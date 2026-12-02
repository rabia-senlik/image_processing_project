import copy
import os
import re
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageTk

# main.py icindeki dedeksiyon fonksiyonunu canli test icin cagirabilme
try:
    from main import ROIS as MAIN_ROIS
    from main import detect_rois
except ImportError:
    MAIN_ROIS = None
    detect_rois = None

# -------------------------------------------------------------
# SPS Fikstur Kontrol - 4'lu ROI Kalibrasyon Arayuzu (Tkinter)
# -------------------------------------------------------------

DEFAULT_ROIS: dict[str, dict[str, Any]] = {
    "Percin_1": {
        "label": "Percin #1",
        "bbox": [816, 704, 26, 26],
        "hex_color": "#00e676",  # Canli Yesil
        "bgr_color": (0, 255, 0),
    },
    "Percin_2": {
        "label": "Percin #2",
        "bbox": [816, 731, 26, 24],
        "hex_color": "#ffd600",  # Sari
        "bgr_color": (0, 255, 255),
    },
    "Ust_Braket": {
        "label": "Ust Braket",
        "bbox": [804, 756, 36, 34],
        "hex_color": "#00e5ff",  # Turkuaz-Mavi
        "bgr_color": (255, 200, 0),
    },
    "Alt_Braket": {
        "label": "Alt Braket",
        "bbox": [759, 817, 63, 66],
        "hex_color": "#ff9100",  # Turuncu
        "bgr_color": (0, 165, 255),
    },
}

IMAGE_FILES = ["a (29).jpg", "a (24).jpg", "a (15).jpg", "a (6).jpg", "a (1).jpg"]


class ROICalibratorApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("SPS Fikstur - 4'lu ROI Kalibrasyon ve Ayar Paneli")
        self.root.geometry("1260x860")
        self.root.minsize(1100, 750)
        self.root.configure(bg="#1e1e1e")

        # Mevcut ROI verileri (Varsayilandan kopyala)
        self.rois: dict[str, dict[str, Any]] = copy.deepcopy(DEFAULT_ROIS)
        self.roi_keys = list(self.rois.keys())

        # Gorsel yukleme
        self.current_img_idx = 0
        self.current_cv_image: np.ndarray | None = None
        self.tk_canvas_image: ImageTk.PhotoImage | None = None

        # Gorunum Modu: 'zoom' (Odakli yakin cekim) veya 'full' (Tam gorsel)
        self.view_mode = tk.StringVar(value="zoom")
        self.zoom_bounds = (710, 650, 930, 930)  # (x1, y1, x2, y2)

        # Fare ile kutu tasima/boyutlandirma durumu
        self.drag_roi_key: str | None = None
        self.drag_mode: str | None = None  # 'move' veya 'resize'
        self.drag_start_x = 0
        self.drag_start_y = 0
        self.drag_orig_bbox = [0, 0, 0, 0]

        # Slider arayuz kontrolleri referanslari
        self.slider_vars: dict[str, dict[str, tk.IntVar]] = {}
        self.preview_labels: dict[str, tk.Label] = {}
        self.crop_photo_refs: dict[str, ImageTk.PhotoImage] = {}
        self.test_result_labels: dict[str, tk.Label] = {}

        self._build_ui()
        self._load_image(0)
        self._refresh_all_sliders()
        self._update_display()

    def _build_ui(self) -> None:
        # 1. Ust Bilgi ve Arac Cubugu
        top_bar = tk.Frame(self.root, bg="#252526", height=45)
        top_bar.pack(side=tk.TOP, fill=tk.X, padx=8, pady=(8, 4))

        tk.Label(
            top_bar,
            text="Gorsel:",
            font=("Segoe UI", 10, "bold"),
            fg="#ffffff",
            bg="#252526",
        ).pack(side=tk.LEFT, padx=(10, 4), pady=6)

        self.img_combobox = ttk.Combobox(
            top_bar, values=IMAGE_FILES, state="readonly", width=14
        )
        self.img_combobox.current(0)
        self.img_combobox.bind("<<ComboboxSelected>>", self._on_image_combo_select)
        self.img_combobox.pack(side=tk.LEFT, padx=4, pady=6)

        tk.Button(
            top_bar,
            text="Sonraki Gorsel (N)",
            command=self._next_image,
            bg="#3e3e42",
            fg="#ffffff",
            activebackground="#505054",
            relief=tk.FLAT,
            padx=8,
        ).pack(side=tk.LEFT, padx=6)

        # Gorunum Modu Secimi
        tk.Label(
            top_bar,
            text="|  Gorunum:",
            font=("Segoe UI", 10, "bold"),
            fg="#888888",
            bg="#252526",
        ).pack(side=tk.LEFT, padx=(15, 6))

        tk.Radiobutton(
            top_bar,
            text="Odakli Zoom (Detay)",
            variable=self.view_mode,
            value="zoom",
            command=self._update_display,
            bg="#252526",
            fg="#00e5ff",
            selectcolor="#1e1e1e",
            activebackground="#252526",
        ).pack(side=tk.LEFT, padx=4)

        tk.Radiobutton(
            top_bar,
            text="Tam Kamera (Genel)",
            variable=self.view_mode,
            value="full",
            command=self._update_display,
            bg="#252526",
            fg="#cccccc",
            selectcolor="#1e1e1e",
            activebackground="#252526",
        ).pack(side=tk.LEFT, padx=4)

        # Durum mesaji etiketi
        self.status_label = tk.Label(
            top_bar,
            text="Hazir. Kutulari slider ile veya fareyle cizerek ayarlayabilirsiniz.",
            font=("Segoe UI", 9),
            fg="#81c784",
            bg="#252526",
        )
        self.status_label.pack(side=tk.RIGHT, padx=12)

        # 2. Ana Icerik Alani: Sol (Canvas) + Sag (4 ROI Kontrol Panelleri)
        main_content = tk.Frame(self.root, bg="#1e1e1e")
        main_content.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=8, pady=4)

        # Sol: Cizim Tuvali
        canvas_container = tk.Frame(main_content, bg="#2d2d30", bd=1, relief=tk.SOLID)
        canvas_container.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 6))

        self.canvas = tk.Canvas(
            canvas_container, bg="#121212", highlightthickness=0, cursor="crosshair"
        )
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=2, pady=2)

        # Fare Olaylari (Drag & Drop)
        self.canvas.bind("<ButtonPress-1>", self._on_canvas_mouse_down)
        self.canvas.bind("<B1-Motion>", self._on_canvas_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_canvas_mouse_up)

        # Sag: 4 ROI Ayar Kartlari
        right_panel = tk.Frame(main_content, bg="#1e1e1e", width=560)
        right_panel.pack(side=tk.RIGHT, fill=tk.Y, padx=(6, 0))
        right_panel.pack_propagate(False)

        # Sag panel baslik
        header_frame = tk.Frame(right_panel, bg="#252526")
        header_frame.pack(fill=tk.X, pady=(0, 6))
        tk.Label(
            header_frame,
            text="4 ROI CANLI KOORDINAT AYARI",
            font=("Segoe UI", 11, "bold"),
            fg="#ffffff",
            bg="#252526",
        ).pack(side=tk.LEFT, padx=10, pady=6)

        # Kartlari dikey siralayan frame
        cards_frame = tk.Frame(right_panel, bg="#1e1e1e")
        cards_frame.pack(fill=tk.BOTH, expand=True)

        for key in self.roi_keys:
            self._create_roi_card(cards_frame, key)

        # 3. Alt Eylem Butonlari
        actions_frame = tk.Frame(right_panel, bg="#252526")
        actions_frame.pack(fill=tk.X, pady=(8, 0))

        btn_save = tk.Button(
            actions_frame,
            text="[ S ]  main.py DOSYASINA KAYDET",
            command=self._save_to_main_py,
            font=("Segoe UI", 11, "bold"),
            bg="#2e7d32",  # Koyu yesil
            fg="#ffffff",
            activebackground="#388e3c",
            relief=tk.FLAT,
            pady=8,
            cursor="hand2",
        )
        btn_save.pack(fill=tk.X, padx=8, pady=(8, 4))

        sub_btns = tk.Frame(actions_frame, bg="#252526")
        sub_btns.pack(fill=tk.X, padx=8, pady=(0, 8))

        tk.Button(
            sub_btns,
            text="Canli Test Et (OK / NOK)",
            command=self._run_live_test,
            bg="#0277bd",
            fg="#ffffff",
            activebackground="#0288d1",
            relief=tk.FLAT,
            pady=5,
            cursor="hand2",
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))

        tk.Button(
            sub_btns,
            text="Varsayilana Sifirla",
            command=self._reset_to_default,
            bg="#424242",
            fg="#e0e0e0",
            activebackground="#616161",
            relief=tk.FLAT,
            pady=5,
            cursor="hand2",
        ).pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(4, 0))

        # Klavye Kisayollari
        self.root.bind("<n>", lambda _e: self._next_image())
        self.root.bind("<N>", lambda _e: self._next_image())
        self.root.bind("<s>", lambda _e: self._save_to_main_py())
        self.root.bind("<S>", lambda _e: self._save_to_main_py())

    def _create_roi_card(self, parent: tk.Widget, key: str) -> None:
        """Her bir ROI icin bagimsiz, renkli kart paneli olusturur."""
        cfg = self.rois[key]
        card = tk.LabelFrame(
            parent,
            text=f"  {cfg['label']}  ",
            font=("Segoe UI", 10, "bold"),
            fg=cfg["hex_color"],
            bg="#252526",
            bd=1,
            relief=tk.SOLID,
        )
        card.pack(fill=tk.X, pady=3, padx=2)

        content = tk.Frame(card, bg="#252526")
        content.pack(fill=tk.X, padx=6, pady=4)

        # Sol taraf: X, Y, W, H sliderlari
        slider_grid = tk.Frame(content, bg="#252526")
        slider_grid.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.slider_vars[key] = {
            "x": tk.IntVar(value=cfg["bbox"][0]),
            "y": tk.IntVar(value=cfg["bbox"][1]),
            "w": tk.IntVar(value=cfg["bbox"][2]),
            "h": tk.IntVar(value=cfg["bbox"][3]),
        }

        # X Slider
        self._add_slider_row(slider_grid, key, "X", "x", 650, 950, 0)
        # Y Slider
        self._add_slider_row(slider_grid, key, "Y", "y", 650, 950, 1)
        # W Slider
        self._add_slider_row(slider_grid, key, "W", "w", 10, 100, 2)
        # H Slider
        self._add_slider_row(slider_grid, key, "H", "h", 10, 100, 3)

        # Sag taraf: Kırpım onizleme karesi ve Karar durumu
        side_info = tk.Frame(content, bg="#252526", width=80)
        side_info.pack(side=tk.RIGHT, padx=(8, 2))

        lbl_img = tk.Label(side_info, bg="#121212", width=60, height=60)
        lbl_img.pack()
        self.preview_labels[key] = lbl_img

        lbl_res = tk.Label(
            side_info,
            text="-",
            font=("Segoe UI", 8, "bold"),
            fg="#888888",
            bg="#252526",
        )
        lbl_res.pack(pady=(2, 0))
        self.test_result_labels[key] = lbl_res

    def _add_slider_row(
        self,
        parent: tk.Widget,
        key: str,
        label: str,
        coord_key: str,
        from_: int,
        to_: int,
        row: int,
    ) -> None:
        var = self.slider_vars[key][coord_key]

        tk.Label(
            parent,
            text=f"{label}:",
            font=("Segoe UI", 9, "bold"),
            fg="#b0b0b0",
            bg="#252526",
            width=2,
            anchor="w",
        ).grid(row=row, column=0, sticky="w", pady=1)

        scale = tk.Scale(
            parent,
            from_=from_,
            to=to_,
            orient=tk.HORIZONTAL,
            variable=var,
            command=lambda _val: self._on_slider_change(key),
            bg="#252526",
            fg="#ffffff",
            troughcolor="#3e3e42",
            highlightthickness=0,
            bd=0,
            showvalue=False,
            length=180,
        )
        scale.grid(row=row, column=1, sticky="ew", padx=4, pady=1)

        val_label = tk.Label(
            parent,
            textvariable=var,
            font=("Segoe UI", 9, "bold"),
            fg="#ffffff",
            bg="#252526",
            width=4,
            anchor="e",
        )
        val_label.grid(row=row, column=2, sticky="e", pady=1)

    def _on_slider_change(self, key: str) -> None:
        """Kullanici bir slider hareket ettirdiginde bbox'i gunceller ve ekrani tazeler."""
        x = self.slider_vars[key]["x"].get()
        y = self.slider_vars[key]["y"].get()
        w = max(5, self.slider_vars[key]["w"].get())
        h = max(5, self.slider_vars[key]["h"].get())

        self.rois[key]["bbox"] = [x, y, w, h]
        self._update_display()

    def _refresh_all_sliders(self) -> None:
        for key in self.roi_keys:
            bx, by, bw, bh = self.rois[key]["bbox"]
            self.slider_vars[key]["x"].set(bx)
            self.slider_vars[key]["y"].set(by)
            self.slider_vars[key]["w"].set(bw)
            self.slider_vars[key]["h"].set(bh)

    def _load_image(self, idx: int) -> None:
        self.current_img_idx = idx % len(IMAGE_FILES)
        img_name = IMAGE_FILES[self.current_img_idx]
        img_path = (
            img_name if os.path.exists(img_name) else os.path.join("SPS", img_name)
        )
        im = cv2.imread(img_path)
        if im is None:
            im = np.zeros((1280, 1280, 3), dtype=np.uint8)
        self.current_cv_image = im
        self.img_combobox.set(img_name)

    def _on_image_combo_select(self, _event: Any = None) -> None:
        sel_name = self.img_combobox.get()
        if sel_name in IMAGE_FILES:
            idx = IMAGE_FILES.index(sel_name)
            self._load_image(idx)
            self._update_display()

    def _next_image(self) -> None:
        self._load_image(self.current_img_idx + 1)
        self._update_display()

    def _update_display(self) -> None:
        """Canvas ve onizleme kucuk resimlerini gunceller."""
        if self.current_cv_image is None:
            return

        canvas_w = max(200, self.canvas.winfo_width())
        canvas_h = max(200, self.canvas.winfo_height())
        if canvas_w < 50 or canvas_h < 50:
            canvas_w, canvas_h = 580, 720

        mode = self.view_mode.get()
        vis_img = self.current_cv_image.copy()

        if mode == "zoom":
            # Odakli Bolge: (710..930, 650..930)
            zx1, zy1, zx2, zy2 = self.zoom_bounds
            cropped_focus = vis_img[zy1:zy2, zx1:zx2].copy()

            # ROI kutularini ciz
            for key in self.roi_keys:
                bx, by, bw, bh = self.rois[key]["bbox"]
                bgr = self.rois[key]["bgr_color"]
                rx1 = bx - zx1
                ry1 = by - zy1
                rx2 = rx1 + bw
                ry2 = ry1 + bh

                cv2.rectangle(cropped_focus, (rx1, ry1), (rx2, ry2), bgr, 2)
                # Merkez arti
                cx = rx1 + bw // 2
                cy = ry1 + bh // 2
                cv2.drawMarker(
                    cropped_focus, (cx, cy), bgr, cv2.MARKER_CROSS, 6, 1
                )
                cv2.putText(
                    cropped_focus,
                    self.rois[key]["label"],
                    (rx1 + bw + 3, ry1 + bh // 2 + 3),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    bgr,
                    1,
                )

            # Canvas boyutuna gore orantili resize
            h_f, w_f = cropped_focus.shape[:2]
            scale = min(canvas_w / w_f, canvas_h / h_f)
            nw = int(w_f * scale)
            nh = int(h_f * scale)
            display_img = cv2.resize(
                cropped_focus, (nw, nh), interpolation=cv2.INTER_NEAREST
            )
            self.disp_offset = (
                (canvas_w - nw) // 2,
                (canvas_h - nh) // 2,
                scale,
                zx1,
                zy1,
            )

        else:
            # Tam goruntu modu
            for key in self.roi_keys:
                bx, by, bw, bh = self.rois[key]["bbox"]
                bgr = self.rois[key]["bgr_color"]
                cv2.rectangle(vis_img, (bx, by), (bx + bw, by + bh), bgr, 3)
                cv2.putText(
                    vis_img,
                    self.rois[key]["label"],
                    (bx + bw + 5, by + bh // 2 + 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    bgr,
                    2,
                )

            h_f, w_f = vis_img.shape[:2]
            scale = min(canvas_w / w_f, canvas_h / h_f)
            nw = int(w_f * scale)
            nh = int(h_f * scale)
            display_img = cv2.resize(
                vis_img, (nw, nh), interpolation=cv2.INTER_AREA
            )
            self.disp_offset = (
                (canvas_w - nw) // 2,
                (canvas_h - nh) // 2,
                scale,
                0,
                0,
            )

        # Tkinter Canvas'a yukle
        rgb = cv2.cvtColor(display_img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        self.tk_canvas_image = ImageTk.PhotoImage(pil_img)

        self.canvas.delete("all")
        self.canvas.create_image(
            self.disp_offset[0],
            self.disp_offset[1],
            anchor=tk.NW,
            image=self.tk_canvas_image,
        )

        # Sag paneldeki 4 kucuk onizleme karesini guncelle
        for key in self.roi_keys:
            bx, by, bw, bh = self.rois[key]["bbox"]
            ih, iw = self.current_cv_image.shape[:2]
            bx = max(0, min(iw - bw, bx))
            by = max(0, min(ih - bh, by))
            crop = self.current_cv_image[by : by + bh, bx : bx + bw]
            if crop.size > 0:
                crop_zoom = cv2.resize(
                    crop, (60, 60), interpolation=cv2.INTER_NEAREST
                )
                cv2.drawMarker(
                    crop_zoom, (30, 30), (0, 255, 255), cv2.MARKER_CROSS, 8, 1
                )
                crop_rgb = cv2.cvtColor(crop_zoom, cv2.COLOR_BGR2RGB)
                pil_c = Image.fromarray(crop_rgb)
                photo = ImageTk.PhotoImage(pil_c)
                self.crop_photo_refs[key] = photo
                self.preview_labels[key].configure(image=photo)

    def _screen_to_image_coords(self, sx: int, sy: int) -> tuple[int, int]:
        """Canvas uzerindeki pikseli orijinal 1280x1280 koordinatina cevirir."""
        ox, oy, scale, ref_x, ref_y = self.disp_offset
        ix = int((sx - ox) / scale) + ref_x
        iy = int((sy - oy) / scale) + ref_y
        return ix, iy

    def _on_canvas_mouse_down(self, event: tk.Event) -> None:
        ix, iy = self._screen_to_image_coords(event.x, event.y)

        # Kullanicinin tikladigi kutuyu bul (En icten disa)
        selected_key = None
        for key in self.roi_keys:
            bx, by, bw, bh = self.rois[key]["bbox"]
            if bx - 4 <= ix <= bx + bw + 4 and by - 4 <= iy <= by + bh + 4:
                selected_key = key
                break

        if selected_key:
            self.drag_roi_key = selected_key
            bx, by, bw, bh = self.rois[selected_key]["bbox"]
            self.drag_orig_bbox = [bx, by, bw, bh]
            self.drag_start_x = ix
            self.drag_start_y = iy

            # Eger sag-alt koseye yakin tiklandiysa boyutlandir, yoksa tasi
            if abs(ix - (bx + bw)) <= 6 and abs(iy - (by + bh)) <= 6:
                self.drag_mode = "resize"
            else:
                self.drag_mode = "move"
            self.status_label.configure(
                text=f"{self.rois[selected_key]['label']} surukleniyor..."
            )

    def _on_canvas_mouse_drag(self, event: tk.Event) -> None:
        if not self.drag_roi_key or not self.drag_mode:
            return

        ix, iy = self._screen_to_image_coords(event.x, event.y)
        dx = ix - self.drag_start_x
        dy = iy - self.drag_start_y

        obx, oby, obw, obh = self.drag_orig_bbox
        key = self.drag_roi_key

        if self.drag_mode == "move":
            new_x = max(0, min(1280, obx + dx))
            new_y = max(0, min(1280, oby + dy))
            self.slider_vars[key]["x"].set(new_x)
            self.slider_vars[key]["y"].set(new_y)
            self.rois[key]["bbox"][0] = new_x
            self.rois[key]["bbox"][1] = new_y
        elif self.drag_mode == "resize":
            new_w = max(10, min(150, obw + dx))
            new_h = max(10, min(150, obh + dy))
            self.slider_vars[key]["w"].set(new_w)
            self.slider_vars[key]["h"].set(new_h)
            self.rois[key]["bbox"][2] = new_w
            self.rois[key]["bbox"][3] = new_h

        self._update_display()

    def _on_canvas_mouse_up(self, _event: tk.Event) -> None:
        if self.drag_roi_key:
            self.status_label.configure(
                text=f"{self.rois[self.drag_roi_key]['label']} koordinatlari guncellendi."
            )
        self.drag_roi_key = None
        self.drag_mode = None

    def _save_to_main_py(self) -> None:
        """Secilen tum koordinatlari image_processing/detector.py dosyasina regex ile yazar."""
        target_path = os.path.join("image_processing", "detector.py")
        if not os.path.exists(target_path):
            target_path = "main.py"
        if not os.path.exists(target_path):
            messagebox.showerror("Hata", "image_processing/detector.py dosyasi bulunamadi!")
            return

        try:
            with open(target_path, "r", encoding="utf-8") as f:
                content = f.read()

            for key, data in self.rois.items():
                x, y, w, h = data["bbox"]
                pattern = rf'("{key}":\s*\{{[^}}]*?"bbox":\s*)\([^)]+\)'
                replacement = rf"\1({x}, {y}, {w}, {h})"
                content = re.sub(pattern, replacement, content, count=1)

            with open(target_path, "w", encoding="utf-8") as f:
                f.write(content)

            self.status_label.configure(
                text=f"BASARILI: Yeni ROI koordinatlari {target_path} dosyasina kaydedildi!",
                fg="#00e676",
            )
            messagebox.showinfo(
                "Kaydedildi",
                f"Yeni ROI koordinatlari basariyla {target_path} dosyasina yazildi!\n"
                "Artik arayuz calistirildiginda bu yeni koordinatlar kullanilacaktir.",
            )
        except (OSError, RuntimeError) as e:
            messagebox.showerror("Hata", f"Kaydederken hata olustu: {e}")

    def _run_live_test(self) -> None:
        """main.py'deki gercek dedeksiyon fonksiyonunu canli calistirip kartlara yazar."""
        if self.current_cv_image is None:
            return

        if detect_rois is None:
            messagebox.showwarning(
                "Uyari", "main.py dosyasindaki detect_rois fonksiyonuna erisilemedi."
            )
            return

        results, details = detect_rois(self.current_cv_image, self.rois)
        for key in self.roi_keys:
            is_ok = results.get(key, False)
            det = details.get(key, {})
            metric = det.get("metric_label", "")

            color = "#00e676" if is_ok else "#ff5252"
            text = f"{'OK' if is_ok else 'NOK'}\n{metric}"
            self.test_result_labels[key].configure(text=text, fg=color)

        self.status_label.configure(
            text="Canli dedeksiyon testi calistirildi ve sonuclar kartlara yazildi.",
            fg="#00e5ff",
        )

    def _reset_to_default(self) -> None:
        """Varsayilan ortalanmis koordinatlara dondurur."""
        self.rois = copy.deepcopy(DEFAULT_ROIS)
        self._refresh_all_sliders()
        self._update_display()
        self.status_label.configure(
            text="Varsayilan koordinatlara sifirlandi.", fg="#ffd600"
        )


def main() -> None:
    root = tk.Tk()
    # Pencere boyutlandirildiginda canvas'in otomatik guncellenmesi
    app = ROICalibratorApp(root)

    def on_resize(_e: tk.Event) -> None:
        if hasattr(app, "canvas"):
            app._update_display()

    root.bind("<Configure>", lambda e: on_resize(e) if e.widget == root else None)
    root.mainloop()


if __name__ == "__main__":
    main()
