from typing import Any

import cv2
import numpy as np

# -------------------------------------------------------------
# Diniz Adient SPS Fikstur - Sabit ROI Koordinatlari
# Orijinal Cozunurluk: 1280 x 1280 piksel
# -------------------------------------------------------------

ROIS: dict[str, dict[str, Any]] = {
    "Percin_1": {
        "label": "Percin #1",
        "bbox": (816, 704, 26, 26),  # (x, y, w, h) - 1. Percin kafa merkezinde
        "color": (0, 255, 0),         # BGR: Yesil
    },
    "Percin_2": {
        "label": "Percin #2",
        "bbox": (814, 736, 26, 24),  # (x, y, w, h) - 2. Percin kafa ve delik merkezinde
        "color": (0, 255, 255),       # BGR: Sari
    },
    "Ust_Braket": {
        "label": "Ust Braket",
        "bbox": (808, 762, 35, 30),  # (x, y, w, h) - Ust montaj kulagi govdesinde
        "color": (255, 100, 0),       # BGR: Mavi-Turkuaz
    },
    "Alt_Braket": {
        "label": "Alt Braket",
        "bbox": (784, 824, 55, 65),  # (x, y, w, h) - Alt siyah braket kanadinda
        "color": (0, 165, 255),       # BGR: Turuncu
    },
}

# -------------------------------------------------------------
# Kalibre Edilmis Fiziksel Esik Degerleri (220 SPS Gorseli Uzerinde Dogrulanmis)
# -------------------------------------------------------------
RIVET_MIN_PEAK_P98 = 150.0        # Bos siyah delik reddi icin min parlaklik tepe degeri
RIVET_REL_THRESH_RATIO = 0.55     # Isik degisimlerine dayanikli adaptif esik orani (p98'e gore)
RIVET_MIN_REL_THRESH = 85         # Alt taban esik degeri
RIVET_MIN_BRIGHT_PIXELS = 65      # Min parlak piksel sayisi
RIVET_MIN_AREA = 72.0             # Min percin kafasi kontur alani (px^2)
RIVET_MIN_CIRCULARITY = 0.78      # Dairesellik esigi (4*pi*A / P^2)
RIVET_MIN_HOLE_CONTRAST = 105.0   # Cakilmis pop percin ic delik kontrasti (Halka Ort - Merkez Min)
RIVET_MAX_MANDREL_RATIO = 0.56    # Cakilmamis percin pimi (sag-alt kuyruk) max parlaklik orani

UB_EXPOSURE_RATIO = 0.35          # Ust Braket adaptif koyu esik orani (ref_p90'a gore)
UB_MIN_DARK_RATIO = 0.48          # Ust Braket min koyu alan doluluk orani
LB_EXPOSURE_RATIO = 0.40          # Alt Braket adaptif koyu esik orani (ref_p90'a gore)
LB_MIN_DARK_RATIO = 0.58          # Alt Braket min koyu alan doluluk orani

# Cakilmamis percin pimi (mandrel) tespiti icin onceden hesaplanmis sag-alt sektor isinlari
# Acilar: 30..95 derece (5'er derece adimla), Yaricap: 8..16 piksel
_RAY_ANGLES = np.deg2rad(np.arange(30, 96, 5))
_RAY_RADII = np.arange(8, 17)
_RAY_DX = np.round(np.outer(np.cos(_RAY_ANGLES), _RAY_RADII)).astype(np.int32)
_RAY_DY = np.round(np.outer(np.sin(_RAY_ANGLES), _RAY_RADII)).astype(np.int32)


def crop_rois(
    image: np.ndarray,
    rois: dict[str, dict[str, Any]] | None = None,
) -> dict[str, np.ndarray]:
    """Tanimli 4 ROI bolgesini goruntu uzerinden kirpar."""
    active_rois = ROIS if rois is None else rois

    crops: dict[str, np.ndarray] = {}
    for name, config in active_rois.items():
        x, y, w, h = config["bbox"]
        crops[name] = image[y : y + h, x : x + w]
    return crops


def detect_rois(
    image: np.ndarray,
    rois: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, bool], dict[str, dict[str, Any]]]:
    """Isik-adaptif klasik goruntu isleme (Gray, Blur, Adaptif Esikleme, Dairesellik,
    Pop-Percin Ic Delik Kontrasti, Mandrel/Pim Kuyruk Tespiti ve Koyu Alan Orani)
    ile her bir ROI icin VAR / YOK (OK / NOK) karari verir.
    """
    active_rois = ROIS if rois is None else rois
    results: dict[str, bool] = {}
    details: dict[str, dict[str, Any]] = {}

    img_h, img_w = image.shape[:2]

    # Hizli calisma alani (1280x1280'in tamamini cevirmek yerine sadece aktif 320x320 fikstur bolgesi)
    if img_h >= 940 and img_w >= 1000:
        wx0, wy0, wx1, wy1 = 680, 620, 1000, 940
    else:
        wx0, wy0, wx1, wy1 = 0, 0, img_w, img_h

    work_gray = cv2.cvtColor(image[wy0:wy1, wx0:wx1], cv2.COLOR_BGR2GRAY)

    # Pozlama (auto-exposure) dalgalanmalarina karsi referans parlaklik (90. yuzdelik)
    ref_p90 = float(np.percentile(work_gray[::4, ::4], 90))
    ref_p90 = max(ref_p90, 120.0)

    for name, config in active_rois.items():
        x, y, w, h = config["bbox"]
        crop_bgr = image[y : y + h, x : x + w]

        if wx0 <= x and y >= wy0 and (x + w) <= wx1 and (y + h) <= wy1:
            lx, ly = x - wx0, y - wy0
            gray = work_gray[ly : ly + h, lx : lx + w]
            in_work = True
        else:
            gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
            lx, ly = x, y
            in_work = False

        if "Percin" in name:
            # 1. On Isleme: 3x3 Gaussian Blur (pop-percin merkez deligini ve keskin halkayi korur)
            blur = cv2.GaussianBlur(gray, (3, 3), 0)
            p98 = float(np.percentile(blur, 98))

            # 2. Pozlamaya Duyarli Adaptif Esikleme (Koyu cekimlerdeki sahte redleri onler)
            rel_thresh = max(RIVET_MIN_REL_THRESH, int(RIVET_REL_THRESH_RATIO * p98))
            _, thresh = cv2.threshold(blur, rel_thresh, 255, cv2.THRESH_BINARY)
            bright_pixel_count = int(cv2.countNonZero(thresh))

            # 3. Kontur, Alan, Dairesellik ve Merkez Koordinati Analizi
            contours, hierarchy = cv2.findContours(
                thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
            )

            circularity = 0.0
            largest_area = 0.0
            has_inner_hole = False
            cx_loc, cy_loc = w / 2.0, h / 2.0

            if len(contours) > 0:
                cnt = max(contours, key=cv2.contourArea)
                largest_area = float(cv2.contourArea(cnt))
                perimeter = float(cv2.arcLength(cnt, True))
                if perimeter > 0:
                    circularity = float(
                        4.0 * np.pi * (largest_area / (perimeter * perimeter))
                    )
                moments = cv2.moments(cnt)
                if moments["m00"] > 0:
                    cx_loc = moments["m10"] / moments["m00"]
                    cy_loc = moments["m01"] / moments["m00"]
                if hierarchy is not None:
                    for h_info in hierarchy[0]:
                        if h_info[3] != -1:
                            has_inner_hole = True
                            break

            # 4. Pop-Percin Ic Delik Kontrasti (Cakilmis percinde merkez karanlik deliktir;
            #    cakilmamis/ters percinde merkezde parlak celik pim bulunur)
            yy, xx = np.mgrid[0:h, 0:w]
            rr2 = (xx - cx_loc) ** 2 + (yy - cy_loc) ** 2
            center_vals = gray[rr2 <= 4.84]  # r <= 2.2 px
            ring_vals = gray[(rr2 >= 12.25) & (rr2 <= 36.0)]  # 3.5 <= r <= 6.0 px
            center_min = float(center_vals.min()) if center_vals.size > 0 else 255.0
            ring_mean = float(ring_vals.mean()) if ring_vals.size > 0 else 0.0
            hole_contrast = ring_mean - center_min

            # 5. Mandrel / Pim Kuyruk Tespiti (Sag-alt sektorde disari uzanan parlak pim)
            if in_work:
                cx_w = round(lx + cx_loc)
                cy_w = round(ly + cy_loc)
                sx = np.clip(cx_w + _RAY_DX, 0, work_gray.shape[1] - 1)
                sy = np.clip(cy_w + _RAY_DY, 0, work_gray.shape[0] - 1)
                ray_means = work_gray[sy, sx].mean(axis=1)
                mandrel_ray_ratio = float(ray_means.max()) / max(p98, 1.0)
            else:
                mandrel_ray_ratio = 0.0

            # Karar Kriteri (6 fiziksel kosul birlikte dogrulanir)
            is_present = (
                (p98 >= RIVET_MIN_PEAK_P98)
                and (bright_pixel_count >= RIVET_MIN_BRIGHT_PIXELS)
                and (largest_area >= RIVET_MIN_AREA)
                and (circularity >= RIVET_MIN_CIRCULARITY)
                and (hole_contrast >= RIVET_MIN_HOLE_CONTRAST)
                and (mandrel_ray_ratio <= RIVET_MAX_MANDREL_RATIO)
            )

            results[name] = is_present
            details[name] = {
                "crop": crop_bgr,
                "gray": gray,
                "blur": blur,
                "thresh": thresh,
                "metric_val": circularity,
                "metric_label": f"Daire:{circularity:.2f} Delik:{hole_contrast:.0f}",
                "p98": p98,
                "rel_thresh": rel_thresh,
                "bright_pixels": bright_pixel_count,
                "largest_area": largest_area,
                "circularity": circularity,
                "has_inner_hole": has_inner_hole,
                "hole_contrast": hole_contrast,
                "center_min": center_min,
                "ring_mean": ring_mean,
                "mandrel_ray_ratio": mandrel_ray_ratio,
                "mean_gray": float(gray.mean()),
            }

        elif name == "Ust_Braket":
            # Pozlama-adaptif siyah montaj kulagi koyu alan analizi
            blur = cv2.GaussianBlur(gray, (5, 5), 0)
            adapt_thresh = int(np.clip(UB_EXPOSURE_RATIO * ref_p90, 50, 105))
            dark_ratio = float(np.mean(blur < adapt_thresh))
            _, thresh = cv2.threshold(blur, adapt_thresh, 255, cv2.THRESH_BINARY_INV)

            is_present = dark_ratio >= UB_MIN_DARK_RATIO

            results[name] = is_present
            details[name] = {
                "crop": crop_bgr,
                "gray": gray,
                "blur": blur,
                "thresh": thresh,
                "metric_val": dark_ratio,
                "metric_label": f"Koyu Alan: %{dark_ratio * 100:.0f}",
                "dark_ratio": dark_ratio,
                "adapt_thresh": adapt_thresh,
                "ref_p90": ref_p90,
                "mean_gray": float(gray.mean()),
            }

        elif name == "Alt_Braket":
            # Pozlama-adaptif siyah alt braket kanadi analizi
            blur = cv2.GaussianBlur(gray, (5, 5), 0)
            adapt_thresh = int(np.clip(LB_EXPOSURE_RATIO * ref_p90, 50, 110))
            dark_ratio = float(np.mean(blur < adapt_thresh))
            _, thresh = cv2.threshold(blur, adapt_thresh, 255, cv2.THRESH_BINARY_INV)

            is_present = dark_ratio >= LB_MIN_DARK_RATIO

            results[name] = is_present
            details[name] = {
                "crop": crop_bgr,
                "gray": gray,
                "blur": blur,
                "thresh": thresh,
                "metric_val": dark_ratio,
                "metric_label": f"Koyu Alan: %{dark_ratio * 100:.0f}",
                "dark_ratio": dark_ratio,
                "adapt_thresh": adapt_thresh,
                "ref_p90": ref_p90,
                "mean_gray": float(gray.mean()),
            }

    return results, details


def draw_rois(
    image: np.ndarray,
    rois: dict[str, dict[str, Any]] | None = None,
    results: dict[str, bool] | None = None,
    elapsed_sec: float | None = None,
) -> np.ndarray:
    """Goruntu uzerine ROI kutularini ve durum etiketlerini cizer."""
    active_rois = ROIS if rois is None else rois
    annotated = image.copy()

    # Tepe Bilgi Seridi
    if results is not None:
        all_ok = all(results.values())
        header_color = (0, 180, 0) if all_ok else (0, 0, 220)
        header_text = (
            "GENEL DURUM: OK (TUM PARCALAR MEVCUT)"
            if all_ok
            else "GENEL DURUM: NOK (EKSIK / HATALI PARCA VAR)"
        )
        cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 45), (20, 20, 20), -1)
        cv2.putText(
            annotated,
            header_text,
            (25, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            header_color,
            2,
        )

        if elapsed_sec is not None:
            time_text = f"Sure: {elapsed_sec * 1000:.1f} ms"
            cv2.putText(
                annotated,
                time_text,
                (annotated.shape[1] - 260, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.70,
                (0, 255, 255),
                2,
            )

    # 4 ROI Kutusunu ciz
    for name, config in active_rois.items():
        x, y, w, h = config["bbox"]
        label = config["label"]

        if results is not None and name in results:
            is_ok = results[name]
            color = (0, 255, 0) if is_ok else (0, 0, 255)
            status_text = "OK" if is_ok else "NOK"
            display_label = f"{label} {status_text}"
        else:
            color = config["color"]
            display_label = label

        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            annotated,
            display_label,
            (x + w + 8, y + h // 2 + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )

    return annotated


def build_pipeline_dashboard(
    details: dict[str, dict[str, Any]],
    results: dict[str, bool],
    rois: dict[str, dict[str, Any]] | None = None,
    title: str | None = None,
) -> np.ndarray:
    """Her bir ROI icin yapilan Gray, Blur ve Adaptif Esikleme adimlarini gosteren karsilastirmali panel."""
    active_rois = ROIS if rois is None else rois
    target_wh = (155, 155)
    col_titles = [
        "1. Orijinal ROI",
        "2. Gri Ton (Gray)",
        "3. Filtre (Blur)",
        "4. Esikleme (Threshold)",
    ]
    row_keys = ["Percin_1", "Percin_2", "Ust_Braket", "Alt_Braket"]

    top_bar_h = 42 if title else 0
    header_h = 42
    sidebar_w = 225
    grid_w = target_wh[0] * 4
    grid_h = target_wh[1] * 4
    total_w = sidebar_w + grid_w
    total_h = top_bar_h + header_h + grid_h

    canvas = np.full((total_h, total_w, 3), 25, dtype=np.uint8)

    if title:
        all_ok = all(results.values())
        bar_col = (35, 135, 50) if all_ok else (40, 40, 185)
        cv2.rectangle(canvas, (0, 0), (total_w, top_bar_h), bar_col, -1)
        cv2.putText(
            canvas,
            title,
            (14, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    for c_idx, col_title in enumerate(col_titles):
        x_pos = sidebar_w + c_idx * target_wh[0] + 6
        cv2.putText(
            canvas,
            col_title,
            (x_pos, top_bar_h + 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (225, 225, 225),
            1,
            cv2.LINE_AA,
        )

    for r_idx, key in enumerate(row_keys):
        if key not in details:
            continue
        d = details[key]
        is_ok = results.get(key, False)
        y_pos = top_bar_h + header_h + r_idx * target_wh[1]

        label_name = active_rois[key]["label"]
        status_text = "OK (VAR)" if is_ok else "NOK (YOK)"
        status_color = (0, 235, 0) if is_ok else (0, 60, 255)

        cv2.putText(
            canvas,
            label_name,
            (12, y_pos + 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            status_text,
            (12, y_pos + 66),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            status_color,
            2,
            cv2.LINE_AA,
        )

        if "Percin" in key:
            line1 = f"Daire: {d.get('circularity', 0.0):.2f} | Alan: {d.get('largest_area', 0.0):.0f}"
            line2 = f"Delik: {d.get('hole_contrast', 0.0):.0f} | Pim: {d.get('mandrel_ray_ratio', 0.0):.2f}"
        else:
            line1 = f"Koyu Alan: %{d.get('dark_ratio', 0.0) * 100:.1f}"
            line2 = f"Adaptif Esik: {d.get('adapt_thresh', 0)}"

        cv2.putText(
            canvas,
            line1,
            (12, y_pos + 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.41,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            line2,
            (12, y_pos + 124),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.41,
            (175, 175, 175),
            1,
            cv2.LINE_AA,
        )

        img_orig = cv2.resize(d["crop"], target_wh, interpolation=cv2.INTER_NEAREST)
        img_gray = cv2.cvtColor(
            cv2.resize(d["gray"], target_wh, interpolation=cv2.INTER_NEAREST),
            cv2.COLOR_GRAY2BGR,
        )
        img_blur = cv2.cvtColor(
            cv2.resize(d["blur"], target_wh, interpolation=cv2.INTER_LINEAR),
            cv2.COLOR_GRAY2BGR,
        )
        img_thresh = cv2.cvtColor(
            cv2.resize(d["thresh"], target_wh, interpolation=cv2.INTER_NEAREST),
            cv2.COLOR_GRAY2BGR,
        )

        steps = [img_orig, img_gray, img_blur, img_thresh]
        for c_idx, step_img in enumerate(steps):
            x_step = sidebar_w + c_idx * target_wh[0]
            canvas[
                y_pos : y_pos + target_wh[1], x_step : x_step + target_wh[0]
            ] = step_img
            cv2.rectangle(
                canvas,
                (x_step, y_pos),
                (x_step + target_wh[0] - 1, y_pos + target_wh[1] - 1),
                (55, 55, 55),
                1,
            )

        cv2.rectangle(
            canvas,
            (sidebar_w + 3 * target_wh[0], y_pos),
            (sidebar_w + 4 * target_wh[0] - 1, y_pos + target_wh[1] - 1),
            status_color,
            2,
        )

    return canvas
