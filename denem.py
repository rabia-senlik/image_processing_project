"""Diniz Adient Fikstur Kontrol Sistemi - Test ve Esik Kalibrasyon Scripti (denem.py)

Kullanim:
    1) Dogrudan calistirma (asagidaki IMAGE_NAME degiskenini degistirerek):
       python denem.py

    2) Komut satirindan gorsel belirterek:
       python denem.py "a (42).jpg"
       python denem.py "a (9).jpg"

    3) Coklu karsilastirma modu (Problem gorsellerini topluca analiz eder):
       python denem.py --batch

    4) Tum 220 gorseli tarama modu:
       python denem.py --all

    5) Sadece saf Inference + Karar hiz testi:
       python denem.py "a (65).jpg" --benchmark
"""

import argparse
import os
import re
import time
from typing import Any

import cv2
import numpy as np

from image_processing.detector import (
    LB_MIN_DARK_RATIO,
    RIVET_MAX_MANDREL_RATIO,
    RIVET_MIN_AREA,
    RIVET_MIN_BRIGHT_PIXELS,
    RIVET_MIN_CIRCULARITY,
    RIVET_MIN_HOLE_CONTRAST,
    RIVET_MIN_PEAK_P98,
    ROIS,
    UB_MIN_DARK_RATIO,
    detect_rois,
)

# ==============================================================================
# 1. TEST EDILECEK GORSEL AYARI (Ister burayi degistir, ister parametre ver)
# ==============================================================================
IMAGE_NAME = "a (42).jpg"
SPS_DIR = "SPS"
OUTPUT_DIR = "saved_images"


def _natural_sort_key(filename: str) -> int:
    nums = re.findall(r"\d+", filename)
    return int(nums[0]) if nums else 0


def analyze_image(
    image_path: str,
    rois: dict[str, dict[str, Any]] | None = None,
    save_dashboard: bool = True,
) -> dict[str, Any]:
    """Tek bir gorseli uretim motoru (detect_rois) ile analiz edip tum metrikleri raporlar."""
    active_rois = ROIS if rois is None else rois

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Gorsel bulunamadi: {image_path}")

    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Gorsel yuklenemedi: {image_path}")

    results, details = detect_rois(img, rois=active_rois)

    metrics: dict[str, dict[str, Any]] = {}
    crops_data: dict[str, dict[str, np.ndarray]] = {}

    for name, cfg in active_rois.items():
        d = details[name]
        is_ok = results[name]
        fail_reasons: list[str] = []

        if "Percin" in name:
            p98 = d["p98"]
            bright_count = d["bright_pixels"]
            largest_area = d["largest_area"]
            circularity = d["circularity"]
            hole_contrast = d["hole_contrast"]
            mandrel_ratio = d["mandrel_ray_ratio"]

            if p98 < RIVET_MIN_PEAK_P98:
                fail_reasons.append(f"Parlaklik Dusuk ({p98:.0f} < {RIVET_MIN_PEAK_P98:.0f})")
            if bright_count < RIVET_MIN_BRIGHT_PIXELS:
                fail_reasons.append(f"Piksel Az ({bright_count} < {RIVET_MIN_BRIGHT_PIXELS})")
            if largest_area < RIVET_MIN_AREA:
                fail_reasons.append(f"Alan Kucuk ({largest_area:.1f} < {RIVET_MIN_AREA:.0f})")
            if circularity < RIVET_MIN_CIRCULARITY:
                fail_reasons.append(f"Daire Degil ({circularity:.2f} < {RIVET_MIN_CIRCULARITY:.2f})")
            if hole_contrast < RIVET_MIN_HOLE_CONTRAST:
                fail_reasons.append(f"Ic Delik Yok/Pim Var ({hole_contrast:.0f} < {RIVET_MIN_HOLE_CONTRAST:.0f})")
            if mandrel_ratio > RIVET_MAX_MANDREL_RATIO:
                fail_reasons.append(f"Pim Kuyrugu Var ({mandrel_ratio:.2f} > {RIVET_MAX_MANDREL_RATIO:.2f})")

            metrics[name] = {
                "label": cfg["label"],
                "status": "OK" if is_ok else "NOK",
                "p98": p98,
                "rel_thresh": d["rel_thresh"],
                "bright_count": bright_count,
                "largest_area": largest_area,
                "circularity": circularity,
                "has_hole": d["has_inner_hole"],
                "hole_contrast": hole_contrast,
                "mandrel_ratio": mandrel_ratio,
                "mean_gray": d["mean_gray"],
                "fail_reasons": fail_reasons,
            }
        else:
            dark_ratio = d["dark_ratio"]
            min_dr = UB_MIN_DARK_RATIO if name == "Ust_Braket" else LB_MIN_DARK_RATIO
            if dark_ratio < min_dr:
                fail_reasons.append(
                    f"Koyu Alan Yetersiz (%{dark_ratio * 100:.1f} < %{min_dr * 100:.0f})"
                )

            metrics[name] = {
                "label": cfg["label"],
                "status": "OK" if is_ok else "NOK",
                "dark_ratio": dark_ratio,
                "adapt_thresh": d["adapt_thresh"],
                "ref_p90": d["ref_p90"],
                "mean_gray": d["mean_gray"],
                "fail_reasons": fail_reasons,
            }

        crops_data[name] = {
            "crop": d["crop"],
            "gray": d["gray"],
            "blur": d["blur"],
            "thresh": d["thresh"],
        }

    dashboard_path = None
    if save_dashboard:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        safe_name = base_name.replace(" ", "_").replace("(", "").replace(")", "")
        dashboard_img = create_dashboard(crops_data, metrics, results, base_name)
        dashboard_path = os.path.join(OUTPUT_DIR, f"deneme_{safe_name}_analiz.jpg")
        cv2.imwrite(dashboard_path, dashboard_img)

    return {
        "image_path": image_path,
        "image_name": os.path.basename(image_path),
        "results": results,
        "all_ok": all(results.values()),
        "metrics": metrics,
        "dashboard_path": dashboard_path,
    }


def create_dashboard(
    crops_data: dict[str, dict[str, np.ndarray]],
    metrics: dict[str, dict[str, Any]],
    results: dict[str, bool],
    title: str,
) -> np.ndarray:
    """4 sutun (Orijinal, Gri, Filtre, Adaptif Esik) ve 4 satirdan olusan karsilastirma tablosu."""
    cell_w, cell_h = 160, 160
    sidebar_w = 275
    header_h = 60
    cols = ["1. Orijinal ROI", "2. Gri Ton", "3. Filtre (Blur)", "4. Adaptif Esik"]
    rows = ["Percin_1", "Percin_2", "Ust_Braket", "Alt_Braket"]

    total_w = sidebar_w + cell_w * 4
    total_h = header_h + cell_h * 4

    canvas = np.full((total_h, total_w, 3), 30, dtype=np.uint8)

    all_ok = all(results.values())
    bar_color = (40, 140, 40) if all_ok else (40, 40, 180)
    cv2.rectangle(canvas, (0, 0), (total_w, header_h), bar_color, -1)
    status_str = "TUM PARCALAR OK" if all_ok else "NOK - EKSIK / HATALI PARCA!"
    header_text = f"ANALIZ: {title}  |  DURUM: {status_str}"
    cv2.putText(
        canvas,
        header_text,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.82,
        (255, 255, 255),
        2,
    )

    for c_idx, col_name in enumerate(cols):
        x = sidebar_w + c_idx * cell_w
        cv2.putText(
            canvas,
            col_name,
            (x + 10, header_h - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (200, 200, 200),
            1,
        )

    for r_idx, r_key in enumerate(rows):
        y = header_h + r_idx * cell_h
        m = metrics[r_key]
        c = crops_data[r_key]
        is_ok = results[r_key]

        box_color = (0, 200, 0) if is_ok else (0, 0, 220)
        cv2.rectangle(canvas, (10, y + 8), (sidebar_w - 10, y + cell_h - 8), (45, 45, 45), -1)
        cv2.rectangle(canvas, (10, y + 8), (sidebar_w - 10, y + cell_h - 8), box_color, 2)

        cv2.putText(
            canvas,
            f"{m['label']}: {m['status']}",
            (18, y + 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            box_color,
            2,
        )

        if "bright_count" in m:
            cv2.putText(
                canvas,
                f"Daire: {m['circularity']:.2f} | Alan: {m['largest_area']:.0f}",
                (18, y + 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (220, 220, 220),
                1,
            )
            cv2.putText(
                canvas,
                f"Delik Kontrast: {m['hole_contrast']:.0f}",
                (18, y + 82),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (220, 220, 220),
                1,
            )
            cv2.putText(
                canvas,
                f"Pim Kuyruk: {m['mandrel_ratio']:.2f} | Esik: {m['rel_thresh']}",
                (18, y + 104),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (220, 220, 220),
                1,
            )
        else:
            cv2.putText(
                canvas,
                f"Koyu Alan: %{m['dark_ratio'] * 100:.1f}",
                (18, y + 66),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (220, 220, 220),
                1,
            )
            cv2.putText(
                canvas,
                f"Adaptif Esik: {m['adapt_thresh']} (Ref:{m['ref_p90']:.0f})",
                (18, y + 92),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (200, 200, 200),
                1,
            )

        if m["fail_reasons"]:
            fail_str = m["fail_reasons"][0]
            cv2.putText(
                canvas,
                fail_str,
                (18, y + 136),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (0, 165, 255),
                1,
            )

        cell_images = [
            c["crop"],
            cv2.cvtColor(c["gray"], cv2.COLOR_GRAY2BGR),
            cv2.cvtColor(c["blur"], cv2.COLOR_GRAY2BGR),
            cv2.cvtColor(c["thresh"], cv2.COLOR_GRAY2BGR),
        ]

        for c_idx, c_img in enumerate(cell_images):
            cx = sidebar_w + c_idx * cell_w
            resized = cv2.resize(c_img, (cell_w - 6, cell_h - 6), interpolation=cv2.INTER_NEAREST)
            canvas[y + 3 : y + cell_h - 3, cx + 3 : cx + cell_w - 3] = resized
            cv2.rectangle(canvas, (cx + 1, y + 1), (cx + cell_w - 2, y + cell_h - 2), (80, 80, 80), 1)

    return canvas


def print_report(res: dict[str, Any]) -> None:
    """Terminalde detayli, okunakli bir kalibrasyon raporu basar."""
    print("=" * 84)
    print(f" GORSEL ANALIZ RAPORU: {res['image_name']}")
    status_str = (
        ">>> GENEL DURUM: OK (TUM PARCALAR MEVCUT) <<<"
        if res["all_ok"]
        else ">>> GENEL DURUM: NOK (EKSIK / HATALI PARCA VAR!) <<<"
    )
    print(f" {status_str}")
    print("=" * 84)

    for name, m in res["metrics"].items():
        print(f"\n[{m['label']}] -> DURUM: {m['status']}")
        print(f"  * Ortalama Gri Tonu          : {m['mean_gray']:.1f} / 255")

        if "bright_count" in m:
            print(f"  * Tepe Parlaklik (p98)       : {m['p98']:.1f} (Min Sinir: {RIVET_MIN_PEAK_P98:.0f}, Adaptif Esik: {m['rel_thresh']})")
            print(f"  * Parlak Piksel Sayisi       : {m['bright_count']} (Min Sinir: {RIVET_MIN_BRIGHT_PIXELS})")
            print(f"  * En Buyuk Kontur Alani      : {m['largest_area']:.1f} px^2 (Min Sinir: {RIVET_MIN_AREA:.0f})")
            print(f"  * Dairesellik Skoru (0-1)    : {m['circularity']:.3f} (Min Sinir: {RIVET_MIN_CIRCULARITY:.2f})")
            print(f"  * Pop-Percin Delik Kontrasti : {m['hole_contrast']:.1f} (Min Sinir: {RIVET_MIN_HOLE_CONTRAST:.0f})")
            print(f"  * Pim/Mandrel Kuyruk Orani   : {m['mandrel_ratio']:.3f} (Max Sinir: {RIVET_MAX_MANDREL_RATIO:.2f})")
        else:
            min_dr = UB_MIN_DARK_RATIO if name == "Ust_Braket" else LB_MIN_DARK_RATIO
            print(f"  * Koyu Piksel Orani          : %{m['dark_ratio'] * 100:.1f} (Min Sinir: %{min_dr * 100:.0f})")
            print(f"  * Adaptif Koyu Esik          : {m['adapt_thresh']} (Referans Pozlama p90: {m['ref_p90']:.0f})")

        if m["fail_reasons"]:
            print(f"  ! HATA / EKSIKLIK NEDENI     : {', '.join(m['fail_reasons'])}")

    if res["dashboard_path"]:
        print("\n" + "-" * 84)
        print(f" [KAYDEDILEN ON ISLEME TABLOSU]: {res['dashboard_path']}")
        print("-" * 84)


def print_benchmark_report(stats: dict[str, Any]) -> None:
    """Saf goruntu isleme (Inference) ve Karar surelerini gosteren performans tablosu basar."""
    print("=" * 84)
    print(" SAF ALGORITMA PERFORMANS RAPORU (Gorsel Yakalama / Disk Okuma HARIC)")
    print("=" * 84)
    print(f" Test Edilen Gorsel       : {stats['image_name']} (1280x1280)")
    print(f" Orneklem Sayisi          : {stats['iterations']} iterasyon (CPU Cache Isitilmis)")
    verdict_str = (
        "ONAYLANDI (OK) - Tum Parcalar Mevcut"
        if stats["all_ok"]
        else f"REDDEDILDI (NOK) - Eksik/Hatali: {', '.join(stats['missing'])}"
    )
    print(f" Genel Parca Durumu       : {verdict_str}")
    print("-" * 84)
    print(
        f" ⏱️  SAF INFERENCE SURESI : {stats['avg_infer_ms']:.4f} ms "
        f"({stats['avg_infer_ms'] * 1000.0:.1f} mikrosaniye)\n"
        f"     * Min Sure            : {stats['min_infer_ms']:.4f} ms ({stats['min_infer_ms'] * 1000.0:.1f} µs)\n"
        f"     * Max Sure            : {stats['max_infer_ms']:.4f} ms ({stats['max_infer_ms'] * 1000.0:.1f} µs)"
    )
    print("-" * 84)
    print(
        f" 🧠  SAF KARAR SURESI     : {stats['avg_dec_ms']:.4f} ms "
        f"({stats['avg_dec_ms'] * 1000.0:.1f} mikrosaniye)\n"
        f"     * Min Sure            : {stats['min_dec_ms']:.4f} ms ({stats['min_dec_ms'] * 1000.0:.1f} µs)\n"
        f"     * Max Sure            : {stats['max_dec_ms']:.4f} ms ({stats['max_dec_ms'] * 1000.0:.1f} µs)"
    )
    print("-" * 84)
    print(
        f" 🚀  TOPLAM ALGORITMA     : {stats['total_algo_ms']:.4f} ms "
        f"({stats['total_algo_ms'] * 1000.0:.1f} mikrosaniye)"
    )
    print(
        f" ⚡  ISLEM KAPASITESI     : {stats['theoretical_fps']:,.0f} FPS "
        f"(Saniyede {stats['theoretical_fps']:,.0f} parca analiz potansiyeli)"
    )
    print("=" * 84)


def benchmark_algorithm(image_path: str, iterations: int = 100) -> dict[str, Any]:
    """Gorseli onceden RAM'e yukler; disk okumayi haric tutarak saf Inference ve Karar surelerini olcer."""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Gorsel bulunamadi: {image_path}")

    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Gorsel yuklenemedi: {image_path}")

    for _ in range(10):
        detect_rois(img)

    infer_times: list[float] = []
    decision_times: list[float] = []
    last_results: dict[str, bool] = {}
    last_missing: list[str] = []
    last_all_ok = True

    for _ in range(iterations):
        t_infer_start = time.perf_counter()
        results, _details = detect_rois(img)
        t_infer = time.perf_counter() - t_infer_start

        t_dec_start = time.perf_counter()
        is_all_ok = all(results.values())
        missing = [ROIS[k]["label"] for k, is_ok in results.items() if not is_ok]
        t_dec = time.perf_counter() - t_dec_start

        infer_times.append(t_infer * 1000.0)
        decision_times.append(t_dec * 1000.0)
        last_results = results
        last_missing = missing
        last_all_ok = is_all_ok

    avg_infer_ms = sum(infer_times) / len(infer_times)
    avg_dec_ms = sum(decision_times) / len(decision_times)
    total_algo_ms = avg_infer_ms + avg_dec_ms
    theoretical_fps = (1000.0 / total_algo_ms) if total_algo_ms > 0 else 0.0

    stats = {
        "image_name": os.path.basename(image_path),
        "iterations": iterations,
        "avg_infer_ms": avg_infer_ms,
        "min_infer_ms": min(infer_times),
        "max_infer_ms": max(infer_times),
        "avg_dec_ms": avg_dec_ms,
        "min_dec_ms": min(decision_times),
        "max_dec_ms": max(decision_times),
        "total_algo_ms": total_algo_ms,
        "theoretical_fps": theoretical_fps,
        "results": last_results,
        "missing": last_missing,
        "all_ok": last_all_ok,
    }

    print_benchmark_report(stats)
    return stats


def run_all_images() -> None:
    """SPS klasorundeki tum gorselleri sirali tarayip ozet tablo basar."""
    files = sorted(
        [f for f in os.listdir(SPS_DIR) if f.lower().endswith(".jpg")],
        key=_natural_sort_key,
    )
    print(f"\n=== TUM SPS KLASORU TARANIYOR ({len(files)} Gorsel) ===\n")
    header = (
        f"{'Gorsel':12s} | {'P1':3s} | {'P2':3s} | {'UB':3s} | {'LB':3s} | {'GENEL':5s} | "
        f"{'P1(C/HC/Ray)':16s} | {'P2(C/HC/Ray)':16s}"
    )
    print(header)
    print("-" * len(header))

    ok_total = 0
    counts = {"Percin_1": 0, "Percin_2": 0, "Ust_Braket": 0, "Alt_Braket": 0}
    t_start = time.perf_counter()

    for fname in files:
        res = analyze_image(os.path.join(SPS_DIR, fname), save_dashboard=False)
        m = res["metrics"]
        r = res["results"]
        for k in counts:
            if r[k]:
                counts[k] += 1
        if res["all_ok"]:
            ok_total += 1
        p1_str = f"{m['Percin_1']['circularity']:.2f}/{m['Percin_1']['hole_contrast']:3.0f}/{m['Percin_1']['mandrel_ratio']:.2f}"
        p2_str = f"{m['Percin_2']['circularity']:.2f}/{m['Percin_2']['hole_contrast']:3.0f}/{m['Percin_2']['mandrel_ratio']:.2f}"
        print(
            f"{fname:12s} | {m['Percin_1']['status']:3s} | {m['Percin_2']['status']:3s} | "
            f"{m['Ust_Braket']['status']:3s} | {m['Alt_Braket']['status']:3s} | "
            f"{'OK' if res['all_ok'] else 'NOK':5s} | {p1_str:16s} | {p2_str:16s}"
        )

    elapsed = time.perf_counter() - t_start
    print("-" * len(header))
    print(
        f"OZET ({len(files)} Gorsel, {elapsed:.2f} sn): "
        f"GENEL OK={ok_total} | GENEL NOK={len(files) - ok_total} | "
        f"P1 OK={counts['Percin_1']} | P2 OK={counts['Percin_2']} | "
        f"UB OK={counts['Ust_Braket']} | LB OK={counts['Alt_Braket']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Diniz Adient Goruntu Isleme Esik Kalibrasyon Scripti")
    parser.add_argument("image", nargs="?", default=IMAGE_NAME, help="Analiz edilecek gorsel dosya adi")
    parser.add_argument("--batch", action="store_true", help="Kritik test gorsellerini topluca analiz et")
    parser.add_argument("--all", action="store_true", help="SPS klasorundeki tum 220 gorseli test et")
    parser.add_argument("--benchmark", action="store_true", help="Sadece saf Inference ve Karar benchmark'i calistir")
    args = parser.parse_args()

    if args.all:
        run_all_images()
        return

    if args.batch:
        problem_imgs = [
            "a (9).jpg",    # Percinler cakilmamis/pim var (NOK olmali)
            "a (29).jpg",   # Referans OK (Tumu OK olmali)
            "a (39).jpg",   # Percin 2 pimli (NOK olmali)
            "a (42).jpg",   # Percin 1 pimli + eldiven (NOK olmali)
            "a (59).jpg",   # Her iki percin pimli (NOK olmali)
            "a (61).jpg",   # Parlak cekim: P1 OK, P2 yok, Braketler OK
            "a (65).jpg",   # Referans OK (Tumu OK olmali)
            "a (67).jpg",   # Parlak cekim: P1/P2 pimli, Braketler OK
            "a (88).jpg",   # Her iki percin pimli (NOK olmali)
            "a (111).jpg",  # Koyu cekim: Ust braket YOK (NOK olmali)
            "a (114).jpg",  # Referans OK (Tumu OK olmali)
            "a (115).jpg",  # Koyu cekim: Tumu OK olmali
            "a (116).jpg",  # Koyu cekim: Tumu OK olmali
            "a (120).jpg",  # P1/P2 pimli, Braketler OK
            "a (143).jpg",  # Koyu cekim: Tumu OK olmali
            "a (190).jpg",  # Koyu cekim: Tumu OK olmali
            "a (207).jpg",  # Percin 2 pimli (NOK olmali)
        ]
        print(f"\n=== KRITIK TEST MODU ({len(problem_imgs)} Gorsel Analiz Ediliyor) ===\n")
        header = (
            f"{'Gorsel':12s} | {'P1':3s} | {'P2':3s} | {'UB':3s} | {'LB':3s} | {'GENEL':5s} | "
            f"{'P1(C/HC/Ray)':16s} | {'P2(C/HC/Ray)':16s}"
        )
        print(header)
        print("-" * len(header))

        for img_name in problem_imgs:
            p = os.path.join(SPS_DIR, img_name)
            if not os.path.exists(p):
                print(f"Dosya bulunamadi: {p}")
                continue
            res = analyze_image(p, save_dashboard=True)
            m = res["metrics"]
            p1_str = f"{m['Percin_1']['circularity']:.2f}/{m['Percin_1']['hole_contrast']:3.0f}/{m['Percin_1']['mandrel_ratio']:.2f}"
            p2_str = f"{m['Percin_2']['circularity']:.2f}/{m['Percin_2']['hole_contrast']:3.0f}/{m['Percin_2']['mandrel_ratio']:.2f}"
            print(
                f"{img_name:12s} | {m['Percin_1']['status']:3s} | {m['Percin_2']['status']:3s} | "
                f"{m['Ust_Braket']['status']:3s} | {m['Alt_Braket']['status']:3s} | "
                f"{'OK' if res['all_ok'] else 'NOK':5s} | {p1_str:16s} | {p2_str:16s}"
            )

        print("\nTum gorsellerin on isleme tablolari 'saved_images/' klasorune kaydedildi.")
        return

    target = args.image
    if not os.path.isabs(target) and not os.path.exists(target):
        target = os.path.join(SPS_DIR, target)

    if args.benchmark:
        benchmark_algorithm(target, iterations=100)
        return

    print(f"\nAnaliz baslatiliyor: {target}")
    t0 = time.perf_counter()
    res = analyze_image(target, save_dashboard=True)
    t_total = (time.perf_counter() - t0) * 1000

    print_report(res)
    print(f"Toplam Analiz Suresi (Dashboard Cizimi Dahil): {t_total:.2f} ms\n")

    benchmark_algorithm(target, iterations=100)


if __name__ == "__main__":
    main()
