"""Diniz Adient SPS Kalite Kontrol Sistemi - Sunucu (Server) Motoru ve Canli Operator Web HMI.

Fabrika sunucusu (Docker / Linux / Windows Server) uzerinde 7/24 monitörsüz (headless) olarak
calisir. Kamera + Goruntu Isleme + PLC + SQLite + Zaman Damgali Gorsel Kayit dongusunu yonetir
ve hat yanindaki operator monitorune PyQt tasariminin birebir aynisi olan Web HMI arayuzunu
(http://<SUNUCU_IP>:8000) sunar.

Calistirma:
    1) Sunucu / Docker modu (Operator HMI :8000 + Streamlit Dashboard :8501 birlikte):
       docker compose up -d --build

    2) Yerel test modu (Ikisini de otomatik baslatir ve tarayiciyi acar):
       python server_engine.py
"""

import atexit
import configparser
import os
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import webbrowser
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel

# Ust klasorden (orn. IDE Run butonu ile) calistirilsa bile config.ini, SPS/, logs/ ve DB yollarini AI/ altindan bul
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if os.getcwd() != BASE_DIR:
    os.chdir(BASE_DIR)
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from camera_manager import CameraManager
from database_manager import DatabaseManager
from image_processing.detector import (
    ROIS,
    build_pipeline_dashboard,
    detect_rois,
    draw_rois,
)
from logger_manager import get_logger, recent_logs
from plc_manager import PLCManager

logger = get_logger("VisionServer")


class SettingsUpdate(BaseModel):
    save_input: bool | None = None
    save_output: bool | None = None
    feed_mode: str | None = None
    max_samples: int | None = None


class TriggerRequest(BaseModel):
    feed_mode: str | None = None


class VisionServerController:
    """Sunucu tabanli goruntu isleme, PLC tetikleme ve canli HMI durum yoneticisi."""

    def __init__(self, config_path: str = "config.ini") -> None:
        self.config_path = config_path
        self._load_config()

        self.camera_mgr = CameraManager(config_path=config_path)
        self.plc_mgr = PLCManager(config_path=config_path)
        self.db_mgr = DatabaseManager()

        self.saved_input_dir = os.path.join(self.saved_images_dir, "input")
        self.saved_output_dir = os.path.join(self.saved_images_dir, "output")
        self._io_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="SrvImgSaver")

        if self.save_input:
            os.makedirs(self.saved_input_dir, exist_ok=True)
        if self.save_output:
            os.makedirs(self.saved_output_dir, exist_ok=True)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._plc_thread: threading.Thread | None = None

        self.sequence_id: int = 0
        self.total_count: int = 0
        self.ok_count: int = 0
        self.nok_count: int = 0
        self.latest_status: dict[str, Any] = {}
        self.latest_focus_jpg: bytes = b""
        self.latest_raw_focus_jpg: bytes = b""
        self.latest_full_jpg: bytes = b""
        self.latest_raw_full_jpg: bytes = b""
        self.latest_pipeline_jpg: bytes = b""

    def _load_config(self) -> None:
        config = configparser.ConfigParser()
        if os.path.isfile(self.config_path):
            config.read(self.config_path, encoding="utf-8")

        self.station_id = os.environ.get(
            "STATION_ID", config.get("STATION", "id", fallback="SPS-2026-001")
        )
        self.station_name = os.environ.get(
            "STATION_NAME", config.get("STATION", "station_name", fallback="Istasyon 1")
        )
        self.station_title = os.environ.get(
            "STATION_TITLE",
            config.get("STATION", "name", fallback="SPS Fikstur ve Braket Montaj"),
        )
        self.version_str = config.get("STATION", "version", fallback="v1.0.0")
        self.logo_path = config.get("SETTINGS", "logo_path", fallback="assets/images.jfif")
        self.saved_images_dir = os.environ.get(
            "SAVED_IMAGES_DIR",
            config.get("SETTINGS", "saved_images_directory", fallback="saved_images"),
        )
        self.save_input = config.getboolean("SETTINGS", "save_input_images", fallback=True)
        self.save_output = config.getboolean("SETTINGS", "save_output_images", fallback=True)
        self.max_samples = config.getint("SETTINGS", "max_samples", fallback=100)
        self.feed_mode = os.environ.get(
            "FEED_MODE", config.get("CAMERA", "feed_mode", fallback="sequential")
        )
        self.dashboard_port = int(os.environ.get("DASHBOARD_PORT", "8501"))
        self.plc_poll_enabled = os.environ.get("PLC_POLL_ENABLED", "true").lower() == "true"

    @staticmethod
    def _write_image_and_prune(
        folder: str,
        filepath: str,
        img_data: np.ndarray,
        max_samples: int,
    ) -> None:
        """Gorseli diske yazar ve klasor limitini asan en eski dosyalari temizler."""
        try:
            os.makedirs(folder, exist_ok=True)
            cv2.imwrite(filepath, img_data)
            if max_samples > 0:
                jpgs = sorted(f for f in os.listdir(folder) if f.lower().endswith(".jpg"))
                excess = len(jpgs) - max_samples
                for old_name in jpgs[: max(0, excess)]:
                    try:
                        os.remove(os.path.join(folder, old_name))
                    except OSError:
                        pass
        except OSError as e:
            logger.error(f"Gorsel diske yazilamadi ({filepath}): {e}")

    @staticmethod
    def _encode_jpg(img: np.ndarray, quality: int = 90) -> bytes:
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        return buf.tobytes() if ok else b""

    def run_inspection(self, feed_mode: str | None = None, source: str = "MANUAL") -> dict[str, Any]:
        """Tek bir kamera + goruntu isleme + PLC + DB kontrol dongusu kosturur."""
        with self._lock:
            t_cycle_start = time.perf_counter()
            mode = feed_mode or self.feed_mode

            # 1. Goruntu Yakalama
            img, filename, scenario_desc, t_capture = self.camera_mgr.grab_image(mode=mode)
            if img is None:
                logger.error(f"Frame yakalanamadi: {filename}")
                return {"error": f"Frame yakalanamadi: {filename}"}

            # 2. Goruntu Isleme (detect_rois)
            t_infer_start = time.perf_counter()
            results, details = detect_rois(img)
            t_infer = time.perf_counter() - t_infer_start

            # 3. Karar Verme
            t_dec_start = time.perf_counter()
            all_ok = all(results.values())
            missing_parts = [
                ROIS[name]["label"] for name, is_ok in results.items() if not is_ok
            ]
            t_decision = time.perf_counter() - t_dec_start

            # 4. PLC Haberlesmesi
            _plc_state, t_plc = self.plc_mgr.send_inspection_result(
                all_ok, missing_parts, part_results=results
            )

            # 5. Gorsel Cizimler (Odak Zoom 960x960 + Tam 1280x1280 + 4x4 Analiz Paneli)
            now_local = datetime.now(timezone.utc).astimezone()
            ts_file = now_local.strftime("%Y%m%d_%H%M%S_%f")[:-3]
            ts_display = now_local.strftime("%Y-%m-%d %H:%M:%S")
            status_word = "OK" if all_ok else "NOK"

            annotated = draw_rois(img, results=results, elapsed_sec=t_infer)
            h_img, w_img = annotated.shape[:2]
            if h_img >= 940 and w_img >= 1000:
                focus_crop = cv2.resize(
                    annotated[620:940, 680:1000], (900, 900), interpolation=cv2.INTER_LINEAR
                )
                raw_focus_crop = cv2.resize(
                    img[620:940, 680:1000], (900, 900), interpolation=cv2.INTER_LINEAR
                )
            else:
                focus_crop = annotated
                raw_focus_crop = img

            pipeline_img = build_pipeline_dashboard(
                details,
                results,
                title=f"{filename}  |  {ts_display}  |  GENEL: {status_word}",
            )

            self.latest_focus_jpg = self._encode_jpg(focus_crop, quality=90)
            self.latest_raw_focus_jpg = self._encode_jpg(raw_focus_crop, quality=90)
            self.latest_full_jpg = self._encode_jpg(annotated, quality=85)
            self.latest_raw_full_jpg = self._encode_jpg(img, quality=85)
            self.latest_pipeline_jpg = self._encode_jpg(pipeline_img, quality=90)

            t_total_ms = (time.perf_counter() - t_cycle_start) * 1000.0

            # 6. Sayaclari Guncelle
            self.sequence_id += 1
            self.total_count += 1
            if all_ok:
                self.ok_count += 1
            else:
                self.nok_count += 1

            # 7. Zaman Damgali Input / Output Gorsel Kaydi (Asenkron)
            safe_base = (
                os.path.splitext(filename)[0]
                .replace(" ", "_")
                .replace("(", "")
                .replace(")", "")
            )
            if self.save_input:
                in_path = os.path.join(
                    self.saved_input_dir, f"{ts_file}_{safe_base}_{status_word}_input.jpg"
                )
                self._io_executor.submit(
                    self._write_image_and_prune,
                    self.saved_input_dir,
                    in_path,
                    img.copy(),
                    self.max_samples,
                )
            if self.save_output:
                out_path = os.path.join(
                    self.saved_output_dir, f"{ts_file}_{safe_base}_{status_word}_output.jpg"
                )
                self._io_executor.submit(
                    self._write_image_and_prune,
                    self.saved_output_dir,
                    out_path,
                    pipeline_img,
                    self.max_samples,
                )

            # 8. Veritabanina Asenkron Kayit
            try:
                self.db_mgr.insert_inspection(
                    genel_sonuc=status_word,
                    alt_braket=1 if results.get("Alt_Braket", False) else 0,
                    ust_braket=1 if results.get("Ust_Braket", False) else 0,
                    percin_1=1 if results.get("Percin_1", False) else 0,
                    percin_2=1 if results.get("Percin_2", False) else 0,
                    islem_suresi_ms=t_total_ms,
                    gorsel_yolu=None,
                    timestamp=ts_display,
                )
            except (sqlite3.Error, OSError) as e:
                logger.error(f"Veritabanina kayit basarisiz: {e}")

            # 9. Log Kaydi
            missing_msg = f" - EKSIK: [{', '.join(missing_parts)}]" if not all_ok else ""
            log_line = (
                f"[{source} | {filename} - {scenario_desc}] {status_word}{missing_msg} "
                f"(Yakalama: {t_capture * 1000:.1f}ms, Infer: {t_infer * 1000:.2f}ms, "
                f"Karar: {t_decision * 1000:.2f}ms, PLC: {t_plc * 1000:.1f}ms, Toplam: {t_total_ms:.1f}ms)"
            )
            if all_ok:
                logger.info(log_line)
            else:
                logger.warning(log_line)

            parts_summary = {}
            for key, cfg in ROIS.items():
                d = details[key]
                parts_summary[key] = {
                    "label": cfg["label"],
                    "ok": bool(results[key]),
                    "metric_label": d.get("metric_label", ""),
                }

            self.latest_status = {
                "sequence_id": self.sequence_id,
                "station_id": self.station_id,
                "station_name": self.station_name,
                "station_title": self.station_title,
                "version": self.version_str,
                "timestamp": ts_display,
                "filename": filename,
                "scenario_desc": scenario_desc,
                "source": source,
                "all_ok": all_ok,
                "status_word": status_word,
                "missing_parts": missing_parts,
                "parts": parts_summary,
                "timings_ms": {
                    "capture": round(t_capture * 1000.0, 2),
                    "infer": round(t_infer * 1000.0, 2),
                    "decision": round(t_decision * 1000.0, 3),
                    "plc": round(t_plc * 1000.0, 2),
                    "total": round(t_total_ms, 2),
                },
                "counters": {
                    "total": self.total_count,
                    "ok": self.ok_count,
                    "nok": self.nok_count,
                },
                "comm": {
                    "s7_connected": bool(getattr(self.plc_mgr, "s7_connected", False)),
                    "beckhoff_connected": bool(self.plc_mgr.ads_connected),
                    "plc_ip": self.plc_mgr.plc_ip,
                    "camera_count": self.camera_mgr.physical_camera_count,
                    "camera_name": self.camera_mgr.camera_name,
                },
                "settings": {
                    "save_input": self.save_input,
                    "save_output": self.save_output,
                    "feed_mode": self.feed_mode,
                    "max_samples": self.max_samples,
                    "dashboard_port": self.dashboard_port,
                },
            }
            return self.latest_status

    def update_settings(self, req: SettingsUpdate) -> dict[str, Any]:
        with self._lock:
            if req.save_input is not None:
                self.save_input = req.save_input
                if self.save_input:
                    os.makedirs(self.saved_input_dir, exist_ok=True)
                    logger.info(f"Save Input Images AKTIF -> {self.saved_input_dir}")
            if req.save_output is not None:
                self.save_output = req.save_output
                if self.save_output:
                    os.makedirs(self.saved_output_dir, exist_ok=True)
                    logger.info(f"Save Output Images AKTIF -> {self.saved_output_dir}")
            if req.feed_mode in ("sequential", "scenario"):
                self.feed_mode = req.feed_mode
            if req.max_samples is not None and 10 <= req.max_samples <= 5000:
                self.max_samples = req.max_samples
            if self.latest_status:
                self.latest_status["settings"] = {
                    "save_input": self.save_input,
                    "save_output": self.save_output,
                    "feed_mode": self.feed_mode,
                    "max_samples": self.max_samples,
                    "dashboard_port": self.dashboard_port,
                }
            return {
                "save_input": self.save_input,
                "save_output": self.save_output,
                "feed_mode": self.feed_mode,
                "max_samples": self.max_samples,
            }

    def start_background_plc_polling(self) -> None:
        if not self.plc_poll_enabled:
            return
        self._plc_thread = threading.Thread(
            target=self._plc_poll_loop,
            daemon=True,
            name="PLCTriggerPoller",
        )
        self._plc_thread.start()

    def _plc_poll_loop(self) -> None:
        """Fiziksel PLC bagli oldugunda MAIN.bKameraTetik yukselen kenarini dinler."""
        prev_trigger = False
        while not self._stop_event.is_set():
            if self.plc_mgr.ads_connected:
                cur_trigger = self.plc_mgr.read_trigger()
                if cur_trigger and not prev_trigger:
                    self.run_inspection(source="PLC_TRIGGER")
                prev_trigger = cur_trigger
                time.sleep(0.02)
            else:
                prev_trigger = False
                if self._stop_event.wait(3.0):
                    break
                self.plc_mgr.check_connection(quiet=True)

    def shutdown(self) -> None:
        self._stop_event.set()
        self._io_executor.shutdown(wait=True)
        self.db_mgr.close()


controller: VisionServerController | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    global controller
    logger.info("Diniz Adient Vision Server (Sunucu & Web HMI) baslatiliyor...")
    controller = VisionServerController()
    controller.run_inspection(source="STARTUP")
    controller.start_background_plc_polling()
    logger.info("Vision Server hazir! Operator Web HMI: http://0.0.0.0:8000")
    yield
    if controller is not None:
        controller.shutdown()
    logger.info("Vision Server guvenli sekilde kapatildi.")


app = FastAPI(
    title="Diniz Adient SPS Vision Server & Operator Web HMI",
    version="2.0.0",
    lifespan=lifespan,
)


# -------------------------------------------------------------
# DINIZ ADIENT PYQT TASARIMININ BIREBIR WEB HMI IKIZI
# (Krem/Bej #f1ede5 + Turkuaz #2d7a7a + Analog Saat + Tam Ekran Kamera)
# -------------------------------------------------------------
OPERATOR_HMI_HTML = """<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Diniz Adient - SPS Fikstur Kalite Kontrol</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    height: 100%;
    overflow: hidden;
    font-family: 'Segoe UI', Arial, sans-serif;
    background: #f1ede5;
    color: #2d3436;
  }
  .app-shell {
    height: 100vh;
    display: flex;
    flex-direction: column;
    padding: 14px 22px 16px 22px;
    gap: 14px;
  }

  /* UST BASLIK (Buyuk & Orantili Marka Logosu, Net Basliklar, Buyuk Saat) */
  .top-header {
    height: 124px;
    flex-shrink: 0;
    display: grid;
    grid-template-columns: 1fr auto 1fr;
    align-items: center;
    gap: 18px;
  }
  .logo-box {
    width: min(100%, 500px);
    height: 108px;
    background: #ffffff;
    border-radius: 10px;
    border: 1px solid #d5cfc3;
    padding: 14px 24px;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    box-shadow: 0 2px 6px rgba(0,0,0,0.09);
  }
  .logo-box img { width: 100%; height: 100%; object-fit: contain; display: block; }
  .logo-fallback { font-weight: 800; font-size: 32px; color: #1e5a5a; letter-spacing: 1px; }

  .title-center { text-align: center; }
  .title-id { font-size: 23px; font-weight: 800; color: #1e5a5a; line-height: 1.2; }
  .title-name { font-size: 32px; font-weight: 800; color: #1e5a5a; line-height: 1.2; }
  .title-ver { font-size: 16px; color: #636e72; margin-top: 3px; font-weight: 700; }

  .clock-area {
    display: flex;
    align-items: center;
    justify-content: flex-end;
    gap: 16px;
  }
  .clock-meta {
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    justify-content: center;
    gap: 4px;
  }
  .digital-time {
    font-size: 30px;
    font-weight: 800;
    color: #1e5a5a;
    font-variant-numeric: tabular-nums;
    letter-spacing: 0.8px;
    line-height: 1.05;
  }
  .date-text {
    font-size: 18px;
    font-weight: 800;
    color: #2c3e50;
    white-space: nowrap;
  }
  .analog-clock {
    width: 108px;
    height: 108px;
    flex-shrink: 0;
    filter: drop-shadow(0 2px 4px rgba(0,0,0,0.12));
  }

  /* 3 SUTUNLU ANA GOVDE: Orta pencere gorsel boyutuna tam oturur, Sol ve Sag genisleyip ferahlar! */
  .main-body {
    flex: 1;
    min-height: 0;
    display: grid;
    grid-template-columns: minmax(340px, 1fr) auto minmax(360px, 1fr);
    gap: 20px;
    align-items: stretch;
  }

  /* SOL & SAG PANELLER (Endustriyel Monitor Icin Buyuk & Cok Okunakli) */
  .left-panel, .right-panel {
    display: flex;
    flex-direction: column;
    gap: 10px;
    min-height: 0;
    overflow-y: auto;
    padding-right: 2px;
  }
  .sec-title {
    font-size: 20px;
    font-weight: 800;
    color: #1e3748;
    margin-top: 4px;
    letter-spacing: 0.2px;
  }
  .btn-station {
    width: 100%;
    height: 46px;
    background: #389b9b;
    color: #ffffff;
    border: 1px solid #2d7a7a;
    border-radius: 6px;
    font-size: 18px;
    font-weight: 800;
    cursor: default;
  }
  .status-card {
    background: #ffffff;
    border: 1px solid #d5cfc3;
    border-radius: 8px;
    padding: 14px 16px;
    display: flex;
    flex-direction: column;
    gap: 9px;
    flex-shrink: 0;
    box-shadow: 0 1px 4px rgba(0,0,0,0.05);
  }
  #partsList {
    min-height: 112px;
    flex-shrink: 0;
  }
  .chk-item {
    font-size: 19px;
    font-weight: 800;
    line-height: 1.45;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }
  .chk-ok { color: #1e8449; }
  .chk-nok { color: #d63031; }
  .chk-sub { font-size: 14px; font-weight: 600; color: #7f8c8d; }
  .missing-box {
    margin-top: 6px;
    padding: 10px 12px;
    border-radius: 6px;
    font-size: 16px;
    line-height: 1.45;
    height: 142px;
    min-height: 142px;
    max-height: 142px;
    flex-shrink: 0;
    overflow-y: auto;
  }
  .missing-ok {
    background: #eafaf1;
    border: 1px solid #a9dfbf;
    color: #1e8449;
    font-weight: 700;
  }
  .missing-nok {
    background: #fdecea;
    border: 1px solid #f5c6cb;
    color: #c0392b;
    font-weight: 800;
  }

  .field-lbl { font-size: 15px; font-weight: 700; color: #57606f; margin-top: 2px; }
  .val-box {
    width: 100%;
    height: 44px;
    background: #ffffff;
    border: 1px solid #ced6e0;
    border-radius: 6px;
    padding: 0 14px;
    display: flex;
    align-items: center;
    font-size: 21px;
    font-weight: 800;
    color: #2d3436;
  }
  .ok-nok-line {
    font-size: 19px;
    font-weight: 800;
    margin: 4px 0;
  }
  .feed-select {
    width: 100%;
    height: 44px;
    background: #ffffff;
    border: 1px solid #ced6e0;
    border-radius: 6px;
    padding: 0 12px;
    font-size: 16px;
    font-weight: 700;
    color: #2d3436;
  }
  .btn-grab {
    width: 100%;
    height: 56px;
    background: #389b9b;
    color: #ffffff;
    border: 1px solid #2f8787;
    border-radius: 7px;
    font-size: 20px;
    font-weight: 800;
    cursor: pointer;
    margin-top: 4px;
    box-shadow: 0 2px 5px rgba(0,0,0,0.12);
  }
  .btn-grab:hover { background: #2d7a7a; }
  .btn-grab:active { background: #205c5c; }

  .btn-dashboard {
    width: 100%;
    height: 48px;
    background: #576574;
    color: #ffffff;
    border: 1px solid #434e5a;
    border-radius: 7px;
    font-size: 17px;
    font-weight: 800;
    text-decoration: none;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 8px;
    cursor: pointer;
  }
  .btn-dashboard:hover { background: #434e5a; }

  /* ORTA PANEL: KARE GORSELLE BIREBIR AYNI GENISLIKTE (Siyah Bosluk SIFIR!) */
  .center-card {
    width: clamp(480px, calc(100vh - 276px), 52vw);
    background: #ffffff;
    border: 1px solid #c9c3b8;
    border-radius: 8px;
    display: flex;
    flex-direction: column;
    min-height: 0;
    overflow: hidden;
    box-shadow: 0 2px 8px rgba(0,0,0,0.10);
    transition: width 0.15s ease;
  }
  .center-card.wide-pipeline {
    width: clamp(560px, calc((100vh - 276px) * 1.21), 60vw);
  }
  .station-bar {
    height: 52px;
    flex-shrink: 0;
    background: #2d7a7a;
    padding: 0 16px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }
  .station-bar-left {
    display: flex;
    align-items: center;
    gap: 10px;
    color: #ffffff;
    font-size: 19px;
    font-weight: 800;
  }
  .file-chip {
    background: rgba(255,255,255,0.22);
    color: #ffffff;
    font-size: 14px;
    font-weight: 700;
    padding: 4px 10px;
    border-radius: 12px;
  }
  .station-btns {
    display: flex;
    align-items: center;
    gap: 7px;
  }
  .vbtn {
    height: 34px;
    padding: 0 12px;
    border-radius: 5px;
    font-size: 14px;
    font-weight: 800;
    cursor: pointer;
    border: 1px solid rgba(255,255,255,0.5);
    background: rgba(255,255,255,0.20);
    color: #f1ede5;
  }
  .vbtn:hover { background: rgba(255,255,255,0.36); }
  .vbtn.active {
    background: #ffffff;
    color: #1e5a5a;
    border-color: #ffffff;
  }

  /* GORSEL ALANI: PENCEREYE TAM OTURUR */
  .viewer-area {
    flex: 1;
    min-height: 0;
    background: #14171a;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
  }
  .viewer-area img {
    width: 100%;
    height: 100%;
    object-fit: contain;
    display: block;
  }

  .status-banner {
    height: 54px;
    flex-shrink: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #ffffff;
    font-size: 19px;
    font-weight: 800;
    letter-spacing: 0.4px;
    padding: 0 14px;
    text-align: center;
  }
  .banner-ok { background: #27ae60; }
  .banner-nok { background: #c0392b; }

  /* SAG PANEL (Buyuk LED'ler, Buyuk Yazilar, Net Log) */
  .comm-card {
    background: #ffffff;
    border: 1px solid #d5cfc3;
    border-radius: 8px;
    padding: 14px 16px;
    display: flex;
    flex-direction: column;
    gap: 10px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.05);
  }
  .comm-row {
    display: flex;
    align-items: center;
    gap: 11px;
    font-size: 17px;
    font-weight: 800;
    color: #2d3436;
  }
  .led {
    width: 16px;
    height: 16px;
    border-radius: 50%;
    flex-shrink: 0;
  }
  .led-red { background: #e74c3c; box-shadow: 0 0 6px rgba(231,76,60,0.55); }
  .led-green { background: #27ae60; box-shadow: 0 0 6px rgba(39,174,96,0.55); }
  .cam-status {
    font-size: 15.5px;
    font-weight: 800;
    color: #d35400;
    margin-top: 2px;
  }
  .cam-status.online { color: #27ae60; }

  .settings-card {
    background: #ffffff;
    border: 1px solid #d5cfc3;
    border-radius: 8px;
    padding: 14px 16px;
    display: flex;
    flex-direction: column;
    gap: 11px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.05);
  }
  .chk-row {
    display: flex;
    align-items: center;
    gap: 11px;
    font-size: 17px;
    font-weight: 700;
    color: #2d3436;
    cursor: pointer;
  }
  .chk-row input[type="checkbox"] {
    width: 21px;
    height: 21px;
    accent-color: #2d7a7a;
    cursor: pointer;
  }
  .max-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    font-size: 16.5px;
    font-weight: 700;
    color: #2d3436;
    margin-top: 2px;
  }
  .max-input {
    width: 110px;
    height: 38px;
    background: #ffffff;
    border: 1px solid #ced6e0;
    border-radius: 5px;
    padding: 0 10px;
    font-size: 17px;
    font-weight: 800;
  }

  .log-box {
    flex: 1;
    min-height: 0;
    background: #ffffff;
    border: 1px solid #b2bec3;
    border-radius: 8px;
    padding: 12px 15px;
    font-family: 'Cascadia Mono', Consolas, 'Courier New', monospace;
    font-size: 16.5px;
    font-weight: 600;
    color: #1e272e;
    overflow-y: auto;
    line-height: 1.5;
  }
  .log-line {
    padding: 6px 4px;
    border-bottom: 1px solid #eceff1;
    word-break: break-word;
  }
  .log-line:last-child { border-bottom: none; }
  .log-warn { color: #b33939; }
  .log-err { color: #c0392b; font-weight: 700; }
  .log-ok { color: #1e6b43; }
</style>
</head>
<body>
<div class="app-shell">
  <!-- UST BASLIK -->
  <div class="top-header">
    <div class="logo-box">
      <img src="/api/logo?v=4" alt="DINIZ ADIENT" onerror="this.style.display='none'; document.getElementById('logoFb').style.display='block';" />
      <span id="logoFb" class="logo-fallback" style="display:none;">DINIZ ADIENT</span>
    </div>

    <div class="title-center">
      <div class="title-id" id="stId">SPS-2026-001</div>
      <div class="title-name" id="stTitle">SPS Fikstur ve Braket Montaj</div>
      <div class="title-ver" id="stVer">v1.0.0</div>
    </div>

    <div class="clock-area">
      <div class="clock-meta">
        <div class="digital-time" id="digitalTime">--:--:--</div>
        <div class="date-text" id="dateText">--</div>
      </div>
      <svg class="analog-clock" viewBox="0 0 100 100" aria-label="Saat">
        <circle cx="50" cy="50" r="46" fill="#ffffff" stroke="#1e3748" stroke-width="4" />
        <g stroke="#1e3748" stroke-width="3" stroke-linecap="round">
          <line x1="50" y1="8" x2="50" y2="17" />
          <line x1="50" y1="83" x2="50" y2="92" />
          <line x1="8" y1="50" x2="17" y2="50" />
          <line x1="83" y1="50" x2="92" y2="50" />
        </g>
        <g stroke="#7f8c8d" stroke-width="2" stroke-linecap="round">
          <line x1="50" y1="10" x2="50" y2="15" transform="rotate(30 50 50)" />
          <line x1="50" y1="10" x2="50" y2="15" transform="rotate(60 50 50)" />
          <line x1="50" y1="10" x2="50" y2="15" transform="rotate(120 50 50)" />
          <line x1="50" y1="10" x2="50" y2="15" transform="rotate(150 50 50)" />
          <line x1="50" y1="10" x2="50" y2="15" transform="rotate(210 50 50)" />
          <line x1="50" y1="10" x2="50" y2="15" transform="rotate(240 50 50)" />
          <line x1="50" y1="10" x2="50" y2="15" transform="rotate(300 50 50)" />
          <line x1="50" y1="10" x2="50" y2="15" transform="rotate(330 50 50)" />
        </g>
        <line id="hHand" x1="50" y1="50" x2="50" y2="25" stroke="#1e3748" stroke-width="4.8" stroke-linecap="round" />
        <line id="mHand" x1="50" y1="50" x2="50" y2="17" stroke="#1e3748" stroke-width="3.4" stroke-linecap="round" />
        <line id="sHand" x1="50" y1="50" x2="50" y2="13" stroke="#e74c3c" stroke-width="2" stroke-linecap="round" />
        <circle cx="50" cy="50" r="4" fill="#1e3748" />
        <circle cx="50" cy="50" r="1.8" fill="#e74c3c" />
      </svg>
    </div>
  </div>

  <!-- ANA 3 SUTUNLU GOVDE -->
  <div class="main-body">
    <!-- SOL PANEL -->
    <div class="left-panel">
      <div class="sec-title">Stations</div>
      <button class="btn-station" id="btnStName">İstasyon 1 (SPS)</button>

      <div class="sec-title">Durum Bilgileri</div>
      <div class="status-card">
        <div id="partsList"></div>
        <div id="missingBox" class="missing-box missing-ok">Tüm parçalar eksiksiz!</div>
      </div>

      <div class="sec-title">Indicators</div>
      <div class="field-lbl">Total Operation</div>
      <div class="val-box" id="kTotal">0</div>
      <div class="field-lbl">Performance</div>
      <div class="val-box" id="kTime">0.0 ms</div>
      <div class="ok-nok-line" id="kOkNok">OK: 0 &nbsp;|&nbsp; NOK: 0</div>

      <div class="sec-title">Operations</div>
      <select class="feed-select" id="feedMode" onchange="saveSettings()">
        <option value="sequential">Tüm Klasör Sıralı (1-220)</option>
        <option value="scenario">Test Senaryoları</option>
      </select>
      <button class="btn-grab" onclick="triggerGrab()">Grab Image</button>
      <a class="btn-dashboard" id="dashLink" href="#" target="_blank">📊 Kalite Dashboard (Web)</a>
    </div>

    <!-- ORTA PANEL (GORSEL BOYUTUNA TAM OTURAN KAMERA KARTI) -->
    <div class="center-card" id="centerCard">
      <div class="station-bar">
        <div class="station-bar-left">
          <span id="barStName">İstasyon 1</span>
          <span class="file-chip" id="fileChip">-</span>
        </div>
        <div class="station-btns">
          <button class="vbtn active" id="mFocus" onclick="setView('focus')">🔍 ODAK (ZOOM)</button>
          <button class="vbtn" id="mFull" onclick="setView('full')">🔲 TAM</button>
          <button class="vbtn" id="mPipe" onclick="setView('pipeline')">🔬 4×4 ANALİZ</button>
          <button class="vbtn active" id="btnProc" onclick="toggleProc()">PROC</button>
        </div>
      </div>

      <div class="viewer-area">
        <img id="liveImg" src="/api/image/focus" alt="Istasyon Goruntusu" />
      </div>

      <div id="statusBanner" class="status-banner banner-ok">BEKLEMEDE...</div>
    </div>

    <!-- SAG PANEL -->
    <div class="right-panel">
      <div class="sec-title">Communication</div>
      <div class="comm-card">
        <div class="comm-row">
          <span class="led led-red" id="ledS7"></span>
          <span id="lblS7">Siemens PLC (S7 / TCP-IP)</span>
        </div>
        <div class="comm-row">
          <span class="led led-red" id="ledBeckhoff"></span>
          <span id="lblBeckhoff">Beckhoff PLC (ADS / TCP-IP)</span>
        </div>
        <div class="cam-status" id="lblCam">Connected Cameras: 0/1 (SPS Klasörü Aktif)</div>
      </div>

      <div class="sec-title">Settings</div>
      <div class="settings-card">
        <label class="chk-row">
          <input type="checkbox" id="chkIn" onchange="saveSettings()" />
          <span>Save Input Images</span>
        </label>
        <label class="chk-row">
          <input type="checkbox" id="chkOut" onchange="saveSettings()" />
          <span>Save Output Images</span>
        </label>
        <div class="max-row">
          <span>Maximum Samples:</span>
          <input type="number" class="max-input" id="maxSamples" min="10" max="5000" value="100" onchange="saveSettings()" />
        </div>
      </div>

      <div class="sec-title">Log</div>
      <div class="log-box" id="logBox">Sistem baglaniyor...</div>
    </div>
  </div>
</div>

<script>
  let viewMode = "focus";
  let isProc = true;
  let lastSeq = -1;
  let lastLogKey = "";

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function updateAnalogClock() {
    const now = new Date();
    const s = now.getSeconds();
    const m = now.getMinutes() + s / 60;
    const h = (now.getHours() % 12) + m / 60;
    document.getElementById("sHand").setAttribute("transform", `rotate(${s * 6} 50 50)`);
    document.getElementById("mHand").setAttribute("transform", `rotate(${m * 6} 50 50)`);
    document.getElementById("hHand").setAttribute("transform", `rotate(${h * 30} 50 50)`);
    const pad2 = (n) => String(n).padStart(2, "0");
    document.getElementById("digitalTime").textContent =
      `${pad2(now.getHours())}:${pad2(now.getMinutes())}:${pad2(s)}`;
    document.getElementById("dateText").textContent = now.toLocaleDateString("en-GB", {
      day: "2-digit", month: "long", year: "numeric"
    });
  }
  setInterval(updateAnalogClock, 1000);
  updateAnalogClock();

  function setView(mode) {
    viewMode = mode;
    document.getElementById("mFocus").classList.toggle("active", mode === "focus");
    document.getElementById("mFull").classList.toggle("active", mode === "full");
    document.getElementById("mPipe").classList.toggle("active", mode === "pipeline");
    document.getElementById("centerCard").classList.toggle("wide-pipeline", mode === "pipeline");
    refreshImg();
  }

  function toggleProc() {
    isProc = !isProc;
    const btn = document.getElementById("btnProc");
    btn.textContent = isProc ? "PROC" : "RAW";
    btn.classList.toggle("active", isProc);
    refreshImg();
  }

  function refreshImg() {
    let kind = viewMode;
    if (!isProc && viewMode === "focus") kind = "raw_focus";
    if (!isProc && viewMode === "full") kind = "raw_full";
    document.getElementById("liveImg").src = `/api/image/${kind}?t=${Date.now()}`;
  }

  function applyStatus(data) {
    if (!data) return;

    if (data.logs && data.logs.length > 0) {
      const logKey = `${data.logs.length}|${data.logs[data.logs.length - 1] || ""}`;
      if (logKey !== lastLogKey) {
        lastLogKey = logKey;
        const lb = document.getElementById("logBox");
        lb.innerHTML = data.logs.map((line) => {
          let cls = "log-line";
          if (line.includes(" - ERROR - ")) cls += " log-err";
          else if (line.includes(" - WARNING - ") || line.includes("] NOK")) cls += " log-warn";
          else if (line.includes("] OK ")) cls += " log-ok";
          return `<div class="${cls}">${escapeHtml(line)}</div>`;
        }).join("");
        lb.scrollTop = lb.scrollHeight;
      }
    }

    if (!data.status || !data.status.timings_ms) return;
    const st = data.status;

    document.getElementById("stId").textContent = st.station_id || "SPS-2026-001";
    document.getElementById("stTitle").textContent = st.station_title || "SPS Fikstur ve Braket Montaj";
    document.getElementById("stVer").textContent = st.version || "v1.0.0";
    document.getElementById("barStName").textContent = st.station_name || "İstasyon 1";
    document.getElementById("fileChip").textContent = `${st.filename} | Infer: ${st.timings_ms.infer.toFixed(2)} ms`;

    const dashPort = (st.settings && st.settings.dashboard_port) || 8501;
    document.getElementById("dashLink").href = `${window.location.protocol}//${window.location.hostname}:${dashPort}`;

    const banner = document.getElementById("statusBanner");
    if (st.all_ok) {
      banner.className = "status-banner banner-ok";
      banner.textContent = "ONAYLANDI (OK) - TUM PARCALAR MEVCUT (KLEMPLER ACILDI)";
    } else {
      banner.className = "status-banner banner-nok";
      banner.textContent = `REDDEDILDI (NOK) - ALARM! EKSIK: ${(st.missing_parts || []).join("; ")}`;
    }

    const labels = [
      ["Alt_Braket", "Alt Braket"],
      ["Ust_Braket", "Üst Braket"],
      ["Percin_1", "Perçin-1"],
      ["Percin_2", "Perçin-2"]
    ];
    let pHtml = "";
    for (const [key, trName] of labels) {
      const p = st.parts && st.parts[key];
      if (!p) continue;
      const cls = p.ok ? "chk-ok" : "chk-nok";
      const icon = p.ok ? "✔" : "✖";
      const word = p.ok ? "OK" : "NOK";
      pHtml += `<div class="chk-item ${cls}"><span>${icon} ${trName} ${word}</span></div>`;
    }
    document.getElementById("partsList").innerHTML = pHtml;

    const mBox = document.getElementById("missingBox");
    if (st.all_ok) {
      mBox.className = "missing-box missing-ok";
      mBox.innerHTML = "✔ Tüm parçalar eksiksiz.";
    } else {
      mBox.className = "missing-box missing-nok";
      const bullets = (st.missing_parts || []).map(m => `• ${m}`).join("<br/>");
      mBox.innerHTML = `⚠ EKSIK PARCA:<br/>${bullets}`;
    }

    document.getElementById("kTotal").textContent = st.counters.total;
    document.getElementById("kTime").textContent = `${st.timings_ms.total.toFixed(1)} ms`;
    document.getElementById("kOkNok").innerHTML =
      `<span style="color:#27ae60;">OK: ${st.counters.ok}</span> &nbsp;|&nbsp; <span style="color:#c0392b;">NOK: ${st.counters.nok}</span>`;

    document.getElementById("ledS7").className = "led " + (st.comm.s7_connected ? "led-green" : "led-red");
    document.getElementById("ledBeckhoff").className = "led " + (st.comm.beckhoff_connected ? "led-green" : "led-red");
    document.getElementById("lblBeckhoff").textContent =
      st.comm.beckhoff_connected ? "Beckhoff PLC (ADS / Aktif)" : "Beckhoff PLC (ADS / TCP-IP)";

    const camEl = document.getElementById("lblCam");
    if (st.comm.camera_count > 0) {
      camEl.className = "cam-status online";
      camEl.textContent = `Connected Cameras: ${st.comm.camera_count}/1 (${st.comm.camera_name})`;
    } else {
      camEl.className = "cam-status";
      camEl.textContent = "Connected Cameras: 0/1 (SPS Klasörü Aktif)";
    }

    document.getElementById("chkIn").checked = !!st.settings.save_input;
    document.getElementById("chkOut").checked = !!st.settings.save_output;
    document.getElementById("feedMode").value = st.settings.feed_mode || "sequential";
    if (document.activeElement.id !== "maxSamples") {
      document.getElementById("maxSamples").value = st.settings.max_samples || 100;
    }

    if (st.sequence_id !== lastSeq) {
      lastSeq = st.sequence_id;
      refreshImg();
    }
  }

  async function pollStatus() {
    try {
      const res = await fetch("/api/status");
      if (res.ok) applyStatus(await res.json());
    } catch (e) {}
  }

  async function triggerGrab() {
    const mode = document.getElementById("feedMode").value;
    await fetch("/api/trigger", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ feed_mode: mode })
    });
    await pollStatus();
  }

  async function saveSettings() {
    const msVal = parseInt(document.getElementById("maxSamples").value, 10) || 100;
    await fetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        save_input: document.getElementById("chkIn").checked,
        save_output: document.getElementById("chkOut").checked,
        feed_mode: document.getElementById("feedMode").value,
        max_samples: msVal
      })
    });
  }

  document.addEventListener("keydown", (e) => {
    if (e.code === "Space" && !["SELECT", "INPUT"].includes(document.activeElement.tagName)) {
      e.preventDefault();
      triggerGrab();
    } else if (e.key === "p" || e.key === "P") {
      toggleProc();
    } else if (e.key === "z" || e.key === "Z") {
      setView(viewMode === "focus" ? "full" : "focus");
    }
  });

  pollStatus();
  setInterval(pollStatus, 600);
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def operator_hmi() -> HTMLResponse:
    """Hat yanindaki operator monitoru icin PyQt tasariminin birebir Web HMI arayuzu."""
    return HTMLResponse(
        content=OPERATOR_HMI_HTML,
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@app.get("/api/logo")
def get_logo() -> Response:
    """Diniz Adient logosunun bos kenarlarini kirpar, 3x netlestirir ve orantili PNG olarak sunar."""
    logo_file = controller.logo_path if controller else "assets/images.jfif"
    if not os.path.isfile(logo_file):
        return Response(status_code=404)
    img = cv2.imread(logo_file)
    if img is None:
        return FileResponse(logo_file)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(gray < 235)
    if len(xs) > 0 and len(ys) > 0:
        pad = 8
        y1 = max(0, int(ys.min()) - pad)
        y2 = min(img.shape[0], int(ys.max()) + pad + 1)
        x1 = max(0, int(xs.min()) - pad)
        x2 = min(img.shape[1], int(xs.max()) + pad + 1)
        crop = img[y1:y2, x1:x2].copy()
        crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        crop[crop_gray > 240] = 255
        up = cv2.resize(
            crop,
            (crop.shape[1] * 3, crop.shape[0] * 3),
            interpolation=cv2.INTER_LANCZOS4,
        )
        blur = cv2.GaussianBlur(up, (0, 0), 1.1)
        sharp = cv2.addWeighted(up, 1.25, blur, -0.25, 0)
        sharp_gray = cv2.cvtColor(sharp, cv2.COLOR_BGR2GRAY)
        sharp[sharp_gray > 245] = 255
        img = sharp
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return FileResponse(logo_file)
    return Response(
        content=buf.tobytes(),
        media_type="image/png",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@app.get("/health")
def health_check() -> JSONResponse:
    """Docker ve fabrika izleme sistemleri icin saglik kontrolu."""
    if controller is None:
        return JSONResponse({"status": "starting"}, status_code=503)
    return JSONResponse(
        {
            "status": "healthy",
            "station_id": controller.station_id,
            "total_inspections": controller.total_count,
            "plc_beckhoff_connected": bool(controller.plc_mgr.ads_connected),
            "camera_count": controller.camera_mgr.physical_camera_count,
        }
    )


@app.get("/api/status")
def get_status() -> JSONResponse:
    if controller is None:
        return JSONResponse({"status": None, "logs": []}, status_code=503)
    if controller.latest_status and "comm" in controller.latest_status:
        controller.latest_status["comm"]["beckhoff_connected"] = bool(
            controller.plc_mgr.ads_connected
        )
    return JSONResponse(
        {
            "status": controller.latest_status,
            "logs": list(recent_logs)[-40:],
        }
    )


@app.post("/api/trigger")
def trigger_inspection(req: TriggerRequest | None = None) -> JSONResponse:
    if controller is None:
        return JSONResponse({"error": "Server initializing"}, status_code=503)
    mode = req.feed_mode if req else None
    result = controller.run_inspection(feed_mode=mode, source="WEB_TRIGGER")
    return JSONResponse(result)


@app.post("/api/settings")
def update_settings(req: SettingsUpdate) -> JSONResponse:
    if controller is None:
        return JSONResponse({"error": "Server initializing"}, status_code=503)
    updated = controller.update_settings(req)
    return JSONResponse(updated)


@app.get("/api/image/{kind}")
def get_image(kind: str) -> Response:
    if controller is None:
        return Response(status_code=503)
    image_map = {
        "focus": controller.latest_focus_jpg,
        "raw_focus": controller.latest_raw_focus_jpg,
        "full": controller.latest_full_jpg,
        "raw_full": controller.latest_raw_full_jpg,
        "pipeline": controller.latest_pipeline_jpg,
    }
    data = image_map.get(kind, controller.latest_focus_jpg)
    if not data:
        return Response(status_code=404)
    return Response(
        content=data,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store, max-age=0"},
    )


def _is_port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _ensure_local_streamlit_started(dash_port: int) -> None:
    """Yerel calistirmada (Docker disinda) Streamlit Dashboard'u otomatik baslatir."""
    if _is_port_open(dash_port):
        return
    if not os.path.isfile("dashboard.py"):
        return
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "dashboard.py",
            f"--server.port={dash_port}",
            "--server.headless=true",
            "--browser.gatherUsageStats=false",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    atexit.register(proc.terminate)


if __name__ == "__main__":
    host = os.environ.get("SERVER_HOST", "0.0.0.0")
    port = int(os.environ.get("SERVER_PORT", "8000"))
    dash_port = int(os.environ.get("DASHBOARD_PORT", "8501"))
    in_docker = os.path.exists("/.dockerenv")
    auto_open = os.environ.get("AUTO_OPEN_BROWSER", "true").lower() == "true"

    if not in_docker:
        _ensure_local_streamlit_started(dash_port)
        hmi_url = f"http://localhost:{port}"
        dash_url = f"http://localhost:{dash_port}"
        print("=" * 72)
        print(f" 1) CANLI OPERATOR EKRANI (HMI)  : {hmi_url}")
        print(f" 2) KALITE DASHBOARD & PDF (WEB) : {dash_url}")
        print("=" * 72)
        if auto_open:
            threading.Timer(1.5, webbrowser.open, args=[hmi_url]).start()

    uvicorn.run("server_engine:app", host=host, port=port, reload=False)
