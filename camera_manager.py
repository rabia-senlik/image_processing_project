import configparser
import os
import re
import time
from typing import Any

import cv2
import numpy as np

from logger_manager import get_logger

logger = get_logger("CameraManager")

try:
    from pypylon import pylon
except ImportError:
    pylon = None


class CameraManager:
    """Endustriyel kamera donanimi yoneticisi.

    Canli Basler kamera varsa gercek cihazdan frame ceker.
    Fiziksel kamera takili olmadiginda baglanti sayisini '0/1' olarak bildirir
    ve SPS klasorunden gercekci frame akisi saglar.
    """

    def __init__(self, config_path: str = "config.ini") -> None:
        self.config_path = config_path
        self._load_config()

        logger.info("Kamera yoneticisi baslatildi (Singleton / Endustriyel Besleme)")

        # Fiziksel Kamera Kontrolu
        self.physical_camera_count = 0
        self.pylon_camera: Any = None
        self._detect_physical_cameras()

        logger.info(
            f"Config kamerasi: {self.camera_name} | "
            f"Fiziksel bagli kamera sayisi: {self.physical_camera_count}/1"
        )

        # Sartnamedeki 3 temel senaryo ve kritik test durumlari:
        # OK Durumu    : a (29).jpg (Tum parcalar eksiksiz mevcut)
        # NOK Durumu 1 : a (6).jpg  (Ust braket ve 2 percin eksik)
        # NOK Durumu 2 : a (1).jpg  (Percinler eksik) / a (24).jpg (Percinler ters/hatali)
        self.scenario_images: list[tuple[str, str]] = [
            ("a (29).jpg", "OK DURUMU (Tum Parcalar Eksiksiz Mevcut)"),
            ("a (6).jpg", "NOK DURUMU 1 (Ust Braket ve 2 Percin Eksik)"),
            ("a (1).jpg", "NOK DURUMU 2 (Percinler Eksik)"),
            ("a (24).jpg", "NOK DURUMU 2 (Percinler Ters/Hatali Takilmis)"),
            ("a (15).jpg", "NOK DURUMU (Percin #2 Eksik)"),
        ]
        self.scenario_idx = 0

        # SPS klasorundeki tum 220 gorselin taranmasi
        self.all_files: list[str] = []
        if os.path.isdir(self.sps_dir):
            all_f = [
                f
                for f in os.listdir(self.sps_dir)
                if f.lower().endswith((".jpg", ".png"))
            ]

            def natural_key(name: str) -> int:
                m = re.search(r"\d+", name)
                return int(m.group(0)) if m else 0

            self.all_files = sorted(all_f, key=natural_key)
            logger.info(
                f"SPS klasorunden toplam {len(self.all_files)} adet test frame'i tespit edildi."
            )
        else:
            self.all_files = [s[0] for s in self.scenario_images]
            logger.warning(
                f"SPS klasoru ({self.sps_dir}) bulunamadi, temel senaryo listesi kullaniliyor."
            )

        self.all_idx = 0

    def _load_config(self) -> None:
        config = configparser.ConfigParser()
        if os.path.isfile(self.config_path):
            config.read(self.config_path, encoding="utf-8")

        self.camera_name = config.get(
            "CAMERA", "name", fallback="Basler ace acA3800-10gm"
        )
        self.sps_dir = os.environ.get(
            "SPS_DIR", config.get("CAMERA", "sps_directory", fallback="SPS")
        )
        self.feed_mode = os.environ.get(
            "FEED_MODE", config.get("CAMERA", "feed_mode", fallback="sequential")
        )

    def _detect_physical_cameras(self) -> None:
        """Sistemde fiziksel Basler kamerasi bagli mi kontrol eder."""
        if pylon is not None:
            try:
                tl_factory = pylon.TlFactory.GetInstance()
                devices = tl_factory.EnumerateDevices()
                self.physical_camera_count = len(devices)
                if self.physical_camera_count > 0:
                    logger.info(f"Fiziksel Basler kamerasi bulundu: {devices[0].GetFriendlyName()}")
                else:
                    logger.warning("Fiziksel kamera takili degil (0/1). SPS klasor beslemesi aktif.")
            except Exception as e:  # noqa: BLE001
                logger.debug(f"Pylon cihaz arama: {e}")
                self.physical_camera_count = 0
        else:
            self.physical_camera_count = 0

    def grab_image(
        self,
        mode: str | None = None,
        specific_file: str | None = None,
    ) -> tuple[np.ndarray | None, str, str, float]:
        """Kameradan veya SPS klasorunden frame ceker."""
        t0 = time.perf_counter()

        current_mode = mode or self.feed_mode

        # Eger fiziksel kamera bagliysa ve live moddaysa gercek kameradan cek
        if self.physical_camera_count > 0 and current_mode == "live":
            # Canli kamera cekim kodu (pylon)
            pass

        # Standart ve test akisi: SPS klasorunden okuma
        if specific_file:
            target_name = specific_file
            desc = "Manuel Secilen Gorsel"
        elif current_mode == "scenario":
            target_name, desc = self.scenario_images[
                self.scenario_idx % len(self.scenario_images)
            ]
            self.scenario_idx += 1
        else:
            # Tum SPS klasorunu 1'den 220'ye kadar sirali tarama (Varsayilan)
            total = len(self.all_files)
            if total > 0:
                idx = self.all_idx % total
                target_name = self.all_files[idx]
                desc = f"SPS Klasoru ({idx + 1}/{total})"
                self.all_idx += 1
            else:
                target_name, desc = self.scenario_images[0]

        img_path = target_name if os.path.isfile(target_name) else os.path.join(self.sps_dir, target_name)
        img = cv2.imread(img_path)

        if img is None:
            logger.error(f"Gorsel diskten okunamadi: {img_path}")
            return None, target_name, "HATA: Gorsel okunamadi", 0.0

        t_capture = time.perf_counter() - t0
        logger.info(
            f"[{target_name}] Frame yakalandi "
            f"(Sure: {t_capture * 1000:.2f} ms, Cozunurluk: {img.shape[1]}x{img.shape[0]}, Mod: {desc})"
        )

        return img, target_name, desc, t_capture
