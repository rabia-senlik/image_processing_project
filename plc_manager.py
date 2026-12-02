import configparser
import os
import socket
import time
from typing import Any

from logger_manager import get_logger

logger = get_logger("PLCManager")

try:
    import pyads
except ImportError:
    pyads = None


class PLCManager:
    """Fiziksel PLC (Beckhoff TwinCAT ADS / Siemens S7) ve klemp iletisim yoneticisi.

    Donanim baglantisi varsa gercek TwinCAT ADS / TCP soket uzerinden degiskenleri yazar.
    Fiziksel baglanti olmadiginda (masabasi test) baglanti durumunu dogru sekilde 'Offline'
    gosterir, sistemi cokertmeden kontrol cevrimini tamamlar.
    """

    def __init__(self, config_path: str = "config.ini") -> None:
        self.config_path = config_path
        self._load_config()

        logger.info(f"Config dosyasindan PLC ayarlari yuklendi (Hedef: {self.plc_ip}:{self.plc_port}, AMS: {self.target_ams})")

        # Donanim durumunu gercek olarak kontrol et
        # Moduler Mimari: Sahada Siemens S7 (snap7) surucusu, test tezgahinda Beckhoff ADS (pyads)
        self.s7_connected = False
        self.tcp_connected = False
        self.ads_connected = False
        self.ads_client: Any = None

        self.check_connection()

        self.clamp_open: bool = False
        self.digital_out_q0: int = 0
        self.last_alarm: str = "ALARM_00: BASLANGIC (BEKLEMEDE)"

    def _load_config(self) -> None:
        config = configparser.ConfigParser()
        if os.path.isfile(self.config_path):
            config.read(self.config_path, encoding="utf-8")

        self.plc_name = config.get("COMMUNICATION", "plc_name", fallback="Beckhoff TwinCAT ADS")
        self.plc_ip = os.environ.get(
            "PLC_IP", config.get("COMMUNICATION", "plc_ip", fallback="192.168.2.5")
        )
        self.plc_port = int(
            os.environ.get(
                "PLC_PORT", str(config.getint("COMMUNICATION", "plc_port", fallback=48898))
            )
        )
        self.target_ams = os.environ.get(
            "PLC_TARGET_AMS",
            config.get("COMMUNICATION", "target_ams", fallback="192.168.2.5.1.1"),
        )
        self.target_port = int(
            os.environ.get(
                "PLC_TARGET_PORT", str(config.getint("COMMUNICATION", "target_port", fallback=851))
            )
        )
        self.timeout_sec = config.getfloat("COMMUNICATION", "timeout_sec", fallback=0.3)

        # 3 Temel PLC Degiskeni (Haberlesme, Tetik, Sistem OK/NOK)
        sec_var = "PLC_VARIABLES" if config.has_section("PLC_VARIABLES") else "COMMUNICATION"
        self.var_heartbeat = config.get(sec_var, "bohaberlesme", fallback="MAIN.boHaberlesme")
        self.var_trigger = config.get(sec_var, "btetik", fallback="MAIN.bKameraTetik")
        self.var_sistem_ok = config.get(sec_var, "bsistem_ok", fallback="MAIN.bSistemOK")

    def check_connection(self, quiet: bool = False) -> tuple[bool, bool]:
        """Fiziksel PLC'ye gercek TCP/IP ve TwinCAT ADS baglanti kontrolu yapar."""
        # 1. TCP/IP Socket Testi (Hizli timeout ile)
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(self.timeout_sec)
            s.connect((self.plc_ip, self.plc_port))
            s.close()
            self.tcp_connected = True
        except OSError:
            self.tcp_connected = False

        # 2. TwinCAT ADS Baglanti Testi
        if pyads is not None and self.tcp_connected:
            try:
                if self.ads_client is not None:
                    try:
                        self.ads_client.close()
                    except Exception:  # noqa: BLE001
                        pass
                    self.ads_client = None
                plc = pyads.Connection(self.target_ams, self.target_port)
                plc.open()
                # Test amacli device state oku
                state = plc.read_state()
                if state is not None:
                    self.ads_connected = True
                    self.ads_client = plc
                else:
                    self.ads_connected = False
            except Exception as e:  # noqa: BLE001
                self.ads_connected = False
                logger.debug(f"ADS baglanti denemesi: {e}")
        else:
            self.ads_connected = False

        if self.tcp_connected and self.ads_connected:
            logger.info(f"PLC baglantisi AKTIF (IP: {self.plc_ip}, ADS AMS: {self.target_ams})")
        elif not quiet:
            logger.warning(
                f"PLC fiziksel baglantisi YOK (Offline). "
                f"TCP: {'BAGLI' if self.tcp_connected else 'KOPUK'}, "
                f"ADS: {'BAGLI' if self.ads_connected else 'KOPUK'}. "
                f"Pazartesi gercek donanima baglandiginda yesile donecektir."
            )

        return self.tcp_connected, self.ads_connected

    def _mark_disconnected(self, reason: str) -> None:
        """ADS baglantisi koptugunda durumu aninda Offline (kirmizi) yapar."""
        was_connected = self.ads_connected or self.tcp_connected
        self.ads_connected = False
        self.tcp_connected = False
        if self.ads_client is not None:
            try:
                self.ads_client.close()
            except Exception:  # noqa: BLE001
                pass
            self.ads_client = None
        if was_connected:
            logger.warning(f"PLC baglantisi KOPTU (Offline): {reason}")

    def send_inspection_result(
        self,
        all_ok: bool,
        missing_parts: list[str],
        part_results: dict[str, bool] | None = None,
    ) -> tuple[dict[str, Any], float]:
        """Muayene sonucunu PLC'ye iletir ve klemp kontrol komutunu gonderir.

        Hedef Sure: < 50 ms
        """
        t0 = time.perf_counter()

        if all_ok:
            self.clamp_open = True
            self.digital_out_q0 = 1  # HIGH -> Klempleri ac
            self.last_alarm = "ALARM_00: TUM PARCALAR OK (KLEMPLER ACILDI)"
            alarm_code = 0
            action_msg = "KLEMPLER ACILDI. Operator montajli parcayi guvenle alabilir."
            logger.info("PLC Sinyali Gonderildi: OK (Q0.0=HIGH, Klemp=ACIK)")
        else:
            self.clamp_open = False
            self.digital_out_q0 = 0  # LOW -> Klempleri kilitli tut
            alarm_code = len(missing_parts)
            missing_names = ", ".join(missing_parts)
            self.last_alarm = f"ALARM_0{alarm_code}: HATALI PARCA! [{missing_names}]"
            action_msg = f"KLEMPLER KILITLI TUTULDU! Parca fiksturden cikarilamaz. Eksik/Kusurlu: {missing_names}"
            logger.warning(f"PLC Sinyali Gonderildi: NOK (Q0.0=LOW, Klemp=KILITLI) - {self.last_alarm}")

        # Gercek ADS Baglantisi Varsa 3 Temel Degiskeni PLC'ye Yaz
        if self.ads_connected and self.ads_client is not None:
            try:
                # 1. Haberlesme canli teyidi (boHaberlesme = True)
                self.ads_client.write_by_name(self.var_heartbeat, True, pyads.PLCTYPE_BOOL)
                # 2. Sistem sonucu (Tum parcalar okey ise True, eksik varsa False)
                self.ads_client.write_by_name(self.var_sistem_ok, all_ok, pyads.PLCTYPE_BOOL)
            except Exception as e:  # noqa: BLE001
                logger.error(f"PLC'ye ADS verisi yazilirken hata: {e}")
                self._mark_disconnected(str(e))
        else:
            # Donanim olmadiginda haberlesme cevrim suresi simülasyonu (~0.8 ms)
            time.sleep(0.0008)

        t_plc = time.perf_counter() - t0

        plc_state = {
            "tcp_connected": self.tcp_connected,
            "ads_connected": self.ads_connected,
            "clamp_open": self.clamp_open,
            "digital_output": self.digital_out_q0,
            "alarm_code": self.last_alarm,
            "action_message": action_msg,
            "plc_time_ms": t_plc * 1000.0,
            "plc_time_sec": t_plc,
        }
        return plc_state, t_plc

    def read_trigger(self) -> bool:
        """PLC'den gelen tetik sinyalini (bKameraTetik) okur."""
        if self.ads_connected and self.ads_client is not None:
            try:
                val = self.ads_client.read_by_name(self.var_trigger, pyads.PLCTYPE_BOOL)
                return bool(val)
            except Exception as e:  # noqa: BLE001
                self._mark_disconnected(f"Tetik okuma hatasi: {e}")
                return False
        return False

