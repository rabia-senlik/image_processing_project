import logging
import os
from collections import deque
from datetime import datetime, timezone
from typing import Any

# -------------------------------------------------------------
# Diniz Adient Endustriyel Log Yoneticisi
# Hem PyQt5 masaustu arayuzunde hem de Headless Docker/Sunucu
# ortaminda (PyQt5 olmadan) sorunsuz calisir.
# Format: YYYY-MM-DD HH:MM:SS,mmm - Module - LEVEL - Message
# Dosya Adi: logs/YYYYMMDD.log (Orn: 20261129.log)
# -------------------------------------------------------------

try:
    from PyQt5.QtCore import QObject, pyqtSignal

    class QtLogBridge(QObject):
        """Log satirlarini PyQt arayuzune canli aktarmak icin Qt Signal koprusu."""

        log_signal = pyqtSignal(str)

    qt_log_bridge: Any = QtLogBridge()
except ImportError:
    qt_log_bridge = None

# Sunucu Web HMI canli log paneli icin son 120 log satirini bellekte tutar
recent_logs: deque[str] = deque(maxlen=120)


class MemoryAndQtLogHandler(logging.Handler):
    """Log satirlarini hem bellek tamponuna (Web HMI) hem varsa PyQt arayuzune aktarir."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            recent_logs.append(msg)
            if qt_log_bridge is not None:
                qt_log_bridge.log_signal.emit(msg)
        except (RecursionError, ValueError, RuntimeError):
            self.handleError(record)


_initialized = False


def setup_logger(logs_dir: str | None = None) -> logging.Logger:
    """Endustriyel gunluk log dosyasini baslatir ve logger nesnesi dondurur."""
    global _initialized
    target_dir = logs_dir or os.environ.get("LOGS_DIR", "logs")
    os.makedirs(target_dir, exist_ok=True)

    now = datetime.now(timezone.utc).astimezone()
    daily_filename = f"{now.strftime('%Y%m%d')}.log"
    log_file_path = os.path.join(target_dir, daily_filename)

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)

    if not _initialized:
        formatter = logging.Formatter(
            fmt="%(asctime)s,%(msecs)03d - %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        # 1. Dosyaya yazan FileHandler (logs/YYYYMMDD.log)
        file_handler = logging.FileHandler(log_file_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        file_handler.setLevel(logging.INFO)
        root_logger.addHandler(file_handler)

        # 2. Konsola / Docker stdout'a yazan StreamHandler
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        console_handler.setLevel(logging.INFO)
        root_logger.addHandler(console_handler)

        # 3. Web HMI bellek tamponu + (varsa) PyQt UI Handler
        ui_handler = MemoryAndQtLogHandler()
        ui_handler.setFormatter(formatter)
        ui_handler.setLevel(logging.INFO)
        root_logger.addHandler(ui_handler)

        _initialized = True

    return root_logger


def get_logger(module_name: str) -> logging.Logger:
    """Belirtilen modul ismiyle logger nesnesi dondurur."""
    setup_logger()
    return logging.getLogger(module_name)
