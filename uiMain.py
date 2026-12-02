import configparser
import math
import os
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any

import cv2
import numpy as np
from PyQt5.QtCore import QPoint, QPointF, QRectF, Qt, QTime, QTimer, pyqtSignal
from PyQt5.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QMouseEvent,
    QPainter,
    QPen,
    QPixmap,
    QWheelEvent,
)
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

# Ust klasorden calistirilsa bile logs/, saved_images/, SPS/ ve DB her zaman AI/ icinde kalsin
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
from logger_manager import get_logger, qt_log_bridge
from plc_manager import PLCManager

logger = get_logger("InspectionEngine")


class AnalogClockWidget(QWidget):
    """Gorsel 2'deki gibi analog ve dijital saat gosteren ozel Qt bileseni."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(140, 110)
        timer = QTimer(self)
        timer.timeout.connect(self.update)
        timer.start(1000)

    def paintEvent(self, _event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        w = self.width()
        clock_d = 72
        cx = w // 2
        cy = clock_d // 2 + 4

        # Saat Kadrani
        painter.setPen(QPen(QColor("#2c3e50"), 2))
        painter.setBrush(QBrush(QColor("#ffffff")))
        painter.drawEllipse(cx - clock_d // 2, cy - clock_d // 2, clock_d, clock_d)

        # Saat Isaretleri (12 Nokta)
        painter.setPen(QPen(QColor("#7f8c8d"), 1.5))
        for i in range(12):
            angle = i * 30.0 * math.pi / 180.0
            x1 = cx + (clock_d // 2 - 3) * math.sin(angle)
            y1 = cy - (clock_d // 2 - 3) * math.cos(angle)
            x2 = cx + (clock_d // 2 - 8) * math.sin(angle)
            y2 = cy - (clock_d // 2 - 8) * math.cos(angle)
            painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))

        current_time = QTime.currentTime()
        hours = current_time.hour() % 12 + current_time.minute() / 60.0
        minutes = current_time.minute() + current_time.second() / 60.0
        seconds = current_time.second()

        # Akrep
        painter.setPen(QPen(QColor("#2c3e50"), 3))
        h_angle = hours * 30.0 * math.pi / 180.0
        hx = cx + 20 * math.sin(h_angle)
        hy = cy - 20 * math.cos(h_angle)
        painter.drawLine(QPointF(cx, cy), QPointF(hx, hy))

        # Yelkovan
        painter.setPen(QPen(QColor("#34495e"), 2))
        m_angle = minutes * 6.0 * math.pi / 180.0
        mx = cx + 28 * math.sin(m_angle)
        my = cy - 28 * math.cos(m_angle)
        painter.drawLine(QPointF(cx, cy), QPointF(mx, my))

        # Saniye Kolu (Kirmizi)
        painter.setPen(QPen(QColor("#e74c3c"), 1))
        s_angle = seconds * 6.0 * math.pi / 180.0
        sx = cx + 30 * math.sin(s_angle)
        sy = cy - 30 * math.cos(s_angle)
        painter.drawLine(QPointF(cx, cy), QPointF(sx, sy))

        # Merkez Noktasi
        painter.setBrush(QBrush(QColor("#e74c3c")))
        painter.drawEllipse(cx - 2, cy - 2, 4, 4)

        # Dijital Tarih ve Saat Metni (Alt Kisim)
        painter.setPen(QPen(QColor("#2c3e50")))
        painter.setFont(QFont("Segoe UI", 8, QFont.Bold))
        now_dt = datetime.now(timezone.utc).astimezone()
        date_str = now_dt.strftime("%d %B %Y")
        time_str = now_dt.strftime("%H:%M:%S")
        painter.drawText(QRectF(0, clock_d + 10, w, 14), Qt.AlignCenter, date_str)
        painter.setFont(QFont("Segoe UI", 9, QFont.Bold))
        painter.drawText(QRectF(0, clock_d + 24, w, 16), Qt.AlignCenter, time_str)


class ProcRawToggle(QPushButton):
    """PROC / RAW gecisini saglayan oval anahtar butonu."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(True)  # True = PROC, False = RAW
        self.setFixedSize(86, 26)
        self.setCursor(Qt.PointingHandCursor)
        self._update_text()
        self.toggled.connect(self._update_text)

    def _update_text(self) -> None:
        if self.isChecked():
            self.setText("PROC")
            self.setStyleSheet("""
                QPushButton {
                    background-color: #2b8888;
                    color: #ffffff;
                    border: 1px solid #1f6666;
                    border-radius: 12px;
                    font-size: 10px;
                    font-weight: bold;
                    padding-left: 6px;
                }
                QPushButton:hover {
                    background-color: #349999;
                }
            """)
        else:
            self.setText("RAW")
            self.setStyleSheet("""
                QPushButton {
                    background-color: #7f8c8d;
                    color: #ffffff;
                    border: 1px solid #636e72;
                    border-radius: 12px;
                    font-size: 10px;
                    font-weight: bold;
                    padding-right: 6px;
                }
                QPushButton:hover {
                    background-color: #95a5a6;
                }
            """)


class InteractiveImageLabel(QLabel):
    """Fare tekerlegi ile dinamik zoom ve mouse-drag pan ozelligi saglayan endustriyel goruntu etiketi."""

    zoom_changed = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background-color: #121212; border: none;")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(350, 350)
        self.setCursor(Qt.OpenHandCursor)

        self.user_zoom = 1.0  # 1.0x to 6.0x
        self.pan_offset_x = 0
        self.pan_offset_y = 0
        self.is_dragging = False
        self.drag_start_pos = QPoint()

    def reset_view(self) -> None:
        self.user_zoom = 1.0
        self.pan_offset_x = 0
        self.pan_offset_y = 0
        self.zoom_changed.emit()

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta > 0:
            self.user_zoom = min(6.0, self.user_zoom * 1.15)
        else:
            self.user_zoom = max(1.0, self.user_zoom / 1.15)
            if self.user_zoom <= 1.0:
                self.pan_offset_x = 0
                self.pan_offset_y = 0
        self.zoom_changed.emit()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.LeftButton:
            self.is_dragging = True
            self.drag_start_pos = event.pos()
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self.is_dragging:
            delta = event.pos() - self.drag_start_pos
            self.drag_start_pos = event.pos()
            self.pan_offset_x += delta.x()
            self.pan_offset_y += delta.y()
            self.zoom_changed.emit()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.LeftButton:
            self.is_dragging = False
            self.setCursor(Qt.OpenHandCursor)

    def mouseDoubleClickEvent(self, _event: QMouseEvent) -> None:
        self.reset_view()


class MainWindow(QMainWindow):
    """Diniz Adient Endustriyel Kalite Kontrol Istasyonu Arayuzu."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Diniz Adient - SPS Fikstur Kalite Kontrol v1.0.0")
        self.resize(1380, 890)
        self.setMinimumSize(1150, 750)

        # Yoneticileri Baslat
        self.camera_mgr = CameraManager("config.ini")
        self.plc_mgr = PLCManager("config.ini")
        self.db_mgr = DatabaseManager()
        self._load_config()

        # Sayaclar ve Durum
        self.total_operation_count = 0
        self.ok_count = 0
        self.nok_count = 0
        self.last_cycle_ms = 0.0

        # Gorsel Kayit Klasorleri (saved_images/input ve saved_images/output) ve Asenkron Yazici
        self.saved_input_dir = os.path.join(self.saved_images_dir, "input")
        self.saved_output_dir = os.path.join(self.saved_images_dir, "output")
        self._io_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="ImageSaver")

        # Gorsel Verileri
        self.current_raw_img: np.ndarray | None = None
        self.current_annotated_img: np.ndarray | None = None
        self.current_filename = ""
        self.current_scenario_desc = ""

        # Goruntu Gorunum Modu: 'focus' (Odakli Zoom), 'cam169' (16:9 Beyazliksiz Kamera), 'full' (Tam 1280x1280)
        self.view_mode = "focus"

        self._init_ui()
        self._connect_signals()

        # Baslangicta secili kayit klasorlerini olustur
        if self.chk_save_in.isChecked():
            os.makedirs(self.saved_input_dir, exist_ok=True)
        if self.chk_save_out.isChecked():
            os.makedirs(self.saved_output_dir, exist_ok=True)

        logger.info("Diniz Adient Operator Paneli baslatildi.")
        self._update_comm_indicators()
        # Ilk kareyi otomatik tetikle
        self.on_grab_image_clicked()

    def _load_config(self) -> None:
        config = configparser.ConfigParser()
        if os.path.isfile("config.ini"):
            config.read("config.ini", encoding="utf-8")

        self.station_id = config.get("STATION", "id", fallback="SPS-2026-001")
        self.station_title = config.get("STATION", "name", fallback="SPS FIKSTUR VE BRAKET MONTAJ")
        self.version_str = config.get("STATION", "version", fallback="v1.0.0")
        self.logo_path = config.get("SETTINGS", "logo_path", fallback="assets/images.jfif")
        self.save_input = config.getboolean("SETTINGS", "save_input_images", fallback=True)
        self.save_output = config.getboolean("SETTINGS", "save_output_images", fallback=True)
        self.saved_images_dir = config.get("SETTINGS", "saved_images_directory", fallback="saved_images")

    def _init_ui(self) -> None:
        # Genel Pencere Arka Plani (Gorsel 2'deki endustriyel bej/krem tonu)
        self.setStyleSheet("""
            QMainWindow {
                background-color: #f1ede5;
            }
            QLabel {
                font-family: 'Segoe UI', Arial, sans-serif;
            }
        """)

        central_widget = QWidget(self)
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(16, 10, 16, 12)
        main_layout.setSpacing(10)

        # 1. TEPE HEADER (Logo, Baslik ve Saat)
        header_frame = self._build_header()
        main_layout.addWidget(header_frame)

        # 2. ORTA GOVDE (Sol Sidebar + Orta Istasyon + Sag Sidebar)
        body_splitter = QSplitter(Qt.Horizontal)
        body_splitter.setHandleWidth(4)

        # Sol Panel (Stations, Indicators, Operations)
        left_widget = self._build_left_sidebar()
        body_splitter.addWidget(left_widget)

        # Orta Panel (Istasyon 1 Goruntuleme Alani ve PROC/RAW Toggle)
        center_widget = self._build_center_station()
        body_splitter.addWidget(center_widget)

        # Sag Panel (Communication, Settings, Log)
        right_widget = self._build_right_sidebar()
        body_splitter.addWidget(right_widget)

        body_splitter.setStretchFactor(0, 0)  # Sol sabit genislik
        body_splitter.setStretchFactor(1, 1)  # Orta genisleyen ekran
        body_splitter.setStretchFactor(2, 0)  # Sag sabit genislik

        main_layout.addWidget(body_splitter, 1)

    def _build_header(self) -> QWidget:
        header = QFrame()
        header.setFixedHeight(95)
        header.setStyleSheet("background-color: #f1ede5;")
        layout = QHBoxLayout(header)
        layout.setContentsMargins(0, 0, 0, 0)

        # Sol: Diniz Adient Logo
        self.lbl_logo = QLabel()
        self.lbl_logo.setFixedSize(220, 80)
        self.lbl_logo.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        if os.path.isfile(self.logo_path):
            pix = QPixmap(self.logo_path)
            if not pix.isNull():
                self.lbl_logo.setPixmap(pix.scaled(210, 75, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        else:
            self.lbl_logo.setText("DİNİZ ADİENT")
            self.lbl_logo.setStyleSheet("color: #1a3c6e; font-size: 22px; font-weight: bold;")
        layout.addWidget(self.lbl_logo)

        # Orta: Istasyon Kod ve Baslik
        center_f = QFrame()
        c_layout = QVBoxLayout(center_f)
        c_layout.setAlignment(Qt.AlignCenter)
        c_layout.setSpacing(2)

        lbl_code = QLabel(self.station_id)
        lbl_code.setStyleSheet("color: #0d3b66; font-size: 15px; font-weight: bold; letter-spacing: 1px;")
        lbl_code.setAlignment(Qt.AlignCenter)
        c_layout.addWidget(lbl_code)

        lbl_title = QLabel(self.station_title)
        lbl_title.setStyleSheet("color: #1a4a75; font-size: 20px; font-weight: bold;")
        lbl_title.setAlignment(Qt.AlignCenter)
        c_layout.addWidget(lbl_title)

        lbl_ver = QLabel(self.version_str)
        lbl_ver.setStyleSheet("color: #5c7080; font-size: 11px;")
        lbl_ver.setAlignment(Qt.AlignCenter)
        c_layout.addWidget(lbl_ver)

        layout.addWidget(center_f, 1)

        # Sag: Analog/Dijital Saat ve Cikis Butonu
        right_f = QFrame()
        r_layout = QHBoxLayout(right_f)
        r_layout.setContentsMargins(0, 0, 0, 0)
        r_layout.setSpacing(10)

        self.clock_widget = AnalogClockWidget()
        r_layout.addWidget(self.clock_widget)

        btn_exit = QPushButton("✕")
        btn_exit.setFixedSize(26, 26)
        btn_exit.setCursor(Qt.PointingHandCursor)
        btn_exit.setStyleSheet("""
            QPushButton {
                background-color: #e74c3c;
                color: #ffffff;
                border-radius: 13px;
                font-weight: bold;
                font-size: 12px;
                border: none;
            }
            QPushButton:hover {
                background-color: #c0392b;
            }
        """)
        btn_exit.clicked.connect(self.close)
        r_layout.addWidget(btn_exit, alignment=Qt.AlignTop)

        layout.addWidget(right_f)
        return header

    def _build_left_sidebar(self) -> QWidget:
        panel = QFrame()
        panel.setFixedWidth(230)
        panel.setStyleSheet("background-color: #f1ede5;")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 10, 0)
        layout.setSpacing(10)

        # 1. Stations Bolumu
        lbl_sec1 = QLabel("Stations")
        lbl_sec1.setStyleSheet("color: #2c3e50; font-size: 11px; font-weight: bold;")
        layout.addWidget(lbl_sec1)

        self.btn_st1 = QPushButton("İstasyon 1 (SPS)")
        self.btn_st1.setFixedHeight(30)
        self.btn_st1.setCursor(Qt.PointingHandCursor)
        self.btn_st1.setStyleSheet("""
            QPushButton {
                background-color: #389b9b;
                color: #ffffff;
                border: 1px solid #2f8787;
                border-radius: 4px;
                font-weight: bold;
                font-size: 11px;
            }
            QPushButton:hover {
                background-color: #2d8080;
            }
        """)
        layout.addWidget(self.btn_st1)

        # 2. Durum Bilgileri Bolumu (Sartname Madde 5 - Operator Arayuzu)
        lbl_sec_status = QLabel("Durum Bilgileri")
        lbl_sec_status.setStyleSheet("color: #0d3b66; font-size: 12px; font-weight: bold; margin-top: 4px;")
        layout.addWidget(lbl_sec_status)

        checklist_card = QFrame()
        checklist_card.setStyleSheet("""
            QFrame {
                background-color: #ffffff;
                border: 1px solid #ced6e0;
                border-radius: 6px;
            }
        """)
        cl_layout = QVBoxLayout(checklist_card)
        cl_layout.setContentsMargins(10, 8, 10, 8)
        cl_layout.setSpacing(5)

        # Alt Braket
        self.item_alt_braket = QLabel("✔  Alt Braket OK")
        self.item_alt_braket.setStyleSheet("color: #27ae60; font-size: 11px; font-weight: bold; border: none;")
        cl_layout.addWidget(self.item_alt_braket)

        # Ust Braket
        self.item_ust_braket = QLabel("✔  Üst Braket OK")
        self.item_ust_braket.setStyleSheet("color: #27ae60; font-size: 11px; font-weight: bold; border: none;")
        cl_layout.addWidget(self.item_ust_braket)

        # Percin 1
        self.item_percin1 = QLabel("✔  Perçin-1 OK")
        self.item_percin1.setStyleSheet("color: #27ae60; font-size: 11px; font-weight: bold; border: none;")
        cl_layout.addWidget(self.item_percin1)

        # Percin 2
        self.item_percin2 = QLabel("✔  Perçin-2 OK")
        self.item_percin2.setStyleSheet("color: #27ae60; font-size: 11px; font-weight: bold; border: none;")
        cl_layout.addWidget(self.item_percin2)

        # NOK Durumunda Eksik Parca Bildirim Kutusu
        self.lbl_nok_missing_box = QLabel("Tüm Parçalar Eksiksiz OK")
        self.lbl_nok_missing_box.setWordWrap(True)
        self.lbl_nok_missing_box.setStyleSheet("""
            QLabel {
                background-color: #e8f8f5;
                color: #27ae60;
                font-size: 10px;
                font-weight: bold;
                border: 1px solid #a3e4d7;
                border-radius: 4px;
                padding: 4px;
                margin-top: 3px;
            }
        """)
        cl_layout.addWidget(self.lbl_nok_missing_box)
        layout.addWidget(checklist_card)

        # 3. Indicators Bolumu
        lbl_sec2 = QLabel("Indicators")
        lbl_sec2.setStyleSheet("color: #2c3e50; font-size: 11px; font-weight: bold; margin-top: 4px;")
        layout.addWidget(lbl_sec2)

        ind_box = QFrame()
        ind_box.setStyleSheet("background-color: transparent;")
        ind_l = QVBoxLayout(ind_box)
        ind_l.setContentsMargins(0, 0, 0, 0)
        ind_l.setSpacing(3)

        # Total Operation
        ind_l.addWidget(QLabel("Total Operation", styleSheet="color: #4b6584; font-size: 10px; font-weight: 600;"))
        self.txt_total_op = QLineEdit("0")
        self.txt_total_op.setReadOnly(True)
        self.txt_total_op.setFixedHeight(26)
        self.txt_total_op.setStyleSheet("""
            QLineEdit {
                background-color: #ffffff;
                border: 1px solid #ced6e0;
                border-radius: 3px;
                color: #2f3542;
                font-size: 11px;
                font-weight: bold;
                padding-left: 6px;
            }
        """)
        ind_l.addWidget(self.txt_total_op)

        # Performance (Cycle Time)
        ind_l.addWidget(QLabel("Performance", styleSheet="color: #4b6584; font-size: 10px; font-weight: 600; margin-top: 2px;"))
        self.txt_perf = QLineEdit("0.0 ms")
        self.txt_perf.setReadOnly(True)
        self.txt_perf.setFixedHeight(26)
        self.txt_perf.setStyleSheet("""
            QLineEdit {
                background-color: #ffffff;
                border: 1px solid #ced6e0;
                border-radius: 3px;
                color: #2f3542;
                font-size: 11px;
                font-weight: bold;
                padding-left: 6px;
            }
        """)
        ind_l.addWidget(self.txt_perf)

        # OK / NOK Sayaci
        self.lbl_ok_nok = QLabel("OK: 0  |  NOK: 0")
        self.lbl_ok_nok.setStyleSheet("color: #27ae60; font-size: 11px; font-weight: bold; margin-top: 2px;")
        ind_l.addWidget(self.lbl_ok_nok)

        layout.addWidget(ind_box)

        # 4. Operations Bolumu
        lbl_sec3 = QLabel("Operations")
        lbl_sec3.setStyleSheet("color: #2c3e50; font-size: 11px; font-weight: bold; margin-top: 4px;")
        layout.addWidget(lbl_sec3)

        # Besleme Modu (Tum Klasor Sirali vs Test Senaryolari)
        self.cmb_feed_mode = QComboBox()
        self.cmb_feed_mode.addItems(["Tüm Klasör Sıralı (1-220)", "Test Senaryoları (OK/NOK)"])
        self.cmb_feed_mode.setFixedHeight(26)
        self.cmb_feed_mode.setToolTip("Görsel besleme modunu seçin")
        self.cmb_feed_mode.setStyleSheet("""
            QComboBox {
                background-color: #ffffff;
                border: 1px solid #ced6e0;
                border-radius: 3px;
                color: #2f3542;
                font-size: 10px;
                font-weight: 500;
                padding-left: 4px;
            }
        """)
        layout.addWidget(self.cmb_feed_mode)

        self.btn_grab = QPushButton("Grab Image")
        self.btn_grab.setFixedHeight(36)
        self.btn_grab.setCursor(Qt.PointingHandCursor)
        self.btn_grab.setStyleSheet("""
            QPushButton {
                background-color: #389b9b;
                color: #ffffff;
                border: 1px solid #2f8787;
                border-radius: 4px;
                font-weight: bold;
                font-size: 12px;
            }
            QPushButton:hover {
                background-color: #2b7a7a;
            }
            QPushButton:pressed {
                background-color: #205c5c;
            }
        """)
        self.btn_grab.clicked.connect(self.on_grab_image_clicked)
        layout.addWidget(self.btn_grab)

        self.btn_settings = QPushButton("⚙ Ayarlar")
        self.btn_settings.setFixedHeight(30)
        self.btn_settings.setCursor(Qt.PointingHandCursor)
        self.btn_settings.setStyleSheet("""
            QPushButton {
                background-color: #636e72;
                color: #ffffff;
                border: 1px solid #485460;
                border-radius: 4px;
                font-weight: bold;
                font-size: 11px;
            }
            QPushButton:hover {
                background-color: #4b5558;
            }
        """)
        self.btn_settings.clicked.connect(self.on_settings_clicked)
        layout.addWidget(self.btn_settings)

        layout.addStretch()
        return panel

    def _build_center_station(self) -> QWidget:
        card = QFrame()
        card.setStyleSheet("""
            QFrame {
                background-color: #121212;
                border: 2px solid #2b8888;
                border-radius: 8px;
            }
        """)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Istasyon Baslik Seridi (Teal)
        header_bar = QFrame()
        header_bar.setFixedHeight(36)
        header_bar.setStyleSheet("""
            background-color: #2b8888;
            border-top-left-radius: 6px;
            border-top-right-radius: 6px;
            border-bottom: none;
        """)
        h_layout = QHBoxLayout(header_bar)
        h_layout.setContentsMargins(14, 0, 14, 0)

        lbl_station_title = QLabel("İstasyon 1")
        lbl_station_title.setStyleSheet("color: #ffffff; font-size: 13px; font-weight: bold;")
        h_layout.addWidget(lbl_station_title)
        h_layout.addStretch()

        # Goruntu Modu Secici Butonlar (Zoom / Odak, Tam Gorunum)
        self.btn_mode_focus = QPushButton("🔍 ODAK (ZOOM)")
        self.btn_mode_focus.setFixedHeight(24)
        self.btn_mode_focus.setCursor(Qt.PointingHandCursor)
        self.btn_mode_focus.setToolTip("4 Parcanin bulundugu bolgeye yakinlasir (Odakli Zoom)")
        self.btn_mode_focus.clicked.connect(lambda: self._set_view_mode("focus"))
        h_layout.addWidget(self.btn_mode_focus)

        self.btn_mode_full = QPushButton("🔲 TAM")
        self.btn_mode_full.setFixedHeight(24)
        self.btn_mode_full.setCursor(Qt.PointingHandCursor)
        self.btn_mode_full.setToolTip("Tam 1280x1280 ham goruntuyu gosterir")
        self.btn_mode_full.clicked.connect(lambda: self._set_view_mode("full"))
        h_layout.addWidget(self.btn_mode_full)

        h_layout.addSpacing(8)

        # PROC / RAW Toggle Butonu
        self.btn_proc_toggle = ProcRawToggle()
        self.btn_proc_toggle.toggled.connect(self._on_toggle_display_mode)
        h_layout.addWidget(self.btn_proc_toggle)

        layout.addWidget(header_bar)

        # Kamera Gosterim Ekrani (InteractiveImageLabel - Dinamik Zoom & Pan)
        self.lbl_image_viewer = InteractiveImageLabel()
        self.lbl_image_viewer.zoom_changed.connect(self._refresh_image_view)
        layout.addWidget(self.lbl_image_viewer, 1)

        self._update_view_mode_buttons()

        # Alt Karar / Alarm Banneri
        self.lbl_status_banner = QLabel("BEKLEMEDE...")
        self.lbl_status_banner.setFixedHeight(38)
        self.lbl_status_banner.setAlignment(Qt.AlignCenter)
        self.lbl_status_banner.setStyleSheet("""
            background-color: #27ae60;
            color: #ffffff;
            font-size: 13px;
            font-weight: bold;
            border-bottom-left-radius: 6px;
            border-bottom-right-radius: 6px;
        """)
        layout.addWidget(self.lbl_status_banner)

        return card

    def _build_right_sidebar(self) -> QWidget:
        panel = QFrame()
        panel.setFixedWidth(240)
        panel.setStyleSheet("background-color: #f1ede5;")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 0, 0, 0)
        layout.setSpacing(12)

        # 1. Communication Bolumu
        lbl_c1 = QLabel("Communication")
        lbl_c1.setStyleSheet("color: #2c3e50; font-size: 12px; font-weight: bold;")
        layout.addWidget(lbl_c1)

        comm_box = QFrame()
        comm_box.setStyleSheet("background-color: transparent;")
        c_layout = QVBoxLayout(comm_box)
        c_layout.setContentsMargins(0, 0, 0, 0)
        c_layout.setSpacing(6)

        # 1. Siemens PLC (S7 / TCP-IP) LED + Metin
        row_s7 = QHBoxLayout()
        self.led_s7 = QLabel("●")
        self.led_s7.setStyleSheet("color: #e74c3c; font-size: 16px;")
        row_s7.addWidget(self.led_s7)
        self.lbl_s7 = QLabel("Siemens PLC (S7 / TCP-IP)")
        self.lbl_s7.setStyleSheet("color: #2d3436; font-size: 11px; font-weight: 500;")
        self.lbl_s7.setToolTip("Siemens S7-1200 / S7-1500 (python-snap7) haberleşme sürücüsü (Standby)")
        row_s7.addWidget(self.lbl_s7)
        row_s7.addStretch()
        c_layout.addLayout(row_s7)

        # 2. Beckhoff PLC (ADS / TCP-IP) LED + Metin
        row_beckhoff = QHBoxLayout()
        self.led_beckhoff = QLabel("●")
        self.led_beckhoff.setStyleSheet("color: #e74c3c; font-size: 16px;")
        row_beckhoff.addWidget(self.led_beckhoff)
        self.lbl_beckhoff = QLabel("Beckhoff PLC (ADS / TCP-IP)")
        self.lbl_beckhoff.setStyleSheet("color: #2d3436; font-size: 11px; font-weight: 500;")
        self.lbl_beckhoff.setToolTip("Beckhoff TwinCAT ADS (pyads) fiziksel donanım doğrulama sürücüsü")
        row_beckhoff.addWidget(self.lbl_beckhoff)
        row_beckhoff.addStretch()
        c_layout.addLayout(row_beckhoff)

        self.lbl_cam_conn = QLabel("Connected Cameras: 0/1")
        self.lbl_cam_conn.setStyleSheet("color: #636e72; font-size: 10px; margin-top: 2px;")
        c_layout.addWidget(self.lbl_cam_conn)

        layout.addWidget(comm_box)

        # 2. Settings Bolumu
        lbl_c2 = QLabel("Settings")
        lbl_c2.setStyleSheet("color: #2c3e50; font-size: 12px; font-weight: bold; margin-top: 8px;")
        layout.addWidget(lbl_c2)

        set_box = QFrame()
        set_box.setStyleSheet("background-color: transparent;")
        s_layout = QVBoxLayout(set_box)
        s_layout.setContentsMargins(0, 0, 0, 0)
        s_layout.setSpacing(4)

        self.chk_save_in = QCheckBox("Save Input Images")
        self.chk_save_in.setChecked(self.save_input)
        self.chk_save_in.setStyleSheet("color: #2d3436; font-size: 10px;")
        s_layout.addWidget(self.chk_save_in)

        self.chk_save_out = QCheckBox("Save Output Images")
        self.chk_save_out.setChecked(self.save_output)
        self.chk_save_out.setStyleSheet("color: #2d3436; font-size: 10px;")
        s_layout.addWidget(self.chk_save_out)

        row_sp = QHBoxLayout()
        lbl_sp = QLabel("Maximum Samples:")
        lbl_sp.setStyleSheet("color: #2d3436; font-size: 10px;")
        row_sp.addWidget(lbl_sp)

        self.sp_max = QSpinBox()
        self.sp_max.setRange(10, 1000)
        self.sp_max.setValue(100)
        self.sp_max.setFixedHeight(22)
        self.sp_max.setStyleSheet("background-color: #ffffff; border: 1px solid #ced6e0; font-size: 10px;")
        row_sp.addWidget(self.sp_max)
        s_layout.addLayout(row_sp)

        layout.addWidget(set_box)

        # 3. Log Bolumu
        lbl_c3 = QLabel("Log")
        lbl_c3.setStyleSheet("color: #2c3e50; font-size: 12px; font-weight: bold; margin-top: 8px;")
        layout.addWidget(lbl_c3)

        self.txt_log = QPlainTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setMaximumBlockCount(150)
        self.txt_log.setStyleSheet("""
            QPlainTextEdit {
                background-color: #ffffff;
                border: 1px solid #b2bec3;
                border-radius: 4px;
                color: #2d3436;
                font-family: 'Consolas', 'Courier New', monospace;
                font-size: 10px;
            }
        """)
        layout.addWidget(self.txt_log, 1)

        return panel

    def _connect_signals(self) -> None:
        qt_log_bridge.log_signal.connect(self._append_log_message)
        self.chk_save_in.toggled.connect(self._on_save_in_toggled)
        self.chk_save_out.toggled.connect(self._on_save_out_toggled)

    def _on_save_in_toggled(self, checked: bool) -> None:
        if checked:
            os.makedirs(self.saved_input_dir, exist_ok=True)
            logger.info(f"Save Input Images AKTIF -> Klasor: {self.saved_input_dir}")
        else:
            logger.info("Save Input Images PASIF.")

    def _on_save_out_toggled(self, checked: bool) -> None:
        if checked:
            os.makedirs(self.saved_output_dir, exist_ok=True)
            logger.info(f"Save Output Images AKTIF -> Klasor: {self.saved_output_dir} (4x4 Analiz)")
        else:
            logger.info("Save Output Images PASIF.")

    @staticmethod
    def _write_image_and_prune(
        folder: str,
        filepath: str,
        img_data: np.ndarray,
        max_samples: int,
    ) -> None:
        """Gorseli diske yazar ve klasor limitini (Maximum Samples) asan en eski dosyalari temizler."""
        try:
            os.makedirs(folder, exist_ok=True)
            cv2.imwrite(filepath, img_data)
            if max_samples > 0:
                jpgs = sorted(
                    f for f in os.listdir(folder) if f.lower().endswith(".jpg")
                )
                excess = len(jpgs) - max_samples
                for old_name in jpgs[: max(0, excess)]:
                    try:
                        os.remove(os.path.join(folder, old_name))
                    except OSError:
                        pass
        except OSError as e:
            logger.error(f"Gorsel diske yazilamadi ({filepath}): {e}")

    def _append_log_message(self, message: str) -> None:
        self.txt_log.appendPlainText(message)
        # Otomatik en alta kaydir
        sb = self.txt_log.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _on_toggle_display_mode(self) -> None:
        """PROC / RAW gecisi yapildiginda goruntuyu tazeler."""
        self._refresh_image_view()

    def _set_view_mode(self, mode: str) -> None:
        """Goruntu kirpma ve zoom modunu ayarlar (focus, cam169, full)."""
        self.view_mode = mode
        self.lbl_image_viewer.reset_view()
        self._update_view_mode_buttons()
        self._refresh_image_view()

    def _update_view_mode_buttons(self) -> None:
        active_style = """
            QPushButton {
                background-color: #ffffff;
                color: #1e5a5a;
                border: 1px solid #ffffff;
                border-radius: 3px;
                font-size: 10px;
                font-weight: bold;
                padding: 1px 7px;
            }
        """
        inactive_style = """
            QPushButton {
                background-color: rgba(255, 255, 255, 0.22);
                color: #f1ede5;
                border: 1px solid rgba(255, 255, 255, 0.35);
                border-radius: 3px;
                font-size: 10px;
                font-weight: 500;
                padding: 1px 7px;
            }
            QPushButton:hover {
                background-color: rgba(255, 255, 255, 0.38);
            }
        """
        self.btn_mode_focus.setStyleSheet(
            active_style if self.view_mode == "focus" else inactive_style
        )
        self.btn_mode_full.setStyleSheet(
            active_style if self.view_mode == "full" else inactive_style
        )

    def _refresh_image_view(self) -> None:
        if self.current_raw_img is None:
            return

        is_proc = self.btn_proc_toggle.isChecked()
        target_img = (
            self.current_annotated_img
            if is_proc and self.current_annotated_img is not None
            else self.current_raw_img
        )

        h_orig, w_orig = target_img.shape[:2]

        # 1. Gorunum Moduna Gore Temel Kirpma (Crop) Koordinatlari
        if self.view_mode == "focus":
            # 4 Parcanin bulundugu aktif montaj bolgesi (Odakli Zoom - 320x320)
            xmin, xmax = 680, 1000
            ymin, ymax = 620, 940
        elif self.view_mode == "cam169":
            # Alt ve ustteki 280'er piksellik beyazliklari atar (1280x720 gercek kamera alani)
            xmin, xmax = 0, 1280
            ymin, ymax = 280, 1000
        else:
            # Tam gorunum (1280x1280)
            xmin, xmax = 0, 1280
            ymin, ymax = 0, 1280

        # 2. Kullanici Fare Tekerlek Zoom & Pan Ofsetini Uygula
        uz = self.lbl_image_viewer.user_zoom
        bw = xmax - xmin
        bh = ymax - ymin
        cx = (xmin + xmax) / 2.0
        cy = (ymin + ymax) / 2.0

        w_lbl = max(50, self.lbl_image_viewer.width())
        h_lbl = max(50, self.lbl_image_viewer.height())

        sw = bw / uz
        sh = bh / uz

        pan_dx = -self.lbl_image_viewer.pan_offset_x * (sw / w_lbl)
        pan_dy = -self.lbl_image_viewer.pan_offset_y * (sh / h_lbl)
        cx += pan_dx
        cy += pan_dy

        x1 = int(max(0, min(w_orig - 10, cx - sw / 2.0)))
        x2 = int(min(w_orig, max(x1 + 10, cx + sw / 2.0)))
        y1 = int(max(0, min(h_orig - 10, cy - sh / 2.0)))
        y2 = int(min(h_orig, max(y1 + 10, cy + sh / 2.0)))

        cropped = target_img[y1:y2, x1:x2]

        resized = cv2.resize(cropped, (w_lbl, h_lbl), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        qimg = QImage(rgb.data, w_lbl, h_lbl, 3 * w_lbl, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg)
        self.lbl_image_viewer.setPixmap(pixmap)

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        self._refresh_image_view()

    def _update_comm_indicators(self) -> None:
        """PLC ve Kamera baglanti durumlarini sag paneldeki LED ve etiketlere yansitir."""
        # 1. Siemens S7 Durumu (Sahada aktif edilecek moduler surucu)
        if getattr(self.plc_mgr, "s7_connected", False):
            self.led_s7.setStyleSheet("color: #27ae60; font-size: 16px;")
            self.lbl_s7.setText("Siemens PLC (S7 / Aktif)")
        else:
            self.led_s7.setStyleSheet("color: #e74c3c; font-size: 16px;")
            self.lbl_s7.setText("Siemens PLC (S7 / TCP-IP)")

        # 2. Beckhoff ADS Durumu (Test ortamindaki fiziksel donanim)
        is_beckhoff_active = self.plc_mgr.ads_connected or self.plc_mgr.tcp_connected
        if is_beckhoff_active:
            self.led_beckhoff.setStyleSheet("color: #27ae60; font-size: 16px;")
            self.lbl_beckhoff.setText("Beckhoff PLC (ADS / Aktif)")
        else:
            self.led_beckhoff.setStyleSheet("color: #e74c3c; font-size: 16px;")
            self.lbl_beckhoff.setText("Beckhoff PLC (ADS / TCP-IP)")

        cam_count = self.camera_mgr.physical_camera_count
        if cam_count > 0:
            self.lbl_cam_conn.setText(f"Connected Cameras: {cam_count}/1")
            self.lbl_cam_conn.setStyleSheet("color: #27ae60; font-size: 10px; font-weight: bold; margin-top: 2px;")
        else:
            self.lbl_cam_conn.setText("Connected Cameras: 0/1 (SPS Klasörü Aktif)")
            self.lbl_cam_conn.setStyleSheet("color: #e67e22; font-size: 10px; font-weight: bold; margin-top: 2px;")

    def _update_checklist_display(
        self, results: dict[str, bool], missing_parts: list[str]
    ) -> None:
        """Sol paneldeki 4 parcanin [✔] OK / [✖] NOK durumunu gunceller."""
        if results.get("Alt_Braket", False):
            self.item_alt_braket.setText("✔  Alt Braket OK")
            self.item_alt_braket.setStyleSheet("color: #27ae60; font-size: 11px; font-weight: bold; border: none;")
        else:
            self.item_alt_braket.setText("✖  Alt Braket NOK")
            self.item_alt_braket.setStyleSheet("color: #e74c3c; font-size: 11px; font-weight: bold; border: none;")

        if results.get("Ust_Braket", False):
            self.item_ust_braket.setText("✔  Üst Braket OK")
            self.item_ust_braket.setStyleSheet("color: #27ae60; font-size: 11px; font-weight: bold; border: none;")
        else:
            self.item_ust_braket.setText("✖  Üst Braket NOK")
            self.item_ust_braket.setStyleSheet("color: #e74c3c; font-size: 11px; font-weight: bold; border: none;")

        if results.get("Percin_1", False):
            self.item_percin1.setText("✔  Perçin-1 OK")
            self.item_percin1.setStyleSheet("color: #27ae60; font-size: 11px; font-weight: bold; border: none;")
        else:
            self.item_percin1.setText("✖  Perçin-1 NOK")
            self.item_percin1.setStyleSheet("color: #e74c3c; font-size: 11px; font-weight: bold; border: none;")

        if results.get("Percin_2", False):
            self.item_percin2.setText("✔  Perçin-2 OK")
            self.item_percin2.setStyleSheet("color: #27ae60; font-size: 11px; font-weight: bold; border: none;")
        else:
            self.item_percin2.setText("✖  Perçin-2 NOK")
            self.item_percin2.setStyleSheet("color: #e74c3c; font-size: 11px; font-weight: bold; border: none;")

        if missing_parts:
            missing_items = "\n".join([f"• {p}" for p in missing_parts])
            self.lbl_nok_missing_box.setText(f"⚠ EKSİK PARÇA:\n{missing_items}")
            self.lbl_nok_missing_box.setStyleSheet("""
                QLabel {
                    background-color: #fdedec;
                    color: #c0392b;
                    font-size: 10px;
                    font-weight: bold;
                    border: 1px solid #f5b7b1;
                    border-radius: 4px;
                    padding: 5px;
                    margin-top: 3px;
                }
            """)
        else:
            self.lbl_nok_missing_box.setText("✔ Tüm Parçalar Eksiksiz OK")
            self.lbl_nok_missing_box.setStyleSheet("""
                QLabel {
                    background-color: #e8f8f5;
                    color: #27ae60;
                    font-size: 10px;
                    font-weight: bold;
                    border: 1px solid #a3e4d7;
                    border-radius: 4px;
                    padding: 4px;
                    margin-top: 3px;
                }
            """)

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self._refresh_image_view()

    def keyPressEvent(self, event: Any) -> None:
        if event.key() == Qt.Key_Space:
            self.on_grab_image_clicked()
        elif event.key() == Qt.Key_P:
            self.btn_proc_toggle.setChecked(not self.btn_proc_toggle.isChecked())
        elif event.key() == Qt.Key_Z:
            next_mode = "full" if self.view_mode == "focus" else "focus"
            self._set_view_mode(next_mode)
        else:
            super().keyPressEvent(event)

    def on_grab_image_clicked(self) -> None:
        """Kameradan (SPS) sira ile frame ceker, goruntu islemeyi kosturur ve PLC'ye iletir."""
        t_cycle_start = time.perf_counter()

        # 1. Goruntu Yakalama (CameraManager)
        feed_mode = (
            "sequential"
            if hasattr(self, "cmb_feed_mode") and self.cmb_feed_mode.currentIndex() == 0
            else "scenario"
        )
        img, filename, scenario_desc, t_capture = self.camera_mgr.grab_image(mode=feed_mode)
        if img is None:
            logger.error(f"Frame yakalanamadi: {filename}")
            return

        self.current_raw_img = img
        self.current_filename = filename
        self.current_scenario_desc = scenario_desc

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

        # 4. PLC Entegrasyonu
        _plc_state, t_plc = self.plc_mgr.send_inspection_result(
            all_ok, missing_parts, part_results=results
        )

        # Sol Panel Durum Bilgilerini ve Sag Panel LED'lerini Guncelle
        self._update_checklist_display(results, missing_parts)
        self._update_comm_indicators()

        # 5. Cizim ve UI Hazirligi
        annotated = draw_rois(img, results=results, elapsed_sec=t_infer)
        self.current_annotated_img = annotated

        # Goruntuyu Ciz (ROI Kirpma, Boyutlandirma ve QPixmap donusumu)
        self._refresh_image_view()

        t_total = time.perf_counter() - t_cycle_start
        self.last_cycle_ms = t_total * 1000.0

        # Sayaclari Guncelle
        self.total_operation_count += 1
        if all_ok:
            self.ok_count += 1
        else:
            self.nok_count += 1

        self.txt_total_op.setText(str(self.total_operation_count))
        self.txt_perf.setText(f"{self.last_cycle_ms:.1f} ms")
        self.lbl_ok_nok.setText(f"OK: {self.ok_count}  |  NOK: {self.nok_count}")

        # Durum Banneri ve Alarm Mesaji
        if all_ok:
            self.lbl_status_banner.setText("ONAYLANDI (OK) - TUM PARCALAR MEVCUT (KLEMPLER ACILDI)")
            self.lbl_status_banner.setStyleSheet("""
                background-color: #27ae60;
                color: #ffffff;
                font-size: 13px;
                font-weight: bold;
                border-bottom-left-radius: 6px;
                border-bottom-right-radius: 6px;
            """)
        else:
            missing_text = "; ".join(missing_parts)
            self.lbl_status_banner.setText(f"REDDEDILDI (NOK) - ALARM! EKSIK: {missing_text}")
            self.lbl_status_banner.setStyleSheet("""
                background-color: #c0392b;
                color: #ffffff;
                font-size: 13px;
                font-weight: bold;
                border-bottom-left-radius: 6px;
                border-bottom-right-radius: 6px;
            """)

        # 6. Zaman Damgali Gorsel Kayit (saved_images/input ve saved_images/output - Asenkron)
        status_word = "OK" if all_ok else "NOK"
        if self.chk_save_in.isChecked() or self.chk_save_out.isChecked():
            now_local = datetime.now(timezone.utc).astimezone()
            ts_file = now_local.strftime("%Y%m%d_%H%M%S_%f")[:-3]
            ts_display = now_local.strftime("%Y-%m-%d %H:%M:%S")
            safe_base = (
                os.path.splitext(filename)[0]
                .replace(" ", "_")
                .replace("(", "")
                .replace(")", "")
            )
            max_samples = self.sp_max.value()

            if self.chk_save_in.isChecked():
                in_path = os.path.join(
                    self.saved_input_dir, f"{ts_file}_{safe_base}_{status_word}_input.jpg"
                )
                self._io_executor.submit(
                    self._write_image_and_prune,
                    self.saved_input_dir,
                    in_path,
                    img.copy(),
                    max_samples,
                )

            if self.chk_save_out.isChecked():
                pipeline_img = build_pipeline_dashboard(
                    details,
                    results,
                    title=f"{filename}  |  {ts_display}  |  GENEL: {status_word}",
                )
                out_path = os.path.join(
                    self.saved_output_dir, f"{ts_file}_{safe_base}_{status_word}_output.jpg"
                )
                self._io_executor.submit(
                    self._write_image_and_prune,
                    self.saved_output_dir,
                    out_path,
                    pipeline_img,
                    max_samples,
                )

        # uretim_kayitlari.db dosyasina INSERT et (Hafif metin ve metrik verisi tutar)
        try:
            self.db_mgr.insert_inspection(
                genel_sonuc=status_word,
                alt_braket=1 if results.get("Alt_Braket", False) else 0,
                ust_braket=1 if results.get("Ust_Braket", False) else 0,
                percin_1=1 if results.get("Percin_1", False) else 0,
                percin_2=1 if results.get("Percin_2", False) else 0,
                islem_suresi_ms=self.last_cycle_ms,
                gorsel_yolu=None,
            )
        except (sqlite3.Error, OSError) as e:
            logger.error(f"Veritabanina kayit basarisiz: {e}")

        # Log Satiri
        missing_msg = f" - EKSIK: [{', '.join(missing_parts)}]" if not all_ok else ""
        log_line = (
            f"[{filename} - {scenario_desc}] {status_word}{missing_msg} "
            f"(Yakalama: {t_capture * 1000:.1f}ms, Infer: {t_infer * 1000:.2f}ms, "
            f"Karar: {t_decision * 1000:.2f}ms, PLC: {t_plc * 1000:.1f}ms, Toplam: {self.last_cycle_ms:.1f}ms)"
        )
        if all_ok:
            logger.info(log_line)
        else:
            logger.warning(log_line)

    def closeEvent(self, event: Any) -> None:
        self._io_executor.shutdown(wait=True)
        super().closeEvent(event)

    def on_settings_clicked(self) -> None:
        """Ayarlar butonuna basildiginda ROI Kalibrasyon aracini acar."""
        calib_file = "roi_calibrator.py"
        if os.path.isfile(calib_file):
            logger.info("Ayarlar: ROI Kalibrator araci baslatiliyor...")
            subprocess.Popen([sys.executable, calib_file])
        else:
            logger.error("roi_calibrator.py dosyasi bulunamadi!")


if __name__ == "__main__":
    from PyQt5.QtWidgets import QApplication

    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())

