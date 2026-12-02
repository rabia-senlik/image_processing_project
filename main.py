"""
SPS Fikstur ve Braket Montaj - Ana Calistirma Modulu (Main Entry Point)
Diniz Adient Vision System
"""
import os
import sys

# Ust klasorden calistirilsa bile logs/, saved_images/, SPS/ ve DB her zaman AI/ icinde kalsin
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if os.getcwd() != BASE_DIR:
    os.chdir(BASE_DIR)
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from PyQt5.QtWidgets import QApplication

from image_processing.detector import ROIS, detect_rois, draw_rois
from uiMain import MainWindow

__all__ = ["ROIS", "MainWindow", "detect_rois", "draw_rois", "main"]


def main() -> None:
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
