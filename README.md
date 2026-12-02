# Industrial Fixture & Bracket Assembly — Computer Vision Quality Control System

End-to-end, light-adaptive **classical computer vision** quality control system designed for automotive seat-rail fixture inspection (`SPS Fikstur ve Braket Montaj`). The system verifies the presence and assembly quality of **two pop-rivets** (`Percin #1`, `Percin #2`) and **two mounting brackets** (`Ust Braket`, `Alt Braket`), communicates directly with a **Beckhoff TwinCAT ADS PLC**, logs every inspection to **SQLite (WAL mode)**, and serves both a **FastAPI Live Operator Web HMI** and a **Streamlit Quality Analytics Dashboard** with **A4 PDF reporting**.

---

## Key Features

- **Light-Adaptive Hybrid Vision Core (`image_processing/detector.py`)**
  - Processes only the active `320×320` fixture region (`6.25%` of a `1280×1280` frame) and four fixed ROIs (`0.36%` of pixels), achieving **~1.8 ms median inference** on standard CPU without requiring a GPU.
  - **Pop-Rivet Verification (6 Physical Checks):** `3×3` Gaussian blur, `p98` peak brightness (`>= 150`), dynamic threshold `T = max(85, int(0.55 * p98))`, bright pixel count (`>= 65`), contour area (`>= 72 px²`), circularity (`>= 0.78`), inner-hole contrast (`>= 105`), and mandrel/pin tail ray scan (`<= 0.56`).
  - **Bracket Verification:** `5×5` Gaussian blur + scene-adaptive `ref_p90` inverse thresholding (`THRESH_BINARY_INV`) + dark-area fill ratio (`>= 48%` for Upper Bracket, `>= 58%` for Lower Bracket).
- **Industrial PLC Integration (`plc_manager.py`)**
  - Supports **Beckhoff TwinCAT ADS** (`pyads`) with rising-edge trigger polling (`20 ms` interval), clamp control / `OK`/`NOK` signal output, heartbeat watchdog, and safe offline fallback when hardware is disconnected.
- **Multi-Interface Architecture**
  - **Headless Server & Live Web HMI (`server_engine.py` — Port `8000`):** FastAPI server with real-time annotated/raw/zoom/`4×4` pipeline views, live logs, REST API (`/health`, `/api/status`, `/api/trigger`, `/api/settings`, `/api/image/{kind}`), and Swagger docs (`/docs`).
  - **Quality Analytics Dashboard & PDF Export (`dashboard.py` & `report_generator.py` — Port `8501`):** Streamlit KPI dashboard with filtering, defect breakdown, and one-click A4 PDF inspection reports.
  - **Desktop HMI (`main.py` & `uiMain.py`) & ROI Calibrator (`roi_calibrator.py`):** PyQt5 desktop operator interface and Tkinter ROI calibration utility.
- **Docker Compose Deployment (`Dockerfile` & `docker-compose.yml`)**
  - Two-container stack (`vision-server` + `quality-dashboard`) with persistent volumes and healthchecks.

---

## Project Structure

```text
.
├── image_processing/
│   ├── __init__.py
│   └── detector.py           # Light-adaptive 4-ROI vision pipeline & 4x4 analysis grid
├── server_engine.py          # FastAPI vision engine, PLC trigger poller & Web HMI
├── camera_manager.py         # Basler pylon / folder-feed camera manager
├── plc_manager.py            # Beckhoff TwinCAT ADS client & offline simulation
├── database_manager.py       # Thread-safe async SQLite (WAL mode) persistence
├── logger_manager.py         # Rotating file + console + Web HMI / Qt memory logger
├── dashboard.py              # Streamlit quality analytics dashboard
├── report_generator.py       # A4 PDF inspection report generator (ReportLab)
├── main.py / uiMain.py       # PyQt5 desktop operator interface
├── roi_calibrator.py         # Tkinter ROI bounding-box calibration tool
├── denem.py                  # Batch evaluation & threshold calibration script
├── config.example.ini        # Sanitized configuration template (copy to config.ini)
├── Dockerfile                # Headless server container definition
├── docker-compose.yml        # Multi-service stack (Web HMI :8000 + Dashboard :8501)
├── requirements.txt          # Full desktop + server dependencies
└── requirements-server.txt   # Headless server dependencies
```

---

## Setup & Configuration

> **Note:** Sensitive files (`config.ini`, PLC network addresses, test image datasets in `SPS/`, captured images in `saved_images/`, logs, and SQLite `.db` files) are intentionally excluded via `.gitignore`.

1. **Create your local configuration file:**
   ```bash
   cp config.example.ini config.ini
   ```
   Edit `config.ini` with your local PLC IP, AMS Net ID, PLC variable names, and camera feed folder.

2. **Place test images (optional offline mode):**
   Put `.jpg`/`.png` test frames inside `SPS/` if running without a physical Basler camera.

---

## Running the Project

### Option 1: Docker Compose (Recommended)
```bash
docker compose up -d --build
```
- **Live Operator Web HMI:** `http://localhost:8000`
- **API Swagger Docs:** `http://localhost:8000/docs`
- **Quality Dashboard (Streamlit):** `http://localhost:8501`

### Option 2: Local Python Server
```bash
pip install -r requirements-server.txt
python server_engine.py
```

### Option 3: Desktop GUI (PyQt5)
```bash
pip install -r requirements.txt
python main.py
```

### Batch Calibration / Benchmarking
```bash
python denem.py --all
python denem.py --batch
```
