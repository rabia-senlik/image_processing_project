# Diniz Adient SPS Vision System - Production Server Image
# Hem Vision Engine + Operator Web HMI (port 8000) hem de Quality Dashboard (port 8501)
# bu ortak hafif imaj uzerinden calistirilir.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TZ=Europe/Istanbul

WORKDIR /app

# OpenCV headless ve sistem araclarinin minimal kutuphaneleri (curl healthcheck icin)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Oncelikle bagimlilik katmani (Docker cache optimizasyonu)
COPY requirements-server.txt /app/
RUN pip install --no-cache-dir -r requirements-server.txt

# Uygulama kodlarini kopyala
COPY image_processing/ /app/image_processing/
COPY assets/ /app/assets/
COPY camera_manager.py \
     plc_manager.py \
     database_manager.py \
     logger_manager.py \
     report_generator.py \
     server_engine.py \
     dashboard.py \
     config.ini \
     /app/

# Kalici veri klasorlerini hazirla
RUN mkdir -p /app/data /app/saved_images/input /app/saved_images/output /app/logs /app/SPS

EXPOSE 8000 8501

CMD ["uvicorn", "server_engine:app", "--host", "0.0.0.0", "--port", "8000"]
