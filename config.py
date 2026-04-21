"""
V2I Cooperative Perception - Konfigürasyon Dosyası
===================================================
CARLA 0.9.16 | Python 3.12
"""

import os

# ─── CARLA Bağlantı Ayarları ────────────────────────────────────────────────
CARLA_HOST = "localhost"
CARLA_PORT = 2000
CARLA_TIMEOUT = 20.0

# ─── Harita & Hava ──────────────────────────────────────────────────────────
MAP_NAME = "Town03"            # Kavşak senaryosu için ideal harita
WEATHER_PRESET = "ClearNoon"   # Görüntü işleme için en iyi koşul

# ─── Ego Araç (Otonom Araç) ─────────────────────────────────────────────────
EGO_VEHICLE_MODEL = "vehicle.tesla.model3"
EGO_VEHICLE_COLOR = "0,120,255"   # Mavi

# ─── Engelleyici Kamyon (Kör Nokta Oluşturucu) ──────────────────────────────
TRUCK_MODEL = "vehicle.carlamotors.firetruck"  # Büyük araç - görüşü kapatır

# ─── Yaya Ayarları ───────────────────────────────────────────────────────────
PEDESTRIAN_MODEL = "walker.pedestrian.0001"
PEDESTRIAN_SPEED = 3.5   # m/s - hızlı yürüyüş

# ─── Sensör Ayarları ────────────────────────────────────────────────────────
# Araç Kamerası (Ön)
VEHICLE_CAM_WIDTH = 1280
VEHICLE_CAM_HEIGHT = 720
VEHICLE_CAM_FOV = 90.0
VEHICLE_CAM_POS = {"x": 1.8, "y": 0.0, "z": 1.4}    # Aracın ön kaputunda
VEHICLE_CAM_ROT = {"pitch": -5.0, "yaw": 0.0, "roll": 0.0}

# Altyapı Kamerası (Kavşak Direği)
INFRA_CAM_WIDTH = 1920
INFRA_CAM_HEIGHT = 1080
INFRA_CAM_FOV = 110.0
INFRA_CAM_HEIGHT_Z = 8.0   # metre - direk yüksekliği
INFRA_CAM_PITCH = -35.0    # Aşağı bakış açısı

# LiDAR (Araç üstü)
LIDAR_CHANNELS = 32
LIDAR_RANGE = 50.0          # metre
LIDAR_ROTATION_FREQ = 20.0  # Hz
LIDAR_POINTS_PER_SEC = 600000
LIDAR_POS = {"x": 0.0, "y": 0.0, "z": 2.4}

# ─── YOLO Modeli ─────────────────────────────────────────────────────────────
YOLO_MODEL = "yolo12s.pt"           # YOLO12 Small - attention-centric, daha iyi doğruluk
YOLO_CONFIDENCE_THRESHOLD = 0.45
YOLO_IOU_THRESHOLD = 0.5
# COCO sınıf ID'leri
YOLO_PERSON_CLASS_ID = 0
YOLO_CAR_CLASS_ID = 2
YOLO_TRUCK_CLASS_ID = 7
YOLO_DETECT_CLASSES = [0, 1, 2, 3, 5, 7]  # person, bicycle, car, motorcycle, bus, truck

# ─── V2I Haberleşme ─────────────────────────────────────────────────────────
V2I_LATENCY_MS = 20         # Simüle edilen haberleşme gecikmesi (ms)
V2I_UPDATE_RATE_HZ = 30     # Altyapı → Araç güncelleme frekansı
DANGER_ZONE_RADIUS = 15.0   # metre - tehlike bölgesi yarıçapı
BRAKE_TRIGGER_DISTANCE = 8.0  # metre - fren tetikleme mesafesi

# ─── Görselleştirme ─────────────────────────────────────────────────────────
VIS_WIDTH = 1920
VIS_HEIGHT = 540      # Her panel 960x540
BEV_SIZE = 540        # Kuş bakışı harita boyutu (piksel)
BEV_RANGE = 40.0      # Kuş bakışı harita kapsam alanı (metre)

# Renk Paleti (BGR formatı - OpenCV)
COLOR_EGO = (255, 120, 0)     # Mavi - ego araç
COLOR_TRUCK = (0, 100, 200)   # Turuncu - kamyon
COLOR_PEDESTRIAN = (0, 0, 255)  # Kırmızı - yaya
COLOR_DANGER = (0, 0, 255)    # Kırmızı - tehlike
COLOR_SAFE = (0, 200, 0)      # Yeşil - güvenli
COLOR_V2I_LINK = (0, 255, 255)  # Sarı - V2I bağlantı
COLOR_FOV = (200, 200, 200)   # Gri - görüş alanı
COLOR_BLIND = (80, 80, 80)    # Koyu gri - kör nokta

# ─── Kayıt ───────────────────────────────────────────────────────────────────
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
RECORD_VIDEO = True
VIDEO_FPS = 20
os.makedirs(OUTPUT_DIR, exist_ok=True)
