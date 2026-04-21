# V2I Cooperative Perception & Kör Nokta Çarpışma Önleme

## Proje Özeti

CARLA simülatöründe V2I (Vehicle-to-Infrastructure) haberleşme ile kooperatif algılama sistemi. Kavşakta kamyon tarafından görüşü kapanan otonom aracın, altyapı kamerasından gelen V2I uyarısı sayesinde kör noktadaki yayayı tespit edip acil fren yapmasını simüle eder.

## Mimari

```
┌─────────────────────────────────────────────────────────┐
│                    CARLA Simülatör                       │
│  ┌──────────┐  ┌──────────┐  ┌────────────────────┐     │
│  │ Ego Araç │  │  Kamyon   │  │  Yaya (Kör Nokta)  │     │
│  │ (Tesla)  │  │ (Engel)  │  │                    │     │
│  └────┬─────┘  └──────────┘  └────────────────────┘     │
│       │                              ▲                   │
│  ┌────┴─────┐              ┌────────┴──────────┐        │
│  │Araç Kam. │              │ Altyapı Kamerası   │        │
│  │ + LiDAR  │              │ (Kavşak Direği)    │        │
│  └────┬─────┘              └────────┬──────────┘        │
└───────┼─────────────────────────────┼───────────────────┘
        │                             │
   ┌────▼─────┐                 ┌─────▼──────┐
   │  YOLOv8  │                 │   YOLOv8   │
   │ (Araç)   │                 │  (Altyapı) │
   └────┬─────┘                 └─────┬──────┘
        │                             │
        │     ┌───────────────┐       │
        └────►│   SENSÖR      │◄──────┘
              │   FÜZYONU     │
              │ (Cooperative  │
              │  Perception)  │
              └───────┬───────┘
                      │
              ┌───────▼───────┐
              │    TEHDİT     │
              │ DEĞERLENDİRME │
              └───────┬───────┘
                      │
              ┌───────▼───────┐
              │  FREN KARARI  │
              │  + V2I Mesaj  │
              └───────┬───────┘
                      │
              ┌───────▼───────┐
              │ SPLIT-SCREEN  │
              │ GÖRSELLEŞTİRME│
              └───────────────┘
```

## Dosya Yapısı

```
v2i_project/
├── main.py                          # Ana orkestratör
├── config.py                        # Tüm konfigürasyon ayarları
├── scenario_manager.py              # CARLA senaryo yöneticisi
├── requirements.txt                 # Python bağımlılıkları
├── README.md                        # Bu dosya
│
├── detectors/
│   ├── __init__.py
│   └── yolo_detector.py             # YOLOv8 tespit modülü
│
├── sensors/
│   ├── __init__.py
│   ├── vehicle_sensors.py           # Araç kamera + LiDAR işlemcisi
│   └── infrastructure_camera.py     # Altyapı kamerası + V2I mesaj üretici
│
├── fusion/
│   ├── __init__.py
│   └── cooperative_perception.py    # Sensör füzyonu + tehdit değerlendirme
│
├── visualization/
│   ├── __init__.py
│   └── split_screen.py              # Split-screen görselleştirme
│
└── output/                          # Çıktı dosyaları (otomatik oluşur)
    ├── v2i_demo.mp4
    └── screenshot_xxxxx.png
```

## Kurulum

### 1. Gereksinimler

- CARLA 0.9.16 (`C:\Users\TAHA\Desktop\CARLA_0.9.16`)
- Python 3.12 (Conda: `carla_env`)
- GPU önerilir (YOLO inference için)

### 2. Bağımlılıkları Yükle

```bash
conda activate carla_env
pip install -r requirements.txt
```

### 3. CARLA Python API

```bash
pip install C:\Users\TAHA\Desktop\CARLA_0.9.16\PythonAPI\carla\dist\carla-0.9.16-cp312-cp312-win_amd64.whl
```

## Çalıştırma

### 1. CARLA Sunucusunu Başlat

```bash
cd C:\Users\TAHA\Desktop\CARLA_0.9.16
CarlaUE4.exe -quality-level=Epic
```

### 2. Demo'yu Çalıştır

```bash
conda activate carla_env
cd v2i_project
python main.py
```

### Seçenekler

```bash
python main.py --headless          # Görselleştirme olmadan
python main.py --max-frames 500    # 500 frame sonra dur
```

### Kontroller

| Tuş     | İşlev             |
|---------|--------------------|
| `Q`     | Çıkış              |
| `S`     | Ekran görüntüsü    |
| `SPACE` | Durakla/Devam      |

## Senaryo Akışı

1. **APPROACH**: Ego araç kavşağa doğru ilerler
2. **DANGER**: Tehlike bölgesine girer, kamyon görüşü kapatır
3. **BRAKE**: V2I uyarısı alınır → Altyapı kamerası yayayı tespit eder → Acil fren
4. **STOPPED**: Araç durur, yaya güvenle geçer

## Görselleştirme Panelleri

```
┌─────────────────────────┬──────────────────────────┐
│  SOL PANEL              │  SAĞ PANEL               │
│  Araç Kamerası          │  Cooperative Perception   │
│  "KÖR NOKTA"           │  Kuş Bakışı Harita        │
│  (Yaya görünmüyor!)    │  (Yaya kırmızı bbox ile)  │
├─────────────────────────┴──────────────────────────┤
│  ALT PANEL                                          │
│  Altyapı Kamerası + V2I Haberleşme Durumu          │
│  (Yaya tespit edilmiş, mesafe, tehdit seviyesi)    │
└─────────────────────────────────────────────────────┘
```

## Teknik Detaylar

### Sensör Füzyonu
- Araç kamerası (ön): 1280x720, FOV 90°
- Altyapı kamerası: 1920x1080, FOV 110°, yükseklik 8m
- LiDAR: 32 kanal, 50m menzil
- Füzyon: Sınıf eşleştirme + güvenilirlik birleştirme

### V2I Haberleşme
- Gecikme: ~20ms (simüle)
- Güncelleme: 30 Hz
- Mesaj formatı: SAE J2735 BSM ilhamıyla

### Tehdit Değerlendirmesi
- **KRİTİK**: Mesafe < 8m → Acil fren
- **YÜKSEK**: Mesafe < 15m → Fren önerilir
- **ORTA**: Mesafe < 30m → Dikkat
- **DÜŞÜK**: Yaya tespit edildi ama uzakta
