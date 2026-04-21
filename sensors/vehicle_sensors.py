"""
V2I Cooperative Perception - Araç Sensörleri
==============================================
Ego aracın kamera ve LiDAR verilerini işler.
"""

import numpy as np
import cv2
import threading
from config import *


class VehicleSensorProcessor:
    """Araç sensör verilerini işler ve saklar."""

    def __init__(self):
        self._lock = threading.Lock()
        self._front_image = None
        self._lidar_data = None
        self._frame_count = 0

    def camera_callback(self, image, camera_id):
        """
        CARLA kamera callback'i. Gelen görüntüyü numpy array'e çevirir.

        Args:
            image: carla.Image nesnesi
            camera_id: Kamera tanımlayıcı (ör. 'front')
        """
        if camera_id != 'front':
            return

        # CARLA Image → numpy array (BGRA → BGR)
        array = np.frombuffer(image.raw_data, dtype=np.uint8)
        array = array.reshape((image.height, image.width, 4))
        bgr = array[:, :, :3].copy()  # BGRA → BGR

        with self._lock:
            self._front_image = bgr
            self._frame_count += 1

    def lidar_callback(self, lidar_data):
        """
        CARLA LiDAR callback'i.

        Args:
            lidar_data: carla.LidarMeasurement nesnesi
        """
        # LiDAR noktalarını numpy array'e çevir
        points = np.frombuffer(lidar_data.raw_data, dtype=np.float32)
        points = points.reshape((-1, 4))  # [x, y, z, intensity]

        with self._lock:
            self._lidar_data = points.copy()

    def get_front_image(self):
        """Thread-safe olarak en son ön kamera görüntüsünü döndür."""
        with self._lock:
            if self._front_image is not None:
                return self._front_image.copy()
            return None

    def get_lidar_points(self):
        """Thread-safe olarak en son LiDAR verisini döndür."""
        with self._lock:
            if self._lidar_data is not None:
                return self._lidar_data.copy()
            return None

    def get_frame_count(self):
        """İşlenen toplam frame sayısı."""
        with self._lock:
            return self._frame_count

    def lidar_to_bev(self, points, bev_size=BEV_SIZE, bev_range=BEV_RANGE):
        """
        LiDAR noktalarını kuş bakışı (BEV) görüntüye dönüştür.

        Args:
            points: Nx4 numpy array [x, y, z, intensity]
            bev_size: Çıktı görüntü boyutu (piksel)
            bev_range: Kapsam alanı (metre)

        Returns:
            bev_image: BEV görüntü (BGR)
        """
        if points is None or len(points) == 0:
            return np.zeros((bev_size, bev_size, 3), dtype=np.uint8)

        bev = np.zeros((bev_size, bev_size, 3), dtype=np.uint8)

        # Filtreleme: sadece yere yakın noktalar
        mask = (points[:, 2] > -1.5) & (points[:, 2] < 3.0)
        filtered = points[mask]

        if len(filtered) == 0:
            return bev

        # Koordinat dönüşümü: metre → piksel
        scale = bev_size / (2 * bev_range)
        px = (filtered[:, 0] * scale + bev_size / 2).astype(np.int32)
        py = (-filtered[:, 1] * scale + bev_size / 2).astype(np.int32)

        # Sınır kontrolü
        valid = (px >= 0) & (px < bev_size) & (py >= 0) & (py < bev_size)
        px, py = px[valid], py[valid]
        intensities = filtered[valid, 3]

        # Yoğunluğa göre renklendirme
        for i in range(len(px)):
            intensity = min(int(intensities[i] * 255), 255)
            color = (intensity, intensity // 2, 0)  # Mavi tonları
            bev[py[i], px[i]] = color

        return bev
