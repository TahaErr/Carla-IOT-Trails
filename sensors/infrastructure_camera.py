"""
V2I Cooperative Perception - Altyapı Kamerası İşlemcisi
========================================================
Kavşak direğindeki kameranın görüntülerini işler ve V2I mesajları üretir.
"""

import numpy as np
import cv2
import time
import threading
from config import *


class InfrastructureCameraProcessor:
    """Altyapı kamerasından gelen verileri işler ve V2I mesajları üretir."""

    def __init__(self):
        self._lock = threading.Lock()
        self._current_frame = None
        self._frame_count = 0
        self._detections = []
        self._v2i_messages = []
        self._last_update_time = 0

    def camera_callback(self, image, camera_id):
        """
        Altyapı kamerası callback'i.

        Args:
            image: carla.Image nesnesi
            camera_id: 'infrastructure'
        """
        if camera_id != 'infrastructure':
            return

        array = np.frombuffer(image.raw_data, dtype=np.uint8)
        array = array.reshape((image.height, image.width, 4))
        bgr = array[:, :, :3].copy()

        with self._lock:
            self._current_frame = bgr
            self._frame_count += 1

    def get_frame(self):
        """En son altyapı kamera frame'ini döndür."""
        with self._lock:
            if self._current_frame is not None:
                return self._current_frame.copy()
            return None

    def update_detections(self, detections):
        """
        YOLO tespitlerini güncelle ve V2I mesajları üret.

        Args:
            detections: YOLODetector çıktısı
        """
        with self._lock:
            self._detections = detections
            self._v2i_messages = self._create_v2i_messages(detections)
            self._last_update_time = time.time()

    def _create_v2i_messages(self, detections):
        """
        Tespitlerden V2I haberleşme mesajları oluştur.

        V2I Mesaj Formatı (SAE J2735 BSM ilhamıyla):
        {
            'timestamp': float,
            'message_type': 'PEDESTRIAN_ALERT' | 'VEHICLE_ALERT',
            'object_type': str,
            'confidence': float,
            'pixel_position': (x, y),
            'priority': 'HIGH' | 'MEDIUM' | 'LOW',
            'source': 'infrastructure'
        }
        """
        messages = []
        for det in detections:
            if det['class_id'] == 0:  # Yaya
                priority = 'HIGH' if det['confidence'] > 0.6 else 'MEDIUM'
                msg = {
                    'timestamp': time.time(),
                    'message_type': 'PEDESTRIAN_ALERT',
                    'object_type': 'pedestrian',
                    'class_name': det['class_name'],
                    'confidence': det['confidence'],
                    'pixel_position': det['center'],
                    'bbox': det['bbox'],
                    'priority': priority,
                    'source': 'infrastructure',
                    'latency_ms': V2I_LATENCY_MS
                }
                messages.append(msg)
            elif det['class_id'] in [2, 5, 7]:  # Araç türleri
                msg = {
                    'timestamp': time.time(),
                    'message_type': 'VEHICLE_ALERT',
                    'object_type': 'vehicle',
                    'class_name': det['class_name'],
                    'confidence': det['confidence'],
                    'pixel_position': det['center'],
                    'bbox': det['bbox'],
                    'priority': 'LOW',
                    'source': 'infrastructure',
                    'latency_ms': V2I_LATENCY_MS
                }
                messages.append(msg)

        return messages

    def get_v2i_messages(self):
        """Mevcut V2I mesajlarını döndür."""
        with self._lock:
            return list(self._v2i_messages)

    def get_pedestrian_alerts(self):
        """Sadece yaya uyarılarını döndür."""
        with self._lock:
            return [m for m in self._v2i_messages if m['message_type'] == 'PEDESTRIAN_ALERT']

    def has_pedestrian_danger(self):
        """Yüksek öncelikli yaya uyarısı var mı?"""
        alerts = self.get_pedestrian_alerts()
        return any(a['priority'] == 'HIGH' for a in alerts)

    def get_detections(self):
        """Mevcut tespitleri döndür."""
        with self._lock:
            return list(self._detections)

    def get_stats(self):
        """İstatistik bilgilerini döndür."""
        with self._lock:
            return {
                'frame_count': self._frame_count,
                'active_detections': len(self._detections),
                'pedestrian_alerts': sum(1 for m in self._v2i_messages
                                        if m['message_type'] == 'PEDESTRIAN_ALERT'),
                'last_update': self._last_update_time
            }
