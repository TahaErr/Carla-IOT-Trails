"""
V2I Cooperative Perception - YOLO Tespit Modülü
=================================================
YOLOv8 ile gerçek zamanlı yaya ve araç tespiti.
Hem araç kamerasından hem altyapı kamerasından gelen görüntüleri işler.
"""

import numpy as np
import cv2
from ultralytics import YOLO
from config import *


class YOLODetector:
    """YOLOv8 tabanlı nesne tespit sınıfı."""

    # COCO sınıf isimleri (Türkçe etiketler)
    CLASS_NAMES_TR = {
        0: "Yaya",
        1: "Bisiklet",
        2: "Araba",
        3: "Motosiklet",
        5: "Otobus",
        7: "Kamyon"
    }

    CLASS_COLORS = {
        0: (0, 0, 255),     # Kırmızı - Yaya
        1: (255, 165, 0),   # Turuncu - Bisiklet
        2: (255, 255, 0),   # Sarı - Araba
        3: (0, 255, 255),   # Cyan - Motosiklet
        5: (255, 0, 255),   # Magenta - Otobüs
        7: (0, 165, 255),   # Turuncu - Kamyon
    }

    def __init__(self, model_path=YOLO_MODEL):
        """
        Args:
            model_path: YOLOv8 model dosya yolu (varsayılan: yolov8n.pt)
        """
        print(f"[YOLODetector] Model yükleniyor: {model_path}")
        self.model = YOLO(model_path)
        self.confidence_threshold = YOLO_CONFIDENCE_THRESHOLD
        self.iou_threshold = YOLO_IOU_THRESHOLD
        self.detect_classes = YOLO_DETECT_CLASSES
        print("[YOLODetector] Model hazır.")

    def detect(self, frame, source_id="unknown"):
        """
        Bir frame üzerinde nesne tespiti yap.

        Args:
            frame: BGR formatında numpy array (OpenCV)
            source_id: Kaynak tanımlayıcı ('front', 'infrastructure', vb.)

        Returns:
            detections: list of dict, her biri:
                - bbox: [x1, y1, x2, y2]
                - class_id: int
                - class_name: str
                - confidence: float
                - center: (cx, cy)
                - source: str
        """
        results = self.model(
            frame,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            classes=self.detect_classes,
            verbose=False
        )

        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for box in boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2

                detections.append({
                    'bbox': [int(x1), int(y1), int(x2), int(y2)],
                    'class_id': cls_id,
                    'class_name': self.CLASS_NAMES_TR.get(cls_id, f"Sınıf_{cls_id}"),
                    'confidence': round(conf, 3),
                    'center': (int(cx), int(cy)),
                    'source': source_id
                })

        return detections

    def detect_pedestrians(self, frame, source_id="unknown"):
        """Sadece yaya tespiti yap."""
        results = self.model(
            frame,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            classes=[YOLO_PERSON_CLASS_ID],
            verbose=False
        )

        pedestrians = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for box in boxes:
                conf = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

                pedestrians.append({
                    'bbox': [int(x1), int(y1), int(x2), int(y2)],
                    'class_id': YOLO_PERSON_CLASS_ID,
                    'class_name': 'Yaya',
                    'confidence': round(conf, 3),
                    'center': (int((x1+x2)/2), int((y1+y2)/2)),
                    'source': source_id
                })

        return pedestrians

    def draw_detections(self, frame, detections, show_labels=True):
        """
        Tespit edilen nesneleri frame üzerine çiz.

        Args:
            frame: BGR numpy array
            detections: detect() fonksiyonunun çıktısı
            show_labels: Etiket göster/gizle

        Returns:
            annotated_frame: Çizimli frame
        """
        annotated = frame.copy()

        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            cls_id = det['class_id']
            conf = det['confidence']
            color = self.CLASS_COLORS.get(cls_id, (255, 255, 255))

            # Bounding box
            thickness = 3 if cls_id == YOLO_PERSON_CLASS_ID else 2
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

            # Yaya ise çevresine dikkat çekici glow efekti
            if cls_id == YOLO_PERSON_CLASS_ID:
                cv2.rectangle(annotated, (x1-2, y1-2), (x2+2, y2+2), (0, 0, 200), 1)

            if show_labels:
                label = f"{det['class_name']} {conf:.0%}"
                (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)

                # Label arka planı
                cv2.rectangle(annotated, (x1, y1 - th - 10), (x1 + tw + 8, y1), color, -1)
                cv2.putText(annotated, label, (x1 + 4, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        return annotated

    def get_pedestrian_count(self, detections):
        """Tespit listesindeki yaya sayısını döndür."""
        return sum(1 for d in detections if d['class_id'] == YOLO_PERSON_CLASS_ID)

    def get_highest_confidence_pedestrian(self, detections):
        """En yüksek güvenilirlikli yaya tespitini döndür."""
        pedestrians = [d for d in detections if d['class_id'] == YOLO_PERSON_CLASS_ID]
        if not pedestrians:
            return None
        return max(pedestrians, key=lambda d: d['confidence'])
