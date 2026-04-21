"""
V2I Cooperative Perception - Kooperatif Algılama & Sensör Füzyonu
==================================================================
Araç sensörleri ile altyapı kamerasından gelen verileri birleştirir.
Tehlike değerlendirmesi yapar ve fren kararı verir.
"""

import numpy as np
import math
import time
from enum import Enum
from config import *


class ThreatLevel(Enum):
    """Tehdit seviyesi enum'u."""
    NONE = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


class CooperativePerception:
    """
    Araç ve altyapı sensör verilerini birleştiren kooperatif algılama sistemi.

    Sensör Füzyon Stratejisi:
    1. Araç kamerası → Yerel tespit (sınırlı görüş)
    2. Altyapı kamerası → Geniş alan tespiti (kör noktaları kapsar)
    3. Füzyon → Her iki kaynağın tespitlerini birleştir, çakışanları eşleştir
    4. Tehdit Değerlendirmesi → Mesafe + hız + yaya pozisyonu analizi
    5. Karar → Fren / Yavaşla / Devam et
    """

    def __init__(self):
        self.vehicle_detections = []      # Araçtan gelen tespitler
        self.infra_detections = []        # Altyapıdan gelen tespitler
        self.fused_objects = []           # Birleştirilmiş nesne listesi
        self.v2i_messages = []            # V2I mesaj kuyruğu
        self.threat_level = ThreatLevel.NONE
        self.brake_command = False
        self.last_fusion_time = 0

        # Kayıt: zamana göre tehdit geçmişi
        self.threat_history = []
        self.fusion_count = 0

    def update_vehicle_detections(self, detections):
        """Araç kamerasından gelen tespitleri güncelle."""
        self.vehicle_detections = [d for d in detections if d['source'] == 'front']

    def update_infra_detections(self, detections, v2i_messages=None):
        """Altyapı kamerasından gelen tespitleri ve V2I mesajlarını güncelle."""
        self.infra_detections = [d for d in detections if d['source'] == 'infrastructure']
        if v2i_messages:
            self.v2i_messages = v2i_messages

    def fuse(self, actor_transforms=None):
        """
        Sensör füzyonu gerçekleştir.

        1. Araç tespitlerini işaretle
        2. Altyapı tespitlerini işaretle
        3. Eşleştirme (matching) yap → aynı nesne iki kaynaktan da görünüyorsa birleştir
        4. Füzyon sonucunu üret

        Args:
            actor_transforms: Gerçek aktör konumları (ground truth - doğrulama için)

        Returns:
            fused_objects: Birleştirilmiş nesne listesi
        """
        self.fused_objects = []
        self.fusion_count += 1

        # ── 1. Araç tespitlerini ekle ──
        for det in self.vehicle_detections:
            obj = {
                'id': f"veh_{det['center'][0]}_{det['center'][1]}",
                'class_id': det['class_id'],
                'class_name': det['class_name'],
                'confidence': det['confidence'],
                'seen_by_vehicle': True,
                'seen_by_infra': False,
                'vehicle_bbox': det['bbox'],
                'infra_bbox': None,
                'fused_confidence': det['confidence'],
                'source': 'vehicle_only'
            }
            self.fused_objects.append(obj)

        # ── 2. Altyapı tespitlerini ekle / eşleştir ──
        for det in self.infra_detections:
            matched = False
            # Basit eşleştirme: aynı sınıf ve yakın pozisyon
            # (Gerçek dünyada bu kısım çok daha sofistike olur: Kalman filter, Hungarian algorithm)
            for obj in self.fused_objects:
                if obj['class_id'] == det['class_id'] and obj['seen_by_vehicle']:
                    # Aynı sınıf, muhtemelen aynı nesne → güvenilirliği artır
                    obj['seen_by_infra'] = True
                    obj['infra_bbox'] = det['bbox']
                    obj['fused_confidence'] = min(
                        1.0, (obj['confidence'] + det['confidence']) / 1.5
                    )
                    obj['source'] = 'fused'
                    matched = True
                    break

            if not matched:
                # ✨ KRİTİK: Altyapı bir nesne görüyor ama araç görmüyor!
                # Bu kör noktadaki nesnedir.
                obj = {
                    'id': f"inf_{det['center'][0]}_{det['center'][1]}",
                    'class_id': det['class_id'],
                    'class_name': det['class_name'],
                    'confidence': det['confidence'],
                    'seen_by_vehicle': False,
                    'seen_by_infra': True,
                    'vehicle_bbox': None,
                    'infra_bbox': det['bbox'],
                    'fused_confidence': det['confidence'] * 0.9,  # Tek kaynak, hafif ceza
                    'source': 'infra_only',  # Sadece altyapı görüyor = KÖR NOKTA
                    'is_blind_spot': True
                }
                self.fused_objects.append(obj)

        self.last_fusion_time = time.time()
        return self.fused_objects

    def assess_threat(self, actor_transforms=None):
        """
        Tehdit değerlendirmesi yap.

        Faktörler:
        - Kör noktada yaya var mı?
        - V2I yaya uyarısı var mı?
        - Yaya-araç mesafesi
        - Aracın hızı

        Args:
            actor_transforms: dict - ego, truck, pedestrian konumları

        Returns:
            threat_level: ThreatLevel enum
            threat_info: dict - detaylı tehdit bilgisi
        """
        threat_info = {
            'blind_spot_pedestrians': 0,
            'blind_spot_any': 0,
            'vehicle_pedestrians': 0,
            'infra_detections': 0,
            'v2i_pedestrian_alerts': 0,
            'ego_to_pedestrian_dist': float('inf'),
            'ego_speed_kmh': 0.0,
            'brake_recommended': False,
            'trigger_source': '',
            'reason': ''
        }

        # ── Tüm kaynaklardan yaya tespitlerini say ──
        # Araç kamerasından yaya
        vehicle_peds = [
            obj for obj in self.fused_objects
            if obj['seen_by_vehicle'] and obj['class_id'] == 0
        ]
        # Altyapı kamerasından (kör nokta dahil) herhangi bir nesne
        infra_objects = [
            obj for obj in self.fused_objects
            if obj['seen_by_infra'] or obj.get('is_blind_spot')
        ]
        # Kör noktadaki yayalar
        blind_spot_peds = [
            obj for obj in self.fused_objects
            if obj.get('is_blind_spot') and obj['class_id'] == 0
        ]

        threat_info['vehicle_pedestrians'] = len(vehicle_peds)
        threat_info['blind_spot_any'] = len([o for o in self.fused_objects if o.get('is_blind_spot')])
        threat_info['blind_spot_pedestrians'] = len(blind_spot_peds)
        threat_info['infra_detections'] = len(infra_objects)

        # V2I uyarıları
        all_alerts = list(self.v2i_messages)
        ped_alerts = [m for m in self.v2i_messages if m['message_type'] == 'PEDESTRIAN_ALERT']
        threat_info['v2i_pedestrian_alerts'] = len(ped_alerts)

        # Mesafe hesabı
        if actor_transforms and 'ego' in actor_transforms and 'pedestrian' in actor_transforms:
            ego_loc = actor_transforms['ego']['location']
            ped_loc = actor_transforms['pedestrian']['location']
            dist = ego_loc.distance(ped_loc)
            threat_info['ego_to_pedestrian_dist'] = round(dist, 2)

            vel = actor_transforms['ego']['velocity']
            speed = 3.6 * math.sqrt(vel.x**2 + vel.y**2 + vel.z**2)
            threat_info['ego_speed_kmh'] = round(speed, 1)

        # ── Tehdit Seviyesi Hesapla ──
        # İKİLİ MEKANİZMA: Herhangi bir kaynaktan tehdit algılanırsa tetikle
        # 1. Altyapı kamerası kör noktada nesne gördü (V2I erken uyarı)
        # 2. Araç kamerası yaya tespit etti
        # 3. V2I mesajı geldi
        has_threat = False
        trigger_source = []

        if threat_info['blind_spot_any'] > 0 or len(all_alerts) > 0:
            has_threat = True
            trigger_source.append("V2I Altyapi")

        if threat_info['vehicle_pedestrians'] > 0:
            has_threat = True
            trigger_source.append("Arac Kamerasi")

        if threat_info['infra_detections'] > 0:
            has_threat = True
            if "V2I Altyapi" not in trigger_source:
                trigger_source.append("V2I Altyapi")

        threat_info['trigger_source'] = " + ".join(trigger_source)

        if has_threat:
            dist = threat_info['ego_to_pedestrian_dist']

            if dist < BRAKE_TRIGGER_DISTANCE:
                self.threat_level = ThreatLevel.CRITICAL
                threat_info['brake_recommended'] = True
                threat_info['reason'] = (
                    f"⚠️ KRİTİK [{threat_info['trigger_source']}]: "
                    f"Yaya tespit! Mesafe: {dist:.1f}m. ACİL FREN!"
                )
            elif dist < DANGER_ZONE_RADIUS:
                self.threat_level = ThreatLevel.HIGH
                threat_info['brake_recommended'] = True
                threat_info['reason'] = (
                    f"🔶 YÜKSEK [{threat_info['trigger_source']}]: "
                    f"Tehlike bölgesinde yaya! Mesafe: {dist:.1f}m. FREN!"
                )
            elif dist < DANGER_ZONE_RADIUS * 2:
                self.threat_level = ThreatLevel.MEDIUM
                threat_info['reason'] = (
                    f"🟡 ORTA: V2I yaya uyarısı alındı. Mesafe: {dist:.1f}m. "
                    f"Dikkat!"
                )
            else:
                self.threat_level = ThreatLevel.LOW
                threat_info['reason'] = (
                    f"🟢 DÜŞÜK: Altyapı yaya tespit etti. Mesafe: {dist:.1f}m."
                )
        else:
            self.threat_level = ThreatLevel.NONE
            threat_info['reason'] = "✅ Tehdit yok."

        self.brake_command = threat_info['brake_recommended']

        # Geçmişe ekle
        self.threat_history.append({
            'time': time.time(),
            'level': self.threat_level,
            'info': threat_info
        })

        return self.threat_level, threat_info

    def should_brake(self):
        """Fren yapılmalı mı?"""
        return self.brake_command

    def get_fusion_summary(self):
        """Füzyon özet bilgisini döndür."""
        total = len(self.fused_objects)
        vehicle_only = sum(1 for o in self.fused_objects if o['source'] == 'vehicle_only')
        infra_only = sum(1 for o in self.fused_objects if o['source'] == 'infra_only')
        fused = sum(1 for o in self.fused_objects if o['source'] == 'fused')
        blind_spot = sum(1 for o in self.fused_objects if o.get('is_blind_spot'))

        return {
            'total_objects': total,
            'vehicle_only': vehicle_only,
            'infra_only': infra_only,
            'fused': fused,
            'blind_spot_objects': blind_spot,
            'threat_level': self.threat_level.name,
            'fusion_count': self.fusion_count
        }
