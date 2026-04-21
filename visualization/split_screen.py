"""
V2I Cooperative Perception - Split-Screen Görselleştirme
=========================================================
Sol Panel: Araç kamerasının gördüğü (kör nokta - yaya görünmüyor)
Sağ Panel: Altyapı + Araç füzyonu kuş bakışı harita (yaya kırmızı bbox ile)
Alt Panel: Altyapı kamerası + V2I mesaj bilgileri
"""

import numpy as np
import cv2
import math
import time
from config import *
from fusion.cooperative_perception import ThreatLevel


class SplitScreenVisualizer:
    """LinkedIn paylaşım kalitesinde split-screen görselleştirme."""

    def __init__(self):
        self.frame_count = 0
        self.start_time = time.time()
        self.video_writer = None

        if RECORD_VIDEO:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_path = f"{OUTPUT_DIR}/v2i_demo.mp4"
            self.video_writer = cv2.VideoWriter(
                video_path, fourcc, VIDEO_FPS,
                (VIS_WIDTH, VIS_HEIGHT * 2)  # Üst + Alt panel
            )
            print(f"[Visualizer] Video kaydı: {video_path}")

    def create_frame(self, vehicle_frame, infra_frame, vehicle_detections,
                     infra_detections, fused_objects, threat_level, threat_info,
                     actor_transforms, fusion_summary):
        """
        Ana görselleştirme frame'ini oluştur.

        Layout:
        ┌──────────────────────┬──────────────────────┐
        │   SOL PANEL          │   SAĞ PANEL          │
        │   Araç Kamerası      │   Cooperative         │
        │   (Kör Nokta Görüşü) │   Perception BEV     │
        ├──────────────────────┴──────────────────────┤
        │   ALT PANEL: Altyapı Kamerası + V2I Durumu   │
        └──────────────────────────────────────────────┘
        """
        panel_w = VIS_WIDTH // 2
        panel_h = VIS_HEIGHT

        # ── SOL PANEL: Araç kamerasının görüşü ──
        left_panel = self._create_vehicle_panel(
            vehicle_frame, vehicle_detections, panel_w, panel_h
        )

        # ── SAĞ PANEL: Kuş Bakışı Cooperative Perception Haritası ──
        right_panel = self._create_bev_panel(
            fused_objects, actor_transforms, threat_level, fusion_summary,
            panel_w, panel_h
        )

        # Üst paneli birleştir
        top_row = np.hstack([left_panel, right_panel])

        # ── ALT PANEL: Altyapı Kamerası + V2I Bilgileri ──
        bottom_row = self._create_infra_panel(
            infra_frame, infra_detections, threat_level, threat_info,
            VIS_WIDTH, panel_h
        )

        # Tüm panelleri birleştir
        full_frame = np.vstack([top_row, bottom_row])

        # Ayırıcı çizgiler
        cv2.line(full_frame, (panel_w, 0), (panel_w, panel_h), (100, 100, 100), 2)
        cv2.line(full_frame, (0, panel_h), (VIS_WIDTH, panel_h), (100, 100, 100), 2)

        self.frame_count += 1

        # Video kayıt
        if self.video_writer:
            self.video_writer.write(full_frame)

        return full_frame

    def _create_vehicle_panel(self, frame, detections, width, height):
        """Sol panel: Araç kamerasının görüşü (kör nokta vurgusu)."""
        if frame is None:
            panel = np.zeros((height, width, 3), dtype=np.uint8)
            cv2.putText(panel, "Arac Kamerasi Bekleniyor...",
                       (50, height//2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
            return panel

        # Frame'i panel boyutuna ölçekle
        panel = cv2.resize(frame, (width, height))

        # Tespitleri çiz (sadece araç kamerasının gördükleri)
        veh_dets = [d for d in detections if d['source'] == 'front']

        # Yaya yoksa "kör nokta" vurgusu
        has_pedestrian = any(d['class_id'] == 0 for d in veh_dets)

        for det in veh_dets:
            # Bbox'ları panel boyutuna ölçekle
            sx = width / VEHICLE_CAM_WIDTH
            sy = height / VEHICLE_CAM_HEIGHT
            x1 = int(det['bbox'][0] * sx)
            y1 = int(det['bbox'][1] * sy)
            x2 = int(det['bbox'][2] * sx)
            y2 = int(det['bbox'][3] * sy)

            color = (0, 0, 255) if det['class_id'] == 0 else (0, 255, 255)
            cv2.rectangle(panel, (x1, y1), (x2, y2), color, 2)
            label = f"{det['class_name']} {det['confidence']:.0%}"
            cv2.putText(panel, label, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # ── Başlık ──
        self._draw_panel_header(panel, "ARAC KAMERASI (Sinirli Gorus)",
                               (200, 200, 200), width)

        # ── Kör nokta uyarısı ──
        if not has_pedestrian:
            # Kırmızı yarı saydam overlay
            overlay = panel.copy()
            cv2.rectangle(overlay, (width//4, height//3), (3*width//4, 2*height//3),
                         (0, 0, 120), -1)
            panel = cv2.addWeighted(overlay, 0.3, panel, 0.7, 0)

            # Uyarı yazısı
            cv2.putText(panel, "KOR NOKTA",
                       (width//4 + 40, height//2 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
            cv2.putText(panel, "Yaya Gorunmuyor!",
                       (width//4 + 20, height//2 + 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            # Kör nokta ikonu (göz sembolü)
            center_x = width//2
            center_y = height//2 + 60
            cv2.circle(panel, (center_x, center_y), 20, (0, 0, 200), 2)
            cv2.line(panel, (center_x-25, center_y-25), (center_x+25, center_y+25),
                    (0, 0, 200), 3)

        return panel

    def _create_bev_panel(self, fused_objects, actor_transforms, threat_level,
                          fusion_summary, width, height):
        """Sağ panel: Kuş bakışı Cooperative Perception haritası."""
        panel = np.zeros((height, width, 3), dtype=np.uint8)

        # Arka plan ızgara
        self._draw_grid(panel, width, height)

        center_x = width // 2
        center_y = height // 2
        scale = min(width, height) / (2 * BEV_RANGE)  # metre → piksel

        if actor_transforms:
            intersection = actor_transforms.get('intersection')
            ref_x = intersection.x if intersection else 0
            ref_y = intersection.y if intersection else 0

            # ── Kavşak merkezi ──
            cv2.circle(panel, (center_x, center_y), 8, (100, 100, 100), -1)
            cv2.putText(panel, "KAVŞAK", (center_x - 30, center_y - 15),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)

            # ── Yolları çiz ──
            road_color = (60, 60, 60)
            road_w = int(6 * scale)
            cv2.rectangle(panel, (center_x - road_w, 0), (center_x + road_w, height), road_color, -1)
            cv2.rectangle(panel, (0, center_y - road_w), (width, center_y + road_w), road_color, -1)

            # ── Ego Araç ──
            if 'ego' in actor_transforms:
                ego = actor_transforms['ego']
                ego_px = int(center_x + (ego['location'].x - ref_x) * scale)
                ego_py = int(center_y + (ego['location'].y - ref_y) * scale)
                ego_px = np.clip(ego_px, 30, width - 30)
                ego_py = np.clip(ego_py, 30, height - 30)

                # Araç görüş alanı (FOV cone)
                fwd = ego['forward']
                fov_len = int(15 * scale)
                fov_angle = math.radians(VEHICLE_CAM_FOV / 2)
                yaw = math.atan2(fwd.y, fwd.x)

                pt1 = (ego_px, ego_py)
                pt2 = (int(ego_px + fov_len * math.cos(yaw - fov_angle)),
                       int(ego_py + fov_len * math.sin(yaw - fov_angle)))
                pt3 = (int(ego_px + fov_len * math.cos(yaw + fov_angle)),
                       int(ego_py + fov_len * math.sin(yaw + fov_angle)))

                # FOV alanı (yarı saydam)
                overlay = panel.copy()
                pts = np.array([pt1, pt2, pt3], dtype=np.int32)
                cv2.fillPoly(overlay, [pts], (80, 60, 40))
                panel = cv2.addWeighted(overlay, 0.3, panel, 0.7, 0)

                # Araç ikonu
                cv2.circle(panel, (ego_px, ego_py), 10, COLOR_EGO, -1)
                cv2.circle(panel, (ego_px, ego_py), 12, (255, 255, 255), 2)
                cv2.putText(panel, "ARAC", (ego_px - 15, ego_py - 18),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_EGO, 1)

            # ── Kamyon ──
            if 'truck' in actor_transforms:
                truck = actor_transforms['truck']
                truck_px = int(center_x + (truck['location'].x - ref_x) * scale)
                truck_py = int(center_y + (truck['location'].y - ref_y) * scale)
                truck_px = np.clip(truck_px, 30, width - 30)
                truck_py = np.clip(truck_py, 30, height - 30)

                cv2.rectangle(panel,
                             (truck_px - 15, truck_py - 8),
                             (truck_px + 15, truck_py + 8),
                             COLOR_TRUCK, -1)
                cv2.putText(panel, "KAMYON", (truck_px - 22, truck_py - 14),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_TRUCK, 1)

            # ── Yaya ──
            if 'pedestrian' in actor_transforms:
                ped = actor_transforms['pedestrian']
                ped_px = int(center_x + (ped['location'].x - ref_x) * scale)
                ped_py = int(center_y + (ped['location'].y - ref_y) * scale)
                ped_px = np.clip(ped_px, 20, width - 20)
                ped_py = np.clip(ped_py, 20, height - 20)

                # Tehdit seviyesine göre renk
                if threat_level in [ThreatLevel.HIGH, ThreatLevel.CRITICAL]:
                    ped_color = (0, 0, 255)
                    # Tehlike halkası
                    cv2.circle(panel, (ped_px, ped_py), 25, (0, 0, 200), 2)
                    cv2.circle(panel, (ped_px, ped_py), 30, (0, 0, 150), 1)
                else:
                    ped_color = (0, 200, 255)

                cv2.circle(panel, (ped_px, ped_py), 8, ped_color, -1)
                cv2.circle(panel, (ped_px, ped_py), 10, (255, 255, 255), 2)
                cv2.putText(panel, "YAYA", (ped_px - 15, ped_py - 18),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, ped_color, 1)

                # Bounding box (BEV üzerinde)
                cv2.rectangle(panel,
                             (ped_px - 12, ped_py - 12),
                             (ped_px + 12, ped_py + 12),
                             (0, 0, 255), 2)

            # ── V2I Bağlantı Çizgisi ──
            # Altyapı → Araç iletişim hattı
            infra_px = center_x
            infra_py = center_y - 20

            if 'ego' in actor_transforms:
                # V2I link animasyonu
                dash_offset = (self.frame_count * 3) % 20
                self._draw_dashed_line(
                    panel,
                    (infra_px, infra_py),
                    (ego_px, ego_py),
                    COLOR_V2I_LINK, 2, 10, dash_offset
                )

                # Altyapı kamera ikonu
                cv2.drawMarker(panel, (infra_px, infra_py),
                              COLOR_V2I_LINK, cv2.MARKER_DIAMOND, 15, 2)
                cv2.putText(panel, "V2I", (infra_px - 10, infra_py - 12),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_V2I_LINK, 1)

        # ── Kör Nokta Nesneleri Vurgusu ──
        for obj in fused_objects:
            if obj.get('is_blind_spot'):
                # Kırmızı parlayan uyarı
                cv2.putText(panel, f"! KOR NOKTA: {obj['class_name']}",
                           (10, height - 80),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        # ── Başlık ──
        header_color = (0, 0, 255) if threat_level.value >= 3 else (0, 200, 100)
        self._draw_panel_header(panel, "COOPERATIVE PERCEPTION (Kus Bakisi)",
                               header_color, width)

        # ── Bilgi Kutusu ──
        info_y = height - 50
        info_text = (
            f"Nesneler: {fusion_summary['total_objects']} | "
            f"Kor Nokta: {fusion_summary['blind_spot_objects']} | "
            f"Tehdit: {threat_level.name}"
        )
        cv2.putText(panel, info_text, (10, info_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

        # Lejant
        cv2.circle(panel, (10, height - 20), 5, COLOR_EGO, -1)
        cv2.putText(panel, "Arac", (20, height - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200,200,200), 1)
        cv2.circle(panel, (70, height - 20), 5, COLOR_TRUCK, -1)
        cv2.putText(panel, "Kamyon", (80, height - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200,200,200), 1)
        cv2.circle(panel, (150, height - 20), 5, (0, 0, 255), -1)
        cv2.putText(panel, "Yaya", (160, height - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200,200,200), 1)
        cv2.circle(panel, (220, height - 20), 5, COLOR_V2I_LINK, -1)
        cv2.putText(panel, "V2I", (230, height - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200,200,200), 1)

        return panel

    def _create_infra_panel(self, frame, detections, threat_level, threat_info, width, height):
        """Alt panel: Altyapı kamerası görüntüsü + V2I durum bilgisi."""
        panel = np.zeros((height, width, 3), dtype=np.uint8)

        cam_width = int(width * 0.6)
        info_width = width - cam_width

        # ── Altyapı kamera görüntüsü (sol kısım) ──
        if frame is not None:
            cam_view = cv2.resize(frame, (cam_width, height))

            # Tespitleri çiz
            infra_dets = [d for d in detections if d['source'] == 'infrastructure']
            sx = cam_width / INFRA_CAM_WIDTH
            sy = height / INFRA_CAM_HEIGHT

            for det in infra_dets:
                x1 = int(det['bbox'][0] * sx)
                y1 = int(det['bbox'][1] * sy)
                x2 = int(det['bbox'][2] * sx)
                y2 = int(det['bbox'][3] * sy)

                color = (0, 0, 255) if det['class_id'] == 0 else (0, 255, 0)
                thickness = 3 if det['class_id'] == 0 else 2
                cv2.rectangle(cam_view, (x1, y1), (x2, y2), color, thickness)

                label = f"{det['class_name']} {det['confidence']:.0%}"
                cv2.putText(cam_view, label, (x1, y1-5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            panel[:, :cam_width] = cam_view
        else:
            cv2.putText(panel, "Altyapi Kamerasi Bekleniyor...",
                       (50, height//2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 2)

        # ── V2I Durum Bilgisi (sağ kısım) ──
        info_x = cam_width + 15
        y = 35

        # Başlık
        cv2.putText(panel, "V2I HABERLESME", (info_x, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_V2I_LINK, 2)
        y += 30

        # Tehdit durumu
        if threat_level == ThreatLevel.CRITICAL:
            status_color = (0, 0, 255)
            status_text = "KRITIK TEHDIT"
        elif threat_level == ThreatLevel.HIGH:
            status_color = (0, 100, 255)
            status_text = "YUKSEK TEHDIT"
        elif threat_level == ThreatLevel.MEDIUM:
            status_color = (0, 200, 255)
            status_text = "ORTA TEHDIT"
        else:
            status_color = (0, 200, 0)
            status_text = "GUVENLI"

        # Durum kutusu
        cv2.rectangle(panel, (info_x - 5, y - 15), (info_x + info_width - 20, y + 10),
                     status_color, -1)
        cv2.putText(panel, status_text, (info_x + 5, y + 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y += 40

        # Detay bilgiler
        details = [
            f"Gecikme: {V2I_LATENCY_MS}ms",
            f"Mesafe: {threat_info.get('ego_to_pedestrian_dist', '?'):.1f}m"
            if isinstance(threat_info.get('ego_to_pedestrian_dist'), (int, float))
            and threat_info['ego_to_pedestrian_dist'] < 999
            else "Mesafe: --",
            f"Hiz: {threat_info.get('ego_speed_kmh', 0):.0f} km/h",
            f"Kor Nokta Yaya: {threat_info.get('blind_spot_pedestrians', 0)}",
            f"V2I Uyari: {threat_info.get('v2i_pedestrian_alerts', 0)}",
        ]

        for text in details:
            cv2.putText(panel, text, (info_x, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
            y += 25

        # Fren durumu
        y += 10
        if threat_info.get('brake_recommended'):
            # Kırmızı yanıp sönen efekt
            flash = int(time.time() * 4) % 2
            if flash:
                cv2.rectangle(panel, (info_x - 5, y - 15), (info_x + info_width - 20, y + 15),
                             (0, 0, 255), -1)
            cv2.putText(panel, "!! ACIL FREN !!", (info_x, y + 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        else:
            cv2.putText(panel, "Fren: Gerekli degil", (info_x, y + 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1)

        # Panel başlığı
        self._draw_panel_header(panel, "ALTYAPI KAMERASI + V2I DURUMU",
                               COLOR_V2I_LINK, width)

        # Ayırıcı
        cv2.line(panel, (cam_width, 0), (cam_width, height), (100, 100, 100), 1)

        return panel

    def _draw_panel_header(self, panel, text, color, width):
        """Panel başlığı çiz."""
        cv2.rectangle(panel, (0, 0), (width, 28), (30, 30, 30), -1)
        cv2.putText(panel, text, (10, 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    def _draw_grid(self, panel, width, height, spacing=40):
        """Arka plan ızgarası çiz."""
        for x in range(0, width, spacing):
            cv2.line(panel, (x, 0), (x, height), (30, 30, 30), 1)
        for y in range(0, height, spacing):
            cv2.line(panel, (0, y), (width, y), (30, 30, 30), 1)

    def _draw_dashed_line(self, img, pt1, pt2, color, thickness, dash_len, offset=0):
        """Kesikli çizgi çiz (animasyonlu V2I bağlantısı için)."""
        dist = math.hypot(pt2[0]-pt1[0], pt2[1]-pt1[1])
        if dist == 0:
            return
        dx = (pt2[0] - pt1[0]) / dist
        dy = (pt2[1] - pt1[1]) / dist

        pos = offset % (2 * dash_len)
        while pos < dist:
            start_x = int(pt1[0] + dx * pos)
            start_y = int(pt1[1] + dy * pos)
            end_pos = min(pos + dash_len, dist)
            end_x = int(pt1[0] + dx * end_pos)
            end_y = int(pt1[1] + dy * end_pos)
            cv2.line(img, (start_x, start_y), (end_x, end_y), color, thickness)
            pos += 2 * dash_len

    def show(self, frame, window_name="V2I Cooperative Perception"):
        """Görüntüyü ekranda göster."""
        # Ekran boyutuna göre ölçekle
        display = cv2.resize(frame, (1600, 900))
        cv2.imshow(window_name, display)

    def save_screenshot(self, frame, filename=None):
        """Ekran görüntüsünü kaydet."""
        if filename is None:
            filename = f"{OUTPUT_DIR}/screenshot_{self.frame_count:05d}.png"
        cv2.imwrite(filename, frame)
        print(f"[Visualizer] Screenshot kaydedildi: {filename}")

    def release(self):
        """Video writer'ı kapat."""
        if self.video_writer:
            self.video_writer.release()
            print("[Visualizer] Video kaydı tamamlandı.")
        cv2.destroyAllWindows()
