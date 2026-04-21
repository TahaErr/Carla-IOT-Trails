"""
╔══════════════════════════════════════════════════════════════════════════════╗
║       V2I Cooperative Perception & Kör Nokta Çarpışma Önleme Sistemi       ║
║                                                                            ║
║  CARLA 0.9.16 | YOLOv8 | Python 3.12                                      ║
║  Senaryo: Kavşakta kamyon tarafından görüşü kapanan otonom aracın          ║
║           altyapı kamerası (V2I) sayesinde yayayı tespit edip              ║
║           acil fren yapması.                                               ║
╚══════════════════════════════════════════════════════════════════════════════╝

Kullanım:
    1. CARLA 0.9.16 sunucusunu başlatın
    2. conda activate carla_env
    3. python main.py

Çıktılar:
    - Gerçek zamanlı split-screen görselleştirme
    - output/v2i_demo.mp4 (video kaydı)
    - output/screenshot_xxxxx.png (ekran görüntüleri)
"""

import sys
import time
import cv2
import signal
import argparse

import carla
from config import *
from scenario_manager import ScenarioManager
from detectors.yolo_detector import YOLODetector
from sensors.vehicle_sensors import VehicleSensorProcessor
from sensors.infrastructure_camera import InfrastructureCameraProcessor
from fusion.cooperative_perception import CooperativePerception, ThreatLevel
from visualization.split_screen import SplitScreenVisualizer


class V2IDemo:
    """Ana uygulama sınıfı - tüm bileşenleri orkestra eder."""

    def __init__(self, headless=False, max_frames=None):
        self.headless = headless
        self.max_frames = max_frames
        self.running = True

        # Bileşenler
        self.scenario = ScenarioManager()
        self.detector = None  # Geç başlatılacak
        self.vehicle_sensors = VehicleSensorProcessor()
        self.infra_processor = InfrastructureCameraProcessor()
        self.perception = CooperativePerception()
        self.visualizer = SplitScreenVisualizer()

        # Durum
        self.frame_count = 0
        self.brake_applied = False
        self.scenario_phase = "APPROACH"  # APPROACH → DANGER → BRAKE → STOPPED

        # Ctrl+C ile temiz çıkış
        signal.signal(signal.SIGINT, self._signal_handler)

    def _signal_handler(self, sig, frame):
        print("\n[Main] Kapatılıyor...")
        self.running = False

    def initialize(self):
        """Tüm bileşenleri başlat."""
        print("=" * 70)
        print("  V2I Cooperative Perception Demo Başlatılıyor")
        print("=" * 70)

        # 1. YOLO modeli yükle
        print("\n[1/5] YOLO modeli yükleniyor...")
        self.detector = YOLODetector(YOLO_MODEL)

        # 2. CARLA'ya bağlan
        print("\n[2/5] CARLA'ya bağlanılıyor...")
        self.scenario.connect()

        # 3. Dünyayı kur
        print("\n[3/5] Senaryo kuruluyor...")
        self.scenario.setup_world()
        self.scenario.find_intersection()

        # 4. Aktörleri oluştur
        print("\n[4/5] Aktörler spawn ediliyor...")
        self.scenario.spawn_ego_vehicle()
        self.scenario.spawn_truck()
        self.scenario.spawn_pedestrian()

        # 5. Sensörleri ekle
        print("\n[5/5] Sensörler ekleniyor...")
        self.scenario.setup_vehicle_sensors(
            camera_callback=self.vehicle_sensors.camera_callback,
            lidar_callback=self.vehicle_sensors.lidar_callback
        )
        self.scenario.setup_infrastructure_camera(
            callback=self.infra_processor.camera_callback
        )

        # Birkaç tick ile sensörlerin veri üretmesini bekle
        for _ in range(10):
            self.scenario.tick()
            time.sleep(0.05)

        # Yayayı yürüt
        self.scenario.start_pedestrian_walking()

        # Araca 60 km/h başlangıç hızı ver
        ego_fwd = self.scenario.ego_vehicle.get_transform().get_forward_vector()
        speed_ms = 45 / 3.6  # 50 km/h → 13.89 m/s
        self.scenario.ego_vehicle.set_target_velocity(carla.Vector3D(
            x=ego_fwd.x * speed_ms,
            y=ego_fwd.y * speed_ms,
            z=0.0
        ))
        self.scenario.tick()
        print(f"[Main] Araç başlangıç hızı: 50 km/h")

        # Spectator kuş bakışı
        self.scenario.set_spectator_birdseye()

        print("\n" + "=" * 70)
        print("  Demo Hazır! Simülasyon başlıyor...")
        print("  Kontroller: [Q] Çık | [S] Screenshot | [SPACE] Durakla")
        print("=" * 70)

    def run(self):
        """Ana simülasyon döngüsü."""
        try:
            self.initialize()

            while self.running:
                loop_start = time.time()

                # ── 1. Simülasyon Adımı ──
                self.scenario.tick()

                # ── 1.5 Yaya Manuel Yürüyüş Güncelleme ──
                self.scenario.update_pedestrian_walk()

                # ── 2. Araç Kontrolü (Senaryo Fazına Göre) ──
                self._update_vehicle_control()

                # ── 3. Sensör Verilerini Al ──
                vehicle_frame = self.vehicle_sensors.get_front_image()
                infra_frame = self.infra_processor.get_frame()

                # ── 4. YOLO Tespiti ──
                vehicle_detections = []
                infra_detections = []

                if vehicle_frame is not None:
                    vehicle_detections = self.detector.detect(vehicle_frame, source_id='front')

                if infra_frame is not None:
                    infra_detections = self.detector.detect(infra_frame, source_id='infrastructure')
                    self.infra_processor.update_detections(infra_detections)

                # Debug: tespitleri logla (her 30 frame'de bir)
                if self.frame_count % 30 == 0:
                    if infra_detections:
                        classes = [(d['class_name'], d['class_id'], d['confidence']) for d in infra_detections]
                        print(f"  [DEBUG] Altyapı tespitleri: {classes}")
                    if vehicle_detections:
                        classes = [(d['class_name'], d['class_id'], d['confidence']) for d in vehicle_detections]
                        print(f"  [DEBUG] Araç tespitleri: {classes}")

                # ── 5. Cooperative Perception Füzyonu ──
                self.perception.update_vehicle_detections(vehicle_detections)
                self.perception.update_infra_detections(
                    infra_detections,
                    self.infra_processor.get_v2i_messages()
                )

                actor_transforms = self.scenario.get_all_actor_transforms()
                fused_objects = self.perception.fuse(actor_transforms)
                threat_level, threat_info = self.perception.assess_threat(actor_transforms)

                # ── 6. Fren Kararı ──
                if self.perception.should_brake() and not self.brake_applied:
                    self.scenario.apply_emergency_brake()
                    self.brake_applied = True
                    self.scenario_phase = "BRAKE"
                    print(f"\n{'!'*60}")
                    print(f"  V2I UYARISI ALINDI → ACİL FREN!")
                    print(f"  {threat_info['reason']}")
                    print(f"{'!'*60}\n")

                # ── 7. Görselleştirme ──
                fusion_summary = self.perception.get_fusion_summary()
                vis_frame = self.visualizer.create_frame(
                    vehicle_frame=vehicle_frame,
                    infra_frame=infra_frame,
                    vehicle_detections=vehicle_detections,
                    infra_detections=infra_detections,
                    fused_objects=fused_objects,
                    threat_level=threat_level,
                    threat_info=threat_info,
                    actor_transforms=actor_transforms,
                    fusion_summary=fusion_summary
                )

                if not self.headless:
                    self.visualizer.show(vis_frame)

                    # Klavye kontrolleri
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        break
                    elif key == ord('s'):
                        self.visualizer.save_screenshot(vis_frame)
                    elif key == ord(' '):
                        print("[Main] Duraklatıldı. Devam etmek için bir tuşa basın.")
                        cv2.waitKey(0)

                # ── 8. Konsol Çıktısı ──
                self.frame_count += 1
                if self.frame_count % 30 == 0:
                    self._print_status(threat_level, threat_info, fusion_summary)

                # Max frame kontrolü
                if self.max_frames and self.frame_count >= self.max_frames:
                    break

                # FPS limiti
                elapsed = time.time() - loop_start
                sleep_time = (1.0 / 30.0) - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

        except Exception as e:
            print(f"\n[Main] HATA: {e}")
            import traceback
            traceback.print_exc()

        finally:
            self.shutdown()

    def _update_vehicle_control(self):
        """Senaryo fazına göre araç kontrolü."""
        if not self.scenario.ego_vehicle:
            return

        ego_loc = self.scenario.ego_vehicle.get_location()

        # Yayayla mesafe (varsa)
        ped_dist = float('inf')
        if self.scenario.pedestrian and self.scenario.pedestrian.is_alive:
            ped_loc = self.scenario.pedestrian.get_location()
            ped_dist = ego_loc.distance(ped_loc)

        if self.scenario_phase == "APPROACH":
            # 60 km/h'ı koru
            self.scenario.apply_throttle(throttle=0.9, steer=0.0)

            # Yaya geçiş noktasına yaklaşınca DANGER fazına geç
            if ped_dist < 25.0:
                self.scenario_phase = "DANGER"
                print(f"[Main] ⚠️ DANGER fazına geçildi! Yaya mesafesi: {ped_dist:.1f}m")

        elif self.scenario_phase == "DANGER":
            # Hâlâ sür ama biraz yavaşla
            self.scenario.apply_throttle(throttle=0.5, steer=0.0)

        elif self.scenario_phase == "BRAKE":
            self.scenario.apply_emergency_brake()
            speed = self.scenario.get_ego_speed()
            if speed < 0.5:
                self.scenario_phase = "STOPPED"

        elif self.scenario_phase == "STOPPED":
            self.scenario.apply_emergency_brake()

    def _print_status(self, threat_level, threat_info, fusion_summary):
        """Konsola durum bilgisi yazdır."""
        speed = self.scenario.get_ego_speed()
        print(
            f"[Frame {self.frame_count:4d}] "
            f"Faz: {self.scenario_phase:8s} | "
            f"Hız: {speed:5.1f} km/h | "
            f"Tehdit: {threat_level.name:8s} | "
            f"Nesneler: {fusion_summary['total_objects']} "
            f"(Kör Nokta: {fusion_summary['blind_spot_objects']}) | "
            f"Araç: {fusion_summary['vehicle_only']} | "
            f"Altyapı: {fusion_summary['infra_only']} | "
            f"Füzyon: {fusion_summary['fused']}"
        )

    def shutdown(self):
        """Sistemi temiz şekilde kapat."""
        print("\n[Main] Sistem kapatılıyor...")
        self.visualizer.release()
        self.scenario.cleanup()
        print("[Main] Demo tamamlandı.")


def main():
    parser = argparse.ArgumentParser(
        description="V2I Cooperative Perception Demo"
    )
    parser.add_argument('--headless', action='store_true',
                       help='Görselleştirme olmadan çalıştır')
    parser.add_argument('--max-frames', type=int, default=None,
                       help='Maksimum frame sayısı (None = sınırsız)')
    args = parser.parse_args()

    demo = V2IDemo(headless=args.headless, max_frames=args.max_frames)
    demo.run()


if __name__ == "__main__":
    main()
