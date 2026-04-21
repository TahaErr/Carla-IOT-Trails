"""
V2I Cooperative Perception - Senaryo Yöneticisi
=================================================
Kavşak senaryosunu kurar: ego araç, kamyon (kör nokta), yaya, altyapı kamerası.
"""

import carla
import random
import time
import math
import numpy as np
from config import *


class ScenarioManager:
    """CARLA kavşak senaryosunu oluşturur ve yönetir."""

    def __init__(self):
        self.client = None
        self.world = None
        self.blueprint_library = None
        self.traffic_manager = None
        self.spectator = None

        # Aktörler
        self.ego_vehicle = None
        self.truck = None
        self.pedestrian = None
        self.walker_controller = None

        # Yaya manuel yürüyüş durumu
        self.ped_walk_active = False
        self.ped_walk_start = None    # carla.Location
        self.ped_walk_end = None      # carla.Location
        self.ped_walk_progress = 0.0  # 0.0 → 1.0
        self.ped_walk_speed = PEDESTRIAN_SPEED  # m/s

        # Sensörler
        self.sensors = []

        # Kavşak noktası
        self.intersection_point = None
        self.infra_camera_location = None

    def connect(self):
        """CARLA sunucusuna bağlan."""
        print("[ScenarioManager] CARLA sunucusuna bağlanılıyor...")
        self.client = carla.Client(CARLA_HOST, CARLA_PORT)
        self.client.set_timeout(CARLA_TIMEOUT)
        print(f"[ScenarioManager] Bağlantı başarılı. Sunucu sürümü: {self.client.get_server_version()}")

    def setup_world(self):
        """Haritayı yükle ve dünya ayarlarını yap."""
        print(f"[ScenarioManager] Harita yükleniyor: {MAP_NAME}")
        self.world = self.client.load_world(MAP_NAME)
        self.blueprint_library = self.world.get_blueprint_library()

        # Senkron mod
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 1.0 / 30.0   # 30 FPS
        settings.no_rendering_mode = False
        self.world.apply_settings(settings)

        # Traffic Manager
        self.traffic_manager = self.client.get_trafficmanager(8000)
        self.traffic_manager.set_synchronous_mode(True)

        # Hava durumu
        weather = getattr(carla.WeatherParameters, WEATHER_PRESET, carla.WeatherParameters.ClearNoon)
        self.world.set_weather(weather)

        # Spectator
        self.spectator = self.world.get_spectator()

        print("[ScenarioManager] Dünya hazır.")

    def find_intersection(self):
        """Town03'te uygun bir kavşak bul."""
        carla_map = self.world.get_map()
        topology = carla_map.get_topology()

        # Town03'te bilinen iyi bir kavşak noktası
        # Alternatif: topolojiden otomatik bul
        spawn_points = carla_map.get_spawn_points()

        # Kavşağa yakın spawn noktaları bul
        # Town03'te merkezi kavşak bölgesi
        target_area = carla.Location(x=-74.0, y=-50.0, z=0.5)

        # En yakın spawn noktalarını bul
        spawn_by_dist = sorted(
            spawn_points,
            key=lambda sp: sp.location.distance(target_area)
        )

        # Kavşağa yaklaşan yol üzerinde bir spawn noktası seç
        self.intersection_point = target_area

        # En iyi spawn noktalarını seçelim
        # Ego aracı kavşağa yaklaşan yolda (güneydoğudan)
        ego_candidates = []
        truck_candidates = []

        for sp in spawn_by_dist[:30]:
            dist = sp.location.distance(target_area)
            if 20.0 < dist < 50.0:
                ego_candidates.append(sp)
            elif 5.0 < dist < 20.0:
                truck_candidates.append(sp)

        if not ego_candidates:
            ego_candidates = spawn_by_dist[5:15]
        if not truck_candidates:
            truck_candidates = spawn_by_dist[:5]

        self.ego_spawn = ego_candidates[0]
        self.truck_spawn = truck_candidates[0] if truck_candidates else spawn_by_dist[1]

        # Altyapı kamerası kavşağın üstünde
        self.infra_camera_location = carla.Transform(
            carla.Location(
                x=self.intersection_point.x,
                y=self.intersection_point.y,
                z=INFRA_CAM_HEIGHT_Z
            ),
            carla.Rotation(pitch=INFRA_CAM_PITCH, yaw=0.0, roll=0.0)
        )

        print(f"[ScenarioManager] Kavşak noktası: {self.intersection_point}")
        print(f"[ScenarioManager] Ego spawn: {self.ego_spawn.location}")
        print(f"[ScenarioManager] Kamyon spawn: {self.truck_spawn.location}")

    def spawn_ego_vehicle(self):
        """Otonom aracı (ego) oluştur."""
        bp = self.blueprint_library.find(EGO_VEHICLE_MODEL)
        if bp.has_attribute('color'):
            bp.set_attribute('color', EGO_VEHICLE_COLOR)
        bp.set_attribute('role_name', 'ego')

        self.ego_vehicle = self.world.spawn_actor(bp, self.ego_spawn)
        print(f"[ScenarioManager] Ego araç spawn edildi: {EGO_VEHICLE_MODEL}")
        return self.ego_vehicle

    def spawn_truck(self):
        """Görüşü kapatan büyük aracı oluştur."""
        bp = self.blueprint_library.find(TRUCK_MODEL)
        bp.set_attribute('role_name', 'blocker')

        # Kamyonu kavşağa yakın, ego aracın görüş hattını kapatacak şekilde yerleştir
        truck_transform = self.truck_spawn

        self.truck = self.world.spawn_actor(bp, truck_transform)

        # Kamyonu durdur (el freni)
        self.truck.apply_control(carla.VehicleControl(hand_brake=True))

        print(f"[ScenarioManager] Kamyon spawn edildi: {TRUCK_MODEL}")
        return self.truck

    def spawn_pedestrian(self):
        """
        Yayayı kamyonun ÖNÜNDEKİ yola, ego'nun geçeceği noktaya yerleştir.
        Nav mesh'e bağımlı DEĞİL — waypoint + teleport kullanır.
        """
        walker_bp = self.blueprint_library.find(PEDESTRIAN_MODEL)
        if walker_bp.has_attribute('is_invincible'):
            walker_bp.set_attribute('is_invincible', 'false')

        # Senkron modda konumların güncellenmesi için tick gerekli
        for _ in range(5):
            self.world.tick()

        truck_loc = self.truck.get_location()
        ego_loc = self.ego_vehicle.get_location()
        ego_fwd = self.ego_vehicle.get_transform().get_forward_vector()
        carla_map = self.world.get_map()

        print(f"[Pedestrian] Kamyon: ({truck_loc.x:.1f}, {truck_loc.y:.1f}, {truck_loc.z:.1f})")
        print(f"[Pedestrian] Ego:    ({ego_loc.x:.1f}, {ego_loc.y:.1f}, {ego_loc.z:.1f})")
        print(f"[Pedestrian] Ego yön: ({ego_fwd.x:.2f}, {ego_fwd.y:.2f})")

        # ── Adım 1: Kamyonun ilerisindeki yol waypoint'ini bul ──
        # Ego'nun yolu üzerinde, kamyonu geçtikten 3-5m sonraki nokta
        ego_wp = carla_map.get_waypoint(ego_loc, project_to_road=True)
        
        crossing_wp = None
        if ego_wp:
            # Ego'nun ilerisindeki waypoint'leri tara
            for dist in [25.0, 30.0, 20.0, 35.0, 15.0, 40.0]:
                wps = ego_wp.next(dist)
                if not wps:
                    continue
                for wp in wps:
                    # Bu waypoint kamyonun ilerisinde mi?
                    wp_to_truck = wp.transform.location.distance(truck_loc)
                    # Kamyonun yanından geçen waypoint (3-15m)
                    if 3.0 < wp_to_truck < 15.0:
                        crossing_wp = wp
                        print(f"[Pedestrian] Geçiş waypoint'i: ({wp.transform.location.x:.1f}, "
                              f"{wp.transform.location.y:.1f}) kamyona: {wp_to_truck:.1f}m, ego mesafe: {dist}m")
                        break
                if crossing_wp:
                    break

        if not crossing_wp:
            # Fallback: kamyonun waypoint'ini al, ilerisini kullan
            truck_wp = carla_map.get_waypoint(truck_loc, project_to_road=True)
            if truck_wp:
                next_wps = truck_wp.next(8.0)
                crossing_wp = next_wps[0] if next_wps else truck_wp
                print(f"[Pedestrian] Fallback waypoint: kamyondan 8m ileri")

        if not crossing_wp:
            print("[Pedestrian] ❌ Waypoint bulunamadı!")
            return None

        # ── Adım 2: Yaya başlangıç ve bitiş noktalarını hesapla ──
        # Yol üzerindeki waypoint'in sağ vektörü = yolun enine yönü
        road_right = crossing_wp.transform.get_right_vector()
        road_center = crossing_wp.transform.location

        # Yaya yolun bir tarafından başlayıp diğer tarafa geçecek
        # Kamyonun hangi tarafında başlamalı? Ego'dan GÖRÜNMEYECEK tarafta
        # Kamyon ego'nun sağındaysa, yaya kamyonun sağından başlamalı
        offset_start = 7.0   # Yolun kenarında başla (metre)
        offset_end = -7.0    # Karşı tarafa geç

        # Z yüksekliği: araçların z'si yol yüzeyidir, onu referans al
        # road_center.z güvenilmez (-0.65 gibi değerler dönebilir)
        safe_z = max(ego_loc.z, truck_loc.z) + 0.05
        print(f"[Pedestrian] Yol Z: {road_center.z:.2f}, Araç Z: {ego_loc.z:.2f}, Güvenli Z: {safe_z:.2f}")

        self.ped_walk_start = carla.Location(
            x=road_center.x + road_right.x * offset_start,
            y=road_center.y + road_right.y * offset_start,
            z=safe_z
        )
        self.ped_walk_end = carla.Location(
            x=road_center.x + road_right.x * offset_end,
            y=road_center.y + road_right.y * offset_end,
            z=safe_z
        )

        print(f"[Pedestrian] Yolun merkezi: ({road_center.x:.1f}, {road_center.y:.1f})")
        print(f"[Pedestrian] Başlangıç:    ({self.ped_walk_start.x:.1f}, {self.ped_walk_start.y:.1f})")
        print(f"[Pedestrian] Bitiş:        ({self.ped_walk_end.x:.1f}, {self.ped_walk_end.y:.1f})")

        # ── Adım 3: Yayayı herhangi bir nav mesh noktasında spawn et ──
        self.pedestrian = None

        # Önce başlangıç konumuna yakın dene
        for z_off in [0.5, 1.0, 1.5, 2.0]:
            spawn_loc = carla.Location(
                x=self.ped_walk_start.x,
                y=self.ped_walk_start.y,
                z=self.ped_walk_start.z + z_off
            )
            self.pedestrian = self.world.try_spawn_actor(
                walker_bp, carla.Transform(spawn_loc, carla.Rotation())
            )
            if self.pedestrian:
                print(f"[Pedestrian] Doğrudan spawn başarılı! z_offset={z_off}")
                break

        # Doğrudan spawn olmazsa, nav mesh'ten spawn edip teleport et
        if self.pedestrian is None:
            print("[Pedestrian] Doğrudan spawn başarısız, nav mesh + teleport...")
            for _ in range(100):
                nav_loc = self.world.get_random_location_from_navigation()
                if nav_loc:
                    self.pedestrian = self.world.try_spawn_actor(
                        walker_bp, carla.Transform(nav_loc, carla.Rotation())
                    )
                    if self.pedestrian:
                        print(f"[Pedestrian] Nav mesh spawn → teleport yapılacak")
                        break

        if self.pedestrian is None:
            print("[Pedestrian] ❌ Yaya spawn edilemedi!")
            return None

        # ── Adım 4: Yayayı başlangıç konumuna teleport et ──
        self.world.tick()
        # Önce fiziği kapat, teleport et, sonra tekrar aç (animasyon için)
        self.pedestrian.set_simulate_physics(False)
        self.pedestrian.set_transform(
            carla.Transform(self.ped_walk_start, carla.Rotation())
        )
        self.world.tick()
        self.world.tick()
        # Fiziği tekrar aç → yürüme animasyonu çalışsın
        self.pedestrian.set_simulate_physics(True)
        self.world.tick()

        # Walker controller (animasyon için gerekli olmayabilir ama oluşturalım)
        try:
            controller_bp = self.blueprint_library.find('controller.ai.walker')
            self.walker_controller = self.world.spawn_actor(
                controller_bp, carla.Transform(), self.pedestrian
            )
        except:
            self.walker_controller = None
            print("[Pedestrian] Walker controller oluşturulamadı (sorun değil)")

        final_loc = self.pedestrian.get_location()
        print(f"[Pedestrian] ✅ Yaya hazır!")
        print(f"[Pedestrian]   Konum: ({final_loc.x:.1f}, {final_loc.y:.1f}, {final_loc.z:.1f})")
        print(f"[Pedestrian]   Kamyona: {final_loc.distance(truck_loc):.1f}m")
        print(f"[Pedestrian]   Ego'ya:  {final_loc.distance(ego_loc):.1f}m")

        # ── Adım 5: Altyapı kamerasını gerçekçi trafik kamerası olarak konumlandır ──
        # Yolun kenarında, direk üstünde (5m), yaya geçidine bakacak şekilde
        # Bu açı YOLO'nun yayayı "person" olarak tanımasını sağlar
        # (Tepeden bakış insanı tanınmaz kılar, yandan bakış en iyi sonuç verir)

        # Kamerayı yolun sağ kenarına, geçiş noktasının biraz kuzeyine koy
        road_right = crossing_wp.transform.get_right_vector()
        cam_lateral = 10.0   # Yolun kenarına (metre)
        cam_ahead = -5.0     # Geçişin biraz kuzeyinde (ego'nun geldiği tarafta)

        cam_x = road_center.x + road_right.x * cam_lateral + ego_fwd.x * cam_ahead
        cam_y = road_center.y + road_right.y * cam_lateral + ego_fwd.y * cam_ahead
        cam_z = 5.0  # Direk yüksekliği (gerçekçi trafik kamerası)

        # Kameradan yaya geçiş merkezine bak
        look_dx = road_center.x - cam_x
        look_dy = road_center.y - cam_y
        cam_yaw = math.degrees(math.atan2(look_dy, look_dx))
        cam_pitch = -20.0  # Hafif aşağı bakış (yatay görüş ağırlıklı)

        self.infra_camera_location = carla.Transform(
            carla.Location(x=cam_x, y=cam_y, z=cam_z),
            carla.Rotation(pitch=cam_pitch, yaw=cam_yaw, roll=0.0)
        )
        print(f"[Pedestrian] 📷 Altyapı kamerası (trafik kamerası):")
        print(f"[Pedestrian]   Konum: ({cam_x:.1f}, {cam_y:.1f}, {cam_z:.1f})")
        print(f"[Pedestrian]   Açı: yaw={cam_yaw:.1f}° pitch={cam_pitch}°")
        print(f"[Pedestrian]   → Yaya geçidine bakıyor")

        return self.pedestrian

    def start_pedestrian_walking(self):
        """Yaya yürüyüşünü başlat (manuel mod)."""
        if not self.pedestrian:
            print("[Pedestrian] Yaya yok, yürüme atlanıyor.")
            return

        if self.ped_walk_start and self.ped_walk_end:
            self.ped_walk_active = True
            self.ped_walk_progress = 0.0
            total_dist = self.ped_walk_start.distance(self.ped_walk_end)
            print(f"[Pedestrian] 🚶 Manuel yürüyüş başladı!")
            print(f"[Pedestrian]   Toplam mesafe: {total_dist:.1f}m")
            print(f"[Pedestrian]   Hız: {self.ped_walk_speed} m/s")
        else:
            print("[Pedestrian] ⚠️ Yürüyüş noktaları tanımlı değil.")

    def update_pedestrian_walk(self):
        """
        Her tick'te çağrılır — yayayı WalkerControl ile yürüt (animasyonlu).
        """
        if not self.ped_walk_active or not self.pedestrian:
            return

        if not self.pedestrian.is_alive:
            self.ped_walk_active = False
            return

        # Mevcut konum
        current = self.pedestrian.get_location()
        target = self.ped_walk_end

        # Hedefe kalan mesafe
        dx = target.x - current.x
        dy = target.y - current.y
        remaining = math.sqrt(dx**2 + dy**2)

        if remaining < 0.5:
            # Hedefe ulaştı
            self.ped_walk_active = False
            # Dur
            control = carla.WalkerControl()
            control.speed = 0.0
            self.pedestrian.apply_control(control)
            return

        # Yön vektörü (normalize)
        dir_x = dx / remaining
        dir_y = dy / remaining

        # WalkerControl ile yürüt → animasyon çalışır
        control = carla.WalkerControl(
            direction=carla.Vector3D(x=dir_x, y=dir_y, z=0.0),
            speed=self.ped_walk_speed,
            jump=False
        )
        self.pedestrian.apply_control(control)

    def setup_vehicle_sensors(self, camera_callback, lidar_callback=None):
        """Ego araca sensörler ekle."""
        sensors = []

        # --- Ön RGB Kamera ---
        cam_bp = self.blueprint_library.find('sensor.camera.rgb')
        cam_bp.set_attribute('image_size_x', str(VEHICLE_CAM_WIDTH))
        cam_bp.set_attribute('image_size_y', str(VEHICLE_CAM_HEIGHT))
        cam_bp.set_attribute('fov', str(VEHICLE_CAM_FOV))

        cam_transform = carla.Transform(
            carla.Location(
                x=VEHICLE_CAM_POS['x'],
                y=VEHICLE_CAM_POS['y'],
                z=VEHICLE_CAM_POS['z']
            ),
            carla.Rotation(
                pitch=VEHICLE_CAM_ROT['pitch'],
                yaw=VEHICLE_CAM_ROT['yaw'],
                roll=VEHICLE_CAM_ROT['roll']
            )
        )
        front_cam = self.world.spawn_actor(cam_bp, cam_transform, attach_to=self.ego_vehicle)
        front_cam.listen(lambda img: camera_callback(img, 'front'))
        sensors.append(front_cam)
        print("[ScenarioManager] Araç ön kamerası eklendi.")

        # --- LiDAR ---
        if lidar_callback:
            lidar_bp = self.blueprint_library.find('sensor.lidar.ray_cast')
            lidar_bp.set_attribute('channels', str(LIDAR_CHANNELS))
            lidar_bp.set_attribute('range', str(LIDAR_RANGE))
            lidar_bp.set_attribute('rotation_frequency', str(LIDAR_ROTATION_FREQ))
            lidar_bp.set_attribute('points_per_second', str(LIDAR_POINTS_PER_SEC))

            lidar_transform = carla.Transform(
                carla.Location(
                    x=LIDAR_POS['x'],
                    y=LIDAR_POS['y'],
                    z=LIDAR_POS['z']
                )
            )
            lidar = self.world.spawn_actor(lidar_bp, lidar_transform, attach_to=self.ego_vehicle)
            lidar.listen(lidar_callback)
            sensors.append(lidar)
            print("[ScenarioManager] Araç LiDAR sensörü eklendi.")

        self.sensors.extend(sensors)
        return sensors

    def setup_infrastructure_camera(self, callback):
        """Kavşak direğine altyapı kamerası ekle."""
        cam_bp = self.blueprint_library.find('sensor.camera.rgb')
        cam_bp.set_attribute('image_size_x', str(INFRA_CAM_WIDTH))
        cam_bp.set_attribute('image_size_y', str(INFRA_CAM_HEIGHT))
        cam_bp.set_attribute('fov', str(INFRA_CAM_FOV))

        infra_cam = self.world.spawn_actor(cam_bp, self.infra_camera_location)
        infra_cam.listen(lambda img: callback(img, 'infrastructure'))
        self.sensors.append(infra_cam)
        print(f"[ScenarioManager] Altyapı kamerası eklendi: yükseklik={INFRA_CAM_HEIGHT_Z}m")
        return infra_cam

    def set_spectator_birdseye(self):
        """Spectator'ı kuş bakışına ayarla."""
        spec_transform = carla.Transform(
            carla.Location(
                x=self.intersection_point.x,
                y=self.intersection_point.y,
                z=50.0
            ),
            carla.Rotation(pitch=-90.0)
        )
        self.spectator.set_transform(spec_transform)

    def get_ego_speed(self):
        """Ego aracın hızını km/h olarak döndür."""
        vel = self.ego_vehicle.get_velocity()
        return 3.6 * math.sqrt(vel.x**2 + vel.y**2 + vel.z**2)

    def apply_emergency_brake(self):
        """Acil fren uygula."""
        control = carla.VehicleControl()
        control.brake = 1.0
        control.throttle = 0.0
        control.hand_brake = True
        self.ego_vehicle.apply_control(control)

    def apply_throttle(self, throttle=0.5, steer=0.0):
        """Araca gaz ver."""
        control = carla.VehicleControl()
        control.throttle = throttle
        control.steer = steer
        control.brake = 0.0
        self.ego_vehicle.apply_control(control)

    def tick(self):
        """Bir simülasyon adımı ilerlet."""
        self.world.tick()

    def get_all_actor_transforms(self):
        """Tüm aktörlerin konum bilgilerini döndür."""
        data = {}
        if self.ego_vehicle:
            t = self.ego_vehicle.get_transform()
            data['ego'] = {
                'location': t.location,
                'rotation': t.rotation,
                'forward': t.get_forward_vector(),
                'velocity': self.ego_vehicle.get_velocity()
            }
        if self.truck:
            t = self.truck.get_transform()
            data['truck'] = {
                'location': t.location,
                'rotation': t.rotation
            }
        if self.pedestrian:
            t = self.pedestrian.get_transform()
            data['pedestrian'] = {
                'location': t.location,
                'rotation': t.rotation
            }
        data['intersection'] = self.intersection_point
        return data

    def cleanup(self):
        """Tüm aktörleri ve sensörleri temizle."""
        print("[ScenarioManager] Temizlik yapılıyor...")

        for sensor in self.sensors:
            if sensor.is_alive:
                sensor.stop()
                sensor.destroy()
        self.sensors.clear()

        if self.walker_controller and self.walker_controller.is_alive:
            self.walker_controller.stop()
            self.walker_controller.destroy()

        for actor in [self.pedestrian, self.truck, self.ego_vehicle]:
            if actor and actor.is_alive:
                actor.destroy()

        # Senkron modu kapat
        if self.world:
            settings = self.world.get_settings()
            settings.synchronous_mode = False
            self.world.apply_settings(settings)

        print("[ScenarioManager] Temizlik tamamlandı.")
