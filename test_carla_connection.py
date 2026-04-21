"""
CARLA Bağlantı Test Scripti
Sorunu tespit etmek için adım adım dener.
"""
import sys
import time

# ── Test 1: carla modülü import edilebiliyor mu? ──
print("=" * 50)
print("TEST 1: carla modülü import")
try:
    import carla
    print(f"  ✅ carla modülü yüklendi")
    print(f"  Versiyon bilgisi: {dir(carla)[:5]}...")
except ImportError as e:
    print(f"  ❌ carla import hatası: {e}")
    sys.exit(1)

# ── Test 2: Client oluştur ──
print("\nTEST 2: Client oluşturma")
try:
    client = carla.Client("localhost", 2000)
    client.set_timeout(5.0)  # Kısa timeout ile hızlı test
    print(f"  ✅ Client oluşturuldu (localhost:2000)")
except Exception as e:
    print(f"  ❌ Client hatası: {e}")
    sys.exit(1)

# ── Test 3: Sunucuya bağlan ──
print("\nTEST 3: Sunucu bağlantısı (5 sn timeout)")
try:
    version = client.get_server_version()
    print(f"  ✅ Bağlantı başarılı! Sunucu: {version}")
except RuntimeError as e:
    print(f"  ❌ Bağlantı başarısız: {e}")
    print()
    print("  Olası çözümler:")
    print("  1. CarlaUE4.exe açık mı? Pencerede şehir görünüyor mu?")
    print("  2. Farklı port dene:")
    print("     CarlaUE4.exe -carla-rpc-port=2000")
    print()
    print("  3. Şimdi port 2000'i kontrol ediyorum...")

    # Port kontrolü
    import subprocess
    result = subprocess.run(
        ["netstat", "-ano"], capture_output=True, text=True
    )
    lines_2000 = [l for l in result.stdout.split("\n") if ":2000" in l]

    if lines_2000:
        print(f"  Port 2000 kullanımda:")
        for l in lines_2000[:5]:
            print(f"    {l.strip()}")
    else:
        print("  ⚠️ Port 2000'de hiçbir şey dinlemiyor!")
        print("  CARLA sunucusu çalışmıyor olabilir.")

    print()
    print("  4. Farklı portları deniyorum (2001, 2002)...")
    for port in [2001, 2002, 3000]:
        try:
            c2 = carla.Client("localhost", port)
            c2.set_timeout(3.0)
            v2 = c2.get_server_version()
            print(f"  ✅ Port {port}'de CARLA bulundu! Versiyon: {v2}")
            print(f"     config.py'de CARLA_PORT = {port} yapın!")
            break
        except:
            print(f"     Port {port}: yok")

    sys.exit(1)

# ── Test 4: Dünya erişimi ──
print("\nTEST 4: Dünya (World) erişimi")
try:
    world = client.get_world()
    current_map = world.get_map().name
    print(f"  ✅ Dünya erişildi. Mevcut harita: {current_map}")
except Exception as e:
    print(f"  ❌ Dünya hatası: {e}")
    sys.exit(1)

# ── Test 5: Spawn noktaları ──
print("\nTEST 5: Spawn noktaları")
try:
    spawn_points = world.get_map().get_spawn_points()
    print(f"  ✅ {len(spawn_points)} spawn noktası mevcut")
except Exception as e:
    print(f"  ❌ Spawn hatası: {e}")

# ── Test 6: Basit araç spawn ──
print("\nTEST 6: Test araç spawn")
try:
    bp = world.get_blueprint_library().find('vehicle.tesla.model3')
    sp = spawn_points[0]
    vehicle = world.spawn_actor(bp, sp)
    print(f"  ✅ Araç spawn edildi: {vehicle.get_location()}")
    vehicle.destroy()
    print(f"  ✅ Araç temizlendi")
except Exception as e:
    print(f"  ❌ Spawn hatası: {e}")

print("\n" + "=" * 50)
print("TÜM TESTLER TAMAMLANDI - CARLA bağlantısı çalışıyor!")
print("Artık 'python main.py' çalıştırabilirsiniz.")
print("=" * 50)
