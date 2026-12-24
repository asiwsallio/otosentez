"""[ESKİ YÖNTEM, cek KAPATILDI] İki kameralı kalibrasyon: ChArUco tahtası tutucuda.

23 Aralık: tutucuya takılı tahta yöntemi bırakıldı (bağlantı geometrisi tutucu gövdesine
çarpıyor). Yerine kalibrasyon/masa_kalibre.py (masaya yapıştırılmış iki A3 dama) kullanılır.
kameralari_yukle ve el_goz hesapları kalıyor.


Komutlar:
  python kalibrasyon/iki_kamera_kalibre.py plan
      Pozları listeler ve güvenlik sınırlarına göre denetler. Robota bağlanmaz.

  python kalibrasyon/iki_kamera_kalibre.py cek --calistir [--hiz 20]
      Robot her poza gider (her pozdan önce IK + kuru çalıştırma), iki kamerayla çeker,
      kolun gerçek pozunu robottan okur. Çekimler veri/kalibrasyon_cekimi/<tarih_saat>/
      altına yazılır (git'e girmez; yan kamera insanları görebilir).

  python kalibrasyon/iki_kamera_kalibre.py coz veri/kalibrasyon_cekimi/<klasor>
      Tahtayı bulur, yan kameranın iç parametrelerini ve bozulmasını hesaplar, iki kamera
      için el–göz çözümünü yapar (el_goz.py), sonucu kalibrasyon/iki_kamera.json'a yazar.

  python kalibrasyon/iki_kamera_kalibre.py denetle
      Masa etiketini iki kamerayla görüp kalibrasyonun hâlâ geçerli olduğunu denetler.

Tahta: 7 x 5 kare, kare 20 mm, işaret 15 mm, DICT_5X5_100 (kapak etiketleri 4x4,
karışmasın diye). Sert bir plakaya basılır ve tutucuya bir bağlantı parçasıyla takılır:
tahta merkezi TCP'den tutucunun +x yönünde 60 mm ileride ve 40 mm yukarıda, yüzü tutucunun
+x yönüne bakar ve yataydan 35° kalkıktır (el_goz.TAHTA_* sabitleri). Yan kamera robotun −X
tarafında, çapraz baktığı için pozlarda yaw tahtanın yüzü yan kameraya dönecek seçilir ve
yalnızca tahtanın iki kamerada da tam göründüğü pozlar alınır (yan kamera konumu henüz
tahmin: yan_kamera_tahmini.json). Yaw işareti (kavrama.YAW_ISARETI) bu çekimden ÖNCE
donanımda denetlenmelidir.
Masa etiketi: DICT_4X4_50, id 49, 40 mm.

Durum: 'plan' ve 'coz'un hesap kısmı bu ortamda denetlendi (coz, sentetik verilerle;
cv2 olmadan tahta algılama denenemedi). 'cek' ve 'denetle' robot ve kamerayla
DENENMEDİ. İlk denemede hız düşük tutulmalı ve acil durdurma elde olmalı.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "robot"))
sys.path.insert(0, str(KOK / "kalibrasyon"))

import el_goz  # noqa: E402
import guvenlik as gv  # noqa: E402

TAHTA = {"kare_x": 7, "kare_y": 5, "kare_mm": 20.0, "isaret_mm": 15.0, "sozluk": "DICT_5X5_100"}
MASA_ETIKETI = {"sozluk": "DICT_4X4_50", "id": 49, "kenar_mm": 40.0}
CIKTI = KOK / "kalibrasyon" / "iki_kamera.json"
CEKIM_KOK = KOK / "veri" / "kalibrasyon_cekimi"
YAN_KAMERA = 1
MAX_HIZ = 30.0


def plan():
    pozlar = el_goz.kalibrasyon_pozlari()
    print("{} poz (guvenlik.py sınırları içinde):".format(len(pozlar)))
    for i, p in enumerate(pozlar):
        print("  {:2d}: x={:7.1f} y={:7.1f} z={:6.1f}  roll={:6.1f} pitch={:5.1f} yaw={:6.1f}".format(i, *p))
    if len(pozlar) < 15:
        print("UYARI: 15'ten az poz; el–göz çözümü zayıf kalabilir.")
    return pozlar


# --- cv2 gerektirenler ----------------------------------------------------
def _cv2():
    import cv2
    return cv2


def tahta_olustur():
    cv2 = _cv2()
    sz = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, TAHTA["sozluk"]))
    return cv2.aruco.CharucoBoard((TAHTA["kare_x"], TAHTA["kare_y"]), TAHTA["kare_mm"], TAHTA["isaret_mm"], sz)


def tahta_bul(goruntu, tahta):
    """ChArUco köşeleri: (nesne noktaları Nx3 mm, görüntü noktaları Nx2) ya da None."""
    cv2 = _cv2()
    gri = cv2.cvtColor(goruntu, cv2.COLOR_BGR2GRAY) if goruntu.ndim == 3 else goruntu
    koseler, idler, _, _ = cv2.aruco.CharucoDetector(tahta).detectBoard(gri)
    if idler is None or len(idler) < 6:
        return None
    nesne = tahta.getChessboardCorners()[idler.ravel()]
    return nesne.astype(np.float64), koseler.reshape(-1, 2).astype(np.float64)


def tahta_pozu(nesne, goruntu_nok, K, bozulma):
    cv2 = _cv2()
    ok, rvec, tvec = cv2.solvePnP(nesne, goruntu_nok, K, bozulma, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    return el_goz.T_yap(cv2.Rodrigues(rvec)[0], tvec.ravel())


def _yan_foto(yol):
    cv2 = _cv2()
    cap = cv2.VideoCapture(YAN_KAMERA, cv2.CAP_DSHOW)
    if not cap.isOpened():
        return False
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    for _ in range(12):
        cap.read()
    ok, f = cap.read()
    cap.release()
    return bool(ok) and cv2.imwrite(str(yol), f)


def _ust_foto(yol):
    cv2 = _cv2()
    import pyrealsense2 as rs
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_stream(rs.stream.color, 1920, 1080, rs.format.bgr8, 30)
    pipe.start(cfg)
    try:
        for _ in range(20):
            fs = pipe.wait_for_frames()
        img = np.asanyarray(fs.get_color_frame().get_data())
    finally:
        pipe.stop()
    return cv2.imwrite(str(yol), img)


def cek(args):
    """DONANIMDA DENENMEDİ. Her poz için: güvenlik + IK + kuru çalıştırma, hareket, çekim."""
    import beher_tasi as bt
    import kayit
    from xarm.wrapper import XArmAPI
    pozlar = plan()
    if not args.calistir:
        print("--calistir verilmedi: robota bağlanılmadı.")
        return 0
    klasor = CEKIM_KOK / time.strftime("%Y%m%d_%H%M%S")
    klasor.mkdir(parents=True, exist_ok=True)
    arm = XArmAPI(bt.ARM_IP, is_radian=False)
    t = bt.Tasiyici(arm, kayit=kayit.KosuKaydi("iki_kamera_kalibre", ek={"poz_sayisi": len(pozlar)}))
    kayitlar = []
    hiz = min(args.hiz, MAX_HIZ)
    try:
        if not t.init():
            return 3
        for i, (x, y, z, roll, pitch, yaw) in enumerate(pozlar):
            bt.ORI = [roll, pitch, yaw]
            st = [("kal", "kalibrasyon pozu {}".format(i), (x, y), z, hiz, None)]
            if not t.guvenli_kontrol(st, kuru_atla=args.kuru_atla, max_yaricap=gv.MAX_YARICAP):
                bt.log("Poz {} atlandı: kontrol geçmedi.".format(i))
                continue
            if not t.move(st[0][1], (x, y), z, hiz):
                bt.log("Poz {}: hareket başarısız, durduruluyor.".format(i))
                break
            time.sleep(1.0)                      # titreşim sönsün
            code, gercek = arm.get_position()
            ust, yan = klasor / "{:02d}_ust.png".format(i), klasor / "{:02d}_yan.png".format(i)
            _ust_foto(ust)
            _yan_foto(yan)
            kayitlar.append({"i": i, "istenen": [x, y, z, roll, pitch, yaw],
                             "gercek": [float(v) for v in gercek[:6]], "ust": ust.name, "yan": yan.name})
            (klasor / "pozlar.json").write_text(json.dumps(kayitlar, indent=1), encoding="utf-8")
    finally:
        t.close()
        arm.disconnect()
    print("{} poz çekildi: {}".format(len(kayitlar), klasor))
    return 0


def ic_parametreler(tespitler, boyut):
    """ChArUco tespitlerinden iç parametreler + bozulma (cv2.calibrateCamera)."""
    cv2 = _cv2()
    nesne = [n.astype(np.float32) for n, _ in tespitler]
    goruntu = [g.astype(np.float32) for _, g in tespitler]
    hata, K, bozulma, _, _ = cv2.calibrateCamera(nesne, goruntu, boyut, None, None)
    return float(hata), K, bozulma.ravel()


def coz(klasor):
    """Çekim klasöründen iki kamera kalibrasyonu. cv2 gerekir."""
    cv2 = _cv2()
    klasor = Path(klasor)
    kayitlar = json.loads((klasor / "pozlar.json").read_text(encoding="utf-8"))
    tahta = tahta_olustur()
    sonuc = {"tarih": time.strftime("%Y-%m-%d %H:%M"), "tahta": TAHTA, "kameralar": {}}
    for ad in ("ust", "yan"):
        tespit, T_g = [], []
        for k in kayitlar:
            img = cv2.imread(str(klasor / k[ad]))
            if img is None:
                continue
            b = tahta_bul(img, tahta)
            if b is None:
                continue
            tespit.append(b)
            T_g.append(el_goz.xarm_poz(*k["gercek"]))
            boyut = (img.shape[1], img.shape[0])
        if len(tespit) < 8:
            print("{}: yalnızca {} pozda tahta görüldü; en az 8 gerekir.".format(ad, len(tespit)))
            continue
        hata, K, boz = ic_parametreler(tespit, boyut)
        T_c = [tahta_pozu(n, g, K, boz) for n, g in tespit]
        cift = [(a, b) for a, b in zip(T_g, T_c) if b is not None]
        r = el_goz.kalibre_et([a for a, _ in cift], [b for _, b in cift])
        sonuc["kameralar"][ad] = {
            "poz_sayisi": len(cift), "yeniden_izdusum_hatasi_px": hata,
            "K": K.tolist(), "bozulma": boz.tolist(), "genislik": boyut[0], "yukseklik": boyut[1],
            "T_robot_kamera": r["T_robot_kamera"].tolist(), "T_tutucu_tahta": r["T_tutucu_tahta"].tolist(),
            "dondurme_artik_deg": r["dondurme_artik_deg"], "oteleme_artik_mm": r["oteleme_artik_mm"]}
        print("{}: {} poz, yeniden izdüşüm {:.2f} px, artık ortanca {:.2f} mm / {:.2f}°".format(
            ad, len(cift), hata, r["oteleme_artik_mm"]["ortanca"], r["dondurme_artik_deg"]["ortanca"]))
    if len(sonuc["kameralar"]) == 2:
        Y1 = np.array(sonuc["kameralar"]["ust"]["T_tutucu_tahta"])
        Y2 = np.array(sonuc["kameralar"]["yan"]["T_tutucu_tahta"])
        dt, dr = el_goz.tahta_tutarliligi(Y1, Y2)
        sonuc["tahta_tutarliligi"] = {"mm": dt, "derece": dr}
        print("İki kameranın tahta ofseti farkı: {:.2f} mm, {:.2f}° (beklenen ≈ 1 mm, ≈ 0,3°)".format(dt, dr))
    CIKTI.write_text(json.dumps(sonuc, indent=1, ensure_ascii=False), encoding="utf-8")
    print("Yazıldı:", CIKTI)
    return 0


def kameralari_yukle(yol=CIKTI):
    """iki_kamera.json -> {'ust': Kamera, 'yan': Kamera}."""
    import geometri as geo
    k = json.loads(Path(yol).read_text(encoding="utf-8"))
    out = {}
    for ad, c in k["kameralar"].items():
        K = np.array(c["K"])
        out[ad] = geo.Kamera(K[0, 0], K[1, 1], K[0, 2], K[1, 2], np.array(c["T_robot_kamera"]), c["bozulma"],
                             c.get("genislik", 1920), c.get("yukseklik", 1080), ad=ad)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("komut", choices=["plan", "cek", "coz", "denetle"])
    ap.add_argument("klasor", nargs="?")
    ap.add_argument("--calistir", action="store_true")
    ap.add_argument("--hiz", type=float, default=20.0)
    gv.arguman_ekle(ap)
    a = ap.parse_args()
    if a.komut == "plan":
        plan()
        return 0
    if a.komut == "cek":
        print("KAPATILDI: tutucuya takılı tahta yöntemi kullanılmıyor. el_goz.TAHTA_* bağlantı tanımı tahtanın arka "
              "kenarını tutucu gövdesinin içine koyuyor (eksenden ~3 mm, TCP'nin 80 mm üstü); bu pozlarla kol "
              "tahtayı tutucuya çarpabilir. Kalibrasyon artık masaya yapıştırılmış damalarla yapılır: "
              "python kalibrasyon/masa_kalibre.py (README §6.3).")
        return 2
    if a.komut == "coz":
        if not a.klasor:
            ap.error("coz için çekim klasörü gerekir")
        return coz(a.klasor)
    if a.komut == "denetle":
        print("Masa etiketi denetimi: robot/oz_denetim.py içindeki masa_etiketi_denetimi kullanılır; "
              "etiketin robottaki yeri ilk kalibrasyonda ölçülüp iki_kamera.json'a eklenecek. "
              "Bu adım donanım gelince tamamlanacak.")
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
