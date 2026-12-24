"""Yan kamera (A4tech): nerede durduğu ve bundan çıkan görüntü ölçekleri.

Yan kameranın konumuna bağlı her şey buradan okunur; kodun başka yerinde konum,
eğim ya da odak uzaklığı yazılmaz.

Kaynak sırası:
  1. kalibrasyon/iki_kamera.json  (ChArUco kalibrasyonu yapıldıysa, kesin değer)
  2. kalibrasyon/yan_kamera_tahmini.json  (23 Aralık ölçümü, TAHMİN)

23 Aralık tahmini: kamera robota göre (−436, −439) mm'de, masadan 347 mm yukarıda,
26,5° aşağı ve +X'ten +Y'ye 20,4° dönük bakıyor; odak ≈ 1450 px (1400–1500 arası
belirsiz). Robotun sağı −X tarafı. Kalibrasyon yapılana kadar bu dosyadan çıkan
bütün sayılar yaklaşıktır.

Yalnızca numpy kullanır.
"""
import json
import math
from pathlib import Path

import numpy as np

import geometri as geo

KOK = Path(__file__).resolve().parents[1]
IKI_KAMERA_JSON = KOK / "kalibrasyon" / "iki_kamera.json"
TAHMIN_JSON = KOK / "kalibrasyon" / "yan_kamera_tahmini.json"

MASA_Z = -9.335                   # masa yüzeyi, robot z (mm)
IS_ALANI_R = (150.0, 380.0)       # kapların konacağı yarım halka: tabandan uzaklık (mm)
IS_ALANI_Y_EN_COK = -120.0        # ve y bu değerin altında (kol −Y tarafında çalışır)


def _kamera_kaydi(c, ad="yan"):
    K = np.asarray(c["K"], float)
    T = np.asarray(c["T_robot_kamera"], float)
    U, _, Vt = np.linalg.svd(T[:3, :3])        # dosyadaki yuvarlanmış R'yi tam dik matrise getir
    T = geo.donusum(U @ Vt, T[:3, 3])
    return geo.Kamera(K[0, 0], K[1, 1], K[0, 2], K[1, 2], T,
                      c.get("bozulma"), c.get("genislik", 1920), c.get("yukseklik", 1080), ad=ad)


def tahmin(yol=TAHMIN_JSON, f=None):
    """Tahmin dosyasındaki kamerayı kurar. f verilirse odak uzaklığı onunla değiştirilir."""
    c = json.loads(Path(yol).read_text(encoding="utf-8"))
    k = _kamera_kaydi(c)
    if f is not None:
        k.fx = k.fy = float(f)
    return k


def yan_kamera(f=None):
    """(Kamera, kaynak). Kalibrasyon varsa onu, yoksa tahmini verir.

    f yalnızca tahmine uygulanır; kalibre edilmiş kameranın odağı değiştirilmez.
    """
    if IKI_KAMERA_JSON.exists():
        k = json.loads(IKI_KAMERA_JSON.read_text(encoding="utf-8"))
        if "yan" in k.get("kameralar", {}):
            return _kamera_kaydi(k["kameralar"]["yan"]), "iki_kamera.json (kalibrasyon)"
    return tahmin(f=f), "yan_kamera_tahmini.json (TAHMİN, kalibrasyon yok)"


def is_alani_noktalari(z, adim_r=12, adim_aci=19):
    """İş alanından düzenli noktalar (x, y, z)."""
    P = []
    for r in np.linspace(IS_ALANI_R[0], IS_ALANI_R[1], adim_r):
        for a in np.linspace(-math.pi, 0.0, adim_aci):
            x, y = r * math.cos(a), r * math.sin(a)
            if y <= IS_ALANI_Y_EN_COK:
                P.append((x, y, z))
    return np.array(P)


def kaldirma_px_mm(yan, kapak_ust_xyz, dz=20.0):
    """Kapak dz kadar dik kalkınca yan kamerada kaç piksel yukarı çıkar, mm başına.

    Kamera eğik baktığı için bu, kapak genişliğinden çıkan yatay ölçekten küçüktür.
    """
    p = np.asarray(kapak_ust_xyz, float)
    v0 = yan.izdusum(p)[1]
    v1 = yan.izdusum(p + [0.0, 0.0, dz])[1]
    return float(abs(v0 - v1) / dz)


def kapak_boy_en_orani(yan, kapak_ust_xyz, cap=31.0, yukseklik=10.5):
    """Yan kamerada kapağın görünen yüksekliği / genişliği (üst yüzü elips olarak görünür)."""
    c = np.asarray(kapak_ust_xyz, float)
    d = c - yan.merkez
    yukselis = math.atan2(-d[2], math.hypot(d[0], d[1]))   # kameradan kapağa aşağı bakış açısı
    return (yukseklik * math.cos(yukselis) + cap * math.sin(abs(yukselis))) / cap


def kapak_arama_bolgesi(yan, kapak_ust_z_masadan=(40.0, 200.0), cap=31.0, pay=80):
    """İş alanındaki bir kapağın yan kamerada görünebileceği dikdörtgen (u0, u1, v0, v1).

    Kapak bulma bu dikdörtgenin dışına bakmaz; masadaki başka mavi şeyleri dışarıda
    bırakmak için. Kare dışına taşan kısım kırpılır.
    """
    uv = []
    for h in kapak_ust_z_masadan:
        for zz in (h, h - cap / 3):
            uv.append(yan.izdusum(is_alani_noktalari(MASA_Z + zz)))
    uv = np.vstack(uv)
    uv = uv[np.isfinite(uv).all(1)]
    u0, v0 = np.floor(uv.min(0) - pay)
    u1, v1 = np.ceil(uv.max(0) + pay)
    return (int(max(0, u0)), int(min(yan.genislik, u1)), int(max(0, v0)), int(min(yan.yukseklik, v1)))
