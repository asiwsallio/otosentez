"""Kapaktaki etiketlerden kapları bulma.

Etiket: ArUco 4x4 (DICT_4X4_50), kapak üstüne yapıştırılır. Kapak ≈ 31 mm, etiket
en fazla ≈ 25 mm olabilir. Üst kamerada 1 piksel ≈ 0,78 mm olduğundan 20 mm'lik bir
etiket ≈ 26 piksel eder: 4x4 etikette hücre başına ≈ 4,3 piksel düşer. AprilTag
36h11'de bu 3,2 piksele iner ve algılama sınırda kalır; bu yüzden 4x4 seçildi.
Gerçek görüntüyle denenmeden kesinleşmez.

OpenCV 4.7'den beri ArUco ve AprilTag sözlükleri ana pakette (opencv-python,
requirements.txt'te 5.1); ek paket (opencv-contrib-python) gerekmez.

Akış:
    goruntu -> etiketleri_bul -> [{id, merkez, koseler, kenar_px}]
            -> kaplari_konumla(ust_kamera, katalog) -> [{id, tip, xyz kapak üstü, ...}]

Kapak yüksekliği katalogdan biliniyorsa XY, pikselin ışını o yükseklikte kesilerek
bulunur (derinlik kullanılmaz). Bilinmiyorsa yan kamerayla üçgenleme gerekir
(geometri.kapak_yuksekligi).

Durum: geometri kısmı sentetik verilerle test edildi. etiketleri_bul gerçek
görüntüyle DENENMEDİ (bu ortamda cv2 yok).
"""
import json
from pathlib import Path

import numpy as np

import geometri as geo

KOK = Path(__file__).resolve().parents[1]
KATALOG = KOK / "veri" / "kap_katalogu.json"
MASA_Z = -9.335


def katalog_oku(yol=KATALOG):
    k = json.loads(Path(yol).read_text(encoding="utf-8"))
    return {int(i): v for i, v in k["kaplar"].items()}


def etiketleri_bul(goruntu_bgr, sozluk="DICT_4X4_50"):
    """Görüntüdeki etiketler. cv2 yalnızca burada, çağrılınca yüklenir."""
    import cv2
    gri = cv2.cvtColor(goruntu_bgr, cv2.COLOR_BGR2GRAY) if goruntu_bgr.ndim == 3 else goruntu_bgr
    sz = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, sozluk))
    prm = cv2.aruco.DetectorParameters()
    prm.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    koseler, idler, _ = cv2.aruco.ArucoDetector(sz, prm).detectMarkers(gri)
    sonuc = []
    if idler is None:
        return sonuc
    for c, i in zip(koseler, idler.ravel()):
        c = c.reshape(4, 2).astype(float)
        kenar = float(np.mean(np.linalg.norm(c - np.roll(c, 1, axis=0), axis=1)))
        sonuc.append({"id": int(i), "merkez": c.mean(axis=0).tolist(), "koseler": c.tolist(), "kenar_px": kenar})
    return sonuc


def kaplari_konumla(tespitler, ust_kamera, katalog, masa_z=MASA_Z):
    """Etiket tespitlerinden kapak üstü konumları. Katalogda olmayan id'ler ayrı döner."""
    kaplar, bilinmeyen = [], []
    for t in tespitler:
        tip = katalog.get(t["id"])
        if tip is None:
            bilinmeyen.append(t)
            continue
        z = masa_z + float(tip["kapak_ustu_masadan_mm"]) + float(tip.get("etiket_kalinligi_mm", 0.0))
        xyz = geo.bilinen_yukseklikte(ust_kamera, *t["merkez"], z)
        # etiketin pikseldeki boyu da yüksekliği kabaca doğrular
        beklenen_kenar = None
        if tip.get("etiket_kenar_mm"):
            beklenen_kenar = float(tip["etiket_kenar_mm"]) / ust_kamera.mm_piksel(xyz)
        kaplar.append({"id": t["id"], "tip": tip["ad"], "xyz": xyz.tolist(),
                       "kapak_yaricap": float(tip["kapak_capi_mm"]) / 2, "kutle_kg": tip.get("kutle_kg"),
                       "kenar_px": t.get("kenar_px"), "beklenen_kenar_px": beklenen_kenar})
    return kaplar, bilinmeyen


def alma_sirasi(kaplar, yan_kamera_xy, golge_payi_mm=40.0):
    """Kapları yan kameraya en yakından başlayarak sıralar ve önü kapalı olanları işaretler.

    Bir kabın önü kapalı sayılır: kamera ile kap arasındaki doğruya golge_payi_mm'den
    yakın, kameraya daha yakın başka bir kap varsa. Öndeki alınınca arkadaki açılır.
    """
    k = np.asarray(yan_kamera_xy, float)[:2]
    sirali = sorted(kaplar, key=lambda c: float(np.linalg.norm(np.asarray(c["xyz"][:2]) - k)))
    for i, c in enumerate(sirali):
        p = np.asarray(c["xyz"][:2], float)
        d = p - k
        L = np.linalg.norm(d)
        u = d / L
        onunde = []
        for o in sirali[:i]:
            q = np.asarray(o["xyz"][:2], float) - k
            boy = float(q @ u)
            yan = float(np.linalg.norm(q - boy * u))
            if 0 < boy < L and yan < golge_payi_mm:
                onunde.append(o["id"])
        c["onunde"] = onunde
    return sirali
