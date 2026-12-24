#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Kolun baslangic konumu (UFACTORY Studio'daki "initial position") ve oraya guvenli yol. Tek tanim burada.

Butun denemeler buradan baslar, fotograflar kol buradayken cekilir, hata olunca kol buraya doner.
Deger 24 Aralik 11:30'da kontrolcuden okundu (arm.get_initial_point()); betikler her calismada
kontrolcudekiyle karsilastirir, farkliysa kolu oynatmaz (beher_tasi.Tasiyici.baslangic_kaydi_sorunu).

Konum alcakta (TCP z = 116 mm, sise kapagi ~182): buradan hep once DIK YUKARI cikilir, buraya en son
DIK ASAGI inilir. Yatay gecis seyahat yuksekliginde ve tabanin ONUNDEN (negatif y) dolasarak yapilir:
birakma yerinden duz cizgi taban eksenine ~52 mm yaklasiyor. Bilek yonu yol boyunca en fazla
YAW_ADIMI'lik parcalarla doner; tam 180 derecede yon belirsiz kaliyor, J6 bir kez -270'te bitmisti.

Bu modul robota baglanmaz; hesap kisminin testleri robotsuz calisir.
"""
import math

import guvenlik as gv

# ---- konum ------------------------------------------------------------------
EKLEM = (0.0, 9.93, 31.8, 0.0, 21.87, 0.0)      # derece, J1..J6
TCP = (199.58, 2.28, 115.69)                    # mm; bu eklemlerin ileri kinematigi (85 mm TCP payiyla)
YAW = 0.02                                      # derece (roll -179.88, pitch 0)

KAYIT_TOLERANS = 0.5     # derece: kontrolcudeki deger EKLEM'den bundan farkliysa kol oynatilmaz
EKLEM_TOLERANS = 2.0     # derece: kol "baslangicta" sayilir (bilek turu ya da ters bilek 180-360 derece fark eder)
TCP_TOLERANS = 2.0       # mm

# ---- cevre ------------------------------------------------------------------
BOS_YARICAP = 120.0      # mm: sisenin ekseni konuma bundan yakinsa inen tutucu (~60) siseye (33) deger, pay ~25
TAKIM_KG = 0.277         # bos tutucu, kontrolcudeki takim yuku (23 Aralik)
YUK_KALINTISI = 0.04     # kg: takim yuku bundan fazla buyukse onceki kosu nesneyi tutarken durmus olabilir

# ---- yol --------------------------------------------------------------------
SEYAHAT_Z = 230.0        # mm: yatay gecis yuksekligi (parmak ucu kapagin ~48 mm ustunde)
YAW_ADIMI = 90.0         # derece: tek parcada en fazla bilek donusu
ACI_ADIMI = 60.0         # derece: onden dolasirken iki ara nokta arasi en fazla
DUZ_YARICAP = 150.0      # mm: duz cizgi tabana bundan yakin gecmiyorsa ara nokta konmaz (sinir 120)
DOLAS_YARICAP = (220.0, 340.0)   # ara noktalarin tabandan uzakligi


def yaw_normal(a):
    """(-180, 180] araligi."""
    b = (a + 180.0) % 360.0 - 180.0
    return 180.0 if b == -180.0 else b


def on_aci(xy):
    """Tabandan bakis acisi, onden (negatif y) surekli: (-270, 90]. Arka taraftan gecen yol bu acida atlar."""
    a = math.degrees(math.atan2(xy[1], xy[0]))
    return a - 360.0 if a > 90.0 else a


def _aradan(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def ara_noktalar(a, b):
    """a'dan b'ye duz cizgi tabana yakin ya da arkadan geciyorsa onden dolasan ara noktalar, yoksa []."""
    ta, tb = on_aci(a), on_aci(b)
    if gv.parca_yaricapi(a, b) >= DUZ_YARICAP and abs(tb - ta) < 180.0:
        return []
    ra, rb = math.hypot(*a), math.hypot(*b)
    n = max(2, int(math.ceil(abs(tb - ta) / ACI_ADIMI)))
    out = []
    for k in range(1, n):
        t = k / float(n)
        r = min(max(ra + (rb - ra) * t, DOLAS_YARICAP[0]), DOLAS_YARICAP[1])
        aci = math.radians(ta + (tb - ta) * t)
        out.append((r * math.cos(aci), r * math.sin(aci)))
    return out


def yatay_yol(a, b, z, yaw_a, yaw_b, hiz, ad="gecis"):
    """a'dan b'ye z yuksekliginde duraklar (a haric, b dahil): (anahtar, etiket, xy, z, hiz, None, yaw).

    yaw_a ve yaw_b surekli acidir (mod alinmaz): donus yonu bu farkin isaretidir, her parcada <= YAW_ADIMI.
    """
    P = [tuple(a)] + ara_noktalar(a, b) + [tuple(b)]
    boylar = [math.hypot(q[0] - p[0], q[1] - p[1]) for p, q in zip(P, P[1:])]
    toplam = sum(boylar)
    pay = [(l / toplam if toplam > 1.0 else 1.0 / len(boylar)) for l in boylar]
    out, f0 = [], 0.0
    for p, q, f in zip(P, P[1:], pay):
        m = max(1, int(math.ceil(abs(yaw_b - yaw_a) * f / YAW_ADIMI - 1e-9)))
        for k in range(1, m + 1):
            t = k / float(m)
            out.append((ad, "{} {}".format(ad, len(out) + 1), _aradan(p, q, t), z, hiz, None,
                        yaw_normal(yaw_a + (yaw_b - yaw_a) * (f0 + f * t))))
        f0 += f
    x = out[-1]
    out[-1] = x[:2] + (tuple(b),) + x[3:6] + (yaw_normal(yaw_b),)
    return out


def cikis(xy, z, yaw, hiz, dikey_hiz):
    """Baslangictan xy'nin ustune: once dik yukari, sonra yatay. Son durak xy'dedir."""
    return ([("bas_kalk", "baslangictan dik kalkis", TCP[:2], z, dikey_hiz, None, YAW)]
            + yatay_yol(TCP[:2], xy, z, YAW, yaw, hiz, "gidis"))


def donus(xy, z, yaw, hiz, dikey_hiz):
    """xy'den (kol zaten z seyahat yuksekliginde) baslangica: yatay, en son dik asagi."""
    return (yatay_yol(xy, TCP[:2], z, yaw, YAW, hiz, "donus")
            + [("baslangic", "baslangica dik inis", TCP[:2], TCP[2], dikey_hiz, None, YAW)])


def buradan(p, q, hiz, dikey_hiz):
    """Kolun durdugu yerden baslangica duraklar. p: TCP pozu (6), q: eklemler. Doner (duraklar, sebep).

    sebep None degilse yol yoktur. Tutucu asagi bakmali; bilek acisi eklemlerden (J1 - J6) surekli
    alinir, boylece sarilmis J6 geri acilir, ustune bir tur daha binmez.
    """
    if abs(abs(p[3]) - 180.0) > 5.0 or abs(p[4]) > 5.0:
        return None, "tutucu dik asagi bakmiyor (roll {:.1f}, pitch {:.1f})".format(p[3], p[4])
    surekli = q[0] - q[5]
    if abs(q[3]) > 15.0 or q[4] < 2.0 or abs(yaw_normal(surekli - p[5])) > 10.0:
        return None, "bilek ters ya da J4 donuk (J4={:.0f}, J5={:.0f}, J6={:.0f})".format(q[3], q[4], q[5])
    if abs(q[0] - on_aci(p[:2])) > 10.0:
        return None, "J1={:.0f} derece: kol oraya tabanin arkasindan donmus".format(q[0])
    z = max(p[2], SEYAHAT_Z)
    if z > gv.MAX_Z:
        return None, "kol cok yukarida (z={:.0f} mm)".format(p[2])
    xy = (p[0], p[1])
    return ([("kalk", "dik kalkis", xy, z, dikey_hiz, None, yaw_normal(surekli))]
            + donus(xy, z, surekli, hiz, dikey_hiz)), None


# ---- denetimler ---------------------------------------------------------------
def konum_farki(p, q):
    """Kol baslangicta mi: None = evet; degilse aciklama. Yalniz TCP'ye degil eklemlere de bakar."""
    dt = math.sqrt(sum((a - b) ** 2 for a, b in zip(p[:3], TCP)))
    de = [a - b for a, b in zip(q[:6], EKLEM)]
    i = max(range(6), key=lambda j: abs(de[j]))
    if dt <= TCP_TOLERANS and abs(de[i]) <= EKLEM_TOLERANS:
        return None
    return "uc {:.1f} mm uzakta, en buyuk eklem farki J{} {:+.1f} derece".format(dt, i + 1, de[i])


def sise_engeli(xy, ad="sise"):
    """Sise (ya da birakma yeri) baslangic konumuna cok mu yakin: None ya da sebep."""
    d = math.hypot(xy[0] - TCP[0], xy[1] - TCP[1])
    if d >= BOS_YARICAP:
        return None
    return "{} baslangic konumuna {:.0f} mm yakin (en az {:.0f} mm olmali)".format(ad, d, BOS_YARICAP)


# ---- kolun yan kameradaki golgesi -----------------------------------------------
# Kol baslangictayken kaba govdesi: (uc, uc, yaricap) mm; son satir tutucunun kablosu.
# 24 Aralik 11:25'teki gercek yan kareye izdusurulup denetlendi: kolun ustune oturuyor.
GOVDE = (
    ((0, 0, 0), (0, 0, 243), 62), ((0, 0, 243), (0, 70, 243), 62), ((0, 0, 243), (35, 0, 440), 60),
    ((35, 0, 440), (115, 0, 473), 50), ((115, 0, 473), (200, 0, 262), 45), ((200, 0, 262), (200, 0, 150), 42),
    ((200, 0, 150), (200, 0, 116), 28), ((200, -45, 235), (200, -85, 205), 32),
)


def _govde_kureleri(adim=8.0):
    for a, b, r in GOVDE:
        n = max(2, int(math.dist(a, b) / adim) + 1)
        for k in range(n):
            t = k / float(n - 1)
            yield [a[i] + (b[i] - a[i]) * t for i in range(3)], float(r)


def kol_ortuyor(kamera, noktalar):
    """Kol baslangictayken kameradan verilen noktalardan (robot, mm) biri kolun ARKASINDA mi kaliyor?"""
    import numpy as np
    C = np.asarray(kamera.merkez, float)
    kureler = list(_govde_kureleri())
    M = np.array([k[0] for k in kureler], float) - C
    R = np.array([k[1] for k in kureler], float)
    for P in np.atleast_2d(np.asarray(noktalar, float)):
        d = P - C
        D = np.linalg.norm(d)
        d = d / D
        s = M @ d
        uzak = np.linalg.norm(M - s[:, None] * d, axis=1)
        if np.any((s > 0) & (s < D) & (uzak < R)):
            return True
    return False


def kol_maskesi(kamera):
    """Kol baslangictayken kamerada kapladigi pikseller (uint8, 255 = kol)."""
    import cv2
    import numpy as np
    m = np.zeros((kamera.yukseklik, kamera.genislik), np.uint8)
    C = np.asarray(kamera.merkez, float)
    for c, r in _govde_kureleri():
        d = float(np.linalg.norm(np.asarray(c) - C))
        u = kamera.izdusum(np.asarray(c, float))
        if np.all(np.isfinite(u)) and np.all(np.abs(u) < 1e4):
            cv2.circle(m, (int(round(u[0])), int(round(u[1]))), int(round(r * kamera.fx / d)), 255, -1)
    return m
