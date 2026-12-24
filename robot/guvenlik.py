#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Butun robot betiklerinin ortak guvenlik sinirlari ve kurallari (Asama 0).

Tek yerde tanimlanir, her betik buradan okur:
  - calisma hacmi: tabandan yaricap, MIN_Z zemini, ust sinir
  - yuk siniri: tutucu + tasinan nesne, Lite 6 icin 600 g (UFactory teknik ozellikleri)
  - kuru calistirma kurali: atlanirsa kosu durur; devam icin acik bir sebep gerekir

Bu modul robota baglanmaz ve hicbir paket gerektirmez; testleri robotsuz calisir.
"""
import math

# ---- calisma hacmi (mm, robot tabani cercevesi) ----------------------------
MIN_Z = 15.0             # mutlak zemin: altindaki her hedef reddedilir (TITRABOT kurali)
MAX_Z = 400.0            # ust sinir: kamera ve tavan tarafinda pay
MIN_YARICAP = 120.0      # tabana cok yakin hedefler (kol kendi govdesine yaklasir)
MAX_YARICAP = 400.0      # 15 Aralik verisi: r ~ 400 mm otesinde IK cozumu yok / check=24
MAX_YARICAP_UST = 420.0  # --max-r ile en fazla buraya kadar acilabilir (Lite 6: 440 mm)

# ---- yuk -------------------------------------------------------------------
MAX_YUK_KG = 0.600       # tutucu DAHIL azami yuk (Lite 6 teknik ozellikleri)
VARSAYILAN_TUTUCU_KG = 0.290   # Gripper Lite; kontrolcuden okunamazsa kullanilir


class GuvenlikHatasi(Exception):
    """Bir guvenlik kurali ihlal edildi; robota hicbir hareket gonderilmemeli."""


def hedef_sorunlari(x, y, z, max_yaricap=None):
    """Tek bir TCP hedefi icin calisma hacmi ihlallerini liste olarak dondurur (bos liste = tamam)."""
    rmax = MAX_YARICAP if max_yaricap is None else min(max_yaricap, MAX_YARICAP_UST)
    sorunlar = []
    r = math.hypot(x, y)
    if r > rmax:
        sorunlar.append("({:.0f}, {:.0f}) tabandan {:.0f} mm: erisim siniri {:.0f} mm".format(x, y, r, rmax))
    if r < MIN_YARICAP:
        sorunlar.append("({:.0f}, {:.0f}) tabana cok yakin ({:.0f} mm < {:.0f})".format(x, y, r, MIN_YARICAP))
    return sorunlar + z_sorunlari(z)


def duraklar_sorunlari(duraklar, max_yaricap=None):
    """beher_tasi duraklar listesi [(anahtar, etiket, (x, y), z, hiz, sonra), ...] icin ihlaller.

    Ilk durak 'su anki konumdan dik kalkis' olabilir; onun XY'si kolun bulundugu yerdir ve
    yaricap kurali ona uygulanmaz (kol zaten orada), yalniz z kurallari uygulanir.
    """
    sorunlar = []
    for i, durak in enumerate(duraklar):
        anahtar, etiket, xy, z = durak[:4]
        if i == 0 and anahtar == "kalk":
            bulunan = z_sorunlari(z)
        else:
            bulunan = hedef_sorunlari(xy[0], xy[1], z, max_yaricap)
        sorunlar += ["{}: {}".format(etiket, s) for s in bulunan]
    return sorunlar


def parca_yaricapi(a, b):
    """a-b duz parcasinin (x, y) taban eksenine en yakin uzakligi (mm)."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    boy2 = dx * dx + dy * dy
    t = 0.0 if boy2 < 1e-12 else min(1.0, max(0.0, -(a[0] * dx + a[1] * dy) / boy2))
    return math.hypot(a[0] + t * dx, a[1] + t * dy)


def parcalar_sorunlari(duraklar, ilk_xy):
    """Duraklar arasindaki duz yollarin da tabana MIN_YARICAP'tan yakin gecmedigini denetler.

    Yalniz uc noktalara bakmak yetmiyordu: (-213, -115) -> (200, 2) cizgisi taban eksenine 52 mm
    yaklasir. Kol zaten sinirin icinde duruyorsa daha yakina gitmemesi yeter (oradan cikabilsin).
    """
    sorunlar = []
    a = (float(ilk_xy[0]), float(ilk_xy[1]))
    for durak in duraklar:
        b = (float(durak[2][0]), float(durak[2][1]))
        r = parca_yaricapi(a, b)
        if r < min(MIN_YARICAP, math.hypot(*a)) - 0.5:
            sorunlar.append("{}: ({:.0f}, {:.0f}) -> ({:.0f}, {:.0f}) yolu taban eksenine {:.0f} mm yaklasiyor "
                            "(sinir {:.0f})".format(durak[1], a[0], a[1], b[0], b[1], r, MIN_YARICAP))
        a = b
    return sorunlar


def z_sorunlari(z):
    """Yalnizca yukseklik kurallari."""
    sorunlar = []
    if z < MIN_Z - 1e-9:
        sorunlar.append("z={:.1f} mm, MIN_Z={:.0f} altinda".format(z, MIN_Z))
    if z > MAX_Z + 1e-9:
        sorunlar.append("z={:.1f} mm, MAX_Z={:.0f} ustunde".format(z, MAX_Z))
    return sorunlar


def yuk_sorunlari(tutucu_kg, nesne_kg):
    """Tutucu + nesne toplam yukunun sinirla karsilastirmasi."""
    if nesne_kg < 0:
        return ["nesne kutlesi negatif ({:.3f} kg)".format(nesne_kg)]
    t = tutucu_kg if tutucu_kg and tutucu_kg > 0 else VARSAYILAN_TUTUCU_KG
    toplam = t + nesne_kg
    if toplam > MAX_YUK_KG + 1e-9:
        return ["tutucu {:.3f} kg + nesne {:.3f} kg = {:.3f} kg; Lite 6 siniri {:.3f} kg (tutucu dahil), "
                "nesne en fazla {:.3f} kg olabilir".format(t, nesne_kg, toplam, MAX_YUK_KG, MAX_YUK_KG - t)]
    return []


def izin_sebebi(deger):
    """--kuru-atla / --yuk-asimi-izni icin verilen sebebi dogrular: bos ya da cok kisa sebep izin sayilmaz."""
    if deger is None:
        return None
    s = str(deger).strip()
    return s if len(s) >= 5 else None


def arguman_ekle(ap):
    """Ortak izin bayraklarini bir argparse.ArgumentParser'a ekler."""
    ap.add_argument("--kuru-atla", metavar="SEBEP", default=None,
                    help="kuru calistirma yapilamazsa yine de devam et; sebebi yazin (en az 5 karakter), loga gecer")
    ap.add_argument("--yuk-asimi-izni", metavar="SEBEP", default=None,
                    help="600 g yuk sinirini bilerek as; sebebi yazin (en az 5 karakter), loga gecer")
    return ap
