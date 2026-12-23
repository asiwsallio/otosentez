#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Kavrama yuksekliginde duran tutucuyla: kapat, kaldir, (istenirse baska yere tasi), koy, birak.

Kol, nesnenin kavrama noktasinda ve tutucu ACIK olarak beklemelidir (adim.py ile hizalanmis).
Sira:
  1. on kontrol + kuru calistirma (tutucu henuz acikken; kuru calistirma sonundaki
     kontrolcu sifirlamasi kavranmis nesneyi etkilemesin diye)
  2. tutucu kapat, yan foto (kapak satiri)
  3. takim yuku = tutucu + nesne (birlesik agirlik merkeziyle)
  4. tasima yuksekligine kaldir (yavas), yan foto: kapak hic kalkmadiysa nesne masada
     kalmistir -> tutucu yukarida acilir, dur; olcum belirsizse kol tutarak bekler, dur
  5. --hedef verildiyse dusuk ivmeyle hedefin ustune git, sallanma sonsun diye bekle
  6. kavrama yuksekliginin --pay mm ustune in, tutucu ac, takim yukunu geri al
  7. --geri z'ye cekil, iki kameradan foto

  python kaldir_test.py --kg 0.37 --nesne-cg 215 --kalk 20                     (yerinde kaldir-koy)
  python kaldir_test.py --kg 0.37 --nesne-cg 215 --hedef 0 -200 --tasima-z 215 (tasi)

Guvenlik (Asama 0): kuru calistirma yapilamazsa tutucu kapanmaz, kosu durur (--kuru-atla "SEBEP").
Tutucu + nesne 600 g'i asarsa kosu baslamaz (--yuk-asimi-izni "SEBEP"). Ornekteki 0.37 kg
sise, 0.277 kg'lik tutucuyla 0.647 kg eder: izin olmadan artik calismaz.
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import beher_tasi as bt   # noqa: E402
import adim               # noqa: E402
import guvenlik as gv     # noqa: E402
import kayit              # noqa: E402
import geometri as geo    # noqa: E402
import yan_kamera as yk   # noqa: E402

TCP_FLANS_MM = 85.0       # TCP'nin flanstan uzakligi (kontrolcudeki tcp_offset z)
KAVRAMA_DERINLIGI = 9.5   # kapak ustu, TCP'nin bu kadar ustunde (kavrama.py ile ayni)
KAPAK_CAP = 31.0          # mm, 0,5 L sise
# Eskiden YAN_PX_MM = 3.4 sabitti (yatay bakan eski kamera icin). Yan kamera artik egik
# baktigi icin kalkis olcegi kabin yerine gore 1,8-5,2 px/mm arasinda degisiyor; deger
# yan_kamera.py'deki konumdan, kabin x, y'sine gore hesaplanir (--yan-px-mm ile ezilebilir).
TASIMA_HIZ = 30.0         # mm/s
TASIMA_IVME = 100.0       # mm/s2; nesne kapaktan sarkiyor, sallanmasin


def yan_foto(etiket):
    """Sadece yan kamera; kol yukteyken bekleme suresini kisa tutmak icin."""
    os.makedirs(adim.KAYIT, exist_ok=True)
    cap = cv2.VideoCapture(adim.YAN_KAMERA, cv2.CAP_DSHOW)
    if not cap.isOpened():
        bt.log("yan kamera acilamadi")
        return None, None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    for _ in range(8):
        cap.read()
    ok, f = cap.read()
    cap.release()
    if not ok:
        return None, None
    p = os.path.join(adim.KAYIT, "{}_{}_yan.png".format(time.strftime("%H%M%S"), etiket))
    cv2.imwrite(p, f)
    bt.log("foto yan: {}".format(p))
    return p, f


def kapak_beklentisi(x, y, z_tcp, yan=None):
    """Kavrama yerindeki kapagin yan kamerada beklenen yeri ve olcegi (yan_kamera.py konumundan)."""
    yan = yan or yk.yan_kamera()[0]
    c = np.array([x, y, z_tcp + KAVRAMA_DERINLIGI])
    u, v = yan.izdusum(geo.kapak_ust_noktasi(c, yan, KAPAK_CAP / 2))
    return {"u": float(u), "v": float(v), "genislik_px": KAPAK_CAP / yan.mm_piksel(c),
            "boy_en": yk.kapak_boy_en_orani(yan, c, KAPAK_CAP), "kalkis_px_mm": yk.kaldirma_px_mm(yan, c),
            "bolge": yk.kapak_arama_bolgesi(yan)}


def kapak_satiri(img, beklenen=None):
    """Yan goruntude mavi kapagin ust kenar satiri ve orta sutunu.

    Yan kamera egik baktigi icin kapagin ust yuzu elips olarak gorunur: boy/en orani
    kabin yerine gore 0,5-0,85 (eski yatay kamerada < 0,7 idi). Beklenti verilirse
    genisligi ve boy/en orani uyan, beklenen yere en yakin leke secilir; verilmezse
    arama bolgesindeki en ustteki uygun leke.
    """
    if img is None:
        return None
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (100, 120, 40), (130, 255, 255))
    if beklenen:
        u0, u1, v0, v1 = beklenen["bolge"]
        m[:v0] = 0
        m[v1:] = 0
        m[:, :u0] = 0
        m[:, u1:] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, st, ce = cv2.connectedComponentsWithStats(m)
    if beklenen:
        w0, r0 = beklenen["genislik_px"], beklenen["boy_en"]
        ad = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > 0.25 * w0 * w0 * r0
              and 0.6 * w0 <= st[i, cv2.CC_STAT_WIDTH] <= 1.5 * w0
              and st[i, cv2.CC_STAT_HEIGHT] < (r0 + 0.35) * st[i, cv2.CC_STAT_WIDTH]]
        if not ad:
            return None
        i = min(ad, key=lambda j: (ce[j][0] - beklenen["u"]) ** 2 + (st[j, cv2.CC_STAT_TOP] - beklenen["v"]) ** 2)
    else:
        ad = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > 600
              and 40 <= st[i, cv2.CC_STAT_WIDTH] <= 200
              and st[i, cv2.CC_STAT_HEIGHT] < 1.2 * st[i, cv2.CC_STAT_WIDTH]]
        if not ad:
            return None
        i = min(ad, key=lambda j: st[j, cv2.CC_STAT_TOP])
    ys, xs = np.where(lab == i)
    return float(np.percentile(ys, 1)), float(xs.mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kg", type=float, required=True, help="nesne kutlesi (kg)")
    ap.add_argument("--nesne-cg", type=float, default=None,
                    help="nesnenin agirlik merkezinin flanstan uzakligi (mm); verilmezse TCP'de varsayilir")
    ap.add_argument("--kalk", type=float, default=20.0, help="yerinde testte kaldirma miktari (mm), en fazla 30")
    ap.add_argument("--hedef", type=float, nargs=2, default=None, metavar=("X", "Y"),
                    help="nesnenin birakilacagi nokta (mm); ayni masa yuksekligi varsayilir")
    ap.add_argument("--tasima-z", type=float, default=215.0, help="tasima sirasinda TCP z (mm)")
    ap.add_argument("--hiz", type=float, default=5.0, help="kaldirma/indirme hizi (mm/s), en fazla 10")
    ap.add_argument("--pay", type=float, default=None,
                    help="koyarken kavrama z'sinin ne kadar ustunde birakilsin (mm); varsayilan yerinde 1, tasimada 2")
    ap.add_argument("--geri", type=float, default=230.0, help="birakinca cekilinecek z (mm)")
    ap.add_argument("--yaw", type=float, default=0.0)
    ap.add_argument("--yan-px-mm", type=float, default=None,
                    help="kapak dik kalkinca yan kamerada px/mm (kalkis dogrulamasi icin); "
                         "verilmezse yan kameranin konumundan kabin yerine gore hesaplanir")
    ap.add_argument("--zmax-kavrama", type=float, default=190.0,
                    help="kol bu z'nin ustundeyse kavrama yuksekliginde degil sayilir, calismaz")
    gv.arguman_ekle(ap)
    a = ap.parse_args()
    hiz = min(a.hiz, 10.0)
    bt.ORI = [180.0, 0.0, float(a.yaw)]
    bt.TCP_ACC = TASIMA_IVME

    from xarm.wrapper import XArmAPI
    arm = XArmAPI(bt.ARM_IP, is_radian=False)
    t = bt.Tasiyici(arm, kayit=kayit.KosuKaydi("kaldir_test", ek={"kg": a.kg, "hedef": a.hedef}))
    t.yuk_izni = gv.izin_sebebi(a.yuk_asimi_izni)
    yuk_degisti = False
    birakti = False
    try:
        if not t.init():
            return 3
        code, pos = arm.get_position()
        x, y, z0 = pos[:3]
        bt.log("Kavrama noktasi: x={:.1f} y={:.1f} z={:.1f}".format(x, y, z0))
        bek = kapak_beklentisi(x, y, z0)
        px_mm = a.yan_px_mm if a.yan_px_mm is not None else bek["kalkis_px_mm"]
        bt.log("Yan kamera: kapak beklenen ({:.0f}, {:.0f}) px, genislik ~{:.0f} px, kalkis {:.2f} px/mm ({})".format(
            bek["u"], bek["v"], bek["genislik_px"], px_mm, yk.yan_kamera()[1]))
        if z0 > a.zmax_kavrama:
            bt.log("Kol kavrama yuksekliginde gorunmuyor (z>{:.0f}); once adim.py ile indirin.".format(a.zmax_kavrama))
            return 2
        if a.hedef:
            hx, hy = a.hedef
            tz = a.tasima_z
            pay = 2.0 if a.pay is None else a.pay
        else:
            hx, hy = x, y
            tz = z0 + min(a.kalk, 30.0)
            pay = 1.0 if a.pay is None else a.pay
        st = [("kalk", "kaldir", (x, y), tz, hiz, None)]
        if a.hedef:
            st.append(("tasi", "hedefin ustu", (hx, hy), tz, TASIMA_HIZ, None))
        st += [("koy", "koy", (hx, hy), z0 + pay, hiz, "ac"),
               ("geri", "cekil", (hx, hy), a.geri, 10.0, None)]
        if not t.yuk_denetle(a.kg):
            bt.log("Yuk siniri nedeniyle kosu baslamadi; tutucu kapanmadi, kol hareket etmedi.")
            return 4
        if not t.guvenli_kontrol(st, kuru_atla=a.kuru_atla):
            bt.log("Kontrol gecmedi, kol hareket etmedi.")
            return 4

        if not t.grip("kapat"):
            return 6
        _, img = yan_foto("kt_kapali")
        k0 = kapak_satiri(img, bek)

        # birlesik takim yuku
        toplam = t._base_kg + a.kg
        cg_n = a.nesne_cg if a.nesne_cg is not None else TCP_FLANS_MM
        cg = [t._cg[0] * t._base_kg / toplam, t._cg[1] * t._base_kg / toplam,
              (t._cg[2] * t._base_kg + cg_n * a.kg) / toplam]
        c = arm.set_tcp_load(toplam, cg)
        bt.log("Takim yuku -> {:.3f} kg, CG {} (kod {})".format(toplam, [round(v, 1) for v in cg], c))
        if c != 0:
            bt.log("Kontrolcu yuku kabul etmedi; kaldirma yapilmiyor, tutucu aciliyor.")
            t.grip("ac")
            birakti = True
            return 7
        yuk_degisti = True
        arm.set_state(0)
        time.sleep(0.3)

        if not t.move("kaldir", (x, y), tz, hiz):
            bt.log("Kaldirma basarisiz; kol durdu, tutucu KAPALI birakildi.")
            return 8
        code, p = arm.get_position()
        bt.log("Kalkti: z={:.1f}".format(p[2]))
        _, img = yan_foto("kt_kalkti")
        k1 = kapak_satiri(img, dict(bek, v=bek["v"] - (tz - z0) * px_mm))
        beklenen = (tz - z0) * px_mm
        olcu = None
        if k0 and k1:
            olcu = k0[0] - k1[0]
            bt.log("Kapak yan kamerada {:.0f} px kalkti (beklenen ~{:.0f})".format(olcu, beklenen))
        tutuyor = olcu is not None and olcu > 0.6 * beklenen
        if olcu is not None and olcu < 0.2 * beklenen:
            bt.log("Nesne masada kaldi (tutulmuyor): tutucu yukarida aciliyor, dur.")
            t.grip("ac")
            birakti = True
            return 12
        if not tutuyor:
            bt.log("Tutus dogrulanamadi (kapak bulunamadi ya da kismen kalkti): kol yerinde, tutucu KAPALI; "
                   "goruntuye bakip elle karar verin.")
            return 13

        if (hx, hy) != (x, y):
            if not t.move("hedefin ustu", (hx, hy), tz, TASIMA_HIZ):
                bt.log("Tasima basarisiz; tutucu KAPALI birakildi.")
                return 9
            time.sleep(2.0)    # sallanma sonsun
        if not t.move("koy", (hx, hy), z0 + pay, hiz):
            bt.log("Koyma basarisiz; tutucu KAPALI birakildi.")
            return 9
        if not t.grip("ac"):
            return 10
        birakti = True
        arm.set_tcp_load(t._base_kg, t._cg)
        arm.set_state(0)
        time.sleep(0.3)
        yuk_degisti = False
        bt.log("Takim yuku geri alindi: {}".format(arm.tcp_load))
        yan_foto("kt_birakti")
        if not t.move("cekil", (hx, hy), a.geri, 10.0):
            return 11
        code, p = arm.get_position()
        bt.log("Bitti: x={:.1f} y={:.1f} z={:.1f}".format(*p[:3]))
    finally:
        if yuk_degisti and birakti:
            arm.set_tcp_load(t._base_kg, t._cg)
            arm.set_state(0)
        elif yuk_degisti:
            bt.log("UYARI: nesne hala tutucuda; takim yuku {:.3f} kg olarak birakildi.".format(t._base_kg + a.kg))
        t.close()
        arm.disconnect()
    adim.foto("kt_son")
    return 0


if __name__ == "__main__":
    sys.exit(main())
