#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Kameradaki renkli kapakli siseyi bul, kapagindan tut, biraz kaldir, yana koy, birak.

Ardindan kamerayla sisenin yeni yerini olcer ve komut verilen yerle farkini (dogruluk) yazar.
Olcum, kalibrasyonu iyilestirmek icin kalibrasyon/noktalar_otomatik.csv dosyasina eklenir.

Kullanim:
  python sise_tut.py --kontrol            bul + on kontrol + kuru calistirma, HAREKET YOK
  python sise_tut.py                      gercek deneme
  python sise_tut.py --kaydir 0 70        birakma yeri = kavrama yeri + (dx, dy) mm
  python sise_tut.py --renk mavi          kapak rengi (mavi | kirmizi | yesil)

Hareket kabuk ve guvenlik katmani beher_tasi.py'deki Tasiyici sinifindan gelir
(IK + FK on kontrolu, check-only kuru calistirma, MIN_Z, hata kurtarma).
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
KAL = os.path.join(HERE, "..", "kalibrasyon")
sys.path.insert(0, HERE)
sys.path.insert(0, KAL)
import beher_tasi as bt                      # noqa: E402
import guvenlik as gv                        # noqa: E402
import kayit                                 # noqa: E402
from robot_koordinat import Kalibrasyon      # noqa: E402

# ======================================================================
# PARAMETRELER
# ======================================================================
KAVRAMA_DERINLIGI = 8.0      # parmak uclarinin kapak ustunden asagi inecegi mesafe (mm)
YAKLASMA_PAYI = 20.0         # kapak ustunun bu kadar uzerinde yavas inis baslar (mm)
GUVENLI_PAY = 70.0           # seyahat yuksekligi = kapak ustu + bu (mm), en az GUVENLI_MIN_Z
GUVENLI_MIN_Z = 220.0
KALDIRMA = 20.0              # sise tabanindan kaldirma yuksekligi (mm) - duserse az duser
INIS_HIZI = 5.0              # son inis (mm/s)
YAVAS = 15.0                 # kaldirma, yana tasima, birakma (mm/s)
SISE_KG = 0.20               # tahmini sise kutlesi (kontrolcuye yuk olarak bildirilir)
PARK = (148.0, -269.0)       # is bitince kolun cekilecegi yer (kameranin gorusunu kapatmaz)
KAPAK_CAP_ARALIGI = (12.0, 34.0)   # bu araligin disindaki kapak icin denenmez (mm)
RENKLER = {                  # HSV araliklari (OpenCV: H 0-180)
    "mavi": [((95, 120, 60), (130, 255, 255))],
    "yesil": [((40, 80, 50), (85, 255, 255))],
    "kirmizi": [((0, 120, 70), (10, 255, 255)), ((170, 120, 70), (180, 255, 255))],
}
CSV_YOL = os.path.join(KAL, "noktalar_otomatik.csv")
# ======================================================================


def yakala(n=10):
    import pyrealsense2 as rs
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_stream(rs.stream.color, 1920, 1080, rs.format.bgr8, 30)
    cfg.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
    prof = pipe.start(cfg)
    try:
        sc = prof.get_device().first_depth_sensor().get_depth_scale()
        al = rs.align(rs.stream.color)
        for _ in range(30):
            pipe.wait_for_frames()
        st, color = [], None
        while len(st) < n:
            fs = al.process(pipe.wait_for_frames())
            d, c = fs.get_depth_frame(), fs.get_color_frame()
            if d and c:
                st.append(np.asanyarray(d.get_data()).copy())
                color = np.asanyarray(c.get_data()).copy()
        st = np.stack(st).astype(np.float32)
        st[st == 0] = np.nan
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(st, axis=0)
        med[np.isnan(med)] = 0
        return color, (med * sc).astype(np.float32)
    finally:
        pipe.stop()


def kapak_bul(color, depth, k, renk):
    """En buyuk, erisimdeki, masadan yuksek renkli lekeyi bulur. Kapak ustu merkezini dondurur."""
    hsv = cv2.cvtColor(color, cv2.COLOR_BGR2HSV)
    m = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in RENKLER[renk]:
        m |= cv2.inRange(hsv, np.array(lo), np.array(hi))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    adaylar = []
    for i in range(1, n):
        if st[i, 4] < 150:
            continue
        z = depth[lab == i]
        z = z[z > 0]
        if z.size < 50:
            continue
        zc = float(np.median(z))
        u, v = cen[i]
        P = k.pikselden_robota(u, v, zc)
        yuk = P[2] - k_masa_z(k)
        cap = 2 * math.sqrt(st[i, 4] / math.pi) * zc / k.fx * 1000
        r = math.hypot(P[0], P[1])
        if yuk < 20 or r > 440:
            continue
        adaylar.append({"piksel": [float(u), float(v)], "derinlik_m": zc, "robot_mm": [float(x) for x in P],
                        "yukseklik_mm": float(yuk), "cap_mm": float(cap), "r_mm": float(r), "alan": int(st[i, 4])})
    adaylar.sort(key=lambda a: -a["alan"])
    return adaylar


def k_masa_z(k):
    return -9.3


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kontrol", action="store_true")
    ap.add_argument("--kaydir", nargs=2, type=float, default=[0.0, 70.0])
    ap.add_argument("--renk", default="mavi", choices=sorted(RENKLER))
    gv.arguman_ekle(ap)
    args = ap.parse_args()
    bt.log("===== sise_tut  mod={} =====".format("kontrol" if args.kontrol else "gercek"))

    k = Kalibrasyon()
    color, depth = yakala()
    ad = kapak_bul(color, depth, k, args.renk)
    if not ad:
        bt.log("Erisimde {} kapakli sise bulunamadi. Robota bir sey gonderilmedi.".format(args.renk))
        return 2
    s = ad[0]
    x, y, ztop = s["robot_mm"]
    bt.log("Sise: piksel ({:.0f},{:.0f}) -> kapak ustu robot ({:.1f}, {:.1f}, {:.1f}) mm, "
           "masadan {:.0f} mm, kapak capi {:.1f} mm, tabandan {:.0f} mm".format(
               *s["piksel"], x, y, ztop, s["yukseklik_mm"], s["cap_mm"], s["r_mm"]))
    lo, hi = KAPAK_CAP_ARALIGI
    if not lo <= s["cap_mm"] <= hi:
        bt.log("Kapak capi {:.1f} mm, {:.0f}-{:.0f} mm araliginin disinda: denenmeyecek.".format(s["cap_mm"], lo, hi))
        return 2

    grip_z = ztop - KAVRAMA_DERINLIGI
    app_z = ztop + YAKLASMA_PAYI
    safe_z = max(ztop + GUVENLI_PAY, GUVENLI_MIN_Z)
    lift_z = grip_z + KALDIRMA
    hedef = (x + args.kaydir[0], y + args.kaydir[1])
    if math.hypot(*hedef) > bt.MAX_YARICAP:
        bt.log("Birakma yeri erisim disinda.")
        return 2

    from xarm.wrapper import XArmAPI
    arm = XArmAPI(bt.ARM_IP, is_radian=False)
    t = bt.Tasiyici(arm, kayit=kayit.KosuKaydi("sise_tut", ek={"sise": s, "hedef": hedef}))
    t.yuk_izni = gv.izin_sebebi(args.yuk_asimi_izni)
    bt.YUK_KG = SISE_KG
    try:
        if not t.init():
            return 3
        code, pos = arm.get_position()
        cur = (pos[0], pos[1])
        st = [
            ("kalk",      "guvenli yukseklik",  cur,        safe_z, bt.TCP_SPEED, None),
            ("ust",       "sisenin ustu",       (x, y),     safe_z, bt.TCP_SPEED, None),
            ("yaklas",    "kapak yaklasma",     (x, y),     app_z,  YAVAS,        None),
            ("kavra",     "kapagi kavrama",     (x, y),     grip_z, INIS_HIZI,    "kapat"),
            ("kaldir",    "{:.0f} mm kaldirma".format(KALDIRMA), (x, y), lift_z, YAVAS, None),
            ("yana",      "yana tasima",        hedef,      lift_z, YAVAS,        None),
            ("indir",     "masaya indirme",     hedef,      grip_z + 1.0, INIS_HIZI, "ac"),
            ("cekil",     "yukari cekilme",     hedef,      safe_z, YAVAS,        None),
            ("park",      "park",               PARK,       safe_z, bt.TCP_SPEED, None),
        ]
        if pos[2] >= safe_z - 1:
            st = st[1:]
        for _, label, xy, z, sp, after in st:
            bt.log("  plan {:18s} ({:7.1f}, {:7.1f}, {:6.1f}) hiz {:4.0f}{}".format(label, xy[0], xy[1], z, sp,
                                                                                  "  + tutucu " + after if after else ""))
        if not t.guvenli_kontrol(st, kuru_atla=args.kuru_atla):
            bt.log("Guvenlik kontrolu gecmedi. Kol hareket etmedi.")
            return 4
        if not t.yuk_denetle(SISE_KG):
            bt.log("Yuk siniri nedeniyle birakildi. Kol hareket etmedi.")
            return 5
        if args.kontrol:
            bt.log("Kontrol modu: kol hareket ettirilmedi.")
            return 0
        bt.log("!!! 5 saniye icinde hareket basliyor. Acil durdurma elinizin altinda olsun.")
        for i in range(5, 0, -1):
            bt.log("   {}".format(i))
            time.sleep(1)
        ok = t.run(st, with_object=True)
        if not ok:
            bt.log("Deneme yarida kaldi: state={}, error={}".format(arm.state, arm.error_code))
            return 6
    finally:
        t.close()
        arm.disconnect()

    # ---- sonuc: sise nerede? ----
    color2, depth2 = yakala()
    ad2 = kapak_bul(color2, depth2, k, args.renk)
    cv2.imwrite(os.path.join(HERE, "sise_tut_sonuc.png"), color2)
    if not ad2:
        bt.log("SONUC: kapak gorunmuyor (sise devrilmis ya da gorusun disinda olabilir).")
        return 7
    s2 = ad2[0]
    x2, y2, z2 = s2["robot_mm"]
    eski = math.hypot(x2 - x, y2 - y)
    yeni = math.hypot(x2 - hedef[0], y2 - hedef[1])
    if yeni < eski:
        bt.log("SONUC: sise TASINDI. Komut ({:.1f}, {:.1f}) -> olculen ({:.1f}, {:.1f}): hata dx={:+.1f} dy={:+.1f} "
               "|{:.1f}| mm, yukseklik farki {:+.1f} mm".format(hedef[0], hedef[1], x2, y2, x2 - hedef[0],
                                                               y2 - hedef[1], yeni, z2 - ztop))
        yeni_dosya = not os.path.exists(CSV_YOL)
        with open(CSV_YOL, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if yeni_dosya:
                w.writerow(["u", "v", "x", "y", "z", "derinlik_m"])
            # kapak ustu: robotta kavranan nokta + KAVRAMA_DERINLIGI (parmaklar kapagi ortalar)
            w.writerow([round(s2["piksel"][0], 2), round(s2["piksel"][1], 2), round(hedef[0], 2), round(hedef[1], 2),
                        round(grip_z + 1.0 + KAVRAMA_DERINLIGI, 2), round(s2["derinlik_m"], 4)])
        bt.log("Nokta cifti kaydedildi: {}".format(CSV_YOL))
    else:
        bt.log("SONUC: sise yerinde KALDI ({:.1f}, {:.1f}); kavrama basarisiz.".format(x2, y2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
