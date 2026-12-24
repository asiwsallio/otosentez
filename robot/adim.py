#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tek adim: robotu bir noktaya gotur ya da tutucuyu ac/kapat, sonra iki kameradan foto cek.

Her adim icin ayri baglanti; her harekette IK + FK on kontrolu ve check-only kuru calistirma
(beher_tasi.Tasiyici). Gozle dogrulayarak ilerlemek icin.

  python adim.py foto
  python adim.py git X Y Z [--hiz 20] [--yaw 0]   tutucu asagi bakar (beher_tasi.ORI)
  python adim.py tutucu ac|kapat
  python adim.py konum                            kol baslangic konumunda mi, onu da yazar
  python adim.py baslangic --tutucu-bos           initial position'a don (baslangic.py): dik yukari, onden
                                                  dolas, dik asagi. Konum alcakta: tutucuda sise varken
                                                  inilirse sise masaya carpar, bu yuzden tutucuya bakilmadan
                                                  (--tutucu-bos) kol oynamaz.

Fotograflar: robot/adim_kayit/<zaman>_ust.png (RealSense) ve _yan.png (yan webcam).

Guvenlik (Asama 0): kuru calistirma yapilamazsa adim atilmaz; bilerek devam icin --kuru-atla "SEBEP".
Calisma hacmi robot/guvenlik.py'den gelir (varsayilan r < 400 mm, --max-r ile en fazla 420).
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import baslangic as bas   # noqa: E402
import beher_tasi as bt   # noqa: E402
import guvenlik as gv     # noqa: E402
import kayit              # noqa: E402

YAN_KAMERA = 1            # eski sabit sira; foto() artik kameralar.yan_kare() ile kamerayi dogrulayarak secer
KAYIT = os.path.join(HERE, "adim_kayit")
MAX_HIZ = 30.0


def foto(etiket):
    os.makedirs(KAYIT, exist_ok=True)
    zaman = time.strftime("%H%M%S")
    out = {}
    try:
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
        p = os.path.join(KAYIT, "{}_{}_ust.png".format(zaman, etiket))
        cv2.imwrite(p, img)
        out["ust"] = p
    except Exception as e:
        bt.log("RealSense foto alinamadi: {}".format(e))
    import kameralar as km                       # sıra değil, damaları beklenen yerde gören kamera
    f = km.yan_kare(log=bt.log)
    if f is not None:
        p = os.path.join(KAYIT, "{}_{}_yan.png".format(zaman, etiket))
        cv2.imwrite(p, f)
        out["yan"] = p
    for k_, v in out.items():
        bt.log("foto {}: {}".format(k_, v))
    return out


def sise_yakin_mi():
    """Ust kamerada sise baslangic konumunun yakininda mi: sebep ya da None. Goremezse uyarir, None doner."""
    try:
        import etiket
        import kameralar as km
        import sise_bul
        u = sise_bul.ust_kapak(km.ust_kare(), km.yukle()[0], etiket.katalog_oku())
    except Exception as e:
        bt.log("UYARI: baslangic konumunun cevresi kamerayla denetlenemedi ({}); bos oldugunu gozle kontrol edin.".format(e))
        return None
    if u.get("sorun"):
        bt.log("UYARI: ust kamera siseyi bulamadi ({}); baslangic konumunun bos oldugunu gozle kontrol edin.".format(u["sorun"]))
        return None
    return bas.sise_engeli(u["xyz"], "sise")


def baslangica(t, tutucu_bos, hiz, kuru_atla=None, sise_denetle=sise_yakin_mi):
    """'baslangic' komutu. None = kol baslangic konumunda; degilse sebep."""
    t.carpismada_dur = True
    if not tutucu_bos:
        if t.yuk_kalintisi() is None and t.baslangicta_mi() is None:
            return None
        return "tutucunun bos oldugu soylenmedi; bakip --tutucu-bos ile yeniden calistirin (kol hareket etmedi)"
    if t.yuk_kalintisi() is not None:
        t.yuk_sifirla()
    if t.baslangicta_mi() is not None:
        engel = sise_denetle()
        if engel:
            return engel + "; kol hareket etmedi"
    return t.baslangica_git(hiz, min(hiz, 25.0), kuru_atla=kuru_atla)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("komut", choices=["foto", "git", "tutucu", "konum", "baslangic"])
    ap.add_argument("arg", nargs="*")
    ap.add_argument("--hiz", type=float, default=20.0)
    ap.add_argument("--etiket", default="adim")
    ap.add_argument("--max-r", type=float, default=None,
                    help="erisim siniri (mm); varsayilan guvenlik.MAX_YARICAP (400), en fazla 420")
    ap.add_argument("--yaw", type=float, default=None,
                    help="tutucunun bilek acisi (derece); verilmezse beher_tasi.ORI (-90)")
    ap.add_argument("--tutucu-bos", action="store_true",
                    help="baslangic: tutucuya bakildi, bos; baslangic konumunun cevresi acik")
    gv.arguman_ekle(ap)
    a = ap.parse_args()
    if a.yaw is not None:
        bt.ORI = [180.0, 0.0, float(a.yaw)]
    if a.max_r is not None:
        bt.MAX_YARICAP = min(a.max_r, gv.MAX_YARICAP_UST)

    if a.komut == "foto":
        foto(a.etiket)
        return 0

    from xarm.wrapper import XArmAPI
    arm = XArmAPI(bt.ARM_IP, is_radian=False)
    t = bt.Tasiyici(arm, kayit=kayit.KosuKaydi("adim", ek={"komut": a.komut, "arg": a.arg}))
    try:
        if not t.init():
            return 3
        code, pos = arm.get_position()
        bt.log("Uc: x={:.1f} y={:.1f} z={:.1f}  rpy=({:.1f}, {:.1f}, {:.1f})".format(*pos[:6]))
        if a.komut == "konum":
            bt.log("Baslangic konumu: {}".format(t.baslangicta_mi() or "kol orada"))
            sorun = t.baslangic_kaydi_sorunu()
            if sorun:
                bt.log("UYARI: " + sorun)
            return 0
        if a.komut == "tutucu":
            ok = t.grip(a.arg[0])
        elif a.komut == "baslangic":
            sebep = baslangica(t, a.tutucu_bos, min(a.hiz, MAX_HIZ), kuru_atla=a.kuru_atla)
            if sebep:
                bt.log("BASLANGIC KONUMUNA GIDILMEDI: " + sebep)
                return 4
            bt.log("Kol baslangic konumunda.")
            ok = True
        else:
            x, y, z = [float(v) for v in a.arg[:3]]
            hiz = min(a.hiz, MAX_HIZ)
            st = [("git", "hedef", (x, y), z, hiz, None)]
            if not t.guvenli_kontrol(st, kuru_atla=a.kuru_atla, max_yaricap=bt.MAX_YARICAP):
                bt.log("Kontrol gecmedi, kol hareket etmedi.")
                return 4
            ok = t.move("hedef", (x, y), z, hiz)
            code, pos = arm.get_position()
            bt.log("Yeni uc: x={:.1f} y={:.1f} z={:.1f}".format(*pos[:3]))
        if not ok:
            bt.log("Adim basarisiz: state={} error={}".format(arm.state, arm.error_code))
            return 6
    finally:
        t.close()
        arm.disconnect()
    foto(a.etiket)
    return 0


if __name__ == "__main__":
    sys.exit(main())
