#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tek adim: robotu bir noktaya gotur ya da tutucuyu ac/kapat, sonra iki kameradan foto cek.

Her adim icin ayri baglanti; her harekette IK + FK on kontrolu ve check-only kuru calistirma
(beher_tasi.Tasiyici). Gozle dogrulayarak ilerlemek icin.

  python adim.py foto
  python adim.py git X Y Z [--hiz 20] [--yaw 0]   tutucu asagi bakar (beher_tasi.ORI)
  python adim.py tutucu ac|kapat
  python adim.py konum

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
import beher_tasi as bt   # noqa: E402
import guvenlik as gv     # noqa: E402
import kayit              # noqa: E402

YAN_KAMERA = 1            # DirectShow sirasi: 0 = RealSense RGB, 1 = A4tech yan kamera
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
    cap = cv2.VideoCapture(YAN_KAMERA, cv2.CAP_DSHOW)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        for _ in range(12):
            ok, f = cap.read()
        ok, f = cap.read()
        cap.release()
        if ok:
            p = os.path.join(KAYIT, "{}_{}_yan.png".format(zaman, etiket))
            cv2.imwrite(p, f)
            out["yan"] = p
    for k_, v in out.items():
        bt.log("foto {}: {}".format(k_, v))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("komut", choices=["foto", "git", "tutucu", "konum"])
    ap.add_argument("arg", nargs="*")
    ap.add_argument("--hiz", type=float, default=20.0)
    ap.add_argument("--etiket", default="adim")
    ap.add_argument("--max-r", type=float, default=None,
                    help="erisim siniri (mm); varsayilan guvenlik.MAX_YARICAP (400), en fazla 420")
    ap.add_argument("--yaw", type=float, default=None,
                    help="tutucunun bilek acisi (derece); verilmezse beher_tasi.ORI (-90)")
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
            return 0
        if a.komut == "tutucu":
            ok = t.grip(a.arg[0])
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
