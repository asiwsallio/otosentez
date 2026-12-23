"""İki kamerayı (üst RealSense, yan A4tech) robot çerçevesinde yükler ve görüntü çeker.

Kaynak sırası:
  1. kalibrasyon/iki_kamera.json  (masa damalarıyla kalibrasyon: kalibrasyon/masa_kalibre.py coz)
  2. üst: kalibrasyon/kalibrasyon.json (15 Aralık), yan: kalibrasyon/yan_kamera_tahmini.json (23 Aralık)

Görüntü çekmek pyrealsense2 ve cv2 ister (laboratuvar bilgisayarında). Yükleme yalnızca numpy.
"""
import json
import os
import time
from pathlib import Path

import numpy as np

import geometri as geo
import yan_kamera as yk

KOK = Path(__file__).resolve().parents[1]
IKI_KAMERA_JSON = KOK / "kalibrasyon" / "iki_kamera.json"
YAN_KAMERA_SIRASI = 1          # DirectShow: 0 = RealSense RGB, 1 = A4tech yan kamera


def yukle(yol=IKI_KAMERA_JSON):
    """(ust, yan, kaynak_aciklamasi)."""
    yol = Path(yol)
    if yol.exists():
        k = json.loads(yol.read_text(encoding="utf-8"))
        c = k.get("kameralar", {})
        if "ust" in c and "yan" in c:
            return (yk._kamera_kaydi(c["ust"], "ust"), yk._kamera_kaydi(c["yan"], "yan"),
                    "iki_kamera.json ({})".format(k.get("kaynak", "kalibrasyon")))
    ust = geo.Kamera.ust_kamera_json()
    yan, kaynak = yk.yan_kamera()
    return ust, yan, "üst: kalibrasyon.json (15 Aralık), yan: " + kaynak


def kamera_kaydi(kamera):
    """Kamera -> iki_kamera.json'daki kayıt biçimi."""
    return {"K": [[kamera.fx, 0.0, kamera.cx], [0.0, kamera.fy, kamera.cy], [0.0, 0.0, 1.0]],
            "T_robot_kamera": np.asarray(kamera.T).tolist(), "bozulma": np.asarray(kamera.bozulma).tolist(),
            "genislik": kamera.genislik, "yukseklik": kamera.yukseklik}


# --- görüntü çekme (laboratuvar) -------------------------------------------
def ust_kare(isinma=20):
    import pyrealsense2 as rs
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_stream(rs.stream.color, 1920, 1080, rs.format.bgr8, 30)
    pipe.start(cfg)
    try:
        for _ in range(isinma):
            fs = pipe.wait_for_frames()
        return np.asanyarray(fs.get_color_frame().get_data()).copy()
    finally:
        pipe.stop()


def yan_kare(isinma=12):
    import cv2
    cap = cv2.VideoCapture(YAN_KAMERA_SIRASI, cv2.CAP_DSHOW)
    if not cap.isOpened():
        return None
    try:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        f = None
        for _ in range(isinma + 1):
            ok, f = cap.read()
        return f if ok else None
    finally:
        cap.release()


def kareler(goruntu_yollari=None):
    """{'ust': BGR, 'yan': BGR}. goruntu_yollari=(ust.png, yan.png) verilirse dosyadan okur (kamerasız deneme)."""
    import cv2
    if goruntu_yollari:
        return {"ust": cv2.imread(str(goruntu_yollari[0])), "yan": cv2.imread(str(goruntu_yollari[1]))}
    out = {}
    try:
        out["ust"] = ust_kare()
    except Exception as e:                       # RealSense yoksa ya da başka program tutuyorsa
        print("RealSense görüntü alınamadı:", e)
        out["ust"] = None
    out["yan"] = yan_kare()
    return out


def kaydet(kareler_, klasor, on_ek):
    """Kareleri klasöre yazar (git'e girmez). {kamera: yol}."""
    import cv2
    os.makedirs(klasor, exist_ok=True)
    yollar = {}
    for ad, img in kareler_.items():
        if img is None:
            continue
        p = os.path.join(klasor, "{}_{}_{}.png".format(time.strftime("%H%M%S"), on_ek, ad))
        cv2.imwrite(p, img)
        yollar[ad] = p
    return yollar
