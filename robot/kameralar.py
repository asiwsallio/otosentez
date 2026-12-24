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
YAN_KAMERA_ADAYLARI = (1, 0, 2, 3)   # DirectShow sıraları; RealSense çıkınca A4tech 0 olur, sıraya güvenilmez
YAN_ESLESME_PX = 120.0               # yan kamera tahminine göre damaların beklenen yerinden en fazla (medyan)
YAN_EN_AZ_KOSE = 8                   # doğrulamak için en az bir damada bu kadar köşe
_yan_secilen = {"sira": None, "boyut": None}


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


def _yan_ac(sira, isinma):
    import cv2
    cap = cv2.VideoCapture(sira, cv2.CAP_DSHOW)
    if not cap.isOpened():
        return None
    try:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        ok, f = False, None
        for _ in range(isinma + 1):
            ok, f = cap.read()
        return f if ok and f is not None and f.size else None
    finally:
        cap.release()


def yan_dogrula(img, yan=None, cfg=None):
    """Bu kare yan kameranın mı? Damalar, yan kameranın bilinen yerinden beklenen piksellerde görülmeli.

    RealSense (tepeden bakan) ya da başka bir kamera bu denetimi geçmez. Döner (tamam, açıklama).
    """
    import masa_damalari as md
    cfg = cfg or md.oku()
    if yan is None:
        yan = yukle()[1]
    if img is None or not getattr(img, "size", 0):
        return False, "görüntü yok"
    if (img.shape[1], img.shape[0]) != (yan.genislik, yan.yukseklik):
        return False, "çözünürlük {}x{}, yan kamera {}x{} bekleniyor".format(img.shape[1], img.shape[0],
                                                                            yan.genislik, yan.yukseklik)
    r = md.damalari_bul(img, cfg)
    sapma, gorulen = {}, 0
    for ad, v in r["koseler"].items():
        if len(v) < YAN_EN_AZ_KOSE:
            continue
        v = np.asarray(v, float)
        P = md.kose_robot(cfg, ad, v[:, 0].astype(int))
        sapma[ad] = float(np.median(np.linalg.norm(yan.izdusum(P) - v[:, 1:], axis=1)))
        gorulen += len(v)
    if not sapma:
        return False, "damalar görülmedi (bu kamera yan kamera değil ya da damalar örtülü)"
    kotu = {ad: d for ad, d in sapma.items() if d > YAN_ESLESME_PX}
    if kotu:
        return False, "damalar yan kameradan beklenen yerde değil ({}): bu kamera yan kamera değil ya da yan "\
                      "kamera yerinden oynamış".format(", ".join("{} {:.0f} px".format(a, d) for a, d in kotu.items()))
    return True, "damalar beklenen yerde ({})".format(", ".join("{} {:.0f} px".format(a, d) for a, d in sapma.items()))


def yan_kare(isinma=12, adaylar=None, ac=None, log=print):
    """Yan kamera (A4tech) karesi ya da None.

    DirectShow sırası kameralar takılıp çıkarıldıkça değişir (RealSense yokken A4tech 0 olur). Bu yüzden
    sıra, ilk çağrıda karede damaların yan kameradan beklenen yerde görülmesiyle seçilir (yan_dogrula);
    RealSense'in tepeden karesi ya da başka bir kamera reddedilir. Seçilen sıra bu çalıştırma boyunca
    tutulur; sonraki karelerde (kol damaların önünde olabilir) yalnız boyut denetlenir.
    """
    ac = ac or _yan_ac
    if _yan_secilen["sira"] is not None:
        f = ac(_yan_secilen["sira"], isinma)
        if f is not None and f.shape == _yan_secilen["boyut"]:
            return f
        log("Yan kamera (sıra {}) görüntü vermedi; yeniden aranıyor.".format(_yan_secilen["sira"]))
        _yan_secilen["sira"] = None
    sebepler = []
    for sira in (adaylar or YAN_KAMERA_ADAYLARI):
        f = ac(sira, isinma)
        if f is None:
            sebepler.append("sıra {}: açılmadı".format(sira))
            continue
        ok, msg = yan_dogrula(f)
        if ok:
            _yan_secilen.update(sira=sira, boyut=f.shape)
            if sira != YAN_KAMERA_ADAYLARI[0]:
                log("Yan kamera DirectShow sırası {}: {}".format(sira, msg))
            return f
        sebepler.append("sıra {}: {}".format(sira, msg))
    log("YAN KAMERA BULUNAMADI, yan görüntü kullanılmayacak. " + "; ".join(sebepler))
    return None


def ust_referansi(yol=None):
    """15 Aralık ölçümü: üst kamerada bir pikselin masadaki robot noktası (kalibrasyon.json "referans")."""
    yol = yol or (KOK / "kalibrasyon" / "kalibrasyon.json")
    try:
        r = json.loads(Path(yol).read_text(encoding="utf-8"))["referans"]
        return {"piksel": [float(v) for v in r["piksel"]], "robot_mm": [float(v) for v in r["robot_mm"]]}
    except (OSError, KeyError, ValueError, TypeError):
        return None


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
        if img is None or getattr(img, "size", 0) == 0:
            continue
        p = os.path.join(klasor, "{}_{}_{}.png".format(time.strftime("%H%M%S"), on_ek, ad))
        cv2.imwrite(p, img)
        yollar[ad] = p
    return yollar
