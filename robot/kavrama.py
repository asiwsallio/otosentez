"""Kavrama planı: tutucunun yönü, duraklar ve yan kamerayla kapalı döngü düzeltme.

Fikir: tutucunun kapanma yönü yan kameranın bakışına dik çevrilir. README §4'e göre
kapanma yönünde pay yalnızca ±2,5 mm, parmak genişliği yönünde ±11 mm. Böylece dar
eksen yan kamerada doğrudan görünür; bakış yönündeki geniş eksene kalibrasyonun
≈ 2 mm doğruluğu yeter.

Yaw işareti (DONANIMDA DOĞRULANACAK): README'ye göre yaw = 0'da parmaklar robot Y
yönünde kapanıyor. xArm'ın R = Rz(yaw)·Ry(pitch)·Rx(roll) tanımı ve roll = 180 ile
kapanma çizgisi (−sin yaw, cos yaw) olur. yaw = 0 ve ±90 bu işaretten bağımsızdır;
ilk donanım denemesinde yaw = 45 komutuyla parmakların x = −y çizgisinde kapandığı
gözle doğrulanmalı. Ters çıkarsa YAW_ISARETI = −1 yapılır.

Durum: sentetik verilerle test edildi; robotta DENENMEDİ.
"""
import math

import numpy as np

import guvenlik as gv

YAW_ISARETI_JSON = __import__("pathlib").Path(__file__).resolve().parents[1] / "kalibrasyon" / "yaw_isareti.json"


def yaw_dogrulamasi():
    """robot/yaw_denetle.py'nin yazdığı kayıt ya da None (henüz robotta doğrulanmadı)."""
    import json
    try:
        k = json.loads(YAW_ISARETI_JSON.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return k if k.get("dogrulandi") and k.get("isaret") in (1, -1) else None


_d = yaw_dogrulamasi()
YAW_ISARETI = _d["isaret"] if _d else +1   # doğrulanmadıysa +1 varsayılır; deneme döngüsü kavramaz
KAVRAMA_DERINLIGI = 9.5          # parmak ucu kapak üstünün bu kadar altında (README §4)
YAKLASMA_PAYI = 30.0             # kapalı döngü ölçümü kapak üstünün 30 mm üstünde
KALDIRMA = 20.0                  # doğrulama için kaldırma
MAX_DUZELTME_ADIMI = 5.0         # tek döngü adımında en fazla (mm)
YETERLI_HATA = 0.5               # bunun altındaki hata düzeltilmez (mm)
MAX_TOPLAM_DUZELTME = 15.0       # bundan büyük toplam düzeltme ölçümün yanlış olduğunu gösterir


def kapanma_yonu(yaw_deg):
    """Verilen yaw'da parmakların kapandığı yatay çizginin birim vektörü (x, y)."""
    p = math.radians(yaw_deg) * YAW_ISARETI
    return np.array([-math.sin(p), math.cos(p)])


def yaw_normalize(yaw_deg):
    """Kapanma bir çizgi olduğu için yaw 180°'de tekrar eder: (−90, 90] aralığına getirir."""
    y = (yaw_deg + 90.0) % 180.0 - 90.0
    return 90.0 if y == -90.0 else y


def yaw_sec(kapak_xy, yan_kamera_xy, referans=-90.0):
    """Kapanma yönünü yan kameranın kapağa bakışına dik yapan yaw (derece).

    Kapanma bir çizgi olduğu için y ve y ± 180 aynı kavramayı verir; bileğin az dönmesi
    için referansa (beher_tasi.ORI'deki yaw, −90) en yakın olan seçilir.
    """
    s = np.asarray(kapak_xy, float)[:2] - np.asarray(yan_kamera_xy, float)[:2]
    s /= np.linalg.norm(s)
    c = np.array([-s[1], s[0]])                       # bakışa dik yatay yön
    yaw = yaw_normalize(math.degrees(math.atan2(-c[0], c[1])) * YAW_ISARETI)
    adaylar = [a for a in (yaw - 180.0, yaw, yaw + 180.0) if -180.0 <= a <= 180.0]
    return min(adaylar, key=lambda a: abs(a - referans))


def kavrama_duraklari(kapak_ust_xyz, yaw_deg, tasima_z=None, kapak_yaricap=15.5):
    """Kabın alınması için duraklar. Her durak: anahtar, etiket, x, y, z, yaw, sonra.

    Güvenlik kuralları (guvenlik.py) burada da uygulanır; bir durak sınır dışındaysa
    GuvenlikHatasi fırlatılır ve robota hiçbir şey gönderilmez.
    """
    x, y, zt = (float(v) for v in kapak_ust_xyz)
    kavra = zt - KAVRAMA_DERINLIGI
    yaklas = zt + YAKLASMA_PAYI
    kalk = kavra + KALDIRMA
    tz = max(tasima_z if tasima_z is not None else 0.0, yaklas + 20.0)
    duraklar = [
        {"anahtar": "ust", "etiket": "kabin ustu", "x": x, "y": y, "z": tz, "yaw": yaw_deg, "sonra": "ac"},
        {"anahtar": "yaklas", "etiket": "yaklasma (olcum noktasi)", "x": x, "y": y, "z": yaklas, "yaw": yaw_deg, "sonra": "olc"},
        {"anahtar": "kavra", "etiket": "kavrama", "x": x, "y": y, "z": kavra, "yaw": yaw_deg, "sonra": "kapat"},
        {"anahtar": "kaldir", "etiket": "dogrulama kaldirmasi", "x": x, "y": y, "z": kalk, "yaw": yaw_deg, "sonra": "dogrula"},
        {"anahtar": "tasi", "etiket": "tasima yuksekligi", "x": x, "y": y, "z": tz, "yaw": yaw_deg, "sonra": None},
    ]
    sorunlar = []
    for d in duraklar:
        for s in gv.hedef_sorunlari(d["x"], d["y"], d["z"]):
            sorunlar.append("{}: {}".format(d["anahtar"], s))
    if sorunlar:
        raise gv.GuvenlikHatasi("; ".join(sorunlar))
    return duraklar


def _jakobiyen(kamera, P, yonler, h=0.5):
    """Noktanın verilen yönlerde 1 mm hareketinin pikselde etkisi (2 x n)."""
    P = np.asarray(P, float)
    J = []
    for e in yonler:
        e = np.asarray(e, float)
        a = kamera.izdusum(P + h * e)
        b = kamera.izdusum(P - h * e)
        J.append((a - b) / (2 * h))
    return np.column_stack(J)


def yaklasma_duzeltmesi(yan_kamera, kapak_ust_xyz, yaw_deg, du_px, dv_px, dusey=True):
    """Yan kameradaki farktan robot düzeltmesi (dx, dy, dz) mm.

    du_px: parmak iç kenarlarının ortası − kapağın ortası (sütun, piksel)
    dv_px: parmak ucunun satırı − olması gereken satır (piksel; + aşağı)

    Hareket yalnızca kapanma yönünde ve düşeyde aranır; bakış yönündeki hata bu
    kameradan ölçülemez (kalibrasyona bırakılır). Adım MAX_DUZELTME_ADIMI ile sınırlı.
    Dönen sözlükte 'yeterli' True ise düzeltme gerekmez.
    dusey=False: yalnız kapanma yönü düzeltilir (sütun farkından); düşey ölçüm güvenilmezse.
    """
    c = np.r_[kapanma_yonu(yaw_deg), 0.0]
    z = np.array([0.0, 0.0, 1.0])
    J = _jakobiyen(yan_kamera, kapak_ust_xyz, [c, z])          # 2x2
    if dusey:
        a, b = np.linalg.solve(J, -np.array([du_px, dv_px], float))
    else:
        a, b = -float(du_px) / J[0, 0], 0.0
    yeterli = abs(a) < YETERLI_HATA and abs(b) < YETERLI_HATA
    olcek = 1.0
    buyuk = max(abs(a), abs(b))
    if buyuk > MAX_DUZELTME_ADIMI:
        olcek = MAX_DUZELTME_ADIMI / buyuk
    d = olcek * (a * c + b * z)
    return {"duzeltme": d, "kapanma_mm": float(a), "dusey_mm": float(b),
            "kirpildi": olcek < 1.0, "yeterli": bool(yeterli)}


class KapaliDongu:
    """Ölç → düzelt döngüsünün sayacı ve frenleri (robotsuz, yalnız hesap)."""

    def __init__(self, yan_kamera, kapak_ust_xyz, yaw_deg, max_tur=4, dusey=True):
        self.kamera, self.kapak, self.yaw, self.max_tur = yan_kamera, np.asarray(kapak_ust_xyz, float), yaw_deg, max_tur
        self.dusey = dusey
        self.toplam = np.zeros(3)
        self.tur = 0

    def adim(self, du_px, dv_px):
        """Bir ölçümü işler. Dönüş: ('tamam'|'duzelt'|'dur', düzeltme, açıklama)."""
        self.tur += 1
        r = yaklasma_duzeltmesi(self.kamera, self.kapak, self.yaw, du_px, dv_px, self.dusey)
        if r["yeterli"]:
            return "tamam", np.zeros(3), "hata {:.2f} / {:.2f} mm, yeterli".format(r["kapanma_mm"], r["dusey_mm"])
        if self.tur > self.max_tur:
            return "dur", np.zeros(3), "{} turda yakınsamadı".format(self.max_tur)
        if np.linalg.norm(self.toplam + r["duzeltme"]) > MAX_TOPLAM_DUZELTME:
            return "dur", np.zeros(3), "toplam düzeltme {:.0f} mm'yi aşacaktı; ölçüm şüpheli".format(MAX_TOPLAM_DUZELTME)
        self.toplam += r["duzeltme"]
        return "duzelt", r["duzeltme"], "kapanma {:.2f} mm, düşey {:.2f} mm".format(r["kapanma_mm"], r["dusey_mm"])
