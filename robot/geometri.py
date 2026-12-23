"""Kamera geometrisi: iğne deliği modeli, ışın, üçgenleme, bilinen yükseklikte konum.

Bütün konumlar robot çerçevesinde, milimetre. Yalnızca numpy kullanır; görüntü
işleme (etiket bulma vb.) başka dosyalarda, cv2 ile yapılır.

Kamera çerçevesi OpenCV ile aynıdır: x sağa, y aşağı, z ileri (bakış yönü).
T_robot_kamera, kamera çerçevesindeki bir noktayı robot çerçevesine taşır:
    p_robot = R @ p_kamera + t        (t = kamera merkezinin robottaki yeri)

Durum: sentetik verilerle ve 15 Aralık kayıtlarıyla test edildi; kameralarla
DENENMEDİ.
"""
import json
import math
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parents[1]
KALIBRASYON_JSON = KOK / "kalibrasyon" / "kalibrasyon.json"


def donusum(R, t):
    T = np.eye(4)
    T[:3, :3] = np.asarray(R, float)
    T[:3, 3] = np.asarray(t, float)
    return T


def ters_donusum(T):
    R, t = T[:3, :3], T[:3, 3]
    return donusum(R.T, -R.T @ t)


def bakis_dondurmesi(merkez, hedef, asagi_egim_deg=None):
    """Merkezden hedefe bakan, yana yatmayan (roll = 0) bir kameranın R'si (robot <- kamera).

    asagi_egim_deg verilirse bakış yatayda hedefe döner, düşeyde bu açıyla aşağı eğilir.
    """
    merkez, hedef = np.asarray(merkez, float), np.asarray(hedef, float)
    d = hedef - merkez
    if asagi_egim_deg is not None:
        yatay = d[:2] / np.linalg.norm(d[:2])
        e = math.radians(asagi_egim_deg)
        d = np.array([yatay[0] * math.cos(e), yatay[1] * math.cos(e), -math.sin(e)])
    z = d / np.linalg.norm(d)
    x = np.cross(z, [0.0, 0.0, 1.0])            # görüntüde sağ, yatay
    if np.linalg.norm(x) < 1e-9:                 # tam aşağı bakıyorsa
        x = np.array([1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)                           # görüntüde aşağı
    return np.column_stack([x, y, z])


class Kamera:
    """İğne deliği kamera + Brown–Conrady bozulması (k1, k2, p1, p2, k3)."""

    def __init__(self, fx, fy, cx, cy, T_robot_kamera, bozulma=None, genislik=1920, yukseklik=1080, ad=""):
        self.fx, self.fy, self.cx, self.cy = float(fx), float(fy), float(cx), float(cy)
        self.T = np.asarray(T_robot_kamera, float)
        self.T_ters = ters_donusum(self.T)
        b = [] if bozulma is None else list(bozulma)
        self.bozulma = np.array((b + [0.0] * 5)[:5], float)
        self.genislik, self.yukseklik, self.ad = int(genislik), int(yukseklik), ad

    # --- kurucular -------------------------------------------------------
    @classmethod
    def bakan(cls, merkez, hedef, f=1450.0, genislik=1920, yukseklik=1080, asagi_egim_deg=None,
              yuvarlanma_deg=0.0, ad=""):
        """Merkezden hedefe bakan ideal kamera (bozulmasız, ana nokta ortada).

        f varsayılanı A4tech yan kameranın 23 Aralık tahmini (≈ 1450 px, 1400–1500 arası).
        Gerçek yan kamera için yan_kamera.yan_kamera() kullanın; bu kurucu analiz ve testler içindir.
        yuvarlanma_deg: bakış ekseni etrafında, kameranın x ekseni yataydan aşağı dönerse pozitif.
        """
        R = bakis_dondurmesi(merkez, hedef, asagi_egim_deg)
        if yuvarlanma_deg:
            c, s_ = math.cos(math.radians(yuvarlanma_deg)), math.sin(math.radians(yuvarlanma_deg))
            R = R @ np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
        return cls(f, f, genislik / 2, yukseklik / 2, donusum(R, merkez),
                   genislik=genislik, yukseklik=yukseklik, ad=ad)

    @classmethod
    def ust_kamera_json(cls, yol=KALIBRASYON_JSON):
        """Mevcut kalibrasyon.json'daki RealSense'i kurar (T: kamera metre -> robot mm)."""
        k = json.loads(Path(yol).read_text(encoding="utf-8"))
        T_m = np.asarray(k["T_kamera_m_to_robot_mm"], float)
        R_olcekli, t = T_m[:3, :3], T_m[:3, 3]
        R = R_olcekli / 1000.0                    # metre -> mm ölçeğini dönmeden ayır
        U, _, Vt = np.linalg.svd(R)               # sayısal olarak dik matrise yuvarla
        R = U @ Vt
        i = k["intrinsics"]
        return cls(i["fx"], i["fy"], i["ppx"], i["ppy"], donusum(R, t), i.get("coeffs"),
                   i.get("width", 1920), i.get("height", 1080), ad="ust")

    @property
    def merkez(self):
        return self.T[:3, 3].copy()

    @property
    def bakis(self):
        return self.T[:3, 2].copy()

    # --- bozulma ---------------------------------------------------------
    def _boz(self, x, y):
        k1, k2, p1, p2, k3 = self.bozulma
        r2 = x * x + y * y
        rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
        xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        return xd, yd

    def _boz_geri(self, xd, yd, tur=20):
        if not np.any(self.bozulma):
            return xd, yd
        x, y = xd, yd
        for _ in range(tur):
            bx, by = self._boz(x, y)
            x, y = x - (bx - xd), y - (by - yd)
        return x, y

    # --- izdüşüm ve ışın -------------------------------------------------
    def kamerada(self, P_robot):
        P = np.atleast_2d(np.asarray(P_robot, float))
        return (self.T_ters[:3, :3] @ P.T).T + self.T_ters[:3, 3]

    def izdusum(self, P_robot):
        """Robot noktası/noktaları -> (u, v) piksel. Kameranın arkasındakiler nan."""
        Pc = self.kamerada(P_robot)
        z = Pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            x, y = Pc[:, 0] / z, Pc[:, 1] / z
        xd, yd = self._boz(x, y)
        uv = np.column_stack([self.fx * xd + self.cx, self.fy * yd + self.cy])
        uv[z <= 0] = np.nan
        return uv[0] if np.ndim(P_robot) == 1 else uv

    def karede_mi(self, uv, pay=0):
        u, v = uv
        return (pay <= u < self.genislik - pay) and (pay <= v < self.yukseklik - pay)

    def isin(self, u, v):
        """Piksel -> (başlangıç, birim yön), robot çerçevesinde."""
        xd, yd = (u - self.cx) / self.fx, (v - self.cy) / self.fy
        x, y = self._boz_geri(xd, yd)
        d = self.T[:3, :3] @ np.array([x, y, 1.0])
        return self.merkez, d / np.linalg.norm(d)

    def mm_piksel(self, P_robot):
        """Noktanın uzaklığında 1 pikselin karşılığı (mm), yaklaşık."""
        return float(self.kamerada(P_robot)[0, 2]) / self.fx


# --- kesişimler ----------------------------------------------------------
def duzlemle_kesisim(baslangic, yon, z):
    """Işının z = sabit düzlemini kestiği nokta."""
    if abs(yon[2]) < 1e-12:
        raise ValueError("ışın yatay; z düzlemini kesmiyor")
    s = (z - baslangic[2]) / yon[2]
    if s <= 0:
        raise ValueError("düzlem kameranın arkasında")
    return baslangic + s * yon


def bilinen_yukseklikte(kamera, u, v, z):
    """Bilinen yükseklikteki bir noktanın (ör. kapak üstü) robottaki yeri.

    Derinlik okumak yerine pikselin ışını z düzlemiyle kesiştirilir. Derinlik kapakta
    13–16 mm alçak okunduğu için XY'de oluşan paralaks hatası böylece ortadan kalkar.
    """
    o, d = kamera.isin(u, v)
    return duzlemle_kesisim(o, d, z)


def iki_isin(o1, d1, o2, d2):
    """İki ışına en yakın nokta (orta nokta) ve ışınlar arası en kısa uzaklık (mm)."""
    A = np.column_stack([d1, -d2])
    s, *_ = np.linalg.lstsq(A, o2 - o1, rcond=None)
    p1, p2 = o1 + s[0] * d1, o2 + s[1] * d2
    return (p1 + p2) / 2, float(np.linalg.norm(p1 - p2))


def ucgenle(kam1, uv1, kam2, uv2):
    """İki kameradaki aynı noktanın 3B yeri ve ışın arası uzaklık (tutarlılık ölçüsü)."""
    o1, d1 = kam1.isin(*uv1)
    o2, d2 = kam2.isin(*uv2)
    return iki_isin(o1, d1, o2, d2)


def kapak_ust_noktasi(merkez_xyz, yan_kamera, kapak_yaricap):
    """Yan kameradaki kapak siluetinin en üst noktasının 3B yeri.

    Kamera kapakların üstünden hafif aşağı baktığı için siluetin tepesi kapak üst
    yüzeyinin kameraya uzak kenarıdır: merkezden, bakışın yatay yönünde yarıçap kadar ötede.
    """
    c = np.asarray(merkez_xyz, float)
    yatay = c[:2] - yan_kamera.merkez[:2]
    yatay /= np.linalg.norm(yatay)
    egim = c[2] < yan_kamera.merkez[2]           # kamera üstte mi?
    kaydir = kapak_yaricap if egim else -kapak_yaricap
    return np.array([c[0] + kaydir * yatay[0], c[1] + kaydir * yatay[1], c[2]])


def kapak_yuksekligi(ust_kamera, ust_uv, yan_kamera, yan_v, kapak_yaricap=15.5,
                     z_aralik=(0.0, 350.0), tol=0.01, tur=60):
    """Kapak üstünün robot z'si ve XY merkezi.

    ust_uv  : üst kamerada kapak üstü merkezi (etiketin merkezi), piksel
    yan_v   : yan kamerada kapak siluetinin en üst satırı, piksel

    Her z adayı için XY üst kameranın ışınından, yan kameradaki beklenen satır da
    bu XY'den hesaplanır; gözlenen satırla eşleşen z ikiye bölmeyle bulunur.
    Dönen sözlükte 'yan_u_beklenen' de var: yan kameradaki sütunla karşılaştırmak
    kalibrasyonun tutarlılığını gösterir.
    """
    o, d = ust_kamera.isin(*ust_uv)

    def satir(z):
        c = duzlemle_kesisim(o, d, z)
        p = kapak_ust_noktasi(c, yan_kamera, kapak_yaricap)
        return float(yan_kamera.izdusum(p)[1]), c, p

    lo, hi = z_aralik
    v_lo, v_hi = satir(lo)[0], satir(hi)[0]
    if not (min(v_lo, v_hi) <= yan_v <= max(v_lo, v_hi)):
        raise ValueError("yan kameradaki satır {:.1f}, {:.0f}–{:.0f} mm aralığına düşmüyor".format(yan_v, lo, hi))
    artan = v_lo < v_hi
    for _ in range(tur):
        orta = (lo + hi) / 2
        v = satir(orta)[0]
        if (v < yan_v) == artan:
            lo = orta
        else:
            hi = orta
        if hi - lo < tol:
            break
    z = (lo + hi) / 2
    _, c, p = satir(z)
    return {"xyz": c, "z": z, "siluet_noktasi": p,
            "yan_u_beklenen": float(yan_kamera.izdusum(p)[0]),
            "yan_mm_piksel": yan_kamera.mm_piksel(p)}
