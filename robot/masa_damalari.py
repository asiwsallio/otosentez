"""Masaya yapıştırılmış iki A3 ChArUco daması ile iki kameranın kalibrasyonu.

Fikir:
  - Damaların robottaki yeri, tutucudaki sivri bir kalemle her damanın 4 iç köşesine
    (kolun eriştiği, birbirinden en uzak olanlar; masa_damalari.json) dokunularak bulunur (kalem ucunun eksenden kaçıklığı, her köşeye yaw ve yaw+180 ile
    dokunup ortalamayla siler).
  - Her kamera tek karede iki damanın bütün köşelerini görür.
  - İki kameranın pozu, yan kameranın odağı ve bozulması (k1), damaların yeri ve kare
    ölçüsü birlikte en küçük kareler ile çözülür. Üst kameranın (RealSense) odağı
    fabrikadan gelir; bozulması (k1) da çözülür, ana noktası fabrika değerinin birkaç
    pikseli içinde serbesttir. Bozulma 0 sayılınca damalar masada yine tutuyor ama kapak
    hizasında konum ~3 mm +x yönünde eksik çıkıyordu (24 Aralık denemeleri). Yan kameranın
    ana noktası görüntü ortasında sabittir (serbest bırakınca eğim ve odak birbirine karışıyor).
  - Dokunuş yoksa (yalnızca ilk tarama) üst kameranın pozu eski kalibrasyona bağlanır;
    bu sadece dokunuşlar için ilk tahmindir, kalibrasyon sayılmaz.
  - Kamera sonradan kayarsa, damaların yeri bilindiği için dokunmadan yeniden çözülür (yenile).

Ölçüler ve yerler kalibrasyon/masa_damalari.json'da durur; kodda sabit değildir.
Tahta köşe numarası (ChArUco iç köşe kimliği): sütun = id % 6, satır = id // 6.

Hesap kısmı numpy + scipy; görüntüden köşe bulma cv2 (>= 4.7, aruco ana pakette) ister.
Durum: sentetik görüntülerle ve 23 Aralık 16:44 gerçek köşe verisiyle test edildi;
kalem dokunuşu ve robotla DENENMEDİ.
"""
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np

import geometri as geo

KOK = Path(__file__).resolve().parents[1]
DAMA_JSON = KOK / "kalibrasyon" / "masa_damalari.json"
DOKUNUS_JSON = KOK / "kalibrasyon" / "masa_dokunuslar.json"

# Çözümün kabul sınırları (aşılırsa kalibrasyon yazılmaz)
SINIR = {
    "ust_rms_px": 1.0,
    "yan_rms_px": 1.5,
    "dokunus_rms_mm": 1.5,
    "dokunus_max_mm": 3.0,
    "kare_olcek_sapma": 0.02,        # kare ölçüsü cetvelden en fazla %2 sapabilir
    "en_az_kose_ust": 40,
    "en_az_kose_yan": 30,
}
SIGMA_PX = 0.5          # köşe bulma belirsizliği (piksel)
SIGMA_DOKUNUS = 0.7     # kalemle dokunma belirsizliği (mm)
AYKIRI_ESIK = 4.0       # sigma cinsinden; bunu aşan köşe (bant altı vb.) atılır


# --- yapılandırma ---------------------------------------------------------
def oku(yol=DAMA_JSON):
    return json.loads(Path(yol).read_text(encoding="utf-8"))


def yaz(cfg, yol=DAMA_JSON):
    Path(yol).write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def kose_sayisi(cfg):
    nx, ny = cfg["kare_sayisi"]
    return (nx - 1) * (ny - 1)


def kose_robot(cfg, ad, ids, merkez=None, aci_deg=None, sx=None, sy=None):
    """Tahta köşe kimliklerinin robot çerçevesindeki yerleri (N x 3)."""
    nx, ny = cfg["kare_sayisi"]
    t = cfg["tahtalar"][ad]
    merkez = t["merkez"] if merkez is None else merkez
    aci = math.radians(t["aci_deg"] if aci_deg is None else aci_deg)
    sx = cfg["kare_mm"]["x"] if sx is None else sx
    sy = cfg["kare_mm"]["y"] if sy is None else sy
    ids = np.asarray(ids, int)
    bx = ((ids % (nx - 1)) + 1) * sx - nx / 2 * sx
    by = ((ids // (nx - 1)) + 1) * sy - ny / 2 * sy
    lx, ly = -bx, by                                  # tahta x -> robot -X, tahta y -> robot +Y
    c, s = math.cos(aci), math.sin(aci)
    z = cfg["masa_z"] + cfg.get("kagit_kalinligi_mm", 0.0)
    return np.c_[merkez[0] + c * lx - s * ly, merkez[1] + s * lx + c * ly, np.full(len(ids), z)]


# --- görüntüden köşe bulma (cv2) -------------------------------------------
def _cv2_tahta(cfg, ad):
    import cv2
    nx, ny = cfg["kare_sayisi"]
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg["sozluk"]))
    ilk = cfg["tahtalar"][ad]["ilk_id"]
    n = (nx * ny) // 2
    return cv2.aruco.CharucoBoard((nx, ny), cfg["tasarim_kare_mm"], cfg["tasarim_isaret_mm"], d,
                                  np.arange(ilk, ilk + n)), d


def damalari_bul(goruntu, cfg):
    """Bir karede iki damanın köşeleri.

    Döner: {"koseler": {"SAG": [[id, u, v], ...], "SOL": [...]},
            "cift_isaretler": [{"id", "yerler"}], "yabanci_isaretler": [...], "sorunlar": [str]}
    Aynı işaret iki kez görünürse (masada yedek dama ya da eski küçük dama) o damanın
    köşeleri güvenilmez sayılır ve sebebi yerleriyle yazılır.
    """
    import cv2
    gri = goruntu if goruntu.ndim == 2 else cv2.cvtColor(goruntu, cv2.COLOR_BGR2GRAY)
    _, sozluk = _cv2_tahta(cfg, "SAG")
    kose, idler, _ = cv2.aruco.ArucoDetector(sozluk).detectMarkers(gri)
    nx, ny = cfg["kare_sayisi"]
    n = (nx * ny) // 2
    araliklar = {ad: range(t["ilk_id"], t["ilk_id"] + n) for ad, t in cfg["tahtalar"].items()}
    out = {"koseler": {}, "cift_isaretler": [], "yabanci_isaretler": [], "sorunlar": [], "isaret_sayisi": 0}
    yerler = {}
    if idler is not None:
        out["isaret_sayisi"] = int(len(idler))
        for c, i in zip(kose, idler.ravel()):
            yerler.setdefault(int(i), []).append([round(float(v), 1) for v in c.reshape(4, 2).mean(0)])
    for i, ys in sorted(yerler.items()):
        if len(ys) > 1:
            out["cift_isaretler"].append({"id": i, "yerler": ys})
        if not any(i in r for r in araliklar.values()):
            out["yabanci_isaretler"].append({"id": i, "yer": ys[0]})
    for ad, r in araliklar.items():
        ciftler = [c for c in out["cift_isaretler"] if c["id"] in r]
        if ciftler:
            out["sorunlar"].append(
                "{} damasının işaretleri iki kez görünüyor: {}. Masada aynı numaralı ikinci bir dama (yedek "
                "kopya ya da küçük A4 dama) var; kaldırın.".format(
                    ad, "; ".join("id {} @ {}".format(c["id"], " ve ".join(str(tuple(y)) for y in c["yerler"]))
                                  for c in ciftler[:3])))
            out["koseler"][ad] = []
            continue
        tahta, _ = _cv2_tahta(cfg, ad)
        ck, ci, _, _ = cv2.aruco.CharucoDetector(tahta).detectBoard(gri)
        if ci is None or len(ci) == 0:
            out["koseler"][ad] = []
            continue
        out["koseler"][ad] = [[int(i), float(p[0]), float(p[1])] for i, p in zip(ci.ravel(), ck.reshape(-1, 2))]
    return out


# --- izdüşüm ve çözüm -------------------------------------------------------
# dokunuşsuz ilk tahminde üst kameranın bağlandığı öncüller
REF_SIGMA_MM = 1.0          # referans masa noktası
REF_DIKEY_RAD = 0.01        # düşey eksen etrafında dönme
REF_EGIM_RAD = 0.02         # eğim
REF_YUKSEKLIK_MM = 20.0     # kamera yüksekliği
# İç parametre öncülleri. Üst kameranın fabrika değerlerinde bozulma 0 yazıyor, oysa mercek hafif eğri:
# 0 sayılınca damalar masada yine tutuyor (0,29 px) ama kapak hizası (masadan 19 cm) 2-3 mm yana kayıyor.
UST_K1_SIGMA = 0.1          # üst kameranın bozulması (k1) dama köşelerinden çözülür
UST_MERKEZ_SIGMA_PX = 5.0   # fabrikanın görüntü merkezi bu kadar güvenilir


def _rodrigues(r):
    th = np.linalg.norm(r)
    if th < 1e-12:
        return np.eye(3)
    k = r / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def _log(R):
    c = max(-1.0, min(1.0, (np.trace(R) - 1) / 2))
    th = math.acos(c)
    if th < 1e-9:
        return np.zeros(3)
    if th > math.pi - 1e-6:
        w, V = np.linalg.eigh((R + np.eye(3)) / 2)
        return V[:, np.argmax(w)] * th
    return th / (2 * math.sin(th)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def _izdusum(rv, C, fx, fy, cx, cy, boz, P):
    q = (P - C) @ _rodrigues(rv)                       # robot -> kamera (R: robot <- kamera)
    x, y = q[:, 0] / q[:, 2], q[:, 1] / q[:, 2]
    k1, k2, p1, p2, k3 = boz
    r2 = x * x + y * y
    rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
    xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.c_[fx * xd + cx, fy * yd + cy]


class Cozucu:
    """Ortak çözüm. tespitler: {"ust": {"SAG": [[id,u,v]..], "SOL": [...]}, "yan": {...}}.

    dokunuslar: [{"tahta": "SAG", "id": 0, "xy": [x, y]}, ...] (yaw ve yaw+180 ortalaması).
    sabit_tahtalar=True: damaların yeri ve kare ölçüsü cfg'den sabit (yenile); yalnız pozlar çözülür.
    """

    def __init__(self, cfg, tespitler, ust0, yan0, dokunuslar=None, sabit_tahtalar=False, ic_sabit=False,
                 referans=None):
        """referans: {"piksel": [u, v], "robot_mm": [x, y, z]}: üst kamerada bilinen bir masa noktası
        (15 Aralık ölçümü, kalibrasyon.json "referans"). Dokunuş yokken robot çerçevesi buna bağlanır."""
        self.cfg, self.tespit = cfg, tespitler
        self.ust0, self.yan0 = ust0, yan0
        self.referans = referans
        if referans is not None:
            P = np.asarray(referans["robot_mm"], float)
            derinlik = float((P - ust0.merkez) @ ust0.bakis)
            self._ref_sigma_px = REF_SIGMA_MM * ust0.fx / derinlik      # 1 mm masada kaç piksel
        self.dokunus = dokunuslar or []
        self.sabit_tahtalar, self.ic_sabit = sabit_tahtalar, ic_sabit
        self.adlar = list(cfg["tahtalar"])
        self.maske = {(k, ad): np.ones(len(v), bool) for k in tespitler for ad, v in tespitler[k].items()}

    # parametre vektörü: ust rv,C (6) | yan rv,C,f,k1 (8) | ust cx,cy,k1 (3) | [tahta: cx,cy,aci]*n | sx, sy
    def _x0(self):
        u, y = self.ust0, self.yan0
        x = [_log(u.T[:3, :3]), u.merkez, _log(y.T[:3, :3]), y.merkez, [y.fx, y.bozulma[0]],
             [u.cx, u.cy, u.bozulma[0]]]
        if not self.sabit_tahtalar:
            for ad in self.adlar:
                t = self.cfg["tahtalar"][ad]
                x.append([t["merkez"][0], t["merkez"][1], math.radians(t["aci_deg"])])
            x.append([self.cfg["kare_mm"]["x"], self.cfg["kare_mm"]["y"]])
        return np.concatenate([np.ravel(v) for v in x]).astype(float)

    def _ac(self, x):
        p = {"ust_rv": x[0:3], "ust_C": x[3:6], "yan_rv": x[6:9], "yan_C": x[9:12],
             "yan_f": x[12], "yan_k1": x[13], "ust_cx": x[14], "ust_cy": x[15], "ust_k1": x[16]}
        if self.ic_sabit:
            p["yan_f"], p["yan_k1"] = self.yan0.fx, self.yan0.bozulma[0]
            p["ust_cx"], p["ust_cy"], p["ust_k1"] = self.ust0.cx, self.ust0.cy, self.ust0.bozulma[0]
        if self.sabit_tahtalar:
            p["tahta"] = {ad: (self.cfg["tahtalar"][ad]["merkez"], self.cfg["tahtalar"][ad]["aci_deg"])
                          for ad in self.adlar}
            p["sx"], p["sy"] = self.cfg["kare_mm"]["x"], self.cfg["kare_mm"]["y"]
        else:
            i = 17
            p["tahta"] = {}
            for ad in self.adlar:
                p["tahta"][ad] = (x[i:i + 2], math.degrees(x[i + 2]))
                i += 3
            p["sx"], p["sy"] = x[i], x[i + 1]
        return p

    def _kose3b(self, p, ad, ids):
        m, a = p["tahta"][ad]
        return kose_robot(self.cfg, ad, ids, m, a, p["sx"], p["sy"])

    def _izd(self, p, kam, P):
        if kam == "ust":
            u = self.ust0
            return _izdusum(p["ust_rv"], p["ust_C"], u.fx, u.fy, p["ust_cx"], p["ust_cy"],
                            [p["ust_k1"], *u.bozulma[1:]], P)
        y = self.yan0
        return _izdusum(p["yan_rv"], p["yan_C"], p["yan_f"], p["yan_f"], y.cx, y.cy,
                        [p["yan_k1"], 0, 0, 0, 0], P)

    def artiklar(self, x, ayri=False):
        p = self._ac(x)
        r, ayr = [], {}
        for kam, tah in self.tespit.items():
            for ad, v in tah.items():
                v = np.asarray(v, float)
                if len(v) == 0:
                    continue
                m = self.maske[(kam, ad)]
                e = (self._izd(p, kam, self._kose3b(p, ad, v[:, 0].astype(int))) - v[:, 1:]) / SIGMA_PX
                ayr[(kam, ad)] = e
                r.append(e[m].ravel())
        dok = []
        for d in self.dokunus:
            P = self._kose3b(p, d["tahta"], [d["id"]])[0, :2]
            dok.append((P - np.asarray(d["xy"], float)) / SIGMA_DOKUNUS)
        if dok:
            r.append(np.ravel(dok))
        if not self.sabit_tahtalar:
            km = self.cfg["kare_mm"]
            s = km.get("belirsizlik_mm", 0.1)
            r.append([(p["sx"] - km["x"]) / s, (p["sy"] - km["y"]) / s])
        if not self.dokunus and not self.sabit_tahtalar:
            # Dokunuş yok (yalnız ilk tahmin): robot çerçevesi 15 Aralık'ta ölçülen masa noktasına bağlanır.
            # Kameranın merkezini ve yönünü sıkıca eski pozda tutmak, köşelerin düzelttiği 0,6-1,2°'lik eğimle
            # masa noktalarını ~10 mm kaydırıyordu.
            if self.referans is not None:
                P = np.asarray(self.referans["robot_mm"], float)[None, :]
                r.append((self._izd(p, "ust", P)[0] - np.asarray(self.referans["piksel"], float)) / self._ref_sigma_px)
                w = _log(_rodrigues(p["ust_rv"]) @ self.ust0.T[:3, :3].T)    # robot çerçevesinde dönme farkı
                r.append([w[0] / REF_EGIM_RAD, w[1] / REF_EGIM_RAD, w[2] / REF_DIKEY_RAD])
                r.append([(p["ust_C"][2] - self.ust0.merkez[2]) / REF_YUKSEKLIK_MM])
            else:
                r.append((p["ust_rv"] - _log(self.ust0.T[:3, :3])) / 0.002)
                r.append((p["ust_C"] - self.ust0.merkez) / 2.0)
        r.append([(p["yan_f"] - 1450.0) / 300.0, p["yan_k1"] / 0.3])
        u = self.ust0
        r.append([(p["ust_cx"] - u.cx) / UST_MERKEZ_SIGMA_PX, (p["ust_cy"] - u.cy) / UST_MERKEZ_SIGMA_PX,
                  (p["ust_k1"] - u.bozulma[0]) / UST_K1_SIGMA])
        if ayri:
            return ayr, dok
        return np.concatenate(r)

    def coz(self):
        from scipy.optimize import least_squares
        x = self._x0()
        for tur in range(3):
            s = least_squares(self.artiklar, x, loss="soft_l1", f_scale=3.0, x_scale="jac", max_nfev=400)
            x = s.x
            ayr, _ = self.artiklar(x, ayri=True)
            degisti = False
            for k, e in ayr.items():
                yeni = np.linalg.norm(e, axis=1) < AYKIRI_ESIK
                if (yeni != self.maske[k]).any():
                    self.maske[k] = yeni
                    degisti = True
            if not degisti:
                break
        s = least_squares(self.artiklar, x, x_scale="jac", max_nfev=200)    # aykırılar atıldıktan sonra düz kareler
        self.x, self.sonuc = s.x, s
        return self.rapor()

    def kameralar(self, x=None):
        p = self._ac(self.x if x is None else x)
        u, y = self.ust0, self.yan0
        ust = geo.Kamera(u.fx, u.fy, p["ust_cx"], p["ust_cy"], geo.donusum(_rodrigues(p["ust_rv"]), p["ust_C"]),
                         [p["ust_k1"], *u.bozulma[1:]],
                         u.genislik, u.yukseklik, ad="ust")
        yan = geo.Kamera(p["yan_f"], p["yan_f"], y.cx, y.cy, geo.donusum(_rodrigues(p["yan_rv"]), p["yan_C"]),
                         [p["yan_k1"], 0, 0, 0, 0], y.genislik, y.yukseklik, ad="yan")
        return ust, yan

    def rapor(self):
        p = self._ac(self.x)
        ayr, dok = self.artiklar(self.x, ayri=True)
        r = {"kameralar": {}, "tahtalar": {}, "dokunus": None, "sorunlar": []}
        for kam in ("ust", "yan"):
            es = [np.linalg.norm(e[self.maske[(k, ad)]], axis=1) * SIGMA_PX for (k, ad), e in ayr.items() if k == kam]
            atilan = sum(int((~self.maske[(k, ad)]).sum()) for (k, ad) in ayr if k == kam)
            e = np.concatenate(es) if es else np.zeros(0)
            r["kameralar"][kam] = {"kose": int(len(e)), "atilan": atilan,
                                   "rms_px": float(np.sqrt((e ** 2).mean())) if len(e) else None,
                                   "max_px": float(e.max()) if len(e) else None}
        ust, yan = self.kameralar()
        b = yan.bakis
        r["kameralar"]["yan"].update({"f_px": float(p["yan_f"]), "k1": float(p["yan_k1"]),
                                      "merkez_mm": yan.merkez.round(1).tolist(),
                                      "masadan_mm": float(yan.merkez[2] - self.cfg["masa_z"]),
                                      "asagi_egim_deg": math.degrees(math.asin(-b[2]))})
        r["kameralar"]["ust"].update({"k1": float(p["ust_k1"]), "merkez_mm": ust.merkez.round(1).tolist()})
        for ad, (m, a) in p["tahta"].items():
            r["tahtalar"][ad] = {"merkez": [float(m[0]), float(m[1])], "aci_deg": float(a)}
        r["kare_mm"] = {"x": float(p["sx"]), "y": float(p["sy"])}
        if dok:
            d = np.linalg.norm(np.asarray(dok), axis=1) * SIGMA_DOKUNUS
            r["dokunus"] = {"sayi": len(d), "rms_mm": float(np.sqrt((d ** 2).mean())), "max_mm": float(d.max())}
        # kabul sınırları
        ku, kyan = r["kameralar"]["ust"], r["kameralar"]["yan"]
        if ku["kose"] < SINIR["en_az_kose_ust"]:
            r["sorunlar"].append("üst kamerada {} köşe (en az {})".format(ku["kose"], SINIR["en_az_kose_ust"]))
        if kyan["kose"] < SINIR["en_az_kose_yan"]:
            r["sorunlar"].append("yan kamerada {} köşe (en az {})".format(kyan["kose"], SINIR["en_az_kose_yan"]))
        if ku["rms_px"] is not None and ku["rms_px"] > SINIR["ust_rms_px"]:
            r["sorunlar"].append("üst kamera hatası {:.2f} px > {}".format(ku["rms_px"], SINIR["ust_rms_px"]))
        if kyan["rms_px"] is not None and kyan["rms_px"] > SINIR["yan_rms_px"]:
            r["sorunlar"].append("yan kamera hatası {:.2f} px > {}".format(kyan["rms_px"], SINIR["yan_rms_px"]))
        if r["dokunus"]:
            if r["dokunus"]["rms_mm"] > SINIR["dokunus_rms_mm"] or r["dokunus"]["max_mm"] > SINIR["dokunus_max_mm"]:
                r["sorunlar"].append("dokunuşlar damalarla uyuşmuyor: rms {:.2f} mm, en büyük {:.2f} mm".format(
                    r["dokunus"]["rms_mm"], r["dokunus"]["max_mm"]))
        km = self.cfg["kare_mm"]
        for k in ("x", "y"):
            if abs(r["kare_mm"][k] / km[k] - 1) > SINIR["kare_olcek_sapma"]:
                r["sorunlar"].append("kare ölçüsü {} = {:.2f} mm, cetvelden %{:.1f} farklı".format(
                    k, r["kare_mm"][k], 100 * abs(r["kare_mm"][k] / km[k] - 1)))
        return r

    def beklenen_hata(self, n=80, kapak_z=182.4, seed=0):
        """Kalibrasyon belirsizliğinin kapak hizasında üçgenlemeye etkisi (mm): {"p50", "p95"}.

        Çözümün Jakobiyeninden parametre kovaryansı; ondan örneklenen kameralarla, iş alanındaki
        noktaların (ortalama kameralarla izdüşülmüş) yeniden üçgenleme hatası.
        """
        import yan_kamera as yk
        J = self.sonuc.jac
        dof = max(1, J.shape[0] - J.shape[1])
        s2 = max(1.0, float((self.sonuc.fun ** 2).sum()) / dof)
        try:
            cov = np.linalg.pinv(J.T @ J) * s2
            cov = (cov + cov.T) / 2
        except np.linalg.LinAlgError:
            return None
        ust, yan = self.kameralar()
        P = yk.is_alani_noktalari(kapak_z, 5, 7)
        uvu, uvy = ust.izdusum(P), yan.izdusum(P)
        ic = [i for i in range(len(P)) if ust.karede_mi(uvu[i], 10) and yan.karede_mi(uvy[i], 10)]
        rng = np.random.default_rng(seed)
        hatalar = []
        for _ in range(n):
            xs = rng.multivariate_normal(self.x, cov, check_valid="ignore")
            u2, y2 = self.kameralar(xs)
            for i in ic:
                m, _ = geo.ucgenle(u2, uvu[i], y2, uvy[i])
                hatalar.append(np.linalg.norm(m - P[i]))
        if not hatalar:
            return None
        h = np.array(hatalar)
        return {"p50": float(np.percentile(h, 50)), "p95": float(np.percentile(h, 95)), "nokta": len(ic)}


def tahtalari_guncelle(cfg, rapor, dokunuslarla):
    """Çözümdeki damaların yerini ve kare ölçüsünü cfg'ye yazar (kopya döner)."""
    c = json.loads(json.dumps(cfg))
    for ad, t in rapor["tahtalar"].items():
        c["tahtalar"][ad]["merkez"] = [round(v, 2) for v in t["merkez"]]
        c["tahtalar"][ad]["aci_deg"] = round(t["aci_deg"], 3)
        c["tahtalar"][ad]["kaynak"] = ("{} kalem dokunuşu + iki kamera ortak çözümü".format(time.strftime("%Y-%m-%d %H:%M"))
                                       if dokunuslarla else
                                       "{} iki kamera, üst kamera eski kalibrasyona bağlı (ilk tahmin)".format(
                                           time.strftime("%Y-%m-%d %H:%M")))
    if dokunuslarla:
        c["kare_mm"]["x"] = round(rapor["kare_mm"]["x"], 3)
        c["kare_mm"]["y"] = round(rapor["kare_mm"]["y"], 3)
        c["kare_mm"]["kaynak"] = "dokunuşlu çözüm ({}); cetvel 258/7 ve 331/9".format(time.strftime("%Y-%m-%d"))
    c["dokunuslarla_cozuldu"] = bool(dokunuslarla or cfg.get("dokunuslarla_cozuldu"))
    return c


def dokunus_ortalamasi(okumalar):
    """Bir köşeye iki yaw ile dokunuş: [{"x","y","z","yaw"}, ...] -> (xy ortalaması, kalem kaçıklığı xy, z ort.)."""
    xs = np.array([[o["x"], o["y"]] for o in okumalar], float)
    orta = xs.mean(0)
    kac = (xs[0] - xs[-1]) / 2.0 if len(xs) >= 2 else np.zeros(2)
    return orta, kac, float(np.mean([o["z"] for o in okumalar]))
