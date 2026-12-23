"""Aşama 3 testleri: masa damalarıyla kalibrasyon, şişe bulma, kendi kendine deneme döngüsü.

Robot ve kamera gerekmez. Görüntülü testler cv2 ister (yoksa atlanır) ve sentetik
görüntü çizdiği için toplam ~1-2 dakika sürer.
Çalıştırma: python -m unittest discover -s tests
"""
import copy
import importlib.util
import json
import math
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(KOK, "robot"))
sys.path.insert(0, os.path.join(KOK, "kalibrasyon"))
sys.path.insert(0, os.path.join(KOK, "tests"))

import geometri as geo  # noqa: E402
import kavrama  # noqa: E402
import masa_damalari as md  # noqa: E402
import yan_kamera as yk  # noqa: E402

CV2 = importlib.util.find_spec("cv2") is not None
GERCEK_KOSELER = os.path.join(KOK, "veri", "ornek", "dama_koseleri_2026-12-23_1644.json")


def kameralar_gercek():
    """Testlerin 'gerçek' kameraları: üst eski kalibrasyondan biraz döndürülmüş, yan 23 Aralık ölçümüne yakın."""
    u0 = geo.Kamera.ust_kamera_json()
    T = u0.T.copy()
    T[:3, :3] = md._rodrigues(np.radians([0.8, -0.5, 0.3])) @ T[:3, :3]
    T[:3, 3] += [4.0, -3.0, 6.0]
    ust = geo.Kamera(u0.fx, u0.fy, u0.cx, u0.cy, T, u0.bozulma, ad="ust")
    yan = geo.Kamera(1428, 1428, 960, 540, yk.tahmin().T, [0.045, 0, 0, 0, 0], ad="yan")
    return ust, yan


def gercek_masa(cfg):
    g = copy.deepcopy(cfg)
    g["kare_mm"]["x"], g["kare_mm"]["y"] = 36.80, 36.70
    g["tahtalar"]["SAG"].update(merkez=[-76.0, -293.0], aci_deg=0.4)
    g["tahtalar"]["SOL"].update(merkez=[219.0, -291.5], aci_deg=0.6)
    return g


def dokunuslar(gercek, cfg, kalem=(12.0, -20.0), sd=0.4, seed=1):
    rng = np.random.default_rng(seed)
    out = []
    for ad in gercek["tahtalar"]:
        for i in cfg["dokunulacak_koseler"][ad]:
            P = md.kose_robot(gercek, ad, [i])[0, :2]
            w = np.asarray(kalem)
            o = [{"x": P[0] - w[0] + rng.normal(0, sd), "y": P[1] - w[1] + rng.normal(0, sd), "z": 30.0},
                 {"x": P[0] + w[0] + rng.normal(0, sd), "y": P[1] + w[1] + rng.normal(0, sd), "z": 30.0}]
            xy, _, _ = md.dokunus_ortalamasi(o)
            out.append({"tahta": ad, "id": i, "xy": xy.tolist()})
    return out


def ucgen_hatasi(ust_g, yan_g, ust, yan, z=182.4):
    e = []
    for p in yk.is_alani_noktalari(z, 6, 9):
        a, b = ust_g.izdusum(p), yan_g.izdusum(p)
        if ust_g.karede_mi(a, 10) and yan_g.karede_mi(b, 10):
            m, _ = geo.ucgenle(ust, a, yan, b)
            e.append(np.linalg.norm(m - p))
    return np.array(e)


class MasaKalibrasyonHesap(unittest.TestCase):
    def test_gercek_koselerle_kaba_cozum(self):
        """23 Aralık 16:44 gerçek köşeleri: dokunuşsuz çözüm 1 px'ten iyi tutuyor; yan kamera ölçümle uyumlu."""
        cfg = md.oku()
        K = json.loads(Path(GERCEK_KOSELER).read_text(encoding="utf-8"))
        t = {"ust": {"SAG": K["UST SAG"], "SOL": K["UST SOL"]}, "yan": {"SAG": K["YAN SAG"], "SOL": K["YAN SOL"]}}
        r = md.Cozucu(cfg, t, geo.Kamera.ust_kamera_json(), yk.tahmin()).coz()
        self.assertEqual(r["sorunlar"], [])
        self.assertLess(r["kameralar"]["ust"]["rms_px"], 1.0)
        self.assertLess(r["kameralar"]["yan"]["rms_px"], 1.0)
        y = r["kameralar"]["yan"]
        self.assertTrue(1380 < y["f_px"] < 1480)
        self.assertAlmostEqual(y["asagi_egim_deg"], 26.8, delta=0.6)

    def test_gercek_koselerle_referansa_bagli(self):
        """Dokunuşsuz ilk tahmin 15 Aralık masa noktasına bağlı: nokta 1,5 mm, damalar eski masa yerlerinden 4 mm içinde.

        Eski öncül (üst kamera merkezi 2 mm, yönü 0,002 rad sabit) damaları ~10 mm kaydırıyordu.
        """
        import kameralar as km
        cfg = md.oku()
        K = json.loads(Path(GERCEK_KOSELER).read_text(encoding="utf-8"))
        t = {"ust": {"SAG": K["UST SAG"], "SOL": K["UST SOL"]}, "yan": {"SAG": K["YAN SAG"], "SOL": K["YAN SOL"]}}
        ref = km.ust_referansi()
        self.assertIsNotNone(ref)
        c = md.Cozucu(cfg, t, geo.Kamera.ust_kamera_json(), yk.tahmin(), referans=ref)
        r = c.coz()
        self.assertEqual(r["sorunlar"], [])
        self.assertLess(r["kameralar"]["ust"]["rms_px"], 0.4)
        u, _ = c.kameralar()
        o, d = u.isin(*ref["piksel"])
        P = o + d * (ref["robot_mm"][2] - o[2]) / d[2]
        self.assertLess(np.linalg.norm(P[:2] - ref["robot_mm"][:2]), 1.5)
        eski_masa = {"SAG": (-84.2, -297.9), "SOL": (210.1, -295.1)}     # 16:44 köşeleri, eski kalibrasyonla masada
        for ad, m in eski_masa.items():
            self.assertLess(np.linalg.norm(np.subtract(r["tahtalar"][ad]["merkez"], m)), 4.0, ad)
        # eski öncül bu veride 4 mm'yi aşıyordu
        r0 = md.Cozucu(cfg, t, geo.Kamera.ust_kamera_json(), yk.tahmin()).coz()
        self.assertGreater(max(np.linalg.norm(np.subtract(r0["tahtalar"][ad]["merkez"], m))
                               for ad, m in eski_masa.items()), 8.0)

    def test_dokunuslu_ortak_cozum_dogru(self):
        """Sentetik sahne: kare ölçüsü, damaların yeri ve iki kamera birlikte; kapak hizasında %95 hata < 1 mm."""
        cfg = md.oku()
        g = gercek_masa(cfg)
        ust_g, yan_g = kameralar_gercek()
        rng = np.random.default_rng(3)
        n = md.kose_sayisi(cfg)
        t = {"ust": {}, "yan": {}}
        for ad in ("SAG", "SOL"):
            ids = np.arange(n)
            P = md.kose_robot(g, ad, ids)
            for kam, k in (("ust", ust_g), ("yan", yan_g)):
                uv = k.izdusum(P) + rng.normal(0, 0.3, (n, 2))
                m = np.array([k.karede_mi(q, 5) for q in uv])
                t[kam][ad] = [[int(i), float(a), float(b)] for i, (a, b) in zip(ids[m], uv[m])]
        c = md.Cozucu(cfg, t, geo.Kamera.ust_kamera_json(), yk.tahmin(), dokunuslar=dokunuslar(g, cfg))
        r = c.coz()
        self.assertEqual(r["sorunlar"], [])
        self.assertAlmostEqual(r["kare_mm"]["x"], 36.80, delta=0.08)
        self.assertAlmostEqual(r["kare_mm"]["y"], 36.70, delta=0.08)
        ust, yan = c.kameralar()
        e = ucgen_hatasi(ust_g, yan_g, ust, yan)
        self.assertLess(np.percentile(e, 95), 1.0)
        h = c.beklenen_hata(n=20)
        self.assertLess(h["p95"], 2.0)

    def test_kotu_dokunus_reddedilir(self):
        cfg = md.oku()
        g = gercek_masa(cfg)
        ust_g, yan_g = kameralar_gercek()
        n = md.kose_sayisi(cfg)
        t = {"ust": {}, "yan": {}}
        for ad in ("SAG", "SOL"):
            P = md.kose_robot(g, ad, np.arange(n))
            for kam, k in (("ust", ust_g), ("yan", yan_g)):
                uv = k.izdusum(P)
                t[kam][ad] = [[i, float(a), float(b)] for i, (a, b) in enumerate(uv) if k.karede_mi((a, b), 5)]
        dok = dokunuslar(g, cfg)
        dok[2]["xy"][0] += 8.0                     # yanlış köşeye dokunulmuş
        r = md.Cozucu(cfg, t, geo.Kamera.ust_kamera_json(), yk.tahmin(), dokunuslar=dok).coz()
        self.assertTrue(any("dokunuş" in s for s in r["sorunlar"]))

    def test_kalem_kacikligi_ortalamayla_silinir(self):
        o = [{"x": 100.0 - 12, "y": -300.0 + 20, "z": 30.0}, {"x": 100.0 + 12, "y": -300.0 - 20, "z": 30.1}]
        xy, kac, z = md.dokunus_ortalamasi(o)
        self.assertLess(np.linalg.norm(xy - [100, -300]), 1e-9)
        self.assertLess(np.linalg.norm(-kac - [12, -20]), 1e-9)


@unittest.skipUnless(CV2, "cv2 yok")
class MasaKalibrasyonGoruntu(unittest.TestCase):
    def test_goruntuden_kose_ve_tam_cozum(self):
        import sentetik as sn
        cfg = md.oku()
        g = gercek_masa(cfg)
        ust_g, yan_g = kameralar_gercek()
        kareler = {"ust": sn.isle(ust_g, g), "yan": sn.isle(yan_g, g)}
        tespit = {k: md.damalari_bul(im, cfg)["koseler"] for k, im in kareler.items()}
        self.assertGreaterEqual(len(tespit["ust"]["SAG"]) + len(tespit["ust"]["SOL"]), 100)
        self.assertGreaterEqual(len(tespit["yan"]["SOL"]), 45)
        c = md.Cozucu(cfg, tespit, geo.Kamera.ust_kamera_json(), yk.tahmin(), dokunuslar=dokunuslar(g, cfg))
        r = c.coz()
        self.assertEqual(r["sorunlar"], [])
        self.assertLess(r["kameralar"]["ust"]["rms_px"], 0.5)
        ust, yan = c.kameralar()
        self.assertLess(np.percentile(ucgen_hatasi(ust_g, yan_g, ust, yan), 95), 1.0)

    def test_ayni_isaret_iki_kez(self):
        """Masada eski küçük A4 dama (id 0-16) varsa sebebi yeriyle söylenir."""
        import sentetik as sn
        cfg = md.oku()
        ust_g, _ = kameralar_gercek()
        img = sn.isle(ust_g, cfg, ekstra_dama={"merkez": (-230.0, -420.0), "kare": 20.0, "ids_ilk": 0})
        r = md.damalari_bul(img, cfg)
        self.assertTrue(any("iki kez" in s and "SAG" in s for s in r["sorunlar"]))
        self.assertEqual(r["koseler"]["SAG"], [])
        self.assertGreater(len(r["koseler"]["SOL"]), 40)


@unittest.skipUnless(CV2, "cv2 yok")
class SiseBulma(unittest.TestCase):
    def setUp(self):
        import etiket
        self.cfg = md.oku()
        self.kat = etiket.katalog_oku()
        self.ust, self.yan = kameralar_gercek()

    def test_konum_ve_yukseklik(self):
        import sentetik as sn
        import sise_bul
        for xyz in ([60.0, -280.0, 182.6], [-150.0, -250.0, 182.6]):
            k = {"ust": sn.isle(self.ust, self.cfg, sise={"xyz": xyz}),
                 "yan": sn.isle(self.yan, self.cfg, sise={"xyz": xyz})}
            b = sise_bul.bul(k, self.ust, self.yan, self.kat)
            self.assertIsNone(b["sorun"])
            self.assertTrue(b["tutarli"])
            self.assertLess(np.linalg.norm(np.asarray(b["xyz"]) - xyz), 1.0)

    def test_soluk_kapakta_kalkis(self):
        """23 Aralık 19:38: yan kamera kapağı soluk gördü (S ~105), eski eşik (120) kalkışı ölçemedi."""
        import cv2
        import deneme_dongusu as dd
        import sentetik as sn
        import sise_bul
        xyz = np.array([176.1, -320.4, 181.9])

        def kare(z, seed):
            img = sn.isle(self.yan, self.cfg, sise={"xyz": xyz + [0, 0, z]}, seed=seed)
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            m = sise_bul._mavi_maske(img) > 0
            rng = np.random.default_rng(seed)
            n = int(m.sum())
            hsv[m] = np.c_[rng.integers(114, 124, n), rng.integers(85, 118, n), rng.integers(42, 95, n)]
            return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        masada, havada = kare(0, 1), kare(20, 2)
        k = dd.kalkis_olcumu(masada, havada, self.yan, xyz, 20.0)
        self.assertIsNotNone(k["oran"])
        self.assertAlmostEqual(k["oran"], 1.0, delta=0.1)
        k = dd.kalkis_olcumu(masada, kare(0, 3), self.yan, xyz, 20.0)      # kalkmayan şişe: kalkış yok
        self.assertLess(abs(k["oran"]), 0.1)

    def test_parmak_kapanma_hatasi(self):
        import deneme_dongusu as dd
        import sentetik as sn
        xyz = np.array([60.0, -280.0, 182.6])
        yaw = kavrama.yaw_sec(xyz, self.yan.merkez)
        c = np.r_[kavrama.kapanma_yonu(yaw), 0]
        tcp = xyz + [0, 0, 30]
        arka = sn.isle(self.yan, self.cfg, sise={"xyz": xyz}, seed=5)
        for kayma in (0.0, 2.0, -3.0):
            img = sn.isle(self.yan, self.cfg, sise={"xyz": xyz}, parmak={"tcp": tcp + kayma * c, "yaw": yaw})
            o = dd.yaklasma_olcumu(img, self.yan, xyz, tcp, yaw, arka=arka)
            self.assertTrue(o["parmak_goruldu"])
            self.assertAlmostEqual(o["kapanma_mm"], kayma, delta=0.8)


    def test_dama_onunde_parmak(self):
        """Kısa kapta damanın siyah kareleri parmak penceresine giriyor: eski yöntem kareyi parmak sanıyordu."""
        import cv2
        import sentetik as sn
        import sise_bul
        xyz = np.array([-150.0, -250.0, 90.0])
        yaw = kavrama.yaw_sec(xyz, self.yan.merkez)
        tcp = xyz + [0, 0, 30]
        arka = sn.isle(self.yan, self.cfg, sise={"xyz": xyz}, parmak={"tcp": [0.0, -130.0, 300.0], "yaw": -90.0}, seed=1)
        bos = sn.isle(self.yan, self.cfg, sise={"xyz": xyz}, seed=2)
        dolu = sn.isle(self.yan, self.cfg, sise={"xyz": xyz}, parmak={"tcp": tcp, "yaw": yaw}, seed=3)

        def eski(img):                                   # 23 Aralık sürümü: pencerede en büyük koyu leke
            gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            uc, bek = [], []
            for p in sise_bul.parmak_noktalari(tcp, yaw):
                a = self.yan.izdusum(p); b = self.yan.izdusum(p + [0, 0, sise_bul.PARMAK_BOY_GORUNEN])
                bek.append(a)
                x0, x1 = int(min(a[0], b[0]) - 45), int(max(a[0], b[0]) + 45)
                y0, y1 = int(min(a[1], b[1]) - 45), int(max(a[1], b[1]) + 45)
                n, lab, st, _ = cv2.connectedComponentsWithStats((gri[y0:y1, x0:x1] < 70).astype(np.uint8))
                ad = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > 40]
                if not ad:
                    return None
                ys, xs = np.where(lab == max(ad, key=lambda j: st[j, cv2.CC_STAT_AREA]))
                al = ys >= np.percentile(ys, 90)
                uc.append((xs[al].mean() + x0, ys[al].mean() + y0))
            return np.subtract(np.mean(uc, 0), np.mean(bek, 0))

        self.assertIsNotNone(eski(bos))                  # parmak yokken bile bir "parmak" buluyordu
        self.assertGreater(np.linalg.norm(eski(dolu)), 20.0)
        self.assertIsNone(sise_bul.parmaklar(bos, self.yan, tcp, yaw, arka=arka))
        r = sise_bul.parmaklar(dolu, self.yan, tcp, yaw, arka=arka)
        self.assertIsNotNone(r, sise_bul.parmaklar.son_sebep)
        self.assertLess(abs(r["orta"][0] - r["beklenen_orta"][0]), 1.5)   # kapanma yönü (yatay) doğru
        self.assertLess(np.linalg.norm(np.subtract(r["orta"], r["beklenen_orta"])), 4.0)
        # arka plan karesi yoksa şüphe: None ve sebep
        self.assertIsNone(sise_bul.parmaklar(dolu, self.yan, tcp, yaw))
        self.assertIn("arka plan", sise_bul.parmaklar.son_sebep)
        # tek parmak görünüyorsa (öbürü kapalı/yok) aralık denetimi reddeder
        c = np.r_[kavrama.kapanma_yonu(yaw), 0.0]
        p2 = sise_bul.parmak_noktalari(tcp, yaw)[1]
        u0, v0, u1, v1 = [int(round(x)) for x in sise_bul._parmak_kutusu_px(self.yan, p2, -c)]
        for kes in (v0 - 15, (v0 + v1) // 2):           # öbür parmak tamamen yok / yalnız üst yarısı görünüyor
            tek = dolu.copy()
            tek[kes:v1 + 15, u0 - 20:u1 + 20] = arka[kes:v1 + 15, u0 - 20:u1 + 20]
            self.assertIsNone(sise_bul.parmaklar(tek, self.yan, tcp, yaw, arka=arka))


class DonguKarar(unittest.TestCase):
    def test_duzeltme_sinirli(self):
        import deneme_dongusu as dd
        d = {"dx": 0.0, "dy": 0.0, "dz": 0.0, "gecmis": []}
        for _ in range(10):
            d = dd.duzeltme_guncelle(d, [6.0, 0.0, 0.0], "test", yaz=False)
        self.assertLessEqual(math.hypot(d["dx"], d["dy"]), dd.DUZ_TOPLAM + 1e-9)
        d2 = dd.duzeltme_guncelle({"dx": 0.0, "dy": 0.0, "dz": 0.0}, [10.0, 0, 0], "test", yaz=False)
        self.assertAlmostEqual(d2["dx"], dd.DUZ_ADIM)

    def test_analiz_sebepleri(self):
        import deneme_dongusu as dd
        o = [{"kapak_goruldu": True, "parmak_goruldu": True, "kapanma_mm": 3.4, "dusey_mm": 0.0,
              "kapanma_yonu": [0.0, 1.0]}]
        a = dd.analiz({"tutarli": True}, o, {"oran": 0.05}, True, 1.0, None)
        self.assertEqual(a["etiket"], "iska")
        self.assertTrue(any("kapanma yönünde" in s for s in a["sebepler"]))
        a = dd.analiz({"tutarli": True}, o, {"oran": 0.9}, True, 0.5, None)
        self.assertEqual(a["etiket"], "basari")
        a = dd.analiz({"tutarli": True}, [], {}, False, None, None)
        self.assertEqual(a["etiket"], "dogrulanmadi")

    def test_duraklar_guvenli_ve_park(self):
        import deneme_dongusu as dd
        import guvenlik as gv
        st = dd.duraklar([60, -280, 182.6], -162.0, True, park=((0.0, -160.0), 230.0, -90.0))
        self.assertEqual([s[0] for s in st], ["ust", "yaklas", "kavra", "kaldir", "koy", "geri", "park"])
        self.assertEqual(gv.duraklar_sorunlari(st), [])
        self.assertEqual(st[-1][6], -90.0)


@unittest.skipUnless(CV2, "cv2 yok")
class DonguSahteDunya(unittest.TestCase):
    """Sahte kol + sentetik kameralarla tam deneme (her biri ~20 s)."""

    def _dene(self, kacik, parmak=True, yan_yok=None, hedef=None):
        import beher_tasi as bt
        import deneme_dongusu as dd
        import etiket
        import kayit
        from sahte_dunya import SahteDunya
        bt.log = lambda *a: None
        tmp = tempfile.mkdtemp()
        kayit.DENEME_KLASORU = tmp
        cfg = md.oku()
        ust, yan = kameralar_gercek()
        w = SahteDunya(cfg, ust, yan, [60.0, -280.0, 182.6], parmak_gorunur=parmak)
        t = bt.Tasiyici(w)
        t.init()
        t.yuk_izni = "test"
        a = types.SimpleNamespace(kaldir=True, kg=0.27, tip=1, kuru_atla=None, yuk_asimi_izni="test",
                                  hedef_xy=hedef)
        kare_al, yan_kare_al = w.kareler, w.yan_kare
        if yan_yok == "once":
            kare_al = lambda: dict(w.kareler(), yan=None)          # noqa: E731
        if yan_yok == "yaklasma":
            yan_kare_al = lambda: None                              # noqa: E731
        w.gercek_hareket = 0
        w.ivmeler = []
        eski_set = w.set_position

        def say(**kw):
            if not w._only_check_type:
                w.gercek_hareket += 1
                w.ivmeler.append(kw.get("mvacc"))
            return eski_set(**kw)

        w.set_position = say
        de = dd.Deneyici(t, w, ust, yan, etiket.katalog_oku(), a, ((0.0, -160.0), 230.0, -90.0),
                         kare_al=kare_al, yan_kare_al=yan_kare_al, log=lambda *x: None)
        r = de.tek({"dx": kacik[0], "dy": kacik[1], "dz": 0.0})
        kayitlar = [os.path.join(dp, f) for dp, _, fs in os.walk(tmp) for f in fs if f == "deneme.json"]
        self.assertEqual(len(kayitlar), 1)
        k = json.loads(Path(kayitlar[0]).read_text(encoding="utf-8"))
        return r, k, w

    def test_kacik_bulunan_konum_duzeltilip_tutulur(self):
        r, k, w = self._dene((3.0, -2.5))
        self.assertEqual(r["etiket"], "basari")
        self.assertGreater(np.linalg.norm(r["duzeltme_onerisi"]), 1.5)    # sistematik kaçıklık öğrenildi
        for an in ("once", "yaklasma", "kavra_once", "kapali", "kaldirma_sonrasi", "sonra"):
            self.assertIn(an, k["goruntuler"])
        self.assertFalse(w.tutuyor)
        self.assertEqual(w.tutucu[-1], "ac")

    def test_hedefe_tasir(self):
        import deneme_dongusu as dd
        hedef = dd.hedef_coz(["sag-alt"], md.oku())
        r, k, w = self._dene((0.0, 0.0), hedef=hedef)
        self.assertEqual(r["etiket"], "basari")
        self.assertTrue(k["uygulanan"]["tasindi"])
        self.assertIn(dd.TASIMA_IVME, w.ivmeler)
        self.assertFalse(w.tutuyor)
        self.assertLess(np.linalg.norm(np.array(w.kapak[:2]) - hedef), 4.0)

    def test_kalkis_dogrulanmazsa_tasimaz(self):
        r, k, w = self._dene((3.0, -2.5), parmak=False, hedef=(-150.0, -200.0))
        self.assertEqual(r["etiket"], "iska")
        self.assertFalse(k["uygulanan"]["tasindi"])
        self.assertLess(np.linalg.norm(np.array(w.kapak[:2]) - [60.0, -280.0]), 1.0)

    def test_kamera_yoksa_kol_hareket_etmez(self):
        r, k, w = self._dene((0.0, 0.0), yan_yok="once")
        self.assertEqual(r[0], "dur")
        self.assertEqual(k["sonuc"]["etiket"], "iptal")
        self.assertIn("görüntü gelmedi", json.dumps(k, ensure_ascii=False))
        self.assertEqual(w.gercek_hareket, 0)

    def test_yaklasmada_kamera_giderse_park_yerine_doner(self):
        r, k, w = self._dene((0.0, 0.0), yan_yok="yaklasma")
        self.assertEqual(r[0], "dur")
        self.assertEqual(k["sonuc"]["etiket"], "iptal")
        self.assertIn("yan kameradan görüntü gelmedi", json.dumps(k, ensure_ascii=False))
        self.assertNotIn("kapat", w.tutucu)
        self.assertLess(np.linalg.norm(np.array(w.konum[:3]) - [0.0, -160.0, 230.0]), 1.0)

    def test_parmak_gorunmezse_iska_ve_sebep(self):
        r, k, w = self._dene((3.0, -2.5), parmak=False)
        self.assertEqual(r["etiket"], "iska")
        self.assertTrue(any("parmaklar görülmedi" in s for s in r["sebepler"]))


class Dokunus(unittest.TestCase):
    def test_sahte_kolla_klavyeli_dokunus(self):
        """Sahte kol ve otomatik 'operatör': 8 köşe x 2 yaw kaydedilir, kalem kaçıklığı bulunur."""
        import beher_tasi as bt
        import kayit
        import masa_kalibre as mk
        from sahte_kol import SahteKol
        bt.log = lambda *a: None
        tmp = tempfile.mkdtemp()
        kayit.KOSU_KLASORU = tmp
        md.DOKUNUS_JSON = type(md.DOKUNUS_JSON)(os.path.join(tmp, "dokunus.json"))
        cfg = md.oku()
        g = gercek_masa(cfg)
        kalem = np.array([20.0, -8.0])                        # bantlı kalem: yana ~20 mm kaçık olabilir
        kol = SahteKol()
        kol.konum = [0.0, -200.0, 200.0, 180.0, 0.0, -90.0]
        durum = {"yaw": -90.0}
        eski = kol.set_position

        def set_position(**kw):
            if not kol._only_check_type and kw.get("yaw") is not None:
                durum["yaw"] = kw["yaw"]
            return eski(**kw)

        kol.set_position = set_position
        tutucu = []
        kol.open_lite6_gripper = lambda *x, **k: tutucu.append("ac") or 0
        kol.close_lite6_gripper = lambda *x, **k: tutucu.append("kapat") or 0
        hedefler = {}
        for ad in g["tahtalar"]:
            for i in mk.DOKUNULACAK[ad]:
                hedefler[(ad, i)] = md.kose_robot(g, ad, [i])[0, :2]
        kose_sirasi = [(ad, i) for ad, i, _, _, _ in mk.dokunus_plani(cfg)]
        sayac = {"n": 0}
        cevaplar = iter(["e"])                               # yalnız "kalem bantlı ve sıkı mı?"
        adim = {"v": 1.0}

        def giris(soru):
            if not soru.startswith("  [x="):
                return next(cevaplar)
            ad, i = kose_sirasi[sayac["n"]]
            w = mk._dondur(kalem, durum["yaw"] + 90.0)
            hedef = np.r_[hedefler[(ad, i)] - w, 30.0]
            p = np.array(kol.konum[:3])
            e = hedef - p
            j = int(np.argmax(np.abs(e)))
            if abs(e[j]) < 0.15:
                sayac["n"] += 1
                return "k"
            for s in (10.0, 5.0, 1.0, 0.5, 0.2):
                if abs(e[j]) >= s * 0.75:
                    break
            if s != adim["v"]:
                adim["v"] = s
                return str(s)
            return "xyz"[j] + ("+" if e[j] > 0 else "-")

        a = types.SimpleNamespace(kuru_atla=None)
        sonuc = mk.dokun(a, giris=giris, arm=kol, log=lambda *x: None)
        self.assertEqual(sonuc, 0)
        self.assertEqual(tutucu, [])                          # bantlı kalem: tutucuya hiç komut yok
        d = json.loads(Path(md.DOKUNUS_JSON).read_text(encoding="utf-8"))
        self.assertEqual(len(d["dokunuslar"]), 8)
        self.assertLess(np.linalg.norm(np.asarray(d["kalem_kacikligi_yaw_eksi90"]) - kalem), 0.3)
        for x in d["dokunuslar"]:
            self.assertLess(np.linalg.norm(np.asarray(x["xy"]) - hedefler[(x["tahta"], x["id"])]), 0.3)


    def test_bilek_donusu_sinirda_kalir(self):
        """Hicbir gecis 180 derece degil; J6 = J1 - yaw siniri asmaz ve koseler tekillikten uzak."""
        import math
        import beher_tasi as bt
        import kayit
        import masa_kalibre as mk
        from sahte_kol import SahteKol
        bt.log = lambda *a: None
        kayit.KOSU_KLASORU = tempfile.mkdtemp()
        kol = SahteKol()
        kol.konum = [0.0, -200.0, 200.0, 180.0, 0.0, 0.0]
        poz, eski = [], kol.set_position

        def set_position(**kw):
            if kol._only_check_type:
                poz.append((kw["x"], kw["y"], kw["yaw"]))
            return eski(**kw)

        kol.set_position = set_position
        mk.dokun(types.SimpleNamespace(kuru_atla=None), giris=lambda s: "h", arm=kol, log=lambda *x: None)
        self.assertEqual(len(poz), 1 + 16 * 4)
        yon, onceki = 0.0, 0.0
        for x, y, yaw in poz:
            fark = (yaw - onceki + 180.0) % 360.0 - 180.0
            self.assertLess(abs(fark), 135.0)
            yon, onceki = yon + fark, yaw
            self.assertLess(abs(math.degrees(math.atan2(y, x)) - yon), 330.0)
        for x, y, _ in poz[1:]:
            self.assertGreater(math.hypot(x, y), 262.0)
            self.assertLess(math.hypot(x, y), 360.0)

    def test_carpismada_durur_tekrar_etmez(self):
        """Kalem masaya bastırınca (hata 31) dokunuş durur; hareket kendiliğinden tekrarlanmaz."""
        import beher_tasi as bt
        import kayit
        import masa_kalibre as mk
        from sahte_kol import SahteKol
        bt.log = lambda *a: None
        tmp = tempfile.mkdtemp()
        kayit.KOSU_KLASORU = tmp
        md.DOKUNUS_JSON = type(md.DOKUNUS_JSON)(os.path.join(tmp, "dokunus.json"))
        kol = SahteKol()
        kol.konum = [0.0, -200.0, 200.0, 180.0, 0.0, -90.0]
        eski = kol.set_position
        gercek_komut = []

        def set_position(**kw):
            if kol._only_check_type:
                return eski(**kw)
            gercek_komut.append(kw.get("z"))
            if kw.get("z") is not None and kw["z"] < 60.0:   # 60 mm altına inişte kalem masaya değdi
                kol.error_code = 31
                return 31
            return eski(**kw)

        kol.set_position = set_position
        cevaplar = iter(["e"])

        def giris(soru):
            if not soru.startswith("  [x="):
                return next(cevaplar)
            return "z-"

        a = types.SimpleNamespace(kuru_atla=None)
        sonuc = mk.dokun(a, giris=giris, arm=kol, log=lambda *x: None)
        self.assertEqual(sonuc, 6)
        self.assertEqual(sum(1 for z in gercek_komut if z is not None and z < 60.0), 1)
        self.assertFalse(Path(md.DOKUNUS_JSON).exists())


class YawIsareti(unittest.TestCase):
    def test_kayit_olmadan_dogrulanmamis(self):
        import yaw_denetle
        tmp = tempfile.mkdtemp()
        eski = kavrama.YAW_ISARETI_JSON
        try:
            kavrama.YAW_ISARETI_JSON = Path(tmp) / "yaw_isareti.json"
            self.assertIsNone(kavrama.yaw_dogrulamasi())
            yaw_denetle.kaydet(-1, "test", yol=kavrama.YAW_ISARETI_JSON)
            self.assertEqual(kavrama.yaw_dogrulamasi()["isaret"], -1)
            kavrama.YAW_ISARETI_JSON.write_text('{"dogrulandi": false, "isaret": 1}', encoding="utf-8")
            self.assertIsNone(kavrama.yaw_dogrulamasi())
        finally:
            kavrama.YAW_ISARETI_JSON = eski

    def test_depoda_kayit_yok(self):
        self.assertFalse(kavrama.YAW_ISARETI_JSON.exists())



@unittest.skipUnless(CV2, "opencv yok")
class EksikKare(unittest.TestCase):
    """Kamera görüntü vermezse ya da bir dama az köşeliyse hiçbir kalibrasyon dosyası yazılmaz."""

    @classmethod
    def setUpClass(cls):
        import sentetik as sn
        cls.cfg = md.oku()
        cls.ust, cls.yan = kameralar_gercek()          # damalar tam kayıtlı yerinde: denetim geçmeli
        cls.k_ust = sn.isle(cls.ust, cls.cfg)
        cls.k_yan = sn.isle(cls.yan, cls.cfg)
        cls.g = cls.cfg

    def setUp(self):
        import kameralar as km
        import masa_kalibre as mk
        self.mk, self.km = mk, km
        self.tmp = Path(tempfile.mkdtemp())
        self._eski = (mk.SON_TARAMA, mk.TARAMA_KLASORU, md.yaz, mk._yaz_iki_kamera, km.kareler, md.oku, km.yukle)
        mk.TARAMA_KLASORU = self.tmp / "tarama"
        mk.SON_TARAMA = mk.TARAMA_KLASORU / "son_tarama.json"
        mk.TARAMA_KLASORU.mkdir()
        mk.SON_TARAMA.write_text('{"eski": true}', encoding="utf-8")
        self.yazilan = []
        md.yaz = lambda *a, **k: self.yazilan.append("masa_damalari.json")
        mk._yaz_iki_kamera = lambda *a, **k: self.yazilan.append("iki_kamera.json")
        self.kare = {}
        km.kareler = lambda *a, **k: dict(self.kare)

    def tearDown(self):
        (self.mk.SON_TARAMA, self.mk.TARAMA_KLASORU, md.yaz, self.mk._yaz_iki_kamera, self.km.kareler,
         md.oku, self.km.yukle) = self._eski

    def _ns(self, **k):
        d = dict(goruntu=None, guncelle=True, tarama=None)
        d.update(k)
        return types.SimpleNamespace(**d)

    def _ortulu(self, img, kam, ad):
        """Bir damanın üstünü gri boyar (dama yokmuş gibi)."""
        k = self.ust if kam == "ust" else self.yan
        uv = k.izdusum(md.kose_robot(self.g, ad, list(range(md.kose_sayisi(self.cfg))))).astype(int)
        x0, y0 = np.maximum(uv.min(0) - 60, 0)
        x1, y1 = uv.max(0) + 60
        out = img.copy()
        out[y0:y1, x0:x1] = 128
        return out

    def test_tara_kamera_yok(self):
        for kare, beklenen in (({"ust": None, "yan": None}, ["üst", "yan"]),
                               ({"ust": self.k_ust, "yan": None}, ["yan"]),
                               ({"ust": np.zeros((0, 0, 3), np.uint8), "yan": self.k_yan}, ["üst"])):
            self.kare = kare
            self.assertEqual(self.mk.tara(self._ns()), 2)
            self.assertEqual(self.yazilan, [])
            self.assertEqual(self.mk.SON_TARAMA.read_text(encoding="utf-8"), '{"eski": true}')
            eks = self.mk.eksikler(self.mk.tespit_et(kare, self.cfg)[0], self.cfg, kare)
            for b in beklenen:
                self.assertTrue(any(e.startswith(b) and "görüntü gelmedi" in e for e in eks), eks)

    def test_tara_dama_ortulu(self):
        self.kare = {"ust": self.k_ust, "yan": self._ortulu(self.k_yan, "yan", "SOL")}
        self.assertEqual(self.mk.tara(self._ns()), 2)
        self.assertEqual(self.yazilan, [])
        eks = self.mk.eksikler(self.mk.tespit_et(self.kare, self.cfg)[0], self.cfg, self.kare)
        self.assertEqual(len(eks), 1)
        self.assertIn("yan", eks[0]); self.assertIn("SOL", eks[0])
        # eksiksiz taramada son_tarama.json yenilenir
        self.kare = {"ust": self.k_ust, "yan": self.k_yan}
        self.assertEqual(self.mk.tara(self._ns(guncelle=False)), 0)
        self.assertIn("tespit", json.loads(self.mk.SON_TARAMA.read_text(encoding="utf-8")))

    def test_coz_bos_tarama(self):
        self.mk.SON_TARAMA.write_text(json.dumps({"tarih": "x", "tespit": {"ust": {"SAG": [], "SOL": []},
                                                                           "yan": {"SAG": [], "SOL": []}}}),
                                      encoding="utf-8")
        self.assertEqual(self.mk.coz(self._ns()), 2)
        self.assertEqual(self.yazilan, [])

    def test_yenile_ve_denetle_kamera_yok(self):
        cfg = dict(self.cfg, dokunuslarla_cozuldu=True)
        md.oku = lambda *a, **k: cfg
        self.km.yukle = lambda: (self.ust, self.yan, "iki_kamera.json (test)")
        for kare in ({"ust": self.k_ust, "yan": None}, {"ust": self._ortulu(self.k_ust, "ust", "SAG"), "yan": self.k_yan}):
            self.kare = kare
            self.assertEqual(self.mk.yenile(self._ns()), 2)
            self.assertEqual(self.yazilan, [])
            self.assertEqual(self.mk.denetle(self._ns()), 3)
        self.kare = {"ust": self.k_ust, "yan": self.k_yan}
        self.assertEqual(self.mk.denetle(self._ns()), 0)

    def test_deneme_kalibrasyon_denetimi_kamera_yok(self):
        import deneme_dongusu as dd
        self.km.yukle = lambda: (self.ust, self.yan, "iki_kamera.json (test)")
        iyi, satir = dd.kalibrasyon_denetimi({"ust": self.k_ust, "yan": None}, False)
        self.assertFalse(iyi)
        self.assertTrue(any("EKSİK" in s and "yan" in s for s in satir))
        iyi, _ = dd.kalibrasyon_denetimi({"ust": self.k_ust, "yan": self.k_yan}, False)
        self.assertTrue(iyi)



@unittest.skipUnless(CV2, "opencv yok")
class YanKameraSecimi(unittest.TestCase):
    """Yan kamera DirectShow sırasıyla değil, damaları beklenen yerde görmesiyle seçilir."""

    @classmethod
    def setUpClass(cls):
        import sentetik as sn
        cls.cfg = md.oku()
        ust, yan = kameralar_gercek()
        cls.k_ust = sn.isle(ust, cls.cfg)
        cls.k_yan = sn.isle(yan, cls.cfg)

    def setUp(self):
        import kameralar as km
        self.km = km
        km._yan_secilen.update(sira=None, boyut=None)

    def tearDown(self):
        self.km._yan_secilen.update(sira=None, boyut=None)

    def test_realsense_karesi_yan_sayilmaz(self):
        ok, msg = self.km.yan_dogrula(self.k_ust)
        self.assertFalse(ok)
        self.assertIn("beklenen yerde değil", msg)
        self.assertTrue(self.km.yan_dogrula(self.k_yan)[0])
        self.assertFalse(self.km.yan_dogrula(np.full_like(self.k_yan, 128))[0])     # damasız / başka kamera

    def test_sira_degisince_dogru_kamera(self):
        # RealSense çıkarılmış: A4tech sıra 0'da, sıra 1 yok
        kameralar = {0: self.k_yan}
        acilan = []
        ac = lambda sira, isinma: acilan.append(sira) or kameralar.get(sira)      # noqa: E731
        f = self.km.yan_kare(ac=ac, log=lambda *a: None)
        self.assertIs(f, self.k_yan)
        self.assertEqual(self.km._yan_secilen["sira"], 0)
        # RealSense sıra 1'de RGB veriyor, A4tech sıra 2'de: RealSense karesi kullanılmaz
        self.km._yan_secilen.update(sira=None, boyut=None)
        kameralar = {0: None, 1: self.k_ust, 2: self.k_yan}
        f = self.km.yan_kare(ac=lambda s, i: kameralar.get(s), log=lambda *a: None)
        self.assertIs(f, self.k_yan)
        self.assertEqual(self.km._yan_secilen["sira"], 2)

    def test_yan_kamera_yoksa_none_ve_sebep(self):
        satirlar = []
        kameralar = {0: self.k_ust}
        f = self.km.yan_kare(ac=lambda s, i: kameralar.get(s), log=lambda *a: satirlar.append(" ".join(map(str, a))))
        self.assertIsNone(f)
        self.assertTrue(any("YAN KAMERA BULUNAMADI" in x and "sıra 0" in x for x in satirlar))


if __name__ == "__main__":
    unittest.main()
