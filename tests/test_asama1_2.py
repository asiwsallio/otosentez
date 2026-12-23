"""Aşama 1–2 hesap testleri: geometri, iki kameralı kalibrasyon, kavrama planı, öz denetim.

Robot ve kamera gerekmez; numpy yeter (scipy varsa el–göz iyileştirmesi de denenir).
Çalıştırma: python -m unittest discover -s tests
"""
import math
import os
import sys
import unittest

import numpy as np

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(KOK, "robot"))
sys.path.insert(0, os.path.join(KOK, "kalibrasyon"))

import el_goz  # noqa: E402
import etiket  # noqa: E402
import geometri as geo  # noqa: E402
import guvenlik as gv  # noqa: E402
import kavrama  # noqa: E402
import oz_denetim  # noqa: E402

MASA_Z = -9.335
YAN_KONUM = (0.0, -900.0, MASA_Z + 300.0)        # raporda önerilen konum
YAN_HEDEF = (0.0, -260.0, 120.0)


def yan_kamera():
    return geo.Kamera.bakan(YAN_KONUM, YAN_HEDEF, asagi_egim_deg=12.0, ad="yan")


def bolge_noktalari(z):
    pts = []
    for r in np.linspace(150, 380, 12):
        for a in np.linspace(-math.pi, 0, 40):
            x, y = r * math.cos(a), r * math.sin(a)
            if y <= -120:
                pts.append((x, y, z))
    return np.array(pts)


class Geometri(unittest.TestCase):
    def test_izdusum_isin_bozulmali(self):
        k = geo.Kamera(1700, 1705, 955, 530, geo.donusum(geo.bakis_dondurmesi((0, -900, 300), (50, -250, 100)),
                                                         (0, -900, 300)), bozulma=[0.08, -0.15, 0.001, -0.0005, 0.02])
        P = np.array([80.0, -300.0, 150.0])
        u, v = k.izdusum(P)
        o, d = k.isin(u, v)
        # nokta ışının üstünde mi
        w = P - o
        self.assertLess(np.linalg.norm(w - (w @ d) * d), 0.01)

    def test_ust_kamera_kayitli_referansi_verir(self):
        """15 Aralık kalibrasyonundaki referans noktası aynı piksele düşmeli."""
        u = geo.Kamera.ust_kamera_json()
        uv = u.izdusum([-0.144, -200.155, -9.335])
        self.assertLess(np.linalg.norm(uv - [1318.95, 725.12]), 0.5)

    def test_bilinen_yukseklik_paralaks_kayitlarla(self):
        """15 Aralık: RealSense kapak üstünü A'da 166,6, B'de 169,5 okudu; yan kamera 182,4 ve 183,0 buldu.
        Doğru yükseklikle XY'nin ne kadar kaydığını hesaplar. Y hatasının işareti tutmalı; büyüklüğü
        gözlenenden küçük kalmalı (kalanı kalibrasyondaki ≈ 1,6–2° dönme)."""
        u = geo.Kamera.ust_kamera_json()
        for xy_rs, z_rs, z_gercek, y_hatasi in [((145.7, -290.1), 166.6, 182.4, -5.4),
                                                ((390.5, -165.5), 169.5, 183.0, -11.0)]:
            uv = u.izdusum([xy_rs[0], xy_rs[1], z_rs])
            p = geo.bilinen_yukseklikte(u, *uv, z_gercek)
            dy = p[1] - xy_rs[1]
            self.assertLess(dy, 0)                       # aynı yönde
            self.assertLess(abs(dy), abs(y_hatasi))      # ama tamamını açıklamıyor
            self.assertGreater(abs(dy), 0.5)

    def test_ucgenleme(self):
        ust = geo.Kamera.ust_kamera_json()
        yan = yan_kamera()
        P = np.array([120.0, -310.0, 182.4])
        m, ara = geo.ucgenle(ust, ust.izdusum(P), yan, yan.izdusum(P))
        self.assertLess(np.linalg.norm(m - P), 1e-6)
        self.assertLess(ara, 1e-6)

    def test_kapak_yuksekligi_tam_ve_gurultulu(self):
        ust, yan = geo.Kamera.ust_kamera_json(), yan_kamera()
        rng = np.random.default_rng(1)
        for P in [np.array([0.0, -260.0, 182.4]), np.array([250.0, -200.0, 150.0]), np.array([-200.0, -300.0, 120.0])]:
            uv_ust = ust.izdusum(P)
            v_yan = yan.izdusum(geo.kapak_ust_noktasi(P, yan, 15.5))[1]
            r = geo.kapak_yuksekligi(ust, uv_ust, yan, v_yan)
            self.assertLess(np.linalg.norm(r["xyz"] - P), 0.05)
            # 1 piksel gürültü: yükseklik ≈ 0,5 mm içinde kalmalı
            r2 = geo.kapak_yuksekligi(ust, uv_ust + rng.normal(0, 1, 2), yan, v_yan + rng.normal(0, 1))
            self.assertLess(abs(r2["z"] - P[2]), 1.0)

    def test_onerilen_yan_kamera_kapsama(self):
        """Önerilen konumda çalışma alanının tamamı kapak hizasında karede, 1 px ≤ 0,5 mm."""
        yan = yan_kamera()
        for z in (182.4, 212.4):
            P = bolge_noktalari(z)
            uv = yan.izdusum(P)
            self.assertTrue(all(yan.karede_mi(p, 20) for p in uv))
            self.assertLess(max(yan.mm_piksel(p) for p in P), 0.5)

    def test_bugunku_yan_kamera_kapsamaz(self):
        bugun = geo.Kamera.bakan((-370.0, -265.0, MASA_Z + 90), (300.0, -265.0, MASA_Z + 90), ad="bugun")
        P = bolge_noktalari(182.4)
        uv = bugun.izdusum(P)
        oran = np.mean([bugun.karede_mi(p, 20) and np.isfinite(p).all() for p in uv])
        self.assertLess(oran, 0.7)


class ElGoz(unittest.TestCase):
    def _veri(self, gurultu_mm=0.0, gurultu_deg=0.0, seed=0):
        rng = np.random.default_rng(seed)
        X = geo.donusum(geo.bakis_dondurmesi(YAN_KONUM, YAN_HEDEF, 12.0), YAN_KONUM)
        Y = el_goz.T_yap(el_goz.rodrigues([0.3, -0.5, 0.2]), [10.0, -25.0, 40.0])
        T_g = [el_goz.xarm_poz(*p) for p in el_goz.kalibrasyon_pozlari()]
        T_c = []
        for Tg in T_g:
            Tc = np.linalg.inv(X) @ Tg @ Y
            if gurultu_mm or gurultu_deg:
                Rn = el_goz.rodrigues(np.radians(rng.normal(0, gurultu_deg, 3)))
                Tc = el_goz.T_yap(Rn @ Tc[:3, :3], Tc[:3, 3] + rng.normal(0, gurultu_mm, 3))
            T_c.append(Tc)
        return X, Y, T_g, T_c

    def test_pozlar_guvenli_ve_yeterli(self):
        pozlar = el_goz.kalibrasyon_pozlari()
        self.assertGreaterEqual(len(pozlar), 20)
        for x, y, z, roll, pitch, yaw in pozlar:
            self.assertEqual(gv.hedef_sorunlari(x, y, z), [])
            self.assertTrue(-180 < roll <= 180)

    def test_kapali_cozum_gurultusuz(self):
        X, Y, T_g, T_c = self._veri()
        Xh, Yh = el_goz.kapali_cozum(T_g, T_c)
        self.assertLess(np.abs(Xh - X).max(), 1e-6)
        self.assertLess(np.abs(Yh - Y).max(), 1e-6)

    def test_gurultulu_cozum(self):
        X, Y, T_g, T_c = self._veri(gurultu_mm=0.3, gurultu_deg=0.1, seed=3)
        r = el_goz.kalibre_et(T_g, T_c)
        Xh = r["T_robot_kamera"]
        self.assertLess(np.linalg.norm(Xh[:3, 3] - X[:3, 3]), 2.0)
        dr = math.degrees(np.linalg.norm(el_goz.log_so3(Xh[:3, :3].T @ X[:3, :3])))
        self.assertLess(dr, 0.3)
        self.assertLess(r["oteleme_artik_mm"]["ortanca"], 1.5)

    def test_tahta_tutarliligi(self):
        Y = el_goz.T_yap(el_goz.rodrigues([0.1, 0.2, 0.3]), [1, 2, 3])
        Y2 = el_goz.T_yap(el_goz.rodrigues([0.1, 0.2, 0.3]) @ el_goz.rodrigues([0, 0, math.radians(0.5)]), [1, 2, 4])
        dt, dr = el_goz.tahta_tutarliligi(Y, Y2)
        self.assertAlmostEqual(dt, 1.0, places=6)
        self.assertAlmostEqual(dr, 0.5, places=4)

    def test_xarm_poz_tutucu_asagi(self):
        T = el_goz.xarm_poz(0, -260, 200, 180, 0, 0)
        self.assertTrue(np.allclose(T[:3, 2], [0, 0, -1]))   # takım ekseni aşağı


class Kavrama(unittest.TestCase):
    def test_yaw_bakisa_dik(self):
        yan = yan_kamera()
        for P in bolge_noktalari(182.4)[::17]:
            yaw = kavrama.yaw_sec(P, yan.merkez)
            c = kavrama.kapanma_yonu(yaw)
            s = P[:2] - yan.merkez[:2]
            s /= np.linalg.norm(s)
            self.assertLess(abs(c @ s), 1e-9)
            self.assertTrue(-180 <= yaw <= 180)

    def test_eksen_uzerinde_yaw_90(self):
        yaw = kavrama.yaw_sec((0, -300), YAN_KONUM)
        self.assertAlmostEqual(abs(yaw), 90.0, places=6)    # X yönünde kapanır, işaretten bağımsız

    def test_duraklar(self):
        d = kavrama.kavrama_duraklari((100, -280, 182.4), -95.0, tasima_z=230)
        z = {x["anahtar"]: x["z"] for x in d}
        self.assertAlmostEqual(z["kavra"], 182.4 - kavrama.KAVRAMA_DERINLIGI)
        self.assertAlmostEqual(z["yaklas"], 182.4 + kavrama.YAKLASMA_PAYI)
        self.assertGreaterEqual(z["tasi"], z["yaklas"])

    def test_duraklar_sinir_disi_reddedilir(self):
        with self.assertRaises(gv.GuvenlikHatasi):
            kavrama.kavrama_duraklari((300, -300, 182.4), -90.0)    # r = 424 > 400

    def _olc(self, yan, kapak, parmak_hata, yaw):
        """Parmak ortası kapak ortasından parmak_hata (robot mm) kadar sapmışken yan kameradaki farklar."""
        c_uv = yan.izdusum(kapak)
        f_uv = yan.izdusum(kapak + parmak_hata)
        return f_uv[0] - c_uv[0], f_uv[1] - c_uv[1]

    def test_duzeltme_hatayi_bulur(self):
        yan = yan_kamera()
        kapak = np.array([150.0, -250.0, 182.4])
        yaw = kavrama.yaw_sec(kapak, yan.merkez)
        c = np.r_[kavrama.kapanma_yonu(yaw), 0]
        hata = 2.0 * c + np.array([0, 0, 3.0])
        du, dv = self._olc(yan, kapak, hata, yaw)
        r = kavrama.yaklasma_duzeltmesi(yan, kapak, yaw, du, dv)
        self.assertLess(np.linalg.norm(r["duzeltme"] + hata), 0.05)
        self.assertFalse(r["yeterli"])

    def test_kapali_dongu_yakinsar(self):
        yan = yan_kamera()
        rng = np.random.default_rng(7)
        kapak = np.array([-180.0, -280.0, 182.4])
        yaw = kavrama.yaw_sec(kapak, yan.merkez)
        c = np.r_[kavrama.kapanma_yonu(yaw), 0]
        parmak = kapak + 7.0 * c + np.array([0, 0, -4.0])          # 7 mm: tek adımda kırpılır
        dongu = kavrama.KapaliDongu(yan, kapak, yaw)
        for _ in range(6):
            du, dv = self._olc(yan, kapak, parmak - kapak, yaw)
            durum, d, _ = dongu.adim(du + rng.normal(0, 0.5), dv + rng.normal(0, 0.5))
            if durum != "duzelt":
                break
            parmak = parmak + d
        self.assertEqual(durum, "tamam")
        self.assertLess(abs((parmak - kapak) @ c), 0.8)

    def test_kapali_dongu_supheli_olcumde_durur(self):
        yan = yan_kamera()
        kapak = np.array([0.0, -260.0, 182.4])
        dongu = kavrama.KapaliDongu(yan, kapak, -90.0)
        sonuc = [dongu.adim(200.0, 0.0)[0] for _ in range(5)]      # her seferinde 5 mm, toplam 15'i aşar
        self.assertIn("dur", sonuc)


class OzDenetim(unittest.TestCase):
    def test_masa_etiketi(self):
        ust, yan = geo.Kamera.ust_kamera_json(), yan_kamera()
        P = np.array([-250.0, -350.0, MASA_Z])
        kam = {"ust": ust, "yan": yan}
        iyi = {"ust": tuple(ust.izdusum(P) + 1.0), "yan": tuple(yan.izdusum(P) - 1.5)}
        ok, _ = oz_denetim.masa_etiketi_denetimi(kam, P, iyi)
        self.assertTrue(ok)
        kaymis = dict(iyi, yan=tuple(yan.izdusum(P) + [200.0, 0.0]))   # 15 Aralık'taki gibi 200 px
        ok, ay = oz_denetim.masa_etiketi_denetimi(kam, P, kaymis)
        self.assertFalse(ok)
        self.assertEqual(ay["yan"]["durum"], "kaydi")
        ok, ay = oz_denetim.masa_etiketi_denetimi(kam, P, {"ust": iyi["ust"]})
        self.assertFalse(ok)

    def test_isinma(self):
        """4 mm'lik, 6 dakika zaman sabitli üstel kayma + 0,1 mm gürültü."""
        rng = np.random.default_rng(2)
        iz = oz_denetim.IsinmaIzleyici()
        hazir_t = None
        for t in range(0, 1800, 5):
            d = 1050.0 - 4.0 * (1 - math.exp(-t / 360.0)) + rng.normal(0, 0.1)
            s = iz.ekle(t, d)
            if t < 300:
                self.assertFalse(s["hazir"])
            if s["hazir"] and hazir_t is None:
                hazir_t = t
        self.assertIsNotNone(hazir_t)
        self.assertLess(hazir_t, 1500)

    def test_isinma_zaman_asimi(self):
        iz = oz_denetim.IsinmaIzleyici(zaman_asimi_s=600)
        for t in range(0, 700, 5):
            s = iz.ekle(t, 0.01 * t)          # hiç durulmayan kayma
        self.assertTrue(s["zaman_asimi"])
        self.assertFalse(s["hazir"])


class Etiket(unittest.TestCase):
    def test_katalog_ve_konum(self):
        katalog = etiket.katalog_oku()
        ust = geo.Kamera.ust_kamera_json()
        z = MASA_Z + katalog[1]["kapak_ustu_masadan_mm"] + katalog[1]["etiket_kalinligi_mm"]
        P = np.array([200.0, -230.0, z])
        tespit = [{"id": 1, "merkez": ust.izdusum(P).tolist(), "kenar_px": 26.0},
                  {"id": 7, "merkez": [100.0, 100.0], "kenar_px": 26.0}]
        kaplar, bilinmeyen = etiket.kaplari_konumla(tespit, ust, katalog)
        self.assertEqual(len(kaplar), 1)
        self.assertEqual(bilinmeyen[0]["id"], 7)
        self.assertLess(np.linalg.norm(np.array(kaplar[0]["xyz"]) - P), 0.01)
        self.assertGreater(kaplar[0]["beklenen_kenar_px"], 20)

    def test_alma_sirasi_ve_golge(self):
        kaplar = [{"id": 1, "xyz": [0.0, -200.0, 182.0]},
                  {"id": 2, "xyz": [5.0, -330.0, 182.0]},     # kameraya daha yakın, 1'in önünde
                  {"id": 3, "xyz": [250.0, -250.0, 182.0]}]
        sirali = etiket.alma_sirasi(kaplar, YAN_KONUM)
        self.assertEqual(sirali[0]["id"], 2)
        bir = next(c for c in sirali if c["id"] == 1)
        self.assertEqual(bir["onunde"], [2])
        uc = next(c for c in sirali if c["id"] == 3)
        self.assertEqual(uc["onunde"], [])


if __name__ == "__main__":
    unittest.main()
