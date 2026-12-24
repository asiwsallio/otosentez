"""Başlangıç konumu (initial position) testleri: güvenli yol, bilek turu, reddetme halleri, kolun yan kameradaki gölgesi.

Robot ve kamera gerekmez. Çalıştırma: python -m unittest discover -s tests
"""
import importlib.util
import math
import os
import sys
import tempfile
import unittest

import numpy as np

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(KOK, "robot"))
sys.path.insert(0, os.path.join(KOK, "kalibrasyon"))
sys.path.insert(0, os.path.join(KOK, "tests"))
os.environ.setdefault("BEHER_TASI_LOG", os.path.join(tempfile.mkdtemp(), "test.log"))

import baslangic as bas  # noqa: E402
import beher_tasi as bt  # noqa: E402
import guvenlik as gv  # noqa: E402
import sahte_kol as sk  # noqa: E402

CV2 = importlib.util.find_spec("cv2") is not None
bt.time.sleep = lambda s: None
bt.log = lambda *a: None
BIRAKMA = (-213.0, -115.0)


def tasiyici(poz=None, **kw):
    kol = sk.SahteKol(**kw)
    if poz is None:
        kol.baslangica_koy()
    else:
        kol.konum = list(poz)
    t = bt.Tasiyici(kol)
    assert t.init()
    return kol, t


class Yol(unittest.TestCase):
    def _izle(self, st, kol):
        """Yolu gider; her parçada taban uzaklığı, yükseklik ve bilek adımı denetlenir."""
        for s in st:
            a = kol.konum[:3]
            kol.set_position(x=s[2][0], y=s[2][1], z=s[3], yaw=s[6])
            self.assertGreaterEqual(gv.parca_yaricapi(a, s[2]), gv.MIN_YARICAP)
            if math.dist(a[:2], s[2]) > 1.0:
                self.assertGreaterEqual(min(a[2], s[3]), bas.SEYAHAT_Z)      # alçakta yana gidilmez
        self.assertLessEqual(kol.en_buyuk_donus, bas.YAW_ADIMI + 0.1)

    def test_iki_sayisal_ornek(self):
        """Bulunan tehlikeler: düz çizgi bırakma yerinden 52 mm, eski parktan 108 mm tabana yaklaşıyordu."""
        self.assertAlmostEqual(gv.parca_yaricapi(BIRAKMA, bas.TCP[:2]), 52.0, delta=1.5)
        self.assertAlmostEqual(gv.parca_yaricapi(bas.TCP[:2], (0.0, -130.0)), 108.0, delta=1.5)

    def test_gidis_ve_donus_butun_is_alaninda(self):
        """Her yere gidip dönünce eklemler başlangıçtakiyle aynı: bilek sarılmaz."""
        n = 0
        for x in range(-360, 361, 45):
            for y in range(-360, 61, 45):
                if not 130.0 < math.hypot(x, y) < 390.0:
                    continue
                for yaw in (-180.0, -169.0, -104.0, 0.0):
                    kol = sk.SahteKol()
                    kol.baslangica_koy()
                    self._izle(bas.cikis((x, y), 231.0, yaw, 100.0, 25.0), kol)
                    self.assertAlmostEqual(sk._sar(kol.konum[5] - yaw), 0.0, places=6)
                    self._izle(bas.donus((x, y), 231.0, yaw, 100.0, 25.0), kol)
                    self.assertIsNone(bas.konum_farki(kol.konum, kol.eklem), (x, y, yaw))
                    n += 1
        self.assertGreater(n, 200)

    def test_parca_denetimi_duz_cizgiyi_reddeder(self):
        kol, t = tasiyici([*BIRAKMA, 231.0, 180.0, 0.0, -90.0])
        st = [("git", "duz", bas.TCP[:2], 231.0, 50.0, None, 0.0)]
        self.assertFalse(t.guvenli_kontrol(st))
        self.assertEqual(kol.kuru_hareketler, [])
        kol, t = tasiyici([60.0, 40.0, 231.0, 180.0, 0.0, -90.0])            # sınırın içinden dışarı çıkılabilir
        self.assertTrue(t.guvenli_kontrol([("git", "disari", (150.0, 100.0), 231.0, 50.0, None, 0.0)]))


class BaslangicaGit(unittest.TestCase):
    def test_birakma_yerinden(self):
        kol, t = tasiyici([*BIRAKMA, 175.0, 180.0, 0.0, -169.0])
        self.assertIsNone(t.baslangica_git(50.0, 25.0))
        self.assertIsNone(t.baslangicta_mi())
        self.assertEqual(kol.hareketler[0], (*BIRAKMA, bas.SEYAHAT_Z))        # önce dik yukarı
        self.assertEqual(kol.hareketler[-2][:2], bas.TCP[:2])                 # en son dik aşağı
        self.assertEqual(kol.hareketler[-1], bas.TCP)

    def test_sarilmis_bilek_geri_acilir(self):
        """23 Aralık'taki gibi J6 -270'te kalmışsa dönüş onu açar, üstüne bir tur bindirmez."""
        kol, t = tasiyici([0.0, -260.0, 230.0, 180.0, 0.0, -180.0])
        kol.eklem[5] = -270.0
        self.assertIsNone(t.baslangica_git(50.0, 25.0))
        self.assertLess(abs(kol.eklem[5]), 1.0)
        self.assertLessEqual(kol.en_buyuk_donus, 90.1)

    def test_tcp_ayni_eklem_farkliysa_baslangic_sayilmaz(self):
        kol, t = tasiyici()
        self.assertIsNone(t.baslangicta_mi())
        kol.eklem[5] = 360.0
        self.assertIn("J6", t.baslangicta_mi())

    def test_kayit_farkliysa_kol_oynamaz(self):
        for ip in ((0, [0.0, 9.93, 31.8, 0.0, 25.0, 0.0, 0.0]), (1, [0.0] * 7), (0, None)):
            kol, t = tasiyici([*BIRAKMA, 231.0, 180.0, 0.0, -169.0])
            kol.initial_point = ip
            self.assertIn("initial position", t.baslangica_git(50.0, 25.0))
            self.assertEqual(kol.hareketler + kol.kuru_hareketler, [])

    def test_ters_bilek_ve_egik_tutucu_reddedilir(self):
        kol, t = tasiyici([*BIRAKMA, 231.0, 180.0, 0.0, -169.0])
        kol.eklem[3] = 180.0
        self.assertIn("bilek", t.baslangica_git(50.0, 25.0))
        kol, t = tasiyici([*BIRAKMA, 231.0, 150.0, 0.0, -169.0])
        self.assertIn("dik", t.baslangica_git(50.0, 25.0))
        self.assertEqual(kol.hareketler, [])

    def test_gecici_hiz_hatasi_eskisi_gibi_kurtarilir(self):
        """Kod 24 (hız) çarpışma değildir: hareket yarım hızla bir kez tekrarlanır, yol sürer."""
        sayac = {"n": 0}

        def hata(k, h):
            sayac["n"] += 1
            return 24 if sayac["n"] == 2 else None

        kol, t = tasiyici([*BIRAKMA, 175.0, 180.0, 0.0, -169.0], hata_ani=hata)
        t.carpismada_dur = True
        self.assertIsNone(t.baslangica_git(50.0, 25.0))
        self.assertIsNone(t.engel())

    def test_carpismadan_sonra_kendiliginden_gitmez(self):
        kol, t = tasiyici([*BIRAKMA, 175.0, 180.0, 0.0, -169.0],
                          hata_ani=lambda k, h: 31 if h[2] < 120.0 else None)
        t.carpismada_dur = True
        self.assertIn("31", t.baslangica_git(50.0, 25.0))                    # inerken çarptı: durur
        n = len(kol.hareketler)
        kol.clean_error()
        self.assertIsNotNone(t.engel())                                      # hata temizlense de
        self.assertIsNotNone(t.duraklari_git([("x", "x", BIRAKMA, 230.0, 20.0, None, 0.0)]))
        self.assertEqual(len(kol.hareketler), n)


@unittest.skipUnless(CV2, "adim.py cv2 ister")
class AdimBaslangic(unittest.TestCase):
    POZ = [*BIRAKMA, 231.0, 180.0, 0.0, -169.0]

    def test_tutucuya_bakilmadan_gitmez(self):
        import adim
        kol, t = tasiyici(self.POZ)
        self.assertIn("--tutucu-bos", adim.baslangica(t, False, 20.0, sise_denetle=lambda: None))
        self.assertEqual(kol.hareketler, [])
        self.assertIsNone(adim.baslangica(t, True, 20.0, sise_denetle=lambda: None))
        self.assertIsNone(t.baslangicta_mi())

    def test_yakinda_sise_varsa_gitmez(self):
        import adim
        kol, t = tasiyici(self.POZ)
        s = adim.baslangica(t, True, 20.0, sise_denetle=lambda: bas.sise_engeli((230.0, -60.0)))
        self.assertIn("yakin", s)
        self.assertEqual(kol.hareketler + kol.kuru_hareketler, [])

    def test_yuk_kalintisi_sifirlanir(self):
        """Önceki koşu şişeyi tutarken durduysa kontrolcüde 0,49 kg kalır; operatör 'boş' deyince 0,277'ye döner."""
        import adim
        kol, t = tasiyici(self.POZ, takim_kg=0.4915)
        self.assertIsNotNone(t.yuk_kalintisi())
        self.assertIsNotNone(adim.baslangica(t, False, 20.0, sise_denetle=lambda: None))
        self.assertEqual(kol.yukler, [])
        self.assertIsNone(adim.baslangica(t, True, 20.0, sise_denetle=lambda: None))
        self.assertAlmostEqual(kol.yukler[0], bas.TAKIM_KG)


@unittest.skipUnless(CV2, "cv2 yok")
class KolGolgesi(unittest.TestCase):
    """Kol başlangıçtayken yan kameranın önünü nerede kapatıyor (iki_kamera.json'daki gerçek kamerayla)."""

    def setUp(self):
        import kameralar as km
        self.ust, self.yan, _ = km.yukle()

    def _cevre(self, x, y):
        import sise_bul
        return sise_bul.kapak_cevresi((x, y, 182.0), self.yan, 15.5, 10.5)

    def test_is_alani_acik_arkasi_kapali(self):
        for x, y in ((174.7, -319.3), (60.0, -160.0), (0.0, -200.0), (-150.0, -250.0), (300.0, -150.0)):
            self.assertFalse(bas.kol_ortuyor(self.yan, self._cevre(x, y)), (x, y))
        for x, y in ((320.0, -60.0), (260.0, 0.0)):                          # tutucunun arkası
            self.assertTrue(bas.kol_ortuyor(self.yan, self._cevre(x, y)), (x, y))

    def test_ortulen_sise_yanlis_olculmez(self):
        """Kapak kolun arkasındaysa yan ölçüm yapılmaz, bu söylenir; konum üst kameradan gelir."""
        import etiket
        import masa_damalari as md
        import sentetik as sn
        import sise_bul
        cfg, xyz = md.oku(), np.array([320.0, -60.0, 182.6])
        k = {"ust": sn.isle(self.ust, cfg, sise={"xyz": xyz}),
             "yan": sn.isle(self.yan, cfg, sise={"xyz": xyz}, kol=(bas.kol_maskesi(self.yan), True))}
        b = sise_bul.bul(k, self.ust, self.yan, etiket.katalog_oku(), ortuyor=bas.kol_ortuyor)
        self.assertIsNone(b["sorun"])
        self.assertTrue(b["kol_ortuyor"])
        self.assertIn("kol yan kameranın önünde", b["uyari"])
        self.assertLess(np.linalg.norm(np.array(b["xyz"])[:2] - xyz[:2]), 1.5)

    def test_kolun_yerinde_parmak_aranmaz(self):
        """Başlangıç karesinde kolun kapladığı yerden kol çekilince koyu arka plan çıkar: parmak sanılmamalı."""
        import kavrama
        import masa_damalari as md
        import sentetik as sn
        import sise_bul
        cfg, xyz = md.oku(), np.array([60.0, -140.0, 182.6])
        yaw = kavrama.yaw_sec(xyz, self.yan.merkez)
        maske = bas.kol_maskesi(self.yan)
        arka = sn.isle(self.yan, cfg, sise={"xyz": xyz}, kol=(maske, False))
        img = sn.isle(self.yan, cfg, sise={"xyz": xyz}, parmak={"tcp": xyz + [0, 0, 30], "yaw": yaw}, seed=1)
        self.assertIsNone(sise_bul.parmaklar(img, self.yan, xyz + [0, 0, 30], yaw, arka=arka, gecersiz=maske))
        self.assertIn("kol", sise_bul.parmaklar.son_sebep)


if __name__ == "__main__":
    unittest.main()
