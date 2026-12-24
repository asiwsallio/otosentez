# -*- coding: utf-8 -*-
"""Asama 0 testleri: guvenlik kurallari, kuru calistirma karari, yuk siniri, kayitlar. Robot gerekmez.

  python -m unittest discover -s tests -v
"""
import json
import os
import sys
import tempfile
import time
import unittest

KOK = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(KOK, "robot"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_GECICI = tempfile.mkdtemp(prefix="otosentez_test_")
os.environ["BEHER_TASI_LOG"] = os.path.join(_GECICI, "beher_tasi_test.log")   # depodaki loga yazmasin

import beher_tasi as bt      # noqa: E402
import guvenlik as gv        # noqa: E402
import kayit                 # noqa: E402
from sahte_kol import SahteKol   # noqa: E402

bt.time.sleep = lambda s: None    # testlerde bekleme yok
bt.GRIP_PAUSE = 0.0


def duraklar():
    return bt.duraklar((0.0, -265.0), (148.0, -269.0), (200.0, -150.0))


class GuvenlikKurallari(unittest.TestCase):
    def test_erisim_siniri(self):
        self.assertEqual(gv.hedef_sorunlari(0, -265, 100), [])
        self.assertTrue(gv.hedef_sorunlari(300, -300, 100))           # r = 424
        self.assertEqual(gv.hedef_sorunlari(290, -290, 100, max_yaricap=430), [])  # r = 410, 420 ye kadar acilir
        self.assertTrue(gv.hedef_sorunlari(310, -310, 100, max_yaricap=500))       # r = 438 > 420

    def test_taban_ve_z(self):
        self.assertTrue(gv.hedef_sorunlari(50, 50, 100))               # tabana cok yakin
        self.assertTrue(gv.hedef_sorunlari(0, -265, 10))               # MIN_Z alti
        self.assertTrue(gv.hedef_sorunlari(0, -265, 450))              # MAX_Z ustu

    def test_ilk_kalkis_yaricaptan_muaf(self):
        st = [("kalk", "dik kalkis", (420.0, 0.0), 180.0, 50, None),
              ("ust", "ust", (0.0, -265.0), 180.0, 50, None)]
        self.assertEqual(gv.duraklar_sorunlari(st), [])
        st[0] = ("kalk", "dik kalkis", (420.0, 0.0), 5.0, 50, None)
        self.assertTrue(gv.duraklar_sorunlari(st))                     # z kurali yine gecerli

    def test_yuk(self):
        self.assertEqual(gv.yuk_sorunlari(0.277, 0.30), [])
        self.assertTrue(gv.yuk_sorunlari(0.277, 0.37))                 # 15 Aralik: 0.647 kg
        self.assertTrue(gv.yuk_sorunlari(0.0, 0.35))                   # okunamazsa 0.290 varsayilir
        self.assertTrue(gv.yuk_sorunlari(0.277, -0.1))

    def test_izin_sebebi(self):
        self.assertIsNone(gv.izin_sebebi(None))
        self.assertIsNone(gv.izin_sebebi("  x "))
        self.assertEqual(gv.izin_sebebi(" kamera testi "), "kamera testi")


class KuruCalistirmaKarari(unittest.TestCase):
    def setUp(self):
        self.klasor = tempfile.mkdtemp(dir=_GECICI)

    def tasiyici(self, **kol):
        arm = SahteKol(**kol)
        t = bt.Tasiyici(arm, kayit=kayit.KosuKaydi("test", klasor=self.klasor))
        self.assertTrue(t.init())
        return arm, t

    def olaylar(self, t, tur):
        return [o for o in t.kayit.oku() if o["tur"] == tur]

    def test_normal_kosu_gecer(self):
        arm, t = self.tasiyici()
        st = duraklar()
        self.assertTrue(t.guvenli_kontrol(st))
        self.assertIsNone(t.dry_run_skipped)
        self.assertEqual(len(arm.kuru_hareketler), len(st))
        self.assertEqual(arm.hareketler, [])                            # kol hic hareket etmedi
        self.assertEqual(self.olaylar(t, "kuru_calistirma")[0]["sonuc"], "tamam")
        self.assertEqual(len(self.olaylar(t, "on_kontrol")), len(st))

    def test_check_only_yoksa_durur(self):
        arm, t = self.tasiyici(check_modu="yok")
        self.assertFalse(t.guvenli_kontrol(duraklar()))
        self.assertEqual(arm.hareketler, [])
        self.assertEqual(self.olaylar(t, "kuru_calistirma_karari")[0]["karar"], "dur")

    def test_check_only_devreye_girmezse_durur(self):
        arm, t = self.tasiyici(check_modu="devreye_girmez")
        self.assertFalse(t.guvenli_kontrol(duraklar()))

    def test_probe_reddedilirse_durur(self):
        arm, t = self.tasiyici(probe_red=True)
        self.assertFalse(t.guvenli_kontrol(duraklar()))
        self.assertIn("reddediyor", t.dry_run_skipped)
        self.assertEqual(arm.yoklama_sayisi, 3)
        self.assertEqual(arm.hareketler, [])

    def test_gecici_yoklama_reddi_yeniden_denenir(self):
        """24 Aralık 12:35: yoklama iki kez check=24 ile reddedildi, sonraki koşuda geçti."""
        arm, t = self.tasiyici(probe_red=2)
        self.assertTrue(t.guvenli_kontrol(duraklar()))
        self.assertIsNone(t.dry_run_skipped)
        self.assertEqual(arm.yoklama_sayisi, 3)
        self.assertEqual(len(arm.kuru_hareketler), len(duraklar()))     # yollar yine tek tek denetlendi
        self.assertEqual(arm.hareketler, [])

    def test_yoklamada_acil_durdurma_sifirlanmaz(self):
        import beher_tasi as bt
        arm, t = self.tasiyici(probe_red=2)
        t.mudahale = bt.DURDURULDU
        self.assertFalse(t.guvenli_kontrol(duraklar()))
        self.assertEqual(arm.yoklama_sayisi, 1)

    def test_izinle_devam_eder_ve_sebep_kaydedilir(self):
        arm, t = self.tasiyici(check_modu="yok")
        self.assertTrue(t.guvenli_kontrol(duraklar(), kuru_atla="SDK eski, kamera testi"))
        k = self.olaylar(t, "kuru_calistirma_karari")[0]
        self.assertEqual(k["karar"], "izinle_devam")
        self.assertEqual(k["operator_sebebi"], "SDK eski, kamera testi")

    def test_kisa_sebep_izin_sayilmaz(self):
        arm, t = self.tasiyici(check_modu="yok")
        self.assertFalse(t.guvenli_kontrol(duraklar(), kuru_atla="ok"))

    def test_kontrolcu_duragi_reddederse_durur(self):
        arm, t = self.tasiyici(red_poz=(0.0, -265.0, bt.MASA_Z + bt.KAVRAMA_YUKSEKLIGI))
        self.assertFalse(t.guvenli_kontrol(duraklar()))
        self.assertEqual(self.olaylar(t, "kuru_calistirma")[0]["sonuc"], "red")
        self.assertEqual(arm.hareketler, [])

    def test_ik_yoksa_durur(self):
        arm, t = self.tasiyici(ulasilamaz=lambda p: p[0] > 100)
        self.assertFalse(t.guvenli_kontrol(duraklar()))
        self.assertEqual(self.olaylar(t, "on_kontrol")[-1]["sonuc"], "ik_yok")
        self.assertEqual(arm.kuru_hareketler, [])

    def test_calisma_hacmi_disi_robota_gitmez(self):
        arm, t = self.tasiyici()
        st = bt.duraklar((0.0, -265.0), (300.0, -300.0), (200.0, -150.0))   # hedef r = 424
        self.assertFalse(t.guvenli_kontrol(st))
        self.assertEqual(arm.kuru_hareketler, [])
        self.assertEqual(self.olaylar(t, "calisma_hacmi")[0]["sonuc"], "red")


class YukSiniri(unittest.TestCase):
    def setUp(self):
        self.klasor = tempfile.mkdtemp(dir=_GECICI)

    def test_asimda_kosu_baslamaz(self):
        arm = SahteKol(takim_kg=0.277)
        t = bt.Tasiyici(arm, kayit=kayit.KosuKaydi("test", klasor=self.klasor))
        t.init()
        self.assertFalse(t.run(duraklar(), with_object=True, yuk_kg=0.37))
        self.assertEqual(arm.hareketler, [])
        self.assertEqual(arm.tutucu, [])

    def test_izinle_kosar_ve_yuk_geri_alinir(self):
        arm = SahteKol(takim_kg=0.277)
        t = bt.Tasiyici(arm, kayit=kayit.KosuKaydi("test", klasor=self.klasor))
        t.init()
        t.yuk_izni = "kisa sureli kaldirma testi"
        self.assertTrue(t.run(duraklar(), with_object=True, yuk_kg=0.37))
        self.assertAlmostEqual(arm.yukler[0], 0.647)
        self.assertAlmostEqual(arm.yukler[-1], 0.277)
        self.assertEqual(len(arm.hareketler), len(duraklar()))

    def test_sinir_icinde_kosar(self):
        arm = SahteKol(takim_kg=0.277)
        t = bt.Tasiyici(arm)
        t.init()
        self.assertTrue(t.run(duraklar(), with_object=True, yuk_kg=0.20))
        self.assertEqual(arm.tutucu, ["ac", "kapat", "ac"])

    def test_payload_dogrudan_cagrilsa_da_engellenir(self):
        arm = SahteKol(takim_kg=0.277)
        t = bt.Tasiyici(arm)
        t.init()
        with self.assertRaises(gv.GuvenlikHatasi):
            t.payload(0.40)
        self.assertEqual(arm.yukler, [])


class Kayitlar(unittest.TestCase):
    def setUp(self):
        self.kok = tempfile.mkdtemp(dir=_GECICI)

    def test_kosu_kaydi_jsonl(self):
        k = kayit.KosuKaydi("deneme_betigi", klasor=self.kok, ek={"mod": "kontrol"})
        k.olay("komut", x=1.5, y=(2, 3))
        satirlar = k.oku()
        self.assertEqual(satirlar[0]["tur"], "kosu_basladi")
        self.assertEqual(satirlar[0]["mod"], "kontrol")
        self.assertEqual(satirlar[1]["y"], [2, 3])

    def test_deneme_kaydi_semaya_uyar(self):
        d = kayit.DenemeKaydi(kosu_id="k1", kok=self.kok, tarih="2026-12-18")
        yazilan = {}
        d.goruntu_ekle("once", "yan", b"veri", lambda yol, v: yazilan.__setitem__(yol, v))
        d.goruntu_ekle("kaldirma_sonrasi", "ust_derinlik", b"d", lambda yol, v: yazilan.__setitem__(yol, v))
        d.algilama = {"etiket_id": 7, "konum_mm": [100.0, -250.0, 60.0], "cap_mm": 31.0, "boy_mm": 95.0}
        d.hesaplanan = {"kavrama_poz": [100.0, -250.0, 55.0, 180, 0, -90], "bilek_derece": -90}
        d.uygulanan = {"son_poz": [100.4, -250.2, 55.1, 180, 0, -90], "duzeltmeler_mm": [[0.4, -0.2, 0.1]]}
        d.olculen_hata = {"x": 0.4, "y": -0.2, "z": 0.1}
        d.guvenlik = {"kuru_calistirma": "tamam", "hata_kodlari": []}
        d.sonuc_belirle("basari")
        yol = d.kaydet()
        k = json.load(open(yol, encoding="utf-8"))
        self.assertEqual(kayit.sema_sorunlari(k), [])
        self.assertEqual(k["goruntuler"]["once"]["yan"], "once_yan.png")
        self.assertEqual(k["goruntuler"]["kaldirma_sonrasi"]["ust_derinlik"], "kaldirma_sonrasi_ust_derinlik.npy")
        dizin = os.path.join(self.kok, "denemeler.jsonl")
        self.assertEqual(json.loads(open(dizin, encoding="utf-8").readline())["sonuc"], "basari")

    def test_gecersiz_degerler_reddedilir(self):
        d = kayit.DenemeKaydi(kok=self.kok)
        with self.assertRaises(ValueError):
            d.sonuc_belirle("belki")
        with self.assertRaises(ValueError):
            d.goruntu_ekle("sonsuz", "yan", b"", lambda *a: None)
        d.olculen_hata = {"x": 1.0}
        with self.assertRaises(ValueError):
            d.kaydet()

    def test_insan_duzeltmesi(self):
        d = kayit.DenemeKaydi(kok=self.kok)
        d.sonuc_belirle("basari")
        yol = d.kaydet()
        k = kayit.sonuc_duzelt(yol, "kayma", "kap parmaklarda kaydi, gozle goruldu")
        self.assertEqual(k["sonuc"]["kaynak"], "insan")
        self.assertEqual(k["sonuc_gecmisi"][0]["etiket"], "basari")


if __name__ == "__main__":
    unittest.main()
