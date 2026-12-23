#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Yapilandirilmis kayit (Asama 0): koşu olaylari ve kavrama denemeleri.

1. KosuKaydi: her betik calismasi icin bir JSONL dosyasi. Her satir bir olay:
   hareket hedefi, IK sonucu, kuru calistirma sonucu, hata kodlari, tutucu, yuk.
   Dosya: robot/kayitlar/<tarih>/<saat>_<betik>.jsonl

2. DenemeKaydi: her kavrama denemesi icin bir klasor ve deneme.json; butun denemeler
   veri/denemeler/denemeler.jsonl dizininde listelenir. Asama 4'teki ogrenme ve
   modeller bu kayda dayanacak. Alanlar (rapordaki sema):
     kimlik        deneme_id, zaman, git_surumu, kalibrasyon_surumu
     goruntuler    {an: {kamera: dosya_adi}}  anlar: once, yaklasma, kavra_once, kapali, kaldirma_sonrasi, sonra
     algilama      kap/etiket piksel konumu, 3B konum, cap, boy, etiket kimligi
     hesaplanan    planlanan kavrama pozu, bilek acisi, komsu boslugu
     uygulanan     kapali dongu duzeltmeleri, son poz, eklem acilari, tutucu komutu
     olculen_hata  yan kamerayla parmak-kapak farki {x, y, z} mm
     guvenlik      kuru calistirma sonucu, hata ve uyari kodlari
     sonuc         basari | kayma | iska | carpisma | iptal | dogrulanmadi  (+ kaynak: otomatik/insan)

Goruntuler git deposuna GIRMEZ (.gitignore) ve GitHub'a yuklenmez: yan kamera
laboratuvardaki insanlari da gorebilir.

Bu modul yalniz standart kutuphaneyi kullanir; goruntu yazmak isteyen cagiran,
kendi kaydetme fonksiyonunu verir (ornegin cv2.imwrite).
"""
import datetime as _dt
import json
import os
import subprocess
import uuid

KOK = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
KOSU_KLASORU = os.path.join(KOK, "robot", "kayitlar")
DENEME_KLASORU = os.path.join(KOK, "veri", "denemeler")

SEMA_SURUMU = 1
SONUCLAR = ("basari", "kayma", "iska", "carpisma", "iptal", "dogrulanmadi")
SONUC_KAYNAKLARI = ("otomatik", "insan")
ANLAR = ("once", "yaklasma", "kavra_once", "kapali", "kaldirma_sonrasi", "sonra")
KAMERALAR = ("ust_renk", "ust_derinlik", "yan")
ZORUNLU_ALANLAR = ("sema_surumu", "deneme_id", "zaman", "git_surumu", "kalibrasyon_surumu", "goruntuler",
                   "algilama", "hesaplanan", "uygulanan", "olculen_hata", "guvenlik", "sonuc")


def _simdi():
    return _dt.datetime.now().astimezone().isoformat(timespec="milliseconds")


def _json_uygun(v):
    """numpy sayilari, tuple vb. JSON'a cevrilebilir hale getirir."""
    if isinstance(v, dict):
        return {str(k): _json_uygun(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_uygun(x) for x in v]
    if hasattr(v, "tolist"):
        return v.tolist()
    if hasattr(v, "item"):
        return v.item()
    return v


def git_surumu():
    try:
        out = subprocess.run(["git", "-C", KOK, "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, timeout=5)
        surum = out.stdout.strip() or "bilinmiyor"
        kirli = subprocess.run(["git", "-C", KOK, "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=5).stdout.strip()
        return surum + ("+degisik" if kirli else "")
    except Exception:
        return "bilinmiyor"


class KosuKaydi:
    """Bir betik calismasinin olay kaydi (JSONL, satir basina bir olay)."""

    def __init__(self, betik, klasor=None, ek=None):
        simdi = _dt.datetime.now()
        klasor = klasor or os.path.join(KOSU_KLASORU, simdi.strftime("%Y-%m-%d"))
        os.makedirs(klasor, exist_ok=True)
        self.kosu_id = "{}_{}_{}".format(simdi.strftime("%H%M%S"), betik, uuid.uuid4().hex[:4])
        self.yol = os.path.join(klasor, self.kosu_id + ".jsonl")
        self.olay("kosu_basladi", betik=betik, git_surumu=git_surumu(), **(ek or {}))

    def olay(self, tur, **veri):
        satir = {"zaman": _simdi(), "kosu_id": self.kosu_id, "tur": tur}
        satir.update(_json_uygun(veri))
        with open(self.yol, "a", encoding="utf-8") as f:
            f.write(json.dumps(satir, ensure_ascii=False) + "\n")
        return satir

    def oku(self):
        with open(self.yol, encoding="utf-8") as f:
            return [json.loads(s) for s in f if s.strip()]


def kalibrasyon_surumu(yol=None):
    """kalibrasyon.json'un degistirilme zamani ve boyutu: hangi kalibrasyonla calisildigini ayirt etmeye yeter."""
    yol = yol or os.path.join(KOK, "kalibrasyon", "kalibrasyon.json")
    try:
        st = os.stat(yol)
        return "{}:{}".format(_dt.datetime.fromtimestamp(st.st_mtime).strftime("%Y%m%d-%H%M%S"), st.st_size)
    except OSError:
        return "yok"


def sema_sorunlari(kayit):
    """Bir deneme kaydinin semaya uyup uymadigini denetler (bos liste = uygun)."""
    s = []
    for a in ZORUNLU_ALANLAR:
        if a not in kayit:
            s.append("eksik alan: " + a)
    if s:
        return s
    if kayit["sema_surumu"] != SEMA_SURUMU:
        s.append("sema surumu {} (beklenen {})".format(kayit["sema_surumu"], SEMA_SURUMU))
    for an, kameralar in kayit["goruntuler"].items():
        if an not in ANLAR:
            s.append("bilinmeyen an: " + str(an))
        for kam in kameralar:
            if kam not in KAMERALAR:
                s.append("bilinmeyen kamera: " + str(kam))
    sonuc = kayit["sonuc"]
    if sonuc is not None:
        if sonuc.get("etiket") not in SONUCLAR:
            s.append("gecersiz sonuc etiketi: {}".format(sonuc.get("etiket")))
        if sonuc.get("kaynak") not in SONUC_KAYNAKLARI:
            s.append("gecersiz sonuc kaynagi: {}".format(sonuc.get("kaynak")))
    hata = kayit["olculen_hata"]
    if hata is not None and not all(k in hata for k in ("x", "y", "z")):
        s.append("olculen_hata x, y, z icermeli")
    return s


class DenemeKaydi:
    """Tek bir kavrama denemesi. Adim adim doldurulur, sonunda kaydet() ile yazilir.

        d = DenemeKaydi(kosu_id=k.kosu_id)
        d.goruntu_ekle("once", "yan", kare, cv2.imwrite)
        d.algilama = {...}; d.hesaplanan = {...}; d.uygulanan = {...}
        d.olculen_hata = {"x": 0.4, "y": -0.2, "z": 1.1}
        d.sonuc_belirle("basari")
        d.kaydet()
    """

    def __init__(self, kosu_id=None, kok=None, tarih=None):
        self.kok = kok or DENEME_KLASORU
        tarih = tarih or _dt.date.today().isoformat()
        self.deneme_id = "{}_{}".format(_dt.datetime.now().strftime("%H%M%S"), uuid.uuid4().hex[:6])
        self.klasor = os.path.join(self.kok, tarih, self.deneme_id)
        self.kosu_id = kosu_id
        self.zaman = _simdi()
        self.goruntuler = {}
        self.algilama = {}
        self.hesaplanan = {}
        self.uygulanan = {}
        self.olculen_hata = None
        self.guvenlik = {}
        self.sonuc = None
        self.notlar = ""

    def goruntu_ekle(self, an, kamera, veri, yazici):
        """yazici(yol, veri) goruntuyu diske yazar (ornegin cv2.imwrite). Dosya adi kayda girer."""
        if an not in ANLAR:
            raise ValueError("bilinmeyen an: {} (gecerli: {})".format(an, ", ".join(ANLAR)))
        if kamera not in KAMERALAR:
            raise ValueError("bilinmeyen kamera: {} (gecerli: {})".format(kamera, ", ".join(KAMERALAR)))
        os.makedirs(self.klasor, exist_ok=True)
        uzanti = ".png" if kamera != "ust_derinlik" else ".npy"
        ad = "{}_{}{}".format(an, kamera, uzanti)
        yazici(os.path.join(self.klasor, ad), veri)
        self.goruntuler.setdefault(an, {})[kamera] = ad
        return ad

    def sonuc_belirle(self, etiket, kaynak="otomatik", aciklama=""):
        if etiket not in SONUCLAR:
            raise ValueError("gecersiz sonuc: {} (gecerli: {})".format(etiket, ", ".join(SONUCLAR)))
        if kaynak not in SONUC_KAYNAKLARI:
            raise ValueError("gecersiz kaynak: {}".format(kaynak))
        self.sonuc = {"etiket": etiket, "kaynak": kaynak, "aciklama": aciklama}

    def sozluk(self):
        return _json_uygun({
            "sema_surumu": SEMA_SURUMU,
            "deneme_id": self.deneme_id,
            "kosu_id": self.kosu_id,
            "zaman": self.zaman,
            "git_surumu": git_surumu(),
            "kalibrasyon_surumu": kalibrasyon_surumu(),
            "goruntuler": self.goruntuler,
            "algilama": self.algilama,
            "hesaplanan": self.hesaplanan,
            "uygulanan": self.uygulanan,
            "olculen_hata": self.olculen_hata,
            "guvenlik": self.guvenlik,
            "sonuc": self.sonuc,
            "notlar": self.notlar,
        })

    def kaydet(self):
        k = self.sozluk()
        sorunlar = sema_sorunlari(k)
        if sorunlar:
            raise ValueError("deneme kaydi semaya uymuyor: " + "; ".join(sorunlar))
        os.makedirs(self.klasor, exist_ok=True)
        yol = os.path.join(self.klasor, "deneme.json")
        with open(yol, "w", encoding="utf-8") as f:
            json.dump(k, f, ensure_ascii=False, indent=2)
        dizin = os.path.join(self.kok, "denemeler.jsonl")
        ozet = {"deneme_id": self.deneme_id, "zaman": self.zaman, "klasor": os.path.relpath(self.klasor, self.kok),
                "sonuc": (self.sonuc or {}).get("etiket"), "olculen_hata": self.olculen_hata}
        with open(dizin, "a", encoding="utf-8") as f:
            f.write(json.dumps(_json_uygun(ozet), ensure_ascii=False) + "\n")
        return yol


def sonuc_duzelt(deneme_json_yolu, etiket, aciklama=""):
    """Insanin otomatik sonucu duzeltmesi: deneme.json'a 'insan' kaynakli sonucu yazar, eskisini saklar."""
    with open(deneme_json_yolu, encoding="utf-8") as f:
        k = json.load(f)
    if etiket not in SONUCLAR:
        raise ValueError("gecersiz sonuc: {}".format(etiket))
    k.setdefault("sonuc_gecmisi", []).append(k.get("sonuc"))
    k["sonuc"] = {"etiket": etiket, "kaynak": "insan", "aciklama": aciklama}
    with open(deneme_json_yolu, "w", encoding="utf-8") as f:
        json.dump(k, f, ensure_ascii=False, indent=2)
    return k
