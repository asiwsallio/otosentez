"""Kendi kendine kavrama denemesi döngüsü: şişeyi bul, planla, dene, fotoğrafla, kaydet, hatayı incele.

  python robot/deneme_dongusu.py                       KOL HAREKET ETMEZ
      İki kameradan kare alır, kalibrasyonu damalarla denetler, şişeyi bulur, planı yazar.

  python robot/deneme_dongusu.py --calistir [--n 3] [--kaldir --kg 0.27 [--yuk-asimi-izni "SEBEP"]]
      KOL HAREKET EDER. Her deneme kolun başlangıç konumundan (Studio'daki "initial position",
      robot/baslangic.py) başlar ve orada biter; fotoğraflar orada çekilir. Kol orada değilse
      önce oraya gider (tutucu boş görünmüyorsa gitmez, sebebini yazar). Her deneme:
        1. iki kameradan kare, şişeyi bul (kapaktaki etiket ya da mavi kapak; yan kamerayla yükseklik)
        2. yaw'ı ve durakları hesapla (kavrama.py), bütün durakları ön kontrol + kuru çalıştırma
        3. tutucu aç, dik yukarı, kabın üstüne, yaklaşma durağına (parmak ucu kapağın 30 mm üstü)
        4. yan kamerada parmaklar ve kapak: kapanma yönü ve yükseklik hatası; parmaklar
           görünürse en fazla 4 küçük düzeltme (her biri önce kuru çalıştırmadan geçer)
        5. kavrama yüksekliğine in, fotoğraf, kapat, fotoğraf
        6. --kaldir verildiyse: yükü bildir, 20 mm kaldır, fotoğraf; kapak beklenen kadar kalktı mı?
           sonra yerine koy, aç. Verilmezse kaldırmadan açar; sonuç 'doğrulanmadı' olur.
        7. kabın üstüne çekil, önden dolaşıp başlangıç konumuna dön, son fotoğraf, şişe yerinde mi
        8. kayıt (veri/denemeler/<tarih>/<deneme_id>/), sebep ve ölçülen hatalar
        9. ölçülen sistematik kaçıklığın yarısı kalibrasyon düzeltmesine eklenir
           (kalibrasyon/duzeltme.json; adım en fazla 1,5 mm, toplam en fazla 5 mm)
      --hedef X Y | --hedef sag-alt (--kaldir ile): kalkış yan kamerada doğrulanırsa şişe taşıma
      yüksekliğinde hedefe götürülüp bırakılır, koşu biter; doğrulanmazsa eski yerine konur.
      sag-alt = SAĞ damanın robota yakın sağ iç köşesi (kimlik 53).
      Olmazsa (şişe kalkmadı, kaydı, ölçülemedi, kuru çalıştırma reddetti, kare gelmedi): kol
      başlangıca kendisi döner, taze kareyle şişeyi yeniden bulur ve dener (en fazla --n).
      Dur, kol başlangıçta: üst üste 2 başarısız deneme; şişe bulunamadı, iki kamera uyuşmadı ya da
      şişe başlangıç konumuna çok yakın; kalibrasyon denetimi 3 px'i geçti.
      Dur, KOL OLDUĞU YERDE: çarpışma (31/35), acil durdurma, kontrolcü hatası ya da tutucu şişeyi hâlâ
      tutuyor olabilir. Kol kendiliğinden dönmez; bakıp şunu çalıştırın:
        python robot/adim.py baslangic --tutucu-bos

Kod değişikliği betik tarafından yapılmaz: kayıtları bir insan ya da bir Claude oturumu okur
ve düzeltir. Güvenlik sınırları (guvenlik.py), hız sınırları ve kuru çalıştırma kuralı
hiçbir düzeltmeyle gevşetilmez.

Durum: 23 Aralık'ta robotta ilk şişe kapağından tutulup 2 cm kaldırıldı. Başlangıç konumundan başlama,
oraya dönüş ve kendiliğinden yeniden deneme sahte kolla test edildi; robotta DENENMEDİ.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "kalibrasyon"))

import baslangic as bas  # noqa: E402
import etiket  # noqa: E402
import geometri as geo  # noqa: E402
import guvenlik as gv  # noqa: E402
import kameralar as km  # noqa: E402
import kavrama  # noqa: E402
import sise_bul  # noqa: E402
import yan_kamera as yk  # noqa: E402

KOK = HERE.parent
DUZELTME_JSON = KOK / "kalibrasyon" / "duzeltme.json"

GECIS_HIZI = 100.0           # bos tutucuyla gecis (operator istegi, 23 Aralik; once 25)
TASIMA_HIZI = 50.0           # sise tutulurken yatay
TASIMA_IVME = 100.0          # mm/s2: kapagindan asili sise sallanmasin
BIRAKMA_PAYI = 3.0           # mm: masa ~2,4 mm egri; sise masaya bastirilmadan birakilir
INIS_HIZI = 25.0
KAVRAMA_HIZI = 10.0
TASIMA_Z = 230.0
KALKIS_BASARI = 0.6          # kapak beklenen kalkışın en az bu kadarını gösterirse tutuyor
KALKIS_ISKA = 0.2            # bundan azsa şişe masada kaldı
DUZ_KAZANC = 0.5
DUZ_ADIM = 1.5
DUZ_TOPLAM = 5.0
MAX_ARDISIK_HATA = 2
SISE_KAYMA_DUR = 10.0
SAG_ALT_KOSE = 53            # --hedef sag-alt
KAPANMA_PAYI = 2.5           # parmaklar kapaktan bu kadar kaçıkta hâlâ tutar (README §4)
DONUS_KOMUTU = "python robot/adim.py baslangic --tutucu-bos"


# --- kalibrasyon düzeltmesi -------------------------------------------------------
def duzeltme_oku(yol=DUZELTME_JSON):
    if Path(yol).exists():
        return json.loads(Path(yol).read_text(encoding="utf-8"))
    return {"dx": 0.0, "dy": 0.0, "dz": 0.0, "gecmis": []}


def duzeltme_guncelle(d, olcum_xyz, kaynak, yol=DUZELTME_JSON, yaz=True):
    """Ölçülen sistematik kaçıklığın DUZ_KAZANC kadarını ekler; adım ve toplam sınırlı. Yeni sözlük döner."""
    a = np.clip(DUZ_KAZANC * np.asarray(olcum_xyz, float), -DUZ_ADIM, DUZ_ADIM)
    yeni = np.array([d["dx"], d["dy"], d["dz"]]) + a
    n = np.linalg.norm(yeni)
    if n > DUZ_TOPLAM:
        yeni *= DUZ_TOPLAM / n
    out = dict(d, dx=float(yeni[0]), dy=float(yeni[1]), dz=float(yeni[2]))
    out["gecmis"] = list(d.get("gecmis", []))[-49:] + [
        {"zaman": time.strftime("%Y-%m-%d %H:%M:%S"), "olcum": [round(float(v), 2) for v in olcum_xyz],
         "eklenen": [round(float(v), 2) for v in a], "kaynak": kaynak}]
    if yaz:
        Path(yol).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


# --- plan ---------------------------------------------------------------------------
def hedef_coz(deger, cfg=None):
    """--hedef: ['sag-alt'] ya da ['X', 'Y'] -> (x, y) mm; None -> None."""
    if deger is None:
        return None
    if len(deger) == 1 and deger[0] == "sag-alt":
        import masa_damalari as md
        k = md.kose_robot(cfg or md.oku(), "SAG", [SAG_ALT_KOSE])[0]
        return float(k[0]), float(k[1])
    if len(deger) == 2:
        return float(deger[0]), float(deger[1])
    raise ValueError("--hedef: 'sag-alt' ya da iki sayı (X Y)")


def tasima_duraklari(st, hedef, tasima_z=TASIMA_Z):
    """Kaldırılmış şişeyi hedefe götüren duraklar; yükseklikler kavrama durağından."""
    s = {d[0]: d for d in st}
    yaw, xy, z = s["kavra"][6], s["kavra"][2], s["kavra"][3]
    ust = max(tasima_z, s["ust"][3])
    yol = bas.yatay_yol(xy, hedef, ust, yaw, yaw, TASIMA_HIZI, "tasi_ara")   # tabana yakın geçecekse önden dolaşır
    return [("tasi", "tasima yuksekligi", xy, ust, INIS_HIZI, None, yaw)] + yol[:-1] + [
            ("hedef_ust", "hedefin ustu", tuple(hedef), ust, TASIMA_HIZI, None, yaw),
            ("hedef_koy", "hedefe birak", tuple(hedef), z + BIRAKMA_PAYI, INIS_HIZI, "ac", yaw),
            ("hedef_geri", "hedeften cekil", tuple(hedef), ust, INIS_HIZI, None, yaw)]


def duraklar(xyz, yaw, kaldir, tasima_z=TASIMA_Z, kapak_yaricap=15.5):
    """Durak listesi (anahtar, etiket, xy, z, hız, sonra, yaw). kavrama.py'den, güvenlik denetimli.

    Kabın üstünde başlar ve biter; başlangıç konumundan gidiş ve oraya dönüş için gidis() ve donus().
    """
    d = {x["anahtar"]: x for x in kavrama.kavrama_duraklari(xyz, yaw, tasima_z=tasima_z, kapak_yaricap=kapak_yaricap)}
    xy = (d["ust"]["x"], d["ust"]["y"])
    st = [("ust", "kabin ustu", xy, d["ust"]["z"], GECIS_HIZI, "ac", yaw),
          ("yaklas", "yaklasma", xy, d["yaklas"]["z"], INIS_HIZI, "olc", yaw),
          ("kavra", "kavrama", xy, d["kavra"]["z"], KAVRAMA_HIZI, "kapat", yaw)]
    if kaldir:
        st.append(("kaldir", "dogrulama kaldirmasi", xy, d["kaldir"]["z"], KAVRAMA_HIZI, "dogrula", yaw))
    st += [("koy", "yerine koy", xy, d["kavra"]["z"] + 1.0, KAVRAMA_HIZI, "ac", yaw),
           ("geri", "cekil", xy, d["ust"]["z"], INIS_HIZI, None, yaw)]
    return st


def gidis(st):
    """Başlangıç konumundan kabın üstüne kadar (kabın üstü durağı hariç): dik yukarı, sonra yatay."""
    ust = st[0]
    return bas.cikis(ust[2], ust[3], ust[6], GECIS_HIZI, INIS_HIZI)[:-1]


def donus(xy, z, yaw):
    """Boş tutucuyla xy'nin üstünden (seyahat yüksekliği z) başlangıç konumuna: yatay, en son dik aşağı."""
    return bas.donus(xy, z, yaw, GECIS_HIZI, INIS_HIZI)


def tam_yollar(st, birak_xy=None):
    """Başlangıçtan başlangıca bütün yol: [yerine koyma yolu] ve hedef varsa [hedefe taşıma yolu].

    Hangisinin koşulacağı kalkış ölçülünce belli olur; ikisi de kol oynamadan denetlenir.
    """
    ust, yaw = st[0], st[0][6]
    yollar = [gidis(st) + st + donus(ust[2], ust[3], yaw)]
    if birak_xy is not None:
        i = [s[0] for s in st].index("koy")
        yollar.append(gidis(st) + st[:i] + tasima_duraklari(st, birak_xy) + donus(birak_xy, max(TASIMA_Z, ust[3]), yaw))
    return yollar


def duraklari_kaydir(st, dxy, anahtarlar):
    return [(k, e, (xy[0] + dxy[0], xy[1] + dxy[1]) if k in anahtarlar else xy, z, h, s, y)
            for (k, e, xy, z, h, s, y) in st]


# --- ölçüm ---------------------------------------------------------------------------
def yaklasma_olcumu(yan_img, yan, kapak_xyz, tcp_xyz, yaw, arka=None, gecersiz=None):
    """Yaklaşmada parmak-kapak farkı. Döner: sözlük (parmak_goruldu, du, dv, kapanma_mm, dusey_mm) ."""
    out = {"parmak_goruldu": False, "kapak_goruldu": False}
    k = sise_bul.yan_kapak(yan_img, yan, kapak_xyz)
    if k is None:
        return out
    out["kapak_goruldu"] = True
    out["kapak"] = k
    p = sise_bul.parmaklar(yan_img, yan, tcp_xyz, yaw, arka=arka, gecersiz=gecersiz)
    if p is None:
        out["parmak_sebep"] = sise_bul.parmaklar.son_sebep
        return out
    out["parmak_goruldu"] = True
    out["parmak"] = p
    # ölçülen göreli fark − beklenen göreli fark (perspektif kaymasını siler)
    du = (p["orta"][0] - k["u_orta"]) - (p["beklenen_orta"][0] - k["beklenen_u"])
    dv = (p["orta"][1] - k["v_alt"]) - (p["beklenen_orta"][1] - k["beklenen_v_alt"])
    r = kavrama.yaklasma_duzeltmesi(yan, kapak_xyz, yaw, du, dv)
    # yaklasma_duzeltmesi düzeltmeyi verir; hata onun tersidir (parmak − kapak)
    out.update({"du_px": float(du), "dv_px": float(dv), "kapanma_mm": -r["kapanma_mm"], "dusey_mm": -r["dusey_mm"]})
    return out


def kalkis_olcumu(once_img, sonra_img, yan, kapak_xyz, kalkis_mm):
    """Kapak yan kamerada kaç piksel kalktı, beklenenin oranı."""
    a = sise_bul.yan_kapak(once_img, yan, kapak_xyz)
    b = sise_bul.yan_kapak(sonra_img, yan, np.asarray(kapak_xyz) + [0, 0, kalkis_mm])
    beklenen = kalkis_mm * yk.kaldirma_px_mm(yan, kapak_xyz)
    if a is None or b is None:
        # kalkmış kapak beklenen yerde değilse masadaki yerinde ara
        if a is not None and b is None:
            b2 = sise_bul.yan_kapak(sonra_img, yan, kapak_xyz)
            if b2 is not None:
                return {"olculen_px": a["v_alt"] - b2["v_alt"], "beklenen_px": beklenen,
                        "oran": (a["v_alt"] - b2["v_alt"]) / beklenen}
        return {"olculen_px": None, "beklenen_px": beklenen, "oran": None}
    olc = a["v_alt"] - b["v_alt"]
    return {"olculen_px": float(olc), "beklenen_px": float(beklenen), "oran": float(olc / beklenen)}


# --- karar ---------------------------------------------------------------------------
def analiz(bulma, olcumler, kalkis, kaldirildi, kayma_mm, dongu_toplam):
    """Sonuç etiketi, sebepler, ölçülen hata (robot x, y, z mm) ve önerilen kalibrasyon düzeltmesi."""
    sebepler = []
    son = olcumler[-1] if olcumler else {}
    hata = {"x": None, "y": None, "z": None}
    if son.get("parmak_goruldu"):
        c = son.get("kapanma_yonu")
        if c is not None:
            v = np.asarray(c) * son["kapanma_mm"]
            hata = {"x": float(v[0]), "y": float(v[1]), "z": float(son["dusey_mm"])}
    if kaldirildi:
        oran = kalkis.get("oran")
        if oran is None:
            etiket_, ana = "dogrulanmadi", "kalkış ölçülemedi (yan kamerada kapak bulunamadı)"
        elif oran >= KALKIS_BASARI:
            etiket_, ana = "basari", "kapak beklenen kalkışın %{:.0f}'ini gösterdi".format(100 * oran)
        elif oran >= KALKIS_ISKA:
            etiket_, ana = "kayma", "kapak kısmen kalktı (%{:.0f}): şişe parmaklarda kaydı".format(100 * oran)
        else:
            etiket_, ana = "iska", "kapak kalkmadı (%{:.0f}): şişe masada kaldı".format(100 * max(oran, 0))
    else:
        etiket_, ana = "dogrulanmadi", "kaldırılmadı (--kaldir verilmedi); tutuş doğrulanmadı"
    sebepler.append(ana)
    if etiket_ in ("kayma", "iska", "dogrulanmadi"):
        if not son.get("kapak_goruldu"):
            sebepler.append("yaklaşmada yan kamerada kapak görülmedi")
        elif not son.get("parmak_goruldu"):
            sebepler.append("yaklaşmada parmaklar görülmedi ({}): kapanma yönü hatası ölçülemedi".format(
                son.get("parmak_sebep") or "sebep yok"))
        else:
            if abs(son["kapanma_mm"]) > KAPANMA_PAYI:
                sebepler.append("kapanma yönünde {:+.1f} mm kaçık (pay ±{:.1f} mm)".format(son["kapanma_mm"], KAPANMA_PAYI))
            if abs(son["dusey_mm"]) > 2.0:
                sebepler.append("yükseklik {:+.1f} mm farklı (parmaklar kapağı {} kavradı)".format(
                    son["dusey_mm"], "sığ" if son["dusey_mm"] > 0 else "derin"))
        if bulma.get("tutarli") is False:
            sebepler.append("iki kamera uyuşmadı: yükseklik farkı {:+.1f} mm, yan sütun farkı {:+.1f} mm".format(
                bulma.get("yukseklik_farki_mm", 0), bulma.get("yan_sutun_farki_mm", 0)))
    if kayma_mm is not None and kayma_mm > 5.0:
        sebepler.append("şişe denemeden sonra {:.1f} mm yer değiştirdi".format(kayma_mm))
    # kalibrasyon düzeltmesi: kapalı döngünün uyguladığı toplam düzeltme bulunan konumun sistematik hatasıdır
    oneri = np.asarray(dongu_toplam, float) if dongu_toplam is not None else np.zeros(3)
    return {"etiket": etiket_, "sebepler": sebepler, "olculen_hata": hata, "duzeltme_onerisi": oneri.tolist()}


# --- deneme --------------------------------------------------------------------------
class Deneyici:
    def __init__(self, t, arm, ust, yan, katalog, a, kare_al=None, yan_kare_al=None, log=print):
        self.t, self.arm, self.ust, self.yan, self.katalog, self.a = t, arm, ust, yan, katalog, a
        self.kare_al = kare_al or km.kareler
        self.yan_kare_al = yan_kare_al or km.yan_kare
        self.log = log
        self.kol_basta = None        # son denemeden sonra kol başlangıç konumunda mı
        self._golge = None

    def _goruntu(self, kayit, an, kareler):
        import cv2
        for ad, img in kareler.items():
            if img is not None:
                kayit.goruntu_ekle(an, "ust_renk" if ad == "ust" else "yan", img, cv2.imwrite)

    def _kol_golgesi(self):
        """Kol başlangıçtayken yan karede kapladığı pikseller (bir kez hesaplanır)."""
        if self._golge is None:
            self._golge = bas.kol_maskesi(self.yan)
        return self._golge

    def _basa_don(self, xy, z, yaw, denetli):
        """Tutucu boş ve kabın üstündeyken başlangıç konumuna. None = kol orada; değilse sebep (kol durdu).

        denetli: bu yol bu denemede zaten kuru çalıştırmadan geçti. Değilse önce geçirilir; geçici bir
        ret (23 Aralık'ta check=24) için bir kez daha denenir.
        """
        t = self.t
        e = t.engel()
        if e:
            return e
        st = donus(xy, z, yaw)
        if not denetli and not any(t.guvenli_kontrol(st, kuru_atla=self.a.kuru_atla, son_eklem=bas.EKLEM) for _ in range(2)):
            return "dönüş yolu ön kontrolden ya da kuru çalıştırmadan geçmedi; kol yukarıda bekliyor"
        e = t.duraklari_git(st) or t.baslangicta_mi()
        self.kol_basta = e is None
        return e

    def tek(self, duz, kosu_id=None):
        """Başlangıç konumundan başlayıp orada biten bir deneme. Döner:

          sözlük              tamamlandı (analiz: basari, kayma, iska, dogrulanmadi); kol başlangıçta
          ('yeniden', sebep)  olmadı; kol başlangıçta, taze kareyle yeniden denenebilir
          ('dur', sebep)      koşu biter; self.kol_basta False ise kol olduğu yerde durdu
        """
        import kayit
        a, t, yan = self.a, self.t, self.yan
        d = kayit.DenemeKaydi(kosu_id=kosu_id)
        d.guvenlik = {"kuru_atla": a.kuru_atla, "yuk_izni": a.yuk_asimi_izni}

        def bitir(etk, aciklama, sebep=None, tur="dur"):
            d.sonuc_belirle(etk, aciklama=aciklama)
            d.olculen_hata = d.olculen_hata or {"x": None, "y": None, "z": None}
            yol = d.kaydet()
            self.log("Kayıt:", yol)
            return (tur, sebep or aciklama)

        def yerinde_dur(aciklama):
            """Hareket yarıda kaldı ya da tutucu şişeyi tutuyor olabilir: kol kendiliğinden oynamaz."""
            e = t.engel()
            return bitir("iptal", aciklama + (" [{}]".format(e) if e else ""))

        uzak = t.baslangicta_mi()
        self.kol_basta = uzak is None
        if uzak:
            return bitir("iptal", "kol başlangıç konumunda değil ({}); kol hareket etmedi".format(uzak))
        k0 = self.kare_al()
        self._goruntu(d, "once", k0)
        yok = [kam for kam in ("ust", "yan") if k0.get(kam) is None or getattr(k0[kam], "size", 0) == 0]
        if yok:
            return bitir("iptal", "{} kameradan görüntü gelmedi; kol hareket etmedi".format(" ve ".join(yok)),
                         "kamera görüntüsü yok", "yeniden")
        b = sise_bul.bul(k0, self.ust, yan, self.katalog, a.tip, ortuyor=bas.kol_ortuyor)
        d.algilama = b
        if b.get("sorun"):
            return bitir("iptal", "şişe bulunamadı: " + b["sorun"])
        if b.get("uyari"):
            self.log("UYARI:", b["uyari"])
        if b.get("tutarli") is False:
            return bitir("iptal", "iki kamera şişenin yerinde uyuşmuyor (yükseklik farkı {:+.1f} mm, yan sütun farkı {:+.1f} mm); "
                                  "kol hareket etmedi".format(b["yukseklik_farki_mm"], b["yan_sutun_farki_mm"]))
        xyz = np.asarray(b["xyz"], float) + [duz["dx"], duz["dy"], duz["dz"]]
        birak_xy = getattr(a, "hedef_xy", None)
        engel = bas.sise_engeli(xyz, "şişe") or (bas.sise_engeli(birak_xy, "bırakma yeri") if birak_xy is not None else None)
        if engel:
            return bitir("iptal", engel + "; kol hareket etmedi")
        yaw = kavrama.yaw_sec(xyz, yan.merkez)
        try:
            st = duraklar(xyz, yaw, a.kaldir)
        except gv.GuvenlikHatasi as e:
            return bitir("iptal", "plan güvenlik sınırı dışında: {}".format(e))
        d.hesaplanan = {"kapak_xyz": xyz.tolist(), "yaw": yaw, "duzeltme": [duz["dx"], duz["dy"], duz["dz"]],
                        "duraklar": [list(s[:4]) + [s[6]] for s in st]}
        if birak_xy is not None:
            d.hesaplanan["hedef"] = list(birak_xy)
        self.log("Şişe: ({:.1f}, {:.1f}, {:.1f}) mm [{}], yaw {:.1f}°".format(*xyz, b["kaynak"], yaw))
        if a.kaldir and not t.yuk_denetle(a.kg):
            return bitir("iptal", "yük sınırı: --yuk-asimi-izni verilmedi")
        # başlangıçtan başlangıca bütün yol, taşıma ve dönüş dahil, kol oynamadan denetlenir (yollar uç uca eklenir)
        if not t.guvenli_kontrol(sum(tam_yollar(st, birak_xy), []), kuru_atla=a.kuru_atla, son_eklem=bas.EKLEM):
            e = t.engel()
            return bitir("iptal", "ön kontrol ya da kuru çalıştırma geçmedi; kol hareket etmedi" + (" [{}]".format(e) if e else ""),
                         tur="dur" if e else "yeniden")
        S = {s[0]: s for s in st}
        z_ust = S["ust"][3]

        def git(anahtar):
            s = S[anahtar]
            return t.duraklari_git([s]) is None

        def vazgec(aciklama, sebep=None):
            """Tutucu açık, şişe tutulmadı: kabın üstüne çekil, başlangıca dön; koşu yeniden deneyebilir."""
            e = t.duraklari_git([("geri", "cekil", tuple(xy), z_ust, INIS_HIZI, None, yaw)])
            e = e or self._basa_don(tuple(xy), z_ust, yaw, denetli=not uygulanan)
            if e:
                return bitir("iptal", "{}; kol başlangıca dönemedi: {}".format(aciklama, e))
            return bitir("iptal", aciklama + "; kol başlangıç konumuna döndü", sebep, "yeniden")

        if not t.grip("ac"):
            return bitir("iptal", "tutucu açılmadı; kol hareket etmedi")
        self.kol_basta = False
        e = t.duraklari_git(gidis(st) + [S["ust"], S["yaklas"]])
        if e:
            return yerinde_dur("hareket başarısız (yaklaşma); kol olduğu yerde durdu")
        # yaklaşma ölçümü ve kapalı döngü
        olcumler, uygulanan = [], []
        # düşey: kapak yüksekliği iki kameradan zaten ≈ 0,3 mm; parmak ucunun düşey ölçümü ~2 mm sapabiliyor
        dongu = kavrama.KapaliDongu(yan, xyz, yaw, dusey=False)
        xy = np.array(S["yaklas"][2], float)
        for tur in range(dongu.max_tur + 1):
            yimg = self.yan_kare_al()
            if yimg is None or getattr(yimg, "size", 0) == 0:
                d.uygulanan = {"duzeltmeler": uygulanan, "olcumler": olcumler}
                return vazgec("yaklaşmada yan kameradan görüntü gelmedi; kavranmadı", "kamera görüntüsü yok")
            if tur == 0:
                self._goruntu(d, "yaklasma", {"yan": yimg})
            tcp = np.r_[xy, S["yaklas"][3]]
            # arka plan: kol başlangıçtayken çekilen "once" yan karesi (damaların siyah kareleri elensin);
            # o karede kolun kapladığı yerin arkası bilinmiyor, orada parmak aranmaz
            o = yaklasma_olcumu(yimg, yan, np.r_[xy, xyz[2]], tcp, yaw, arka=k0.get("yan"), gecersiz=self._kol_golgesi())
            o["kapanma_yonu"] = kavrama.kapanma_yonu(yaw).tolist()
            olcumler.append(o)
            if not o.get("parmak_goruldu"):
                self.log("Parmaklar yan kamerada görülmedi; düzeltmesiz devam." if tur == 0 else "Parmaklar kayboldu.")
                break
            durum, dz, msg = dongu.adim(o["du_px"], o["dv_px"])
            self.log("Yaklaşma ölçümü: {} -> {}".format(msg, durum))
            if durum == "tamam":
                break
            if durum == "dur":
                d.uygulanan = {"duzeltmeler": uygulanan, "olcumler": olcumler}
                return vazgec("kapalı döngü durdu: " + msg)
            duz_xy = xy + dz[:2]
            yeni_z = S["yaklas"][3] + dz[2]
            duz_st = [("duzelt", "kapali dongu duzeltmesi", tuple(duz_xy), yeni_z, KAVRAMA_HIZI, None, yaw)]
            if not t.guvenli_kontrol(duz_st, kuru_atla=a.kuru_atla):
                return vazgec("düzeltme hareketi ön kontrolden ya da kuru çalıştırmadan geçmedi")
            uygulanan.append(dz.tolist())
            if t.duraklari_git(duz_st):
                return yerinde_dur("düzeltme hareketi başarısız; kol olduğu yerde durdu")
            xy = duz_xy
            S["yaklas"] = S["yaklas"][:3] + (yeni_z,) + S["yaklas"][4:]
        toplam = dongu.toplam.copy()
        d.uygulanan = {"duzeltmeler": uygulanan, "olcumler": olcumler, "dongu_toplam": toplam.tolist()}
        # kalan duraklar düzeltilmiş konuma göre (z düzeltmesi de kavramaya uygulanır)
        kalan = []
        for k in ("kavra", "kaldir", "koy", "geri"):
            if k in S:
                s = S[k]
                kalan.append((s[0], s[1], tuple(xy), s[3] + (toplam[2] if k != "geri" else 0.0), s[4], s[5], s[6]))
        if uygulanan:                       # yol değişti: iki olası devam da yeniden denetlenir
            yollar = [kalan + donus(tuple(xy), z_ust, yaw)]
            if birak_xy is not None:
                i = [x[0] for x in kalan].index("koy")
                yollar.append(kalan[:i] + tasima_duraklari([S["ust"]] + kalan, birak_xy)
                              + donus(birak_xy, max(TASIMA_Z, z_ust), yaw))
            if not all(t.guvenli_kontrol(y, kuru_atla=a.kuru_atla, son_eklem=bas.EKLEM) for y in yollar):
                return vazgec("düzeltilmiş duraklar ön kontrolden ya da kuru çalıştırmadan geçmedi")
        S.update({s[0]: s for s in kalan})
        if not git("kavra"):
            return yerinde_dur("hareket başarısız (kavrama); kol olduğu yerde durdu")
        y_once = self.yan_kare_al()
        self._goruntu(d, "kavra_once", {"yan": y_once})
        if not t.grip("kapat"):
            return yerinde_dur("tutucu kapanmadı; şişeyi tutuyor olabilir, kol olduğu yerde durdu")
        y_kapali = self.yan_kare_al()
        self._goruntu(d, "kapali", {"yan": y_kapali})
        kalkis = {}
        kapak_simdi = np.r_[xy, xyz[2] + toplam[2]]
        if a.kaldir:
            t.payload(a.kg)
            if not git("kaldir"):
                t.grip("ac")
                return yerinde_dur("kaldırma hareketi başarısız; tutucu açıldı, kol olduğu yerde durdu")
            y_kalk = self.yan_kare_al()
            self._goruntu(d, "kaldirma_sonrasi", {"yan": y_kalk})
            if y_kapali is not None and y_kalk is not None:
                kalkis = kalkis_olcumu(y_kapali, y_kalk, yan, kapak_simdi, S["kaldir"][3] - S["kavra"][3])
            self.log("Kalkış: {}".format(kalkis or "ölçülemedi (yan kameradan görüntü gelmedi)"))
        tasindi = False
        if birak_xy is not None and (kalkis.get("oran") or 0.0) >= KALKIS_BASARI:
            for s in tasima_duraklari(list(S.values()), birak_xy):
                if t.engel() or not t.move(s[1], s[2], s[3], s[4], s[6], ivme=None if tasindi else TASIMA_IVME):
                    return yerinde_dur("taşıma hareketi başarısız ({}); tutucu {}; kol olduğu yerde durdu".format(
                        s[1], "AÇIK" if tasindi else "KAPALI, şişe tutuluyor olabilir"))
                if s[5] == "ac":
                    if not t.grip("ac"):
                        return yerinde_dur("hedefte tutucu açılmadı; şişe tutuluyor olabilir, kol olduğu yerde durdu")
                    t.payload(0.0)
                    tasindi = True
        elif birak_xy is not None:
            self.log("Kalkış doğrulanmadı: şişe taşınmıyor, eski yerine konuyor.")
        if not tasindi:
            if a.kaldir and not git("koy"):
                return yerinde_dur("yerine koyma başarısız; tutucu KAPALI, şişe tutuluyor olabilir; kol olduğu yerde durdu")
            if not t.grip("ac"):            # açılmadan yükselmek şişeyi de kaldırır, inmek masaya çarpar
                return yerinde_dur("tutucu açılmadı; şişe tutuluyor olabilir, kol olduğu yerde durdu")
            if a.kaldir:
                t.payload(0.0)
            if not git("geri"):
                return yerinde_dur("çekilme başarısız; kol olduğu yerde durdu")
        e = self._basa_don(tuple(birak_xy) if tasindi else tuple(xy), max(TASIMA_Z, z_ust) if tasindi else z_ust, yaw, denetli=True)
        if e:
            return bitir("iptal", "{}başlangıç konumuna dönüş yarıda kaldı: {}".format("şişe hedefe bırakıldı, ama " if tasindi else "", e))
        k1 = self.kare_al()
        self._goruntu(d, "sonra", k1)
        b1 = None
        if k1.get("ust") is not None:       # kare gelmediyse sonraki denemenin karesi karar verir
            b1 = sise_bul.bul(k1, self.ust, yan, self.katalog, a.tip, ortuyor=bas.kol_ortuyor)
        kayma = None
        if b1 is not None and not b1.get("sorun"):
            kayma = float(np.linalg.norm(np.asarray(b1["xyz"])[:2] - (np.asarray(birak_xy) if tasindi else np.asarray(b["xyz"])[:2])))
        an = analiz(b, olcumler, kalkis, a.kaldir, kayma, toplam if uygulanan else None)
        d.olculen_hata = an["olculen_hata"]
        d.notlar = " | ".join(an["sebepler"])
        d.uygulanan["kalkis"] = kalkis
        d.uygulanan["sise_kaymasi_mm"] = kayma
        d.uygulanan["tasindi"] = tasindi
        an["tasindi"] = tasindi
        if tasindi:
            self.log("Şişe hedefe bırakıldı; hedeften farkı: {}".format(
                "ölçülemedi" if kayma is None else "{:.1f} mm".format(kayma)))
        d.sonuc_belirle(an["etiket"], aciklama=d.notlar)
        yol = d.kaydet()
        self.log("Sonuç: {} | {}".format(an["etiket"], d.notlar))
        self.log("Kayıt:", yol)
        if b1 is not None and b1.get("sorun"):
            return ("dur", "denemeden sonra şişe bulunamadı (devrilmiş olabilir): " + b1["sorun"])
        if tasindi and kayma is not None and kayma > SISE_KAYMA_DUR:
            return ("dur", "şişe hedefe bırakıldı ama hedeften {:.0f} mm uzakta duruyor".format(kayma))
        return an


def kosu(de, a, duz, kosu_id=None, log=print, guncelle=duzeltme_guncelle):
    """En fazla a.n deneme, hepsi başlangıç konumundan. Döner: [(tür, açıklama)] özeti.

    Olmayan denemeden sonra kol başlangıca kendisi dönmüştür (tek); taze kareyle yeniden denenir.
    Üst üste MAX_ARDISIK_HATA olmayan denemede, 'dur'da ve şişe hedefe bırakılınca biter.
    """
    ozet, ardisik = [], 0
    for i in range(a.n):
        log("\n===== Deneme {}/{} =====".format(i + 1, a.n))
        r = de.tek(duz, kosu_id=kosu_id)
        if isinstance(r, tuple):
            ozet.append(r)
            log("DUR:" if r[0] == "dur" else "Olmadı:", r[1])
            if r[0] == "dur":
                break
            basarili = False
        else:
            ozet.append((r["etiket"], "; ".join(r["sebepler"])))
            basarili = r["etiket"] == "basari"
            if np.linalg.norm(r["duzeltme_onerisi"]) > 0.3:
                duz = guncelle(duz, r["duzeltme_onerisi"], "deneme {}".format(i + 1))
                log("Kalibrasyon düzeltmesi: ({:+.1f}, {:+.1f}, {:+.1f}) mm".format(duz["dx"], duz["dy"], duz["dz"]))
            if r.get("tasindi"):
                log("Şişe hedefte; koşu bitti.")
                break
        ardisik = 0 if basarili else ardisik + 1
        if ardisik >= MAX_ARDISIK_HATA:
            log("Üst üste {} başarısız deneme: duruluyor. Kayıtları inceleyin.".format(ardisik))
            break
        if not basarili and i + 1 < a.n:
            log("Kol başlangıç konumunda; taze karelerle yeniden deneniyor.")
    return ozet


def basa_getir(t, arm, b, kuru_atla=None):
    """Koşudan önce kolu başlangıç konumuna getirir. None = kol orada; değilse sebep (kol oynatılmadı ya da durdu).

    b: kol bulunduğu yerdeyken çekilen karelerden şişe. Tutucu şişeyi tutuyor olabilirse gitmez, çünkü
    başlangıç konumu alçakta: tutulan şişe masaya çarpar.
    """
    sebep = t.baslangic_kaydi_sorunu()
    if sebep:
        return sebep
    kg = t.yuk_kalintisi()
    if kg is not None:
        return ("kontrolcüde {:.3f} kg takım yükü kalmış (boş tutucu {:.3f}): önceki koşu şişeyi tutarken durmuş olabilir. "
                "Tutucuya bakın, sonra: {}".format(kg, bas.TAKIM_KG, DONUS_KOMUTU))
    uzak = t.baslangicta_mi()
    if uzak is None:
        return None
    code, p = arm.get_position()
    if code != 0 or not _dik_mi(p):
        return "kol dik değil ya da konumu okunamadı; Studio'dan 'initial position'a getirin"
    k = np.asarray(b["xyz"], float)
    if b.get("tutarli") is False or (np.linalg.norm(k[:2] - p[:2]) < 60.0 and p[2] < k[2] + 15.0):
        return ("kol başlangıç konumunda değil ({}) ve tutucu şişeyi tutuyor olabilir. Bakın, sonra: {}".format(uzak, DONUS_KOMUTU))
    print("Kol başlangıç konumunda değil ({}); önce oraya gidiyor.".format(uzak))
    return t.baslangica_git(TASIMA_HIZI, INIS_HIZI, kuru_atla=kuru_atla)


def _dik_mi(p):
    return abs(abs(p[3]) - 180.0) < 5.0 and abs(p[4]) < 5.0


def kalibrasyon_denetimi(kareler, izin_eski):
    import masa_kalibre
    sonuc, sorunlar, kaynak = masa_kalibre.denetim(kareler)
    satirlar = ["Kalibrasyon: " + kaynak]
    eks = sonuc.pop("eksikler")
    satirlar += ["EKSİK: " + e for e in eks]
    iyi = not eks                    # görüntü vermeyen kamera ya da az köşeli dama: denemeye geçilmez
    for kam, s in sonuc.items():
        if s["rms_px"] is None:
            satirlar.append("  {} kamera: dama köşesi görülmedi".format(kam))
        else:
            satirlar.append("  {} kamera: damalar {:.2f} px tutuyor ({} köşe)".format(kam, s["rms_px"], s["kose"]))
            iyi &= s["rms_px"] <= masa_kalibre.DENETIM_ESIGI_PX
    satirlar += ["SORUN: " + s for s in sorunlar]
    if not kaynak.startswith("iki_kamera.json"):
        satirlar.append("Masa damalarıyla kalibrasyon yok (kalibrasyon/masa_kalibre.py)." +
                        ("" if izin_eski else " Denemeye geçilmez; eski kalibrasyonla denemek için --eski-kalibrasyon."))
        iyi = iyi and izin_eski
    return iyi, satirlar


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calistir", action="store_true", help="KOL HAREKET EDER")
    ap.add_argument("--n", type=int, default=3, help="en fazla deneme sayısı")
    ap.add_argument("--kaldir", action="store_true", help="kavrayınca 20 mm kaldırıp tutuşu doğrula (--kg gerekir)")
    ap.add_argument("--hedef", nargs="+", metavar="YER", help="şişeyi buraya bırak: sag-alt ya da X Y (mm); --kaldir gerekir")
    ap.add_argument("--kg", type=float, default=None, help="şişenin kütlesi (kg), tartıp yazın")
    ap.add_argument("--tip", type=int, default=1, help="kapaktaki etiketin id'si (veri/kap_katalogu.json)")
    ap.add_argument("--eski-kalibrasyon", action="store_true",
                    help="masa damalarıyla kalibrasyon yokken eski kalibrasyonla dene (önerilmez)")
    ap.add_argument("--goruntu", nargs=2, metavar=("UST", "YAN"), help="plan modunda kamera yerine dosya")
    gv.arguman_ekle(ap)
    a = ap.parse_args()
    if a.kaldir and (a.kg is None or a.kg <= 0):
        ap.error("--kaldir için --kg ile şişenin tartılmış kütlesini verin")
    if a.hedef and not a.kaldir:
        ap.error("--hedef için --kaldir ve --kg gerekir")
    try:
        a.hedef_xy = hedef_coz(a.hedef)
    except ValueError as e:
        ap.error(str(e))
    ust, yan, kaynak = km.yukle()
    katalog = etiket.katalog_oku()
    duz = duzeltme_oku()
    kareler = km.kareler(a.goruntu)
    iyi, satirlar = kalibrasyon_denetimi(kareler, a.eski_kalibrasyon)
    for s in satirlar:
        print(s)
    b = sise_bul.bul(kareler, ust, yan, katalog, a.tip, ortuyor=bas.kol_ortuyor)
    if b.get("sorun"):
        print("Şişe bulunamadı:", b["sorun"])
        print("Kol başlangıç konumunda değilse şişeyi örtüyor olabilir; oraya getirmek için:", DONUS_KOMUTU)
        return 2
    xyz = np.asarray(b["xyz"]) + [duz["dx"], duz["dy"], duz["dz"]]
    yaw = kavrama.yaw_sec(xyz, yan.merkez)
    print("Şişe kapağı: ({:.1f}, {:.1f}, {:.1f}) mm [{}]; düzeltme ({:+.1f}, {:+.1f}, {:+.1f})".format(
        *xyz, b["kaynak"], duz["dx"], duz["dy"], duz["dz"]))
    if b.get("uyari"):
        print("UYARI:", b["uyari"])
    try:
        yollar = tam_yollar(duraklar(xyz, yaw, a.kaldir), a.hedef_xy)
        sorun = [x for x in (bas.sise_engeli(xyz, "şişe"),
                             a.hedef_xy is not None and bas.sise_engeli(a.hedef_xy, "bırakma yeri")) if x]
        for st in yollar:
            sorun += gv.duraklar_sorunlari(st) + gv.parcalar_sorunlari(st, bas.TCP[:2])
        if sorun:
            raise gv.GuvenlikHatasi("; ".join(sorun))
    except gv.GuvenlikHatasi as e:
        print("Plan güvenlik sınırı dışında:", e)
        return 3
    for s in st:
        print("  {:9s} x={:7.1f} y={:7.1f} z={:6.1f} yaw={:6.1f} hız={:4.0f}  sonra: {}".format(
            s[0], s[2][0], s[2][1], s[3], s[6], s[4], s[5] or "-"))
    if not a.calistir:
        print("Plan modu: kol hareket etmedi. Denemek için --calistir.")
        return 0
    if not iyi:
        print("Kalibrasyon denetimi geçmedi; deneme yapılmadı.")
        return 4
    if kavrama.yaw_dogrulamasi() is None:
        print("Yaw işareti robotta doğrulanmadı (kalibrasyon/yaw_isareti.json yok); kavramaya geçilmez. "
              "Tutucuyu boşaltıp şunu çalıştırın: python robot/yaw_denetle.py --calistir")
        return 4
    import beher_tasi as bt
    import kayit
    from xarm.wrapper import XArmAPI
    arm = XArmAPI(bt.ARM_IP, is_radian=False)
    olay = kayit.KosuKaydi("deneme_dongusu", ek={"n": a.n, "kaldir": a.kaldir, "kg": a.kg})
    t = bt.Tasiyici(arm, kayit=olay)
    t.yuk_izni = gv.izin_sebebi(a.yuk_asimi_izni)
    t.carpismada_dur = True          # kalem masaya ya da parmak şişeye bastırırsa tekrar denenmez
    try:
        if not t.init():
            return 5
        e = basa_getir(t, arm, b, kuru_atla=a.kuru_atla)
        if e:
            print("BAŞLANGIÇ KONUMU:", e)
            return 5
        print("Kol başlangıç konumunda ({:.1f}, {:.1f}, {:.1f}); fotoğraflar burada çekilir.".format(*bas.TCP))
        de = Deneyici(t, arm, ust, yan, katalog, a)
        ozet = kosu(de, a, duz, kosu_id=olay.kosu_id)
        print("\nÖzet:")
        for e, s in ozet:
            print("  {:12s} {}".format(e, s))
        if de.kol_basta:
            print("Kol başlangıç konumunda.")
        else:
            print("KOL OLDUĞU YERDE DURDU ({}). Kendiliğinden hareket etmez. Tutucuya ve çevresine bakın; tutucu boş ve yol "
                  "açıksa dönüş için: {}".format(t.engel() or "tutucu şişeyi tutuyor olabilir", DONUS_KOMUTU))
        return 0
    finally:
        t.close()


if __name__ == "__main__":
    sys.exit(main())
