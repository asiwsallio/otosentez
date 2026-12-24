"""Masaya yapıştırılmış iki A3 ChArUco damasıyla iki kameranın kalibrasyonu.

Sıra (ayrıntı README §6.3):
  python kalibrasyon/masa_kalibre.py tara                 KOL HAREKET ETMEZ
      İki kameradan kare alır, damaların köşelerini bulur, sorunları yazar (eksik köşe,
      aynı işaretin iki kez görünmesi), damaların yerini eski üst kalibrasyonla kabaca
      tahmin eder. --guncelle ile bu tahmini masa_damalari.json'a yazar (dokunuş için).

  python kalibrasyon/masa_kalibre.py dokun --calistir     KOL HAREKET EDER
      Kol başlangıç konumundan (robot/baslangic.py) başlar ve oraya döner.
      Tutucudaki kalemle her damanın kolun eriştiği 4 köşesine, her köşeye iki bilek açısıyla (yaw −90 ve
      +90) dokunulur. Kol köşenin üstüne güvenli yüksekliğe kendisi gider; kalemi köşeye
      operatör klavyeden küçük adımlarla indirir ve 'k' ile kaydeder.

  python kalibrasyon/masa_kalibre.py coz                  KOL HAREKET ETMEZ
      Son tarama + dokunuşlarla ortak çözüm. Sınırları geçerse kalibrasyon/iki_kamera.json
      yazılır ve damaların yeri masa_damalari.json'a işlenir; geçmezse hiçbir şey yazılmaz.

  python kalibrasyon/masa_kalibre.py yenile               KOL HAREKET ETMEZ
      Kamera kaydıysa: damaların bilinen yerinden iki kameranın pozunu yeniden çözer.

  python kalibrasyon/masa_kalibre.py denetle              KOL HAREKET ETMEZ
      Şu anki kalibrasyonla damaların köşeleri kaç piksel tutuyor; 3 px'i geçerse uyarır.

Kamerasız denemek için tara/yenile/denetle'ye --goruntu UST.png YAN.png verilebilir.
Kareler veri/masa_kalibrasyon/<tarih_saat>/ altına yazılır (git'e girmez).

Durum: hesap kısmı sentetik görüntülerle ve 23 Aralık 16:44 gerçek köşe verisiyle test
edildi; 'dokun' sahte kolla denendi, gerçek robotla DENENMEDİ.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "robot"))
sys.path.insert(0, str(KOK / "kalibrasyon"))

import baslangic as bas  # noqa: E402
import geometri as geo  # noqa: E402
import guvenlik as gv  # noqa: E402
import kameralar as km  # noqa: E402
import masa_damalari as md  # noqa: E402
import yan_kamera as yk  # noqa: E402

TARAMA_KLASORU = KOK / "veri" / "masa_kalibrasyon"
SON_TARAMA = TARAMA_KLASORU / "son_tarama.json"
DENETIM_ESIGI_PX = 3.0

# dokunuş ayarları
GUVENLI_Z = 150.0          # köşeler arası geçiş, TCP z (kalem ucu ~4 cm aşağıda: masadan ~10 cm)
YAWLAR = (-90.0, 90.0)     # her köşeye iki bilek açısıyla dokunulur; ortalama kalem kaçıklığını siler
GECIS_HIZI = 20.0          # mm/s
INIS_HIZI = 10.0
EL_HIZI = 5.0              # klavyeyle adım
ILK_KUTU_MM = 50.0         # ilk köşede kalem kaçıklığı bilinmiyor: TCP köşeden en fazla bu kadar uzaklaşır
KUTU_MM = 20.0             # kaçıklık bilinince
ARA_YAW = 0.0              # -90 ile +90 arasi donus hep buradan gecer: tam 180 derecede yon belirsiz,
                           # robot hep ayni yone donup J6 sinirini asiyordu (23 Aralik, check=23)
KURU_DOKUNUS_Z = 20.0      # kuru calistirmada denenen dokunus yuksekligi
# Dokunulacak koseler (JSON'daki listenin yerine): tabandan 265-355 mm. Daha yakinda (r ~ 190-210) dokunus
# yuksekliginde onkol dikeye gelir, J5 sifirdan gecer (bilek tekilligi) ve J4/J6 bir anda 150 derece doner.
DOKUNULACAK = {"SAG": [18, 29, 32, 41], "SOL": [23, 32, 40, 48]}
KALEM_TUTARLILIK_MM = 1.5  # köşeler arasında kalem kaçıklığı bundan fazla değişirse kalem oynamıştır


# Her kamerada her damadan en az bu kadar köşe görülmeli; yoksa hiçbir şey yazılmaz.
# (23 Aralık gerçek karede yan kamera SAĞ'da 31, SOL'da 54 köşe görüyordu.)
EN_AZ_KOSE_TAHTA = {"ust": 20, "yan": 12}
KAMERA_ADI = {"ust": "üst (RealSense)", "yan": "yan (A4tech)"}


def _kare_yok(img):
    return img is None or getattr(img, "size", 0) == 0


def eksikler(tespit, cfg, kareler=None):
    """Kalibrasyonu yazmayı engelleyen eksikler: görüntü vermeyen kamera, az köşeli dama. [str]"""
    out = []
    for kam in ("ust", "yan"):
        if kareler is not None and _kare_yok(kareler.get(kam)):
            out.append("{} kameradan görüntü gelmedi (kablo takılı mı, kamerayı başka bir program tutuyor mu?)".format(
                KAMERA_ADI[kam]))
            continue
        for ad in cfg["tahtalar"]:
            n = len((tespit.get(kam) or {}).get(ad) or [])
            if n < EN_AZ_KOSE_TAHTA[kam]:
                out.append("{} kamerada {} damasında {} köşe görüldü (en az {}): dama örtülü, karanlık ya da "
                           "görüntünün dışında olabilir".format(KAMERA_ADI[kam], ad, n, EN_AZ_KOSE_TAHTA[kam]))
    return out


def _eksik_bildir(eks):
    for e in eks:
        print("EKSİK:", e)
    print("Hiçbir kalibrasyon dosyası yazılmadı.")


# --- tara ---------------------------------------------------------------------
def tespit_et(kareler, cfg):
    out, sorunlar = {}, []
    for kam in ("ust", "yan"):
        img = kareler.get(kam)
        if _kare_yok(img):
            sorunlar.append("{} kameradan görüntü yok".format(kam))
            out[kam] = {ad: [] for ad in cfg["tahtalar"]}
            continue
        r = md.damalari_bul(img, cfg)
        out[kam] = r["koseler"]
        sorunlar += ["{} kamera: {}".format(kam, s) for s in r["sorunlar"]]
        for y in r["yabanci_isaretler"]:
            sorunlar.append("{} kamera: damalara ait olmayan işaret id {} @ {}".format(kam, y["id"], tuple(y["yer"])))
    return out, sorunlar


def tespit_ozeti(tespit, cfg):
    n = md.kose_sayisi(cfg)
    return "  ".join("{} {}: {}/{}".format(kam, ad, len(v), n) for kam in tespit for ad, v in tespit[kam].items())


def tara(a):
    cfg = md.oku()
    kareler = km.kareler(a.goruntu)
    klasor = TARAMA_KLASORU / time.strftime("%Y%m%d_%H%M%S")
    yollar = km.kaydet(kareler, str(klasor), "tara") if not a.goruntu else {}
    tespit, sorunlar = tespit_et(kareler, cfg)
    print("Köşeler:", tespit_ozeti(tespit, cfg))
    for s in sorunlar:
        print("SORUN:", s)
    eks = eksikler(tespit, cfg, kareler)
    os.makedirs(TARAMA_KLASORU, exist_ok=True)
    kayit = {"tarih": time.strftime("%Y-%m-%d %H:%M:%S"), "kareler": yollar, "tespit": tespit, "sorunlar": sorunlar,
             "eksikler": eks}
    # bu taramanın kendi klasörüne her zaman yazılır; son_tarama.json yalnız eksiksiz taramayla değişir
    hedefler = [klasor / "tarama.json"] + ([] if eks else [SON_TARAMA])
    for p in hedefler:
        os.makedirs(p.parent, exist_ok=True)
        p.write_text(json.dumps(kayit, ensure_ascii=False), encoding="utf-8")
    if any("iki kez" in s for s in sorunlar):
        print("Aynı işaret iki kez görüldü: fazladan damayı kaldırıp yeniden tarayın.")
    if eks:
        _eksik_bildir(eks)
        print("son_tarama.json değiştirilmedi (eski tarama duruyor).")
        return 2
    ust, yan, _ = km.yukle()
    ref = km.ust_referansi()
    c = md.Cozucu(cfg, tespit, geo.Kamera.ust_kamera_json(), yan, referans=ref)
    r = c.coz()
    print("Kabaca çözüm (15 Aralık masa noktasına bağlı, yalnızca dokunuş için ilk tahmin):")
    if ref:
        u, _ = c.kameralar()
        print("  15 Aralık noktası: piksel ({:.1f}, {:.1f}) -> {:.2f} px uzakta".format(
            *ref["piksel"], float(np.linalg.norm(u.izdusum(np.asarray(ref["robot_mm"], float)) - ref["piksel"]))))
    else:
        print("  UYARI: kalibrasyon.json'da 'referans' yok; üst kameranın eski pozuna bağlandı.")
    for k, v in r["kameralar"].items():
        print("  {} kamera: {} köşe, hata {:.2f} px (en büyük {:.2f})".format(k, v["kose"], v["rms_px"] or 0, v["max_px"] or 0))
    for ad, t in r["tahtalar"].items():
        print("  {} daması merkezi ≈ ({:.1f}, {:.1f}) mm, açı {:.2f}°".format(ad, *t["merkez"], t["aci_deg"]))
    if a.guncelle:
        if cfg.get("dokunuslarla_cozuldu"):
            print("masa_damalari.json dokunuşlarla çözülmüş; kaba tahminle üzerine yazılmadı.")
        else:
            md.yaz(md.tahtalari_guncelle(cfg, r, dokunuslarla=False))
            print("İlk tahmin masa_damalari.json'a yazıldı.")
    return 0


# --- dokun --------------------------------------------------------------------
def _dondur(v, derece):
    c, s = math.cos(math.radians(derece)), math.sin(math.radians(derece))
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def dokunus_plani(cfg, kacik=None, yaw_ref=YAWLAR[0]):
    """[(tahta, id, köşe xy, yaw, TCP'nin gideceği xy)]. kacik: kalem ucunun yaw_ref'teki TCP'ye göre yeri (xy)."""
    plan = []
    for ad in cfg["tahtalar"]:
        for i in DOKUNULACAK[ad]:
            k = md.kose_robot(cfg, ad, [i])[0, :2]
            for yaw in YAWLAR:
                tcp = k if kacik is None else k - _dondur(kacik, yaw - yaw_ref)
                plan.append((ad, i, k, yaw, tcp))
    return plan


def el_ile_in(t, bt, arm, hedef_xy, yaw, z_bas, kutu_merkez, kutu, giris, log=print):
    """Operatör klavyeyle kalemi köşeye indirir. Döner: okunan TCP pozu ya da None (vazgeçildi)."""
    adim = 1.0
    x, y, z = float(hedef_xy[0]), float(hedef_xy[1]), float(z_bas)
    log("  Komutlar: x+ x- y+ y- z+ z- (adım kadar), sayı = adım mm (0.2-10), k = kaydet, "
        "u = 10 mm yukarı, q = vazgeç")
    while True:
        cevap = giris("  [x={:.1f} y={:.1f} z={:.1f} adım={:.1f}] > ".format(x, y, z, adim)).strip().lower()
        if cevap == "k":
            code, p = arm.get_position()
            if code != 0:
                log("  Konum okunamadı (kod {}).".format(code))
                return None
            return {"x": p[0], "y": p[1], "z": p[2], "roll": p[3], "pitch": p[4], "yaw": p[5]}
        if cevap == "q":
            return None
        try:
            adim_yeni = float(cevap)
            if 0.2 <= adim_yeni <= 10.0:
                adim = adim_yeni
            else:
                log("  Adım 0.2 ile 10 mm arasında olmalı.")
            continue
        except ValueError:
            pass
        nx, ny, nz = x, y, z
        if cevap == "u":
            nz = z + 10.0
        elif len(cevap) == 2 and cevap[0] in "xyz" and cevap[1] in "+-":
            d = adim if cevap[1] == "+" else -adim
            if cevap[0] == "x":
                nx += d
            elif cevap[0] == "y":
                ny += d
            else:
                nz += d
        else:
            log("  Anlaşılmadı.")
            continue
        if math.hypot(nx - kutu_merkez[0], ny - kutu_merkez[1]) > kutu:
            log("  Köşeden {:.0f} mm'den fazla uzaklaşılamaz.".format(kutu))
            continue
        if nz > GUVENLI_Z + 20:
            log("  Bu kadar yukarı çıkılmaz.")
            continue
        s = gv.hedef_sorunlari(nx, ny, nz)
        if s:
            log("  Güvenlik: {}. (Kalem ucu TCP'nin altında kalmalı: tutucudan en az 3 cm çıksın.)".format("; ".join(s)))
            continue
        if not t.move("el adimi", (nx, ny), nz, EL_HIZI, yaw):
            log("  Hareket başarısız; durduruluyor.")
            return None
        x, y, z = nx, ny, nz


def dokun(a, giris=input, arm=None, log=print):
    import beher_tasi as bt
    import kayit
    cfg = md.oku()
    if arm is None:
        from xarm.wrapper import XArmAPI
        arm = XArmAPI(bt.ARM_IP, is_radian=False)
    t = bt.Tasiyici(arm, kayit=kayit.KosuKaydi("masa_dokun"))
    t.carpismada_dur = True              # kalem masaya bastırırsa kendiliğinden tekrar denenmez
    try:
        if not t.init():
            return 3
        sorun = t.baslangic_kaydi_sorunu() or t.baslangicta_mi()
        if sorun:
            log("Kol başlangıç konumunda değil: {}. Önce tutucuya bakın, sonra: "
                "python robot/adim.py baslangic --tutucu-bos".format(sorun))
            return 4
        plan = dokunus_plani(cfg)
        # kuru çalıştırma: köşelerin üstü (iki yaw) ve kalem ucu ~4 cm aşağıdaysa dokunuş yüksekliği
        # başlangıçtan ilk köşeye ve son köşeden başlangıca yol önden dolaşır (baslangic.py)
        gidis = bas.cikis(tuple(plan[0][4]), GUVENLI_Z, ARA_YAW, GECIS_HIZI, INIS_HIZI)
        duraklar = gidis[:-1]
        for ad, i, k, yaw, tcp in plan:
            duraklar.append(("ara", "{} {} ara donus".format(ad, i), tuple(k), GUVENLI_Z, GECIS_HIZI, None, ARA_YAW))
            duraklar.append(("ust", "{} {} ustu yaw {:.0f}".format(ad, i, yaw), tuple(k), GUVENLI_Z, GECIS_HIZI, None, yaw))
            duraklar.append(("alcak", "{} {} alcak yaw {:.0f}".format(ad, i, yaw), tuple(k), KURU_DOKUNUS_Z, INIS_HIZI, None, yaw))
            duraklar.append(("ust", "{} {} ustu yaw {:.0f}".format(ad, i, yaw), tuple(k), GUVENLI_Z, GECIS_HIZI, None, yaw))
        duraklar += bas.donus(tuple(plan[-1][4]), GUVENLI_Z, plan[-1][3], GECIS_HIZI, INIS_HIZI)
        if not t.guvenli_kontrol(duraklar, kuru_atla=a.kuru_atla, son_eklem=bas.EKLEM):
            log("Ön kontrol geçmedi, kol hareket etmedi.")
            return 4
        log("Masadaki şişeyi ve damaların üstündeki her şeyi kaldırın. Acil durdurma elinizde olsun.")
        # Tamamen kapalı parmaklar arasında ~21 mm kalıyor (README): tutucu kalemi sıkıştıramaz.
        # Kalem TEK parmağın iç yüzüne bantlanır; betik tutucuya hiç komut göndermez. Kuru çalıştırma
        # kontrolcüyü durdurup yeniden başlattı (set_state 4), bandı etkilemez ama yine de elle denetletiyoruz.
        log("Kalem tek parmağın iç yüzüne dik bantlanmış olmalı: ucu parmak ucundan 3-4 cm aşağıda, "
            "yana 20 mm kadar kaçık olması normal. Betik tutucuyu açıp kapatmaz.")
        if giris("Kalem bantlı, sıkı (elle oynatınca kımıldamıyor) ve ucu aşağı bakıyor mu? (e/h) ").strip().lower() != "e":
            log("Kalemi bantlayıp dokunuşu yeniden başlatın. Kol hareket etmedi.")
            return 0
        if t.duraklari_git(gidis[:-1]):
            return 5
        okumalar, kacik, z_dokunus = [], None, None
        sira = plan
        j = 0
        while j < len(sira):
            ad, i, k, yaw, tcp = sira[j]
            kutu = ILK_KUTU_MM if kacik is None else KUTU_MM
            log("\n{} daması, köşe {} @ ({:.1f}, {:.1f}), bilek yaw {:.0f}".format(ad, i, k[0], k[1], yaw))
            if not t.move("ara donus", tuple(tcp), GUVENLI_Z, GECIS_HIZI, ARA_YAW):
                return 5
            if not t.move("kose ustu", tuple(tcp), GUVENLI_Z, GECIS_HIZI, yaw):
                return 5
            z_bas = GUVENLI_Z if z_dokunus is None else z_dokunus + 8.0
            if z_dokunus is not None and not t.move("kose yaklasma", tuple(tcp), z_bas, INIS_HIZI, yaw):
                return 5
            ok = el_ile_in(t, bt, arm, tcp, yaw, z_bas, tcp if kacik is not None else k, kutu, giris, log)
            if ok is None and t.carpisma:
                log("Çarpışma (kod {}) algılandı: kol durdu ve kendiliğinden kalkmayacak. Kalemi ve kolu kontrol edin; "
                    "devam kararı sizin (UFACTORY Studio'dan yavaşça yukarı alın).".format(t.carpisma))
                return 6
            if ok is None:
                t.move("vazgec", tuple(tcp), GUVENLI_Z, GECIS_HIZI, yaw)
                log("Dokunuş yarıda bırakıldı; kaydedilenler yazılıyor.")
                break
            okumalar.append({"tahta": ad, "id": int(i), "kose_tahmin": k.tolist(), **ok})
            z_dokunus = ok["z"] if z_dokunus is None else z_dokunus
            if not t.move("kalk", (ok["x"], ok["y"]), min(ok["z"] + 15.0, GUVENLI_Z), INIS_HIZI, yaw):
                return 5
            # bir köşenin iki yaw'ı tamamlanınca kalem kaçıklığını güncelle
            iki = [o for o in okumalar if o["tahta"] == ad and o["id"] == i]
            if len(iki) == 2:
                orta, kac, _ = md.dokunus_ortalamasi(iki)
                uc = -kac                        # kalem ucunun yaw −90'daki TCP'ye göre yeri
                if kacik is not None and np.linalg.norm(uc - kacik) > KALEM_TUTARLILIK_MM:
                    log("UYARI: kalem kaçıklığı {:.1f} mm değişti; kalem tutucuda oynamış olabilir.".format(
                        np.linalg.norm(uc - kacik)))
                if kacik is None:
                    kacik = uc
                    log("Kalem ucu TCP'ye göre ({:.1f}, {:.1f}) mm kaçık (yaw −90'da).".format(*kacik))
                    sira = sira[:j + 1] + dokunus_plani(cfg, kacik)[j + 1:]
            j += 1
        sonuc = dokunuslari_ozetle(okumalar)
        md.DOKUNUS_JSON.write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
        log("\n{} köşe kaydedildi: {}".format(len(sonuc["dokunuslar"]), md.DOKUNUS_JSON))
        for s in sonuc["uyarilar"]:
            log("UYARI:", s)
        # once dik yukari, onden dolasarak ve ara yaw'lardan gecerek baslangica: +90'dan -90'a tek hamlede
        # donus J6'yi -270'te birakmisti (23 Aralik)
        sebep = t.engel() or t.baslangica_git(GECIS_HIZI, INIS_HIZI, kuru_atla=a.kuru_atla)
        log("Kol başlangıç konumunda." if sebep is None else
            "Kol başlangıç konumuna dönmedi ({}); kalemi çıkarıp: python robot/adim.py baslangic --tutucu-bos".format(sebep))
        log("Kalemin bandını çözüp çıkarın. Sonra: python kalibrasyon/masa_kalibre.py tara ve coz")
        return 0
    finally:
        t.close()


def dokunuslari_ozetle(okumalar):
    koseler = {}
    for o in okumalar:
        koseler.setdefault((o["tahta"], o["id"]), []).append(o)
    dok, kaciklar, zler, uyarilar = [], [], [], []
    for (ad, i), oo in koseler.items():
        if len(oo) < 2:
            uyarilar.append("{} {} köşesine tek yaw ile dokunuldu; çözüme alınmadı.".format(ad, i))
            continue
        orta, kac, z = md.dokunus_ortalamasi(oo[:2])
        dok.append({"tahta": ad, "id": i, "xy": orta.round(3).tolist(), "z_tcp": round(z, 2)})
        kaciklar.append(-kac)
        zler.append(z)
    if kaciklar:
        kk = np.array(kaciklar)
        yayilim = float(np.linalg.norm(kk - kk.mean(0), axis=1).max())
        if yayilim > KALEM_TUTARLILIK_MM:
            uyarilar.append("kalem kaçıklığı köşeden köşeye {:.1f} mm değişiyor: kalem oynamış olabilir".format(yayilim))
        if np.ptp(zler) > 2.0:
            uyarilar.append("dokunuş yükseklikleri {:.1f} mm farklı: masa eğik ya da kalem kayıyor".format(np.ptp(zler)))
    return {"tarih": time.strftime("%Y-%m-%d %H:%M:%S"), "okumalar": okumalar, "dokunuslar": dok,
            "kalem_kacikligi_yaw_eksi90": np.mean(kaciklar, 0).round(2).tolist() if kaciklar else None,
            "uyarilar": uyarilar}


# --- coz / yenile / denetle -------------------------------------------------------
def _yaz_iki_kamera(ust, yan, rapor, kaynak):
    k = {"tarih": time.strftime("%Y-%m-%d %H:%M"), "kaynak": kaynak,
         "kameralar": {"ust": km.kamera_kaydi(ust), "yan": km.kamera_kaydi(yan)},
         "rapor": {kam: {kk: v for kk, v in r.items() if kk in ("kose", "atilan", "rms_px", "max_px")}
                   for kam, r in rapor["kameralar"].items()}}
    km.IKI_KAMERA_JSON.write_text(json.dumps(k, ensure_ascii=False, indent=1), encoding="utf-8")


def _rapor_yaz(r):
    for k, v in r["kameralar"].items():
        print("  {} kamera: {} köşe ({} atıldı), hata {:.2f} px, en büyük {:.2f} px".format(
            k, v["kose"], v["atilan"], v["rms_px"] or 0, v["max_px"] or 0))
    print("  üst kamera: k1 {:+.3f}".format(r["kameralar"]["ust"]["k1"]))
    y = r["kameralar"]["yan"]
    print("  yan kamera: odak {:.0f} px, k1 {:+.3f}, merkez {} mm, masadan {:.0f} mm, {:.1f}° aşağı".format(
        y["f_px"], y["k1"], y["merkez_mm"], y["masadan_mm"], y["asagi_egim_deg"]))
    for ad, t in r["tahtalar"].items():
        print("  {} daması: merkez ({:.1f}, {:.1f}) mm, açı {:.2f}°".format(ad, *t["merkez"], t["aci_deg"]))
    print("  kare: {:.3f} x {:.3f} mm".format(r["kare_mm"]["x"], r["kare_mm"]["y"]))
    if r["dokunus"]:
        print("  dokunuşlar: {} köşe, uyum rms {:.2f} mm, en büyük {:.2f} mm".format(
            r["dokunus"]["sayi"], r["dokunus"]["rms_mm"], r["dokunus"]["max_mm"]))


def coz(a):
    cfg = md.oku()
    if not SON_TARAMA.exists():
        print("Önce: python kalibrasyon/masa_kalibre.py tara")
        return 2
    tarama = json.loads(Path(a.tarama or SON_TARAMA).read_text(encoding="utf-8"))
    eks = eksikler(tarama["tespit"], cfg)
    if eks:
        print("Tarama ({}) eksik:".format(tarama.get("tarih")))
        _eksik_bildir(eks)
        return 2
    if not md.DOKUNUS_JSON.exists():
        print("Dokunuş kaydı yok: önce 'dokun --calistir'.")
        return 2
    dok = json.loads(md.DOKUNUS_JSON.read_text(encoding="utf-8"))
    for s in dok.get("uyarilar", []):
        print("Dokunuş uyarısı:", s)
    if len(dok["dokunuslar"]) < 6:
        print("En az 6 köşe gerekli (her damadan 3); {} var.".format(len(dok["dokunuslar"])))
        return 2
    c = md.Cozucu(cfg, tarama["tespit"], geo.Kamera.ust_kamera_json(), yk.tahmin(), dokunuslar=dok["dokunuslar"])
    r = c.coz()
    print("Ortak çözüm (tarama {}, dokunuş {}):".format(tarama["tarih"], dok["tarih"]))
    _rapor_yaz(r)
    h = c.beklenen_hata()
    if h:
        print("  Kalibrasyondan gelen beklenen konum hatası kapak hizasında: yarısı {:.2f} mm altında, "
              "%95'i {:.2f} mm altında".format(h["p50"], h["p95"]))
    if r["sorunlar"]:
        for s in r["sorunlar"]:
            print("RED:", s)
        print("Kalibrasyon YAZILMADI.")
        return 3
    ust, yan = c.kameralar()
    _yaz_iki_kamera(ust, yan, r, "masa damaları + kalem dokunuşu")
    md.yaz(md.tahtalari_guncelle(cfg, r, dokunuslarla=True))
    print("Yazıldı: kalibrasyon/iki_kamera.json ve kalibrasyon/masa_damalari.json")
    return 0


def yenile(a):
    cfg = md.oku()
    if not cfg.get("dokunuslarla_cozuldu"):
        print("Damaların yeri henüz dokunuşla bulunmadı: önce dokun + coz.")
        return 2
    ust0, yan0, kaynak = km.yukle()
    if not kaynak.startswith("iki_kamera.json"):
        print("iki_kamera.json yok: önce coz.")
        return 2
    kareler = km.kareler(a.goruntu)
    tespit, sorunlar = tespit_et(kareler, cfg)
    print("Köşeler:", tespit_ozeti(tespit, cfg))
    for s in sorunlar:
        print("SORUN:", s)
    eks = eksikler(tespit, cfg, kareler)
    if eks:
        _eksik_bildir(eks)
        return 2
    c = md.Cozucu(cfg, tespit, ust0, yan0, sabit_tahtalar=True, ic_sabit=True)
    r = c.coz()
    _rapor_yaz(r)
    ust, yan = c.kameralar()
    for ad, k0, k1 in (("üst", ust0, ust), ("yan", yan0, yan)):
        dr = math.degrees(np.linalg.norm(md._log(k0.T[:3, :3].T @ k1.T[:3, :3])))
        print("  {} kamera {:.1f} mm, {:.2f}° kaymış".format(ad, np.linalg.norm(k1.merkez - k0.merkez), dr))
    if r["sorunlar"]:
        for s in r["sorunlar"]:
            print("RED:", s)
        print("Kalibrasyon YAZILMADI.")
        return 3
    _yaz_iki_kamera(ust, yan, r, "yenile: masa damalarından, dokunuşsuz ({})".format(time.strftime("%Y-%m-%d %H:%M")))
    print("Yazıldı: kalibrasyon/iki_kamera.json")
    return 0


def denetim(kareler, cfg=None):
    """Şu anki kalibrasyonla köşelerin piksel hatası: {kamera: rms_px, kose, eksikler} ve sorunlar.

    Eksik (görüntü vermeyen kamera, az köşeli dama) her zaman denetimi geçmez sayılmalı:
    sonuc["eksikler"] boş değilse kullanmayın.
    """
    cfg = cfg or md.oku()
    ust, yan, kaynak = km.yukle()
    tespit, sorunlar = tespit_et(kareler, cfg)
    sonuc = {}
    for kam, k in (("ust", ust), ("yan", yan)):
        e = []
        for ad, v in tespit[kam].items():
            if v:
                v = np.asarray(v, float)
                P = md.kose_robot(cfg, ad, v[:, 0].astype(int))
                e.append(np.linalg.norm(k.izdusum(P) - v[:, 1:], axis=1))
        e = np.concatenate(e) if e else np.zeros(0)
        sonuc[kam] = {"kose": int(len(e)), "rms_px": float(np.sqrt((e ** 2).mean())) if len(e) else None}
    sonuc["eksikler"] = eksikler(tespit, cfg, kareler)
    return sonuc, sorunlar, kaynak


def denetle(a):
    kareler = km.kareler(a.goruntu)
    sonuc, sorunlar, kaynak = denetim(kareler)
    print("Kalibrasyon:", kaynak)
    eks = sonuc.pop("eksikler")
    for e in eks:
        print("EKSİK:", e)
    kotu = bool(eks)
    for kam, s in sonuc.items():
        if s["rms_px"] is None:
            print("  {} kamera: köşe bulunamadı".format(kam))
            kotu = True
        else:
            print("  {} kamera: {} köşe, hata {:.2f} px".format(kam, s["kose"], s["rms_px"]))
            kotu |= s["rms_px"] > DENETIM_ESIGI_PX
    for s in sorunlar:
        print("SORUN:", s)
    if kotu:
        print("Hata {} px'i geçiyor ya da köşe yok: 'yenile' çalıştırın (kamera kaymış olabilir).".format(DENETIM_ESIGI_PX))
        return 3
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("komut", choices=["tara", "dokun", "coz", "yenile", "denetle"])
    ap.add_argument("--goruntu", nargs=2, metavar=("UST", "YAN"))
    ap.add_argument("--guncelle", action="store_true", help="tara: kaba damalar yerini masa_damalari.json'a yaz")
    ap.add_argument("--calistir", action="store_true", help="dokun: kol hareket eder")
    ap.add_argument("--tarama", help="coz: son_tarama.json yerine başka bir tarama.json")
    gv.arguman_ekle(ap)
    a = ap.parse_args()
    if a.komut == "tara":
        return tara(a)
    if a.komut == "dokun":
        if not a.calistir:
            plan = dokunus_plani(md.oku())
            print("Dokunuş planı ({} adım; kol hareket etmedi, gerçek dokunuş için --calistir):".format(len(plan)))
            for ad, i, k, yaw, tcp in plan:
                print("  {} köşe {:2d} @ ({:7.1f}, {:7.1f})  yaw {:4.0f}".format(ad, i, k[0], k[1], yaw))
            return 0
        return dokun(a)
    if a.komut == "coz":
        return coz(a)
    if a.komut == "yenile":
        return yenile(a)
    return denetle(a)


if __name__ == "__main__":
    sys.exit(main())
