"""Şişeyi iki kamerada bulma ve yan kamerada parmakları ölçme.

  ust_kapak   : üst kamerada kapaktaki etiket (DICT_4X4_50); yoksa mavi kapak lekesi
  yan_kapak   : yan kamerada mavi kapak (beklenen yerin çevresinde, eğik bakışa göre süzgeç)
  bul         : ikisini birleştirir: katalog yüksekliğiyle konum, yan kamerayla üçgenleme,
                ikisinin farkı (kalibrasyon tutarlılığı)
  parmaklar   : yan kamerada açık parmakların uçları (koyu iki leke, beklenen yerlerin çevresinde)

Hepsi cv2 ister (laboratuvar bilgisayarı). Durum: sentetik görüntülerle test edildi;
gerçek görüntüde DENENMEDİ. 23 Aralık karelerinde parmaklar görünmedi; parmak ölçümü
bulamazsa döngü düzeltmesiz devam eder ve bunu kayda yazar.
"""
import numpy as np

import etiket
import geometri as geo
import kavrama
import yan_kamera as yk

MAVI_HSV = ((100, 120, 40), (130, 255, 255))
# Yan kamera kapağı daha soluk ve koyu görüyor. 23 Aralık'ta 6 gerçek karede kapağın doygunluğu 75-140
# (ortanca ~105), parlaklığı 40-95 çıktı; 120 eşiği kapağı parçalıyor, kalkış bu yüzden ölçülemiyordu.
YAN_MAVI_HSV = ((105, 80, 30), (135, 255, 255))
PARMAK_ACIKLIK = 39.0        # açık tutucu, parmak iç kenarları arası (mm)
PARMAK_BOY_GORUNEN = 25.0    # parmak ucundan yukarı görünen kısım (mm)
KOYU_ESIK = 70               # gri seviye; parmaklar siyah


def _mavi_maske(img, aralik=MAVI_HSV):
    import cv2
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, *aralik)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))


def ust_kapak(img, ust, katalog, tip_id=1, masa_z=etiket.MASA_Z):
    """{'yontem', 'uv', 'xyz', 'sorun'}. xyz: katalog yüksekliğinde kapak üstü merkezi."""
    import cv2
    tip = katalog[tip_id]
    z = masa_z + tip["kapak_ustu_masadan_mm"] + tip.get("etiket_kalinligi_mm", 0.0)
    tespit = etiket.etiketleri_bul(img)
    bizim = [t for t in tespit if t["id"] == tip_id]
    if len(bizim) > 1:
        return {"yontem": "etiket", "sorun": "etiket id {} iki kez görünüyor @ {}".format(
            tip_id, [tuple(round(v) for v in t["merkez"]) for t in bizim])}
    if len(bizim) == 1:
        uv = np.array(bizim[0]["merkez"])
        xyz = geo.bilinen_yukseklikte(ust, *uv, z)
        return {"yontem": "etiket", "uv": uv.tolist(), "xyz": xyz.tolist(), "kenar_px": bizim[0]["kenar_px"],
                "beklenen_kenar_px": tip.get("etiket_kenar_mm", 20.0) / ust.mm_piksel(xyz), "sorun": None}
    # etiket yok: mavi kapak lekesi (kapak üstten daire görünür)
    m = _mavi_maske(img)
    n, lab, st, ce = cv2.connectedComponentsWithStats(m)
    cap_px = tip["kapak_capi_mm"] / ust.mm_piksel(np.array([60.0, -280.0, z]))
    alan0 = np.pi / 4 * cap_px ** 2
    aday = [i for i in range(1, n) if 0.4 * alan0 < st[i, cv2.CC_STAT_AREA] < 2.5 * alan0
            and 0.6 < st[i, cv2.CC_STAT_WIDTH] / max(1, st[i, cv2.CC_STAT_HEIGHT]) < 1.6]
    if not aday:
        return {"yontem": "renk", "sorun": "üst kamerada ne etiket ne de mavi kapak bulundu"}
    if len(aday) > 1:
        return {"yontem": "renk", "sorun": "üst kamerada {} mavi kapak adayı var; tek şişe bırakın".format(len(aday))}
    uv = np.array(ce[aday[0]], float)
    xyz = geo.bilinen_yukseklikte(ust, *uv, z)
    return {"yontem": "renk", "uv": uv.tolist(), "xyz": xyz.tolist(), "sorun": None}


def kapak_alt_noktasi(merkez_xyz, yan, kapak_yaricap, kapak_boy):
    """Yan kamerada kapağın en alt noktası: kameraya yakın kenarın alt ucu (kamera kapağın üstünde)."""
    c = np.asarray(merkez_xyz, float)
    yatay = c[:2] - yan.merkez[:2]
    yatay /= np.linalg.norm(yatay)
    return np.array([c[0] - kapak_yaricap * yatay[0], c[1] - kapak_yaricap * yatay[1], c[2] - kapak_boy])


def kapak_cevresi(merkez_xyz, yan, kapak_yaricap, kapak_boy):
    """Kapağın yan kamerada görünen sınır noktaları: üst ve alt halkanın sağı, solu ve kameraya yakın ucu."""
    c = np.asarray(merkez_xyz, float)
    g = c[:2] - yan.merkez[:2]
    g /= np.linalg.norm(g)
    yonler = (np.array([-g[1], g[0]]), np.array([g[1], -g[0]]), -g)
    return np.array([[c[0] + kapak_yaricap * y[0], c[1] + kapak_yaricap * y[1], c[2] - dz]
                     for y in yonler for dz in (0.0, kapak_boy)])


def yan_kapak(img, yan, kapak_ust_xyz, cap=31.0, boy=10.5, pencere=120):
    """Yan kamerada kapak: sözlük ya da None.

    Kapağın üstündeki etiket eğik bakışta üst kenarı örttüğü için ölçüm kapağın ALT kenarından
    yapılır (v_alt: orta sütunlardaki en alt mavi satır; kameraya yakın alt kenar). u_orta, kapak
    gövdesinin (alt yarısının) yatay ortası. v_ust da verilir ama etiket yüzünden güvenilmez.
    """
    import cv2
    c = np.asarray(kapak_ust_xyz, float)
    u0, v0 = yan.izdusum(geo.kapak_ust_noktasi(c, yan, cap / 2))
    ua, va = yan.izdusum(kapak_alt_noktasi(c, yan, cap / 2, boy))
    w0 = cap / yan.mm_piksel(c)
    m = _mavi_maske(img, YAN_MAVI_HSV)
    H, W = m.shape
    x0, x1 = int(max(0, u0 - pencere)), int(min(W, u0 + pencere))
    y0, y1 = int(max(0, v0 - pencere)), int(min(H, va + pencere))
    if x1 <= x0 or y1 <= y0:
        return None
    alt = m[y0:y1, x0:x1]
    n, lab, st, ce = cv2.connectedComponentsWithStats(alt)
    aday = [i for i in range(1, n) if 0.6 * w0 <= st[i, cv2.CC_STAT_WIDTH] <= 1.5 * w0
            and st[i, cv2.CC_STAT_HEIGHT] < 1.6 * st[i, cv2.CC_STAT_WIDTH]
            and st[i, cv2.CC_STAT_AREA] > 0.1 * w0 * w0]
    if not aday:
        return None
    i = min(aday, key=lambda j: (ce[j][0] + x0 - ua) ** 2 + (st[j, cv2.CC_STAT_TOP] + st[j, cv2.CC_STAT_HEIGHT] + y0 - va) ** 2)
    ys, xs = np.where(lab == i)
    sol, sag = xs.min(), xs.max()
    orta = (xs > sol + 0.25 * (sag - sol)) & (xs < sag - 0.25 * (sag - sol))
    # orta sütunlarda her sütunun en alt mavi pikseli; medyanı alt kenar
    alt_satirlar = [ys[orta & (xs == x)].max() for x in np.unique(xs[orta])]
    v_alt = float(np.median(alt_satirlar)) + 0.5 + y0 if alt_satirlar else float(ys.max()) + y0
    govde = ys > np.percentile(ys, 50)
    u_orta = (float(xs[govde].min()) + float(xs[govde].max())) / 2 + x0
    return {"v_alt": v_alt, "u_orta": u_orta, "v_ust": float(ys.min()) + y0, "genislik_px": float(sag - sol + 1),
            "beklenen_u": float(ua), "beklenen_v_alt": float(va), "beklenen_v_ust": float(v0),
            "beklenen_genislik_px": float(w0)}


def kapak_yuksekligi_alttan(ust, ust_uv, yan, v_alt, kapak_yaricap, kapak_boy, z_aralik=(0.0, 350.0)):
    """Üst kameradaki merkez ışını ve yan kameradaki alt kenar satırından kapak üstü (z ve xyz)."""
    o, d = ust.isin(*ust_uv)

    def satir(z):
        c = geo.duzlemle_kesisim(o, d, z)
        p = kapak_alt_noktasi(c, yan, kapak_yaricap, kapak_boy)
        return float(yan.izdusum(p)[1]), c, p

    lo, hi = z_aralik
    v_lo, v_hi = satir(lo)[0], satir(hi)[0]
    if not (min(v_lo, v_hi) <= v_alt <= max(v_lo, v_hi)):
        raise ValueError("yan kameradaki satır {:.1f} aralığa düşmüyor".format(v_alt))
    artan = v_lo < v_hi
    for _ in range(60):
        orta = (lo + hi) / 2
        if (satir(orta)[0] < v_alt) == artan:
            lo = orta
        else:
            hi = orta
        if hi - lo < 0.01:
            break
    z = (lo + hi) / 2
    _, c, p = satir(z)
    return {"xyz": c, "z": z, "yan_u_beklenen": float(yan.izdusum(p)[0]), "yan_mm_piksel": yan.mm_piksel(p)}


def bul(kareler, ust, yan, katalog, tip_id=1, ortuyor=None):
    """Şişenin konumu. Döner: sözlük; 'xyz' kullanılacak kapak üstü merkezi, 'sorun' None değilse durulur.

    ortuyor(kamera, noktalar): kol kameranın önünü kapatıyor mu (baslangic.kol_ortuyor). Kapağın bir
    kısmı bile kolun arkasındaysa yan ölçüm yapılmaz: yarım görünen kapak yanlış yükseklik verir.
    """
    out = {"sorun": None}
    if kareler.get("ust") is None:
        out["sorun"] = "üst kameradan görüntü yok"
        return out
    u = ust_kapak(kareler["ust"], ust, katalog, tip_id)
    out["ust"] = u
    if u.get("sorun"):
        out["sorun"] = u["sorun"]
        return out
    tip = katalog[tip_id]
    r = tip["kapak_capi_mm"] / 2
    xyz_kat = np.array(u["xyz"])
    out["xyz_katalog"] = xyz_kat.tolist()
    out["xyz"] = xyz_kat.tolist()
    out["kaynak"] = "katalog yüksekliği"
    boy = tip.get("kapak_yuksekligi_mm", 10.5)
    if ortuyor is not None and ortuyor(yan, kapak_cevresi(xyz_kat, yan, r, boy)):
        out["yan"] = None
        out["kol_ortuyor"] = True
        out["uyari"] = ("kol yan kameranın önünde, kapak görünmüyor; yalnız üst kamera ve katalog yüksekliği kullanıldı "
                        "(iki kamera karşılaştırılamadı)")
        return out
    y = yan_kapak(kareler["yan"], yan, xyz_kat, tip["kapak_capi_mm"], boy) if kareler.get("yan") is not None else None
    out["yan"] = y
    if y is None:
        out["uyari"] = "yan kamerada kapak bulunamadı; yalnız üst kamera ve katalog yüksekliği kullanıldı"
        return out
    try:
        h = kapak_yuksekligi_alttan(ust, u["uv"], yan, y["v_alt"], r, boy)
    except ValueError as e:
        out["uyari"] = "yan kamerayla yükseklik bulunamadı: {}".format(e)
        return out
    out["xyz_ucgen"] = np.asarray(h["xyz"]).tolist()
    out["yukseklik_farki_mm"] = float(h["z"] - xyz_kat[2])
    out["yan_sutun_farki_mm"] = float((y["u_orta"] - h["yan_u_beklenen"]) * h["yan_mm_piksel"])
    out["tutarli"] = abs(out["yukseklik_farki_mm"]) <= 4.0 and abs(out["yan_sutun_farki_mm"]) <= 3.0
    if out["tutarli"]:
        out["xyz"] = out["xyz_ucgen"]
        out["kaynak"] = "üst + yan üçgenleme"
    else:
        out["uyari"] = ("iki kamera uyuşmuyor: yükseklik farkı {:.1f} mm, yan sütun farkı {:.1f} mm; "
                        "kalibrasyon kaymış olabilir".format(out["yukseklik_farki_mm"], out["yan_sutun_farki_mm"]))
    return out


def parmak_noktalari(tcp_xyz, yaw_deg, aciklik=PARMAK_ACIKLIK):
    """Açık iki parmağın uç ortaları (robot)."""
    c = np.r_[kavrama.kapanma_yonu(yaw_deg), 0.0]
    t = np.asarray(tcp_xyz, float)
    return t + c * aciklik / 2, t - c * aciklik / 2


PARMAK_KALINLIK = 6.0        # kapanma yönünde (mm), kaba
PARMAK_GENISLIK = 22.0       # kapanmaya dik (mm), kaba
FARK_ESIK = 30               # arka plan karesine göre en az bu kadar koyulaşan piksel "değişmiş" sayılır


def _parmak_kutusu_px(yan, p, c):
    """Bir parmağın görünen kutusunun izdüşüm sınırları (u0, v0, u1, v1)."""
    d = np.array([-c[1], c[0], 0.0])
    pts = []
    for sc in (0.0, PARMAK_KALINLIK):
        for sd in (-PARMAK_GENISLIK / 2, PARMAK_GENISLIK / 2):
            for sz in (0.0, PARMAK_BOY_GORUNEN):
                pts.append(yan.izdusum(p + c * sc + d * sd + [0, 0, sz]))
    pts = np.asarray(pts, float)
    return pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()


def parmaklar(img, yan, tcp_xyz, yaw_deg, arka=None, pencere=45, gecersiz=None):
    """Yan kamerada iki parmağın uçları.

    gecersiz: arka karede kolun kendisinin kapladığı pikseller (baslangic.kol_maskesi). Kol çekilince
    oradan koyu arka plan çıkar ve parmak sanılabilir; parmak oraya düşüyorsa ölçülmez.
    arka: aynı denemede kol başlangıç konumundayken çekilen yan kare. Yalnız ona göre KOYULAŞAN koyu pikseller
    parmak adayı olur; masadaki damaların siyah kareleri iki karede de aynı olduğu için elenir.
    Aday lekenin boyu, eni ve iki ucun arası açık tutucuya (39 mm) uymalı. Şüphede None döner;
    sebebi parmaklar.son_sebep'te. Döner {'uclar', 'orta', 'beklenen_orta'}.
    """
    import cv2
    parmaklar.son_sebep = None

    def yok(sebep):
        parmaklar.son_sebep = sebep
        return None

    if arka is None:
        return yok("arka plan karesi yok (kol başlangıç konumundayken çekilen yan kare gerekli)")
    gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    gri0 = cv2.cvtColor(arka, cv2.COLOR_BGR2GRAY) if arka.ndim == 3 else arka
    if gri.shape != gri0.shape:
        return yok("arka plan karesinin boyutu farklı")
    H, W = gri.shape
    maske = ((gri < KOYU_ESIK) & ((gri0.astype(np.int16) - gri.astype(np.int16)) > FARK_ESIK)).astype(np.uint8)
    if gecersiz is not None:
        maske[gecersiz > 0] = 0
    maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    c = np.r_[kavrama.kapanma_yonu(yaw_deg), 0.0]
    uclar, beklenen = [], []
    for isaret, p in zip((1, -1), parmak_noktalari(tcp_xyz, yaw_deg)):
        a = yan.izdusum(p)
        beklenen.append(a)
        u0, v0, u1, v1 = _parmak_kutusu_px(yan, p, c * isaret)
        bw, bh = u1 - u0, v1 - v0
        x0 = int(max(0, u0 - pencere)); x1 = int(min(W, u1 + pencere))
        y0 = int(max(0, v0 - pencere)); y1 = int(min(H, v1 + pencere))
        if x1 - x0 < 5 or y1 - y0 < 5:
            return yok("parmak görüntünün dışında")
        if gecersiz is not None and np.any(gecersiz[int(max(0, v0)):int(max(0, v1)) + 1, int(max(0, u0)):int(max(0, u1)) + 1]):
            return yok("başlangıç karesinde kol tam burayı kapatıyor; arka plan bilinmiyor")
        # siyah parmak siyah karenin önündeyken fark görünmez: parça parça kalan parmağı düşeyde birleştir
        k = max(5, int(0.2 * bh))
        parca = cv2.morphologyEx(maske[y0:y1, x0:x1], cv2.MORPH_CLOSE, np.ones((k, 3), np.uint8))
        n, lab, st, ce = cv2.connectedComponentsWithStats(parca)
        aday = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= max(40, 0.15 * bw * bh)]
        if not aday:
            return yok("parmak görülmedi (kola göre değişen koyu leke yok)")
        i = max(aday, key=lambda j: st[j, cv2.CC_STAT_AREA])
        ys, xs = np.where(lab == i)
        if ys.max() >= y1 - y0 - 1:
            return yok("parmak lekesi pencerenin altına taşıyor")
        if st[i, cv2.CC_STAT_WIDTH] > 1.8 * bw + 6:
            return yok("leke parmak için fazla geniş ({} px, beklenen ~{:.0f})".format(st[i, cv2.CC_STAT_WIDTH], bw))
        if st[i, cv2.CC_STAT_HEIGHT] < 0.6 * bh:          # yarısı örtülü parmağın ucu yanlış ölçülür
            return yok("leke parmak için fazla kısa ({} px, beklenen ~{:.0f})".format(st[i, cv2.CC_STAT_HEIGHT], bh))
        alt = ys >= np.percentile(ys, 90)                 # en alttaki %10: parmak ucu
        uc = (float(xs[alt].mean()) + x0, float(ys[alt].mean()) + y0)
        if np.hypot(uc[0] - a[0], uc[1] - a[1]) > max(12.0, 0.3 * bh):
            return yok("parmak ucu beklenen yerden çok uzak")
        uclar.append(uc)
    olc = np.hypot(uclar[0][0] - uclar[1][0], uclar[0][1] - uclar[1][1])
    bek = np.hypot(beklenen[0][0] - beklenen[1][0], beklenen[0][1] - beklenen[1][1])
    if olc < 5 or not (0.6 <= olc / max(bek, 1e-6) <= 1.5):
        return yok("iki parmak ucunun arası açık tutucuya uymuyor ({:.0f} px, beklenen ~{:.0f})".format(olc, bek))
    orta = ((uclar[0][0] + uclar[1][0]) / 2, (uclar[0][1] + uclar[1][1]) / 2)
    bo = ((beklenen[0][0] + beklenen[1][0]) / 2, (beklenen[0][1] + beklenen[1][1]) / 2)
    return {"uclar": uclar, "orta": orta, "beklenen_orta": bo}


parmaklar.son_sebep = None
