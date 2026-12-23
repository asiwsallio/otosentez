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
PARMAK_ACIKLIK = 39.0        # açık tutucu, parmak iç kenarları arası (mm)
PARMAK_BOY_GORUNEN = 25.0    # parmak ucundan yukarı görünen kısım (mm)
KOYU_ESIK = 70               # gri seviye; parmaklar siyah


def _mavi_maske(img):
    import cv2
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, *MAVI_HSV)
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
    m = _mavi_maske(img)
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


def bul(kareler, ust, yan, katalog, tip_id=1):
    """Şişenin konumu. Döner: sözlük; 'xyz' kullanılacak kapak üstü merkezi, 'sorun' None değilse durulur."""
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


def parmaklar(img, yan, tcp_xyz, yaw_deg, pencere=45):
    """Yan kamerada iki parmağın uçları. Döner {'uclar': [(u,v),(u,v)], 'orta': (u,v), 'beklenen_orta'} ya da None."""
    import cv2
    gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    H, W = gri.shape
    uclar, beklenen = [], []
    for p in parmak_noktalari(tcp_xyz, yaw_deg):
        a = yan.izdusum(p)
        b = yan.izdusum(p + [0, 0, PARMAK_BOY_GORUNEN])
        beklenen.append(a)
        x0 = int(max(0, min(a[0], b[0]) - pencere)); x1 = int(min(W, max(a[0], b[0]) + pencere))
        y0 = int(max(0, min(a[1], b[1]) - pencere)); y1 = int(min(H, max(a[1], b[1]) + pencere))
        if x1 - x0 < 5 or y1 - y0 < 5:
            return None
        koyu = (gri[y0:y1, x0:x1] < KOYU_ESIK).astype(np.uint8)
        n, lab, st, ce = cv2.connectedComponentsWithStats(koyu)
        aday = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > 40]
        if not aday:
            return None
        i = max(aday, key=lambda j: st[j, cv2.CC_STAT_AREA])
        ys, xs = np.where(lab == i)
        alt = ys >= np.percentile(ys, 90)                 # en alttaki %10: parmak ucu
        uclar.append((float(xs[alt].mean()) + x0, float(ys[alt].mean()) + y0))
    orta = ((uclar[0][0] + uclar[1][0]) / 2, (uclar[0][1] + uclar[1][1]) / 2)
    bo = ((beklenen[0][0] + beklenen[1][0]) / 2, (beklenen[0][1] + beklenen[1][1]) / 2)
    return {"uclar": uclar, "orta": orta, "beklenen_orta": bo}
