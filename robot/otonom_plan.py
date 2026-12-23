"""Bir kabın alınma planı: kapak konumu, tutucu yönü, duraklar. Robota bağlanmaz.

Kullanım:
  # kapak üstü yüksekliği katalogdan (etiket id 1 = 0,5 L şişe):
  python robot/otonom_plan.py --ust-piksel 1310 640 --tip 1

  # yükseklik yan kameradan (kapak siluetinin en üst satırı):
  python robot/otonom_plan.py --ust-piksel 1310 640 --yan-satir 412

  # kameraları bir görüntüden etiket bularak (cv2 gerekir):
  python robot/otonom_plan.py --ust-goruntu ust.png

Kameralar kalibrasyon/iki_kamera.json'dan okunur. Dosya yoksa üst kamera mevcut
kalibrasyon.json'dan, yan kamera önerilen konumdan (--yan-konum, --yan-egim) kurulur;
bu durumda yan kamera sonuçları yalnızca TAHMİNDİR.

Çıktı, ilk donanım denemesinde adım adım ilerlemek için adim.py komutlarını da yazar.
Her adımdan sonra yan kamera fotoğrafına bakılır; kapalı döngü düzeltmesi
kavrama.KapaliDongu ile hesaplanır.

Durum: plan çıktısı bu ortamda denetlendi; kameralar ve robotla DENENMEDİ.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "kalibrasyon"))

import etiket  # noqa: E402
import geometri as geo  # noqa: E402
import guvenlik as gv  # noqa: E402
import kavrama  # noqa: E402

ONERILEN_YAN_KONUM = (0.0, -900.0, -9.3 + 300.0)
ONERILEN_YAN_HEDEF = (0.0, -260.0, 120.0)
ONERILEN_YAN_EGIM = 12.0


def kameralar(args):
    yol = HERE.parent / "kalibrasyon" / "iki_kamera.json"
    if yol.exists():
        import iki_kamera_kalibre as ikk
        k = ikk.kameralari_yukle(yol)
        return k["ust"], k["yan"], "iki_kamera.json"
    ust = geo.Kamera.ust_kamera_json()
    yan = geo.Kamera.bakan(tuple(args.yan_konum), ONERILEN_YAN_HEDEF, asagi_egim_deg=args.yan_egim, ad="yan")
    return ust, yan, "tahmin (iki_kamera.json yok)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ust-piksel", nargs=2, type=float, metavar=("U", "V"))
    ap.add_argument("--ust-goruntu")
    ap.add_argument("--tip", type=int, help="katalogdaki etiket id'si")
    ap.add_argument("--yan-satir", type=float, help="yan kamerada kapak siluetinin en üst satırı")
    ap.add_argument("--kapak-cap", type=float, default=31.0)
    ap.add_argument("--yan-konum", nargs=3, type=float, default=ONERILEN_YAN_KONUM)
    ap.add_argument("--yan-egim", type=float, default=ONERILEN_YAN_EGIM)
    ap.add_argument("--tasima-z", type=float, default=230.0)
    a = ap.parse_args()

    ust, yan, kaynak = kameralar(a)
    print("Kameralar:", kaynak)
    katalog = etiket.katalog_oku()

    if a.ust_goruntu:
        import cv2
        tespit = etiket.etiketleri_bul(cv2.imread(a.ust_goruntu))
        kaplar, bilinmeyen = etiket.kaplari_konumla(tespit, ust, katalog)
        for b in bilinmeyen:
            print("Katalogda olmayan etiket:", b["id"])
        if not kaplar:
            print("Katalogdaki bir etiket bulunamadı.")
            return 2
        sirali = etiket.alma_sirasi(kaplar, yan.merkez)
        print("Alma sırası:", [(c["id"], c["onunde"]) for c in sirali])
        hedef = next((c for c in sirali if not c["onunde"]), sirali[0])
        xyz, yaricap = np.array(hedef["xyz"]), hedef["kapak_yaricap"]
    elif a.ust_piksel and a.yan_satir is not None:
        r = geo.kapak_yuksekligi(ust, a.ust_piksel, yan, a.yan_satir, kapak_yaricap=a.kapak_cap / 2)
        xyz, yaricap = r["xyz"], a.kapak_cap / 2
        print("Yan kamerada beklenen sütun: {:.1f} (gözlenenle karşılaştırın; fark kalibrasyon hatası)".format(r["yan_u_beklenen"]))
    elif a.ust_piksel and a.tip is not None:
        tip = katalog[a.tip]
        z = etiket.MASA_Z + tip["kapak_ustu_masadan_mm"] + tip.get("etiket_kalinligi_mm", 0.0)
        xyz, yaricap = geo.bilinen_yukseklikte(ust, *a.ust_piksel, z), tip["kapak_capi_mm"] / 2
    else:
        ap.error("--ust-piksel ile birlikte --tip ya da --yan-satir verin, veya --ust-goruntu kullanın")

    print("Kapak üstü: x={:.1f} y={:.1f} z={:.1f} mm".format(*xyz))
    yaw = kavrama.yaw_sec(xyz, yan.merkez)
    print("Tutucu yaw: {:.1f}° (kapanma yönü yan kameranın bakışına dik)".format(yaw))
    uv = yan.izdusum(geo.kapak_ust_noktasi(xyz, yan, yaricap))
    print("Yan kamerada kapak: ({:.0f}, {:.0f}) px, 1 px ≈ {:.2f} mm{}".format(
        uv[0], uv[1], yan.mm_piksel(xyz), "" if yan.karede_mi(uv, 20) else "  !!! KARE DIŞI"))
    try:
        duraklar = kavrama.kavrama_duraklari(xyz, yaw, tasima_z=a.tasima_z, kapak_yaricap=yaricap)
    except gv.GuvenlikHatasi as e:
        print("GÜVENLİK: plan reddedildi:", e)
        return 3
    print("\nDuraklar:")
    for d in duraklar:
        print("  {:8s} x={:7.1f} y={:7.1f} z={:6.1f} yaw={:6.1f}  sonra: {}".format(
            d["anahtar"], d["x"], d["y"], d["z"], d["yaw"], d["sonra"] or "-"))
    print("\nİlk donanım denemesi için adım adım (her adımdan sonra fotoğrafa bakın):")
    for d in duraklar[:2]:
        print("  python robot/adim.py git {:.1f} {:.1f} {:.1f} --yaw {:.1f} --etiket {}".format(
            d["x"], d["y"], d["z"], d["yaw"], d["anahtar"]))
    print("  (yaklaşmada yan kamera farkı ölçülür, kavrama.KapaliDongu düzeltmeyi verir; sonra kavrama durağı)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
