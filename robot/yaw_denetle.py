"""Yaw işaretini robotta doğrulama (kavrama.YAW_ISARETI). KOL HAREKET EDER.

  python robot/yaw_denetle.py --calistir

Tutucu BOŞ olmalı (kalem çıkarılmış). Kol başlangıç konumundan (baslangic.py) başlar ve
oraya döner. Arada (0, −260, 230)'a yaw −90 ile, sonra yaw 45 ile
gider ve her durakta iki kameradan fotoğraf çeker (robot/adim_kayit/). İşaret +1 doğruysa
yaw 45'te parmaklar robotun x = −y çizgisinde kapanır: üst kamera fotoğrafında iki parmağı
birleştiren çizgi sol üstten sağ alta (\\) uzanır. Ters yöndeyse (/) işaret −1'dir.

Cevabınız kalibrasyon/yaw_isareti.json'a yazılır; deneme döngüsü bu kayıt olmadan kavramaz.
Emin değilseniz 'b' (bilmiyorum) deyin: kayıt yazılmaz.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import baslangic as bas  # noqa: E402
import guvenlik as gv  # noqa: E402
import kavrama  # noqa: E402

NOKTA = (0.0, -260.0, 230.0)


def kaydet(isaret, aciklama, yol=None):
    yol = yol or kavrama.YAW_ISARETI_JSON
    k = {"dogrulandi": True, "isaret": int(isaret), "tarih": time.strftime("%Y-%m-%d %H:%M:%S"),
         "nasil": aciklama}
    with open(yol, "w", encoding="utf-8") as f:
        json.dump(k, f, ensure_ascii=False, indent=1)
    return k


def main(giris=input):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calistir", action="store_true", help="KOL HAREKET EDER")
    ap.add_argument("--hiz", type=float, default=60.0)
    gv.arguman_ekle(ap)
    a = ap.parse_args()
    d = kavrama.yaw_dogrulamasi()
    print("Şu anki kayıt:", d if d else "yok (doğrulanmadı)")
    if not a.calistir:
        print("Kol hareket etmedi. Denetim için --calistir.")
        return 0
    import adim
    import beher_tasi as bt
    import kayit
    from xarm.wrapper import XArmAPI
    if giris("Tutucu boş mu (kalem çıkarıldı mı)? (e/h) ").strip().lower() != "e":
        print("Önce kalemi çıkarın: python robot/adim.py tutucu ac (kalemi elinizle tutun).")
        return 0
    arm = XArmAPI(bt.ARM_IP, is_radian=False)
    t = bt.Tasiyici(arm, kayit=kayit.KosuKaydi("yaw_denetle"))
    t.carpismada_dur = True
    try:
        if not t.init():
            return 3
        sorun = t.baslangic_kaydi_sorunu() or t.baslangicta_mi()
        if sorun:
            print("Kol başlangıç konumunda değil: {}. Önce: python robot/adim.py baslangic --tutucu-bos".format(sorun))
            return 4
        hiz = min(a.hiz, 60.0)
        st = bas.cikis(NOKTA[:2], NOKTA[2], -90.0, hiz, 20.0)[:-1] + [
              ("yaw-90", "yaw -90", NOKTA[:2], NOKTA[2], hiz, None, -90.0),
              ("yaw45", "yaw 45", NOKTA[:2], NOKTA[2], hiz, None, 45.0)] + bas.donus(NOKTA[:2], NOKTA[2], 45.0, hiz, 20.0)
        if not t.guvenli_kontrol(st, kuru_atla=a.kuru_atla, son_eklem=bas.EKLEM):
            print("Ön kontrol geçmedi, kol hareket etmedi.")
            return 4
        t.grip("ac")
        for s in st:
            if t.duraklari_git([s]):
                print("Hareket başarısız; durdu.")
                return 5
            if s[0] in ("yaw-90", "yaw45"):
                adim.foto(s[0])
        print("Fotoğraflar robot/adim_kayit/ altında (son ikisi: yaw-90 ve yaw45).")
        cevap = giris("yaw 45'te üst fotoğrafta parmak çizgisi hangi yönde? \\ = sol üstten sağ alta, "
                      "/ = sağ üstten sol alta, b = emin değilim: ").strip()
        if cevap == "\\":
            print("Kaydedildi:", kaydet(+1, "yaw 45: parmak çizgisi sol üst - sağ alt (operatör)"))
        elif cevap == "/":
            print("Kaydedildi:", kaydet(-1, "yaw 45: parmak çizgisi sağ üst - sol alt (operatör)"))
        else:
            print("Kayıt yazılmadı. Fotoğrafları ofisteki oturuma ya da bana gönderin.")
        return 0
    finally:
        t.close()


if __name__ == "__main__":
    sys.exit(main())
