"""Yaw işaretini robotta doğrulama (kavrama.YAW_ISARETI). KOL HAREKET EDER.

  python robot/yaw_denetle.py --calistir

Tutucu BOŞ olmalı (kalem çıkarılmış). Kol (0, −260, 230)'a yaw −90 ile, sonra yaw 45 ile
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
        code, p = arm.get_position()
        st = [("kalk", "kalk", (p[0], p[1]), max(p[2], NOKTA[2]), 20.0, None),
              ("yaw-90", "yaw -90", NOKTA[:2], NOKTA[2], min(a.hiz, 60.0), None, -90.0),
              ("yaw45", "yaw 45", NOKTA[:2], NOKTA[2], min(a.hiz, 60.0), None, 45.0)]
        if not t.guvenli_kontrol(st, kuru_atla=a.kuru_atla):
            print("Ön kontrol geçmedi, kol hareket etmedi.")
            return 4
        t.grip("ac")
        for s in st:
            if not t.move(s[1], s[2], s[3], s[4], s[6] if len(s) > 6 else None):
                print("Hareket başarısız; durdu.")
                return 5
            if len(s) > 6:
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
