"""Nokta ciftleriyle kalibrasyonu yeniden hesaplar (varsayimlari ortadan kaldirir).

noktalar.csv bicimi (baslik satiri sart):
    u,v,x,y,z,derinlik_m
    1318.95,725.12,0,-200,-10,
    ...
  u,v        : isaretin renk goruntusundeki pikseli (1920x1080)
  x,y,z      : robotun o noktadaki TCP koordinati (mm)
  derinlik_m : bos birakilirsa nokta masa duzleminde kabul edilir (masadaki isaretler icin)

Yontem:
  - Tum noktalar masadaysa (veya < 3 nokta): masa duzlemi sabit, duzlem icinde
    donme + oteleme (2B Procrustes). 2 nokta yeterli.
  - >= 3 nokta ve yukseklik farki >= 30 mm: tam 3B rijit donusum (Kabsch/SVD).
Her noktanin hatasi mm olarak yazilir. --kaydet verilirse kalibrasyon.json guncellenir
(eskisi kalibrasyon.yedek.json olarak saklanir).

Kullanim: python refine.py noktalar.csv [--kaydet]
"""
import csv, json, os, shutil, sys
import numpy as np
from robot_koordinat import Kalibrasyon, HERE


def kabsch(A, B):
    """B ~ R A + t (satirlar nokta). R, t dondurur."""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    S = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ S @ U.T
    return R, cb - R @ ca


def main():
    yol = sys.argv[1]
    k = Kalibrasyon()
    rows = list(csv.DictReader(open(yol, encoding="utf-8")))
    Pc, Pr, masada = [], [], []
    for r in rows:
        dz = r.get("derinlik_m", "").strip()
        Pc.append(k.pikselden_kameraya(float(r["u"]), float(r["v"]), float(dz) if dz else None))
        Pr.append([float(r["x"]), float(r["y"]), float(r["z"])])
        masada.append(not dz)
    Pc, Pr = np.array(Pc), np.array(Pr) / 1000.0
    N = len(Pc)
    if N < 2:
        sys.exit("En az 2 nokta gerekli.")

    once = np.array([k.kameradan_robota(p) for p in Pc])
    print("Mevcut kalibrasyonla hata (mm):")
    for i in range(N):
        e = once[i] - Pr[i] * 1000
        print(f"  #{i+1} robot {Pr[i]*1000} -> tahmin {once[i].round(1)}  hata {e.round(1)}  |{np.linalg.norm(e):.1f}|")

    tam3b = N >= 3 and np.ptp(Pr[:, 2]) >= 0.03
    if tam3b:
        R, t = kabsch(Pc, Pr)                   # p_robot = R p_cam + t
        yontem = "3B Kabsch"
    else:
        # masa duzlemini koru: robot Z = duzlem normali; yalniz Z etrafinda donme + XY oteleme
        Zc = k.n
        Xc0 = k.R[0] - (k.R[0] @ Zc) * Zc
        Xc0 /= np.linalg.norm(Xc0)
        Yc0 = np.cross(Zc, Xc0)
        B = np.stack([Xc0, Yc0, Zc])            # gecici duzlem cercevesi
        A2 = (Pc @ B.T)[:, :2]
        B2 = Pr[:, :2]
        ca, cb = A2.mean(0), B2.mean(0)
        H = (A2 - ca).T @ (B2 - cb)
        th = np.arctan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
        R2 = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        t2 = cb - R2 @ ca
        R = np.eye(3)
        R[:2, :2] = R2
        R = R @ B
        tz = np.mean(Pr[:, 2] - (Pc @ Zc))
        t = np.array([t2[0], t2[1], tz])
        yontem = "duzlem ici 2B (masa normali sabit)"

    sonra = (Pc @ R.T + t) * 1000
    hata = np.linalg.norm(sonra - Pr * 1000, axis=1)
    print(f"\nYeni donusum ({yontem}), nokta basina hata (mm):")
    for i in range(N):
        print(f"  #{i+1} {hata[i]:.2f}")
    print(f"  RMS {np.sqrt(np.mean(hata**2)):.2f} mm")
    dR = R @ k.R.T
    aci = np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))
    print(f"Onceki kalibrasyona gore donme farki: {aci:.2f} derece")

    if "--kaydet" in sys.argv:
        jp = os.path.join(HERE, "kalibrasyon.json")
        shutil.copy(jp, os.path.join(HERE, "kalibrasyon.yedek.json"))
        c = json.load(open(jp, encoding="utf-8"))
        O = -R.T @ t
        T = np.eye(4)
        T[:3, :3] = R * 1000
        T[:3, 3] = t * 1000
        c["T_kamera_m_to_robot_mm"] = T.round(6).tolist()
        c["R_robot_from_kamera"] = R.round(8).tolist()
        c["robot_orijini_kamerada_m"] = O.round(6).tolist()
        c["durum"] = f"refine.py: {N} nokta, {yontem}, RMS {np.sqrt(np.mean(hata**2)):.2f} mm"
        c["refine_noktalari"] = rows
        json.dump(c, open(jp, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        print("kalibrasyon.json guncellendi (yedek: kalibrasyon.yedek.json)")


if __name__ == "__main__":
    main()
