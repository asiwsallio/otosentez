"""Acili yan kamera icin aday konumlari karsilastirir (tahmin, olcum degil).
Robot cercevesi mm; masa z = -9.3. A4tech: f ~1730 px, 1920x1080 varsayimi."""
import numpy as np
F, W, H = 1730.0, 1920, 1080
MASA = -9.3
def bolge(n=40):
    pts = []
    for r in np.linspace(150, 380, n):
        for a in np.linspace(-np.pi, 0, 4 * n):
            x, y = r * np.cos(a), r * np.sin(a)
            if y <= -120:
                pts.append((x, y))
    return np.array(pts)
def kamera(poz, hedef, pitch_deg):
    poz = np.array(poz, float); d = np.array(hedef, float) - poz
    yaw = np.arctan2(d[1], d[0]); p = np.radians(pitch_deg)
    ileri = np.array([np.cos(p) * np.cos(yaw), np.cos(p) * np.sin(yaw), -np.sin(p)])
    sag = np.array([np.sin(yaw), -np.cos(yaw), 0.0]); asagi = np.cross(ileri, sag)
    return poz, np.vstack([sag, asagi, ileri])
def projeksiyon(cam, P):
    poz, R = cam; q = (P - poz) @ R.T
    return F * q[:, 0] / q[:, 2] + W / 2, F * q[:, 1] / q[:, 2] + H / 2, q[:, 2]
def degerlendir(ad, poz, hedef, pitch):
    cam = kamera(poz, hedef, pitch); xy = bolge()
    sonuc = {}
    for etiket, z in [("masa", MASA), ("kapak_ustu", 182.0), ("parmak+30", 230.0)]:
        P = np.c_[xy, np.full(len(xy), z)]
        u, v, d = projeksiyon(cam, P)
        ic = (u > 20) & (u < W - 20) & (v > 20) & (v < H - 20) & (d > 0)
        sonuc[etiket] = (ic.mean() * 100, d.min(), d.max())
    # bakis ile disa dogru yaricap arasindaki aci (kucuk = parmak onkol onunde)
    P = np.c_[xy, np.zeros(len(xy))]
    v1 = np.array(poz)[:2] - xy; v2 = xy
    cosa = (v1 * v2).sum(1) / np.linalg.norm(v1, axis=1) / np.linalg.norm(v2, axis=1)
    aci = np.degrees(np.arccos(cosa))
    print(f"\n{ad}: konum {poz}, pitch {pitch} derece")
    for k, (yuzde, dmin, dmax) in sonuc.items():
        print(f"  {k:11s} karede %{yuzde:5.1f}  uzaklik {dmin:4.0f}-{dmax:4.0f} mm  -> {dmin/F:.2f}-{dmax/F:.2f} mm/px")
    print(f"  bakis-yaricap acisi: medyan {np.median(aci):.0f}, en kotu {aci.max():.0f} derece (90 ustu = onkol arada kalabilir)")
masa_ustu = lambda h: MASA + h
degerlendir("A) Karsi taraf, orta (onerilen)", (0, -900, masa_ustu(300)), (0, -260, 120), 12)
degerlendir("A') Karsi taraf, daha yakin", (0, -800, masa_ustu(300)), (0, -260, 120), 12)
degerlendir("B) Kose, capraz 45", (-560, -760, masa_ustu(300)), (60, -250, 120), 12)
degerlendir("C) Bugunku yer, yatay", (-370, -265, masa_ustu(90)), (300, -265, 90), 0)
