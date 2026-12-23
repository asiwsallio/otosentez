"""Yan kamera goruntusunde parmaklari (koyu dikey seritler) ve mavi kapagi olcer.
Kullanim: python yan_olc.py goruntu.png [goruntu2.png ...]

Kapak arama bolgesi yan_kamera.py'deki kamera konumundan hesaplanir (eskiden yatay
bakan kamera icin sutun 500-1500, satir < 700 sabitti). Yan kamera egik baktigi icin
kapagin ust yuzu gorunur, boy/en orani 0,5-0,85 olur.
Parmak olcumu 15 Aralik duzeni icin yazildi (parmaklar kapagin ustunde dikey seritler);
yeni acida parmaklar 23 Aralik karelerinde gorunmedi, bu kisim donanimda yeniden denenmeli.
"""
import os
import sys
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import yan_kamera as yk   # noqa: E402

X0, X1, Y0, Y1 = yk.kapak_arama_bolgesi(yk.yan_kamera()[0])  # aranacak sutun ve satir araligi


def gruplar(idx, bosluk=2):
    g = []
    for c in idx:
        if g and c - g[-1][-1] <= bosluk:
            g[-1].append(c)
        else:
            g.append([c])
    return g


def olc(yol):
    im = cv2.imread(yol)
    gri = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (100, 120, 40), (130, 255, 255))
    m[:, :X0] = 0
    m[:, X1:] = 0
    m[:Y0] = 0
    m[Y1:] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    adaylar = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > 1200
               and 40 <= st[i, cv2.CC_STAT_WIDTH] <= 200
               and st[i, cv2.CC_STAT_HEIGHT] < 1.2 * st[i, cv2.CC_STAT_WIDTH]]
    en_ust = min(adaylar, key=lambda i: st[i, cv2.CC_STAT_TOP])
    m = np.where(lab == en_ust, 255, 0).astype(np.uint8)
    ys, xs = np.where(m > 0)
    k_ust = int(np.percentile(ys, 1))
    k_alt = int(np.percentile(ys, 99))
    # kapagin ust yarisinda sol/sag kenar
    orta_satir = (k_ust + k_alt) // 2
    sat = np.where(m[k_ust + 3:orta_satir].any(0))[0]
    k_sol, k_sag = sat.min(), sat.max()
    print(yol.split("\\")[-1].split("/")[-1])
    print("  kapak: sutun {}-{} (orta {:.1f}, genislik {}), satir {}-{}".format(
        k_sol, k_sag, (k_sol + k_sag) / 2, k_sag - k_sol, k_ust, k_alt))
    # parmaklar: kapak ustundeki koyu seritler; her satirda koyu gruplar
    parmak = {}
    for r in range(0, k_ust - 8):
        a0 = max(0, k_sol - 130)
        row = gri[r, a0:k_sag + 130]
        koyu = np.where(row < 135)[0] + a0
        for gp in gruplar(koyu):
            if len(gp) < 6 or len(gp) > 40:
                continue
            c = (gp[0] + gp[-1]) / 2
            # kapak icindeki koyu bolgeleri at
            anahtar = "sol" if c < (k_sol + k_sag) / 2 else "sag"
            parmak.setdefault(anahtar, []).append((r, gp[0], gp[-1]))
    sonuc = {}
    for ad in ("sol", "sag"):
        if ad not in parmak:
            print("  {} parmak: gorunmuyor".format(ad))
            continue
        p = parmak[ad]
        alt = max(r for r, _, _ in p)
        son = [q for q in p if q[0] >= alt - 15]
        sol = int(np.median([q[1] for q in son]))
        sag = int(np.median([q[2] for q in son]))
        sonuc[ad] = (sol, sag, alt)
        print("  {} parmak: sutun {}-{}, alt uc satir {}".format(ad, sol, sag, alt))
    if "sol" in sonuc and "sag" in sonuc:
        ic_sol, ic_sag = sonuc["sol"][1], sonuc["sag"][0]
        orta = (ic_sol + ic_sag) / 2
        kap_orta = (k_sol + k_sag) / 2
        print("  parmak cifti orta {:.1f}  ic aralik {} px  | kapak - parmak = {:+.1f} px".format(
            orta, ic_sag - ic_sol, kap_orta - orta))
        print("  bosluk: sol {} px, sag {} px | parmak ucu kapak ustunden {} px yukarda".format(
            k_sol - ic_sol, ic_sag - k_sag, k_ust - max(sonuc["sol"][2], sonuc["sag"][2])))


for y in sys.argv[1:]:
    olc(y)
