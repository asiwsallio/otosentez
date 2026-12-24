"""23 Aralik: yan kameranin yeni (tahmini) konumuyla kapsama, olcek, kol ortmesi, yaw."""
import sys, math
import numpy as np
sys.path.insert(0, sys.argv[1] + "/robot"); sys.path.insert(0, sys.argv[1] + "/kalibrasyon")
import geometri as geo, yan_kamera as yk, kavrama, guvenlik as gv

def kapsama(yan, h_masadan, cap, ad):
    P = yk.is_alani_noktalari(yk.MASA_Z + h_masadan, 24, 37)
    ok = []; mm = []; lift = []; oran = []
    for p in P:
        ust = geo.kapak_ust_noktasi(p, yan, cap/2)
        alt = p - [0, 0, cap/3]
        uv = yan.izdusum(np.vstack([ust, alt]))
        # kapak + 20 mm ust boslugu karede, 40 px kenar payi
        uv2 = yan.izdusum(p + [0, 0, 30])
        ok.append(all(yan.karede_mi(q, 40) for q in uv) and yan.karede_mi(uv2, 10))
        mm.append(yan.mm_piksel(p)); lift.append(yk.kaldirma_px_mm(yan, p)); oran.append(yk.kapak_boy_en_orani(yan, p, cap))
    ok = np.array(ok); mm = np.array(mm)
    print(f"{ad}: karede %{100*ok.mean():.0f} ({ok.sum()}/{len(ok)}), mm/px {mm[ok].min():.2f}-{mm[ok].max():.2f}, "
          f"kalkis px/mm {min(lift):.2f}-{max(lift):.2f}, kapak boy/en {min(oran):.2f}-{max(oran):.2f}")
    return P, ok

def kol(tcp):
    """Basit Lite 6 modeli: omuz, dirsek, bilek merkezi, flans, TCP (tutucu asagi bakar)."""
    x, y, z = tcp
    W = np.array([x, y, z + 85 + 61.5]); S = np.array([0, 0, 243.3])
    L1, L2 = 200.0, math.hypot(87, 227.6)
    r = math.hypot(x, y); dz = W[2] - S[2]; D = math.hypot(r, dz)
    if D > L1 + L2: return None
    a = math.atan2(dz, r) + math.acos((L1**2 + D**2 - L2**2) / (2*L1*D))
    u = np.array([x, y]) / r
    E = S + np.r_[L1*math.cos(a)*u, L1*math.sin(a)]
    F = np.array([x, y, z + 85])
    return [(S, E, 50.0), (E, W, 45.0), (W, F, 40.0)]

def seg_dist(P, d, A, B):
    # isin P + t d (t>0) ile AB parcasi arasi en kisa uzaklik (orneklemeyle)
    best = 1e9
    for s in np.linspace(0, 1, 40):
        Q = A + s*(B - A); t = max(0.0, np.dot(Q - P, d)); best = min(best, np.linalg.norm(P + t*d - Q))
    return best

def ortme(yan, h_masadan, ad):
    P = yk.is_alani_noktalari(yk.MASA_Z + h_masadan, 12, 19); kapali = 0; n = 0; asim = 0
    for p in P:
        tcp = p + [0, 0, kavrama.YAKLASMA_PAYI]
        k = kol(tcp)
        if k is None: asim += 1; continue
        n += 1
        d = yan.merkez - p; L = np.linalg.norm(d); d /= L
        if any(seg_dist(p, d, A, B) < r for A, B, r in k): kapali += 1
    print(f"{ad}: yaklasmada kol kapagi ortuyor {kapali}/{n} noktada (eris. disi {asim})")

yan, kaynak = yk.yan_kamera(); print("kamera:", kaynak, "merkez", yan.merkez.round(0), "f", yan.fx)
for f in (1400, 1450, 1500):
    y2 = yk.tahmin(f=f)
    print(f"-- f={f}")
    kapsama(y2, 191.7, 31, "  0,5 L sise (kapak usti masadan 192)")
    kapsama(y2, 50.0, 20, "  5 cm sise (kapak ustu masadan 50)")
print("arama bolgesi (u0,u1,v0,v1):", yk.kapak_arama_bolgesi(yan))
ortme(yan, 191.7, "sise"); ortme(yan, 50.0, "5 cm sise")
# yaw
P = yk.is_alani_noktalari(yk.MASA_Z + 191.7, 6, 10)
yawlar = [kavrama.yaw_sec(p, yan.merkez) for p in P]
print("yaw_sec araligi:", round(min(yawlar), 1), round(max(yawlar), 1))
p = np.array([0., -260., 182.4]); print("(0,-260) icin yaw", round(kavrama.yaw_sec(p, yan.merkez), 1),
      "kalkis px/mm", round(yk.kaldirma_px_mm(yan, p), 2), "uv", yan.izdusum(geo.kapak_ust_noktasi(p, yan, 15.5)).round(0))
