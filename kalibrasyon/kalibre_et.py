"""Tek referans noktasi + masa duzlemi + eksen cizgisiyle kamera -> robot eslemesi.

Varsayimlar (sonuc dosyasina da yazilir):
  A1  Izgaranin orta kesisimi robotta (0, -200, -10) mm.
  A2  Robotun XY duzlemi masaya paralel; masa yuzeyi robotta z = -10 mm.
  A3  Kesisimden robot tabanina inen kirmizi cizgi robotun Y ekseni (x = 0).
      Kesisim y = -200'de oldugu icin +Y yonu kesisimden tabana dogrudur.
  A4  Robot cercevesi sag elli, Z yukari (xArm standardi): X = Y x Z.

Girdi : data/color.png, data/depth_m.npy, data/intrinsics.json  (capture.py)
Cikti : kalibrasyon.json, data/overlay.png
"""
import json, os
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
# Robottan okunan TCP (robot_oku.py, 2026-12-15): ucu izgaranin orta kesisimindeyken
REF_ROBOT_MM = np.array([-0.144, -200.155, -9.335])
GRID_GUESS = (1318, 726)            # izgara orta kesisimi icin kaba piksel tahmini

img = cv2.imread(os.path.join(DATA, "color.png"))
D = np.load(os.path.join(DATA, "depth_m.npy"))
K = json.load(open(os.path.join(DATA, "intrinsics.json")))
fx, fy, cx, cy = K["fx"], K["fy"], K["ppx"], K["ppy"]
H_img, W_img = D.shape


def ray(u, v):
    return np.array([(u - cx) / fx, (v - cy) / fy, 1.0])


def backproject(u, v, z):
    return ray(u, v) * z


def project(P):
    P = np.atleast_2d(P)
    return np.stack([fx * P[:, 0] / P[:, 2] + cx, fy * P[:, 1] / P[:, 2] + cy], 1)


def ray_plane(u, v, n, d):            # n . X + d = 0
    r = ray(u, v)
    return r * (-d / (n @ r))


# ---------- 1. Masa duzlemi (RANSAC + SVD) ----------
vs, us = np.mgrid[380:1000:5, 60:1860:5]
z = D[vs, us]
ok = z > 0.3
P = np.stack([(us[ok] - cx) / fx * z[ok], (vs[ok] - cy) / fy * z[ok], z[ok]], 1)
rng = np.random.default_rng(0)
best = None
for _ in range(600):
    a, b, c = P[rng.choice(len(P), 3, replace=False)]
    n = np.cross(b - a, c - a)
    if np.linalg.norm(n) < 1e-9:
        continue
    n /= np.linalg.norm(n)
    inl = np.abs(P @ n - n @ a) < 0.004
    if best is None or inl.sum() > best.sum():
        best = inl
Q = P[best]
cen = Q.mean(0)
n = np.linalg.svd(Q - cen)[2][-1]
if n @ (-cen) < 0:                    # normal kameraya (yukari) baksin
    n = -n
d = -n @ cen
plane_rms_mm = float(np.sqrt(np.mean((Q @ n + d) ** 2)) * 1000)
tilt_deg = float(np.degrees(np.arccos(abs(n[2]))))

# ---------- 2. Kirmizi maske ----------
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.int32)
Hh, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
redw = np.where(((Hh < 12) | (Hh > 165)) & (V > 80), np.clip(S - 60, 0, None), 0).astype(float)


def peak_centroid(profile, offset, guess, half=6):
    i0 = int(np.clip(guess - offset - half, 0, len(profile) - 1))
    i1 = int(np.clip(guess - offset + half + 1, 1, len(profile)))
    seg = profile[i0:i1]
    k = i0 + int(np.argmax(seg))
    lo, hi = max(k - 3, 0), min(k + 4, len(profile))
    w = profile[lo:hi]
    return offset + float((np.arange(lo, hi) * w).sum() / w.sum())


# ---------- 3. Izgara orta kesisimi ----------
gx, gy = GRID_GUESS
rows_v = list(range(gy - 30, gy - 16)) + list(range(gy + 18, gy + 32))   # yatay cizgilerin disi
u_ref = peak_centroid(redw[rows_v, gx - 20:gx + 21].sum(0), gx - 20, gx)
cols_h = list(range(gx - 22, gx - 6)) + list(range(gx + 6, gx + 22))     # dikey cizgilerin disi
v_ref = peak_centroid(redw[gy - 20:gy + 21, cols_h].sum(1), gy - 20, gy)
P_ref = ray_plane(u_ref, v_ref, n, d)
z_raw = D[int(round(v_ref)) - 3:int(round(v_ref)) + 4, int(round(u_ref)) - 3:int(round(u_ref)) + 4]
z_raw = float(np.median(z_raw[z_raw > 0]))

# yan cizgilerin aralari (mm) -- cizimi robot mu yapti diye kontrol
v_lines_u = [peak_centroid(redw[rows_v, gx - 45:gx + 46].sum(0), gx - 45, gx + o) for o in (-28, 0, 30)]
h_lines_v = [peak_centroid(redw[gy - 25:gy + 26, cols_h].sum(1), gy - 25, gy + o) for o in (-12, 0, 11)]
Pv = [ray_plane(u, v_ref, n, d) for u in v_lines_u]
Ph = [ray_plane(u_ref, v, n, d) for v in h_lines_v]
spacing_v_mm = [float(np.linalg.norm(Pv[i + 1] - Pv[i]) * 1000) for i in range(2)]
spacing_h_mm = [float(np.linalg.norm(Ph[i + 1] - Ph[i]) * 1000) for i in range(2)]

# ---------- 4. Eksen cizgisi (Y ekseni) ----------
line_px = []
for v in list(range(gy - 27, gy - 15)) + list(range(gy + 20, gy + 60)) + list(range(855, 900)):
    prof = redw[v, gx - 12:gx + 13]
    if prof.max() < 40:
        continue
    line_px.append((peak_centroid(prof, gx - 12, gx + 1, half=8), v))
line_px = np.array(line_px)
L3 = np.array([ray_plane(u, v, n, d) for u, v in line_px])
c3 = L3.mean(0)
dir3 = np.linalg.svd(L3 - c3)[2][0]
dir3 -= (dir3 @ n) * n
dir3 /= np.linalg.norm(dir3)
if project(c3 + 0.05 * dir3)[0, 1] < project(c3)[0, 1]:   # +Y goruntude asagi (tabana dogru)
    dir3 = -dir3
line_resid_mm = np.abs(np.cross(L3 - c3, dir3) @ n) * 1000
# referans noktasinin cizgiye uzakligi (A1-A3 tutarliligi)
ref_off_line_mm = float(np.cross(P_ref - c3, dir3) @ n * 1000)

# ---------- 5. Donusum ----------
Zr = n
Yr = dir3
Xr = np.cross(Yr, Zr)
R = np.stack([Xr, Yr, Zr])                         # satirlar: robot eksenleri kamera cercevesinde
O = P_ref - R.T @ (REF_ROBOT_MM / 1000.0)          # robot orijini kamera cercevesinde (m)
T = np.eye(4)
T[:3, :3] = R * 1000.0                              # kamera (m) -> robot (mm)
T[:3, 3] = -R @ O * 1000.0


def cam_to_robot(Pc):
    return (R @ (np.asarray(Pc) - O)) * 1000.0


def robot_to_cam(Pr_mm):
    return O + R.T @ (np.asarray(Pr_mm) / 1000.0)


# ---------- 6. Kontrol: taban vidalarinin ortasi ----------
screws_px = {"sol_ust": (1264, 916), "sag_ust": (1411, 911), "sol_alt": (1267, 1062)}
screws_robot = {}
for k_, (u, v) in screws_px.items():
    w = D[v - 4:v + 5, u - 4:u + 5]
    zz = float(np.median(w[w > 0])) if (w > 0).any() else 0
    screws_robot[k_] = cam_to_robot(backproject(u, v, zz)).round(1).tolist() if zz else None
s = {k_: np.array(v_) for k_, v_ in screws_robot.items() if v_}
base_center = None
if len(s) == 3:
    base_center = ((s["sag_ust"] + s["sol_alt"]) / 2).round(1).tolist()   # karenin kosegen ortasi

# ---------- 7. Isaretlerin robot koordinatlari ----------
mask = (redw > 30).astype(np.uint8)
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
nlab, lab, stats, cents = cv2.connectedComponentsWithStats(mask)
marks = []
for i in range(1, nlab):
    x0, y0, w0, h0, a0 = stats[i]
    if a0 < 60 or not (440 <= cents[i][1] <= 660) or w0 < 25:
        continue
    pr = cam_to_robot(ray_plane(*cents[i], n, d))
    marks.append({"piksel": [round(float(cents[i][0])), round(float(cents[i][1]))],
                  "robot_mm": pr.round(1).tolist(), "alan_px": int(a0)})
marks.sort(key=lambda m: (m["piksel"][1] > 560, m["piksel"][0]))

# ---------- 8. Gorsel kontrol ----------
vis = img.copy()
def P2(Pr):
    return tuple(int(round(t)) for t in project(robot_to_cam(Pr))[0])
for x in range(-300, 301, 50):
    cv2.line(vis, P2([x, -450, -10]), P2([x, 0, -10]), (255, 200, 0) if x else (0, 200, 0), 1 if x else 2, cv2.LINE_AA)
    cv2.putText(vis, f"x={x}", P2([x, -460, -10]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 160, 0), 1, cv2.LINE_AA)
for y in range(-450, 1, 50):
    cv2.line(vis, P2([-300, y, -10]), P2([300, y, -10]), (255, 200, 0), 1, cv2.LINE_AA)
    cv2.putText(vis, f"y={y}", P2([305, y, -10]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 160, 0), 1, cv2.LINE_AA)
o = P2([0, 0, 0])
cv2.arrowedLine(vis, o, P2([100, 0, 0]), (0, 0, 255), 3, tipLength=0.15)
cv2.arrowedLine(vis, o, P2([0, 100, 0]), (0, 200, 0), 3, tipLength=0.15)
cv2.putText(vis, "X", P2([115, 0, 0]), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
cv2.putText(vis, "Y", P2([0, 115, 0]), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 0), 2)
cv2.drawMarker(vis, (int(round(u_ref)), int(round(v_ref))), (255, 0, 255), cv2.MARKER_CROSS, 30, 2)
cv2.putText(vis, "(0,-200,-10)", (int(u_ref) + 12, int(v_ref) + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
for m in marks:
    cv2.circle(vis, tuple(m["piksel"]), 4, (0, 255, 255), -1)
    cv2.putText(vis, "({:.0f},{:.0f})".format(*m["robot_mm"][:2]), (m["piksel"][0] - 40, m["piksel"][1] - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 120, 255), 2, cv2.LINE_AA)
cv2.imwrite(os.path.join(DATA, "overlay.png"), vis)

# ---------- 9. Kaydet ----------
out = {
    "aciklama": "p_robot_mm = T @ [p_kamera_m, 1]  (kamera: RealSense renk optik cercevesi, metre)",
    "T_kamera_m_to_robot_mm": T.round(6).tolist(),
    "R_robot_from_kamera": R.round(8).tolist(),
    "robot_orijini_kamerada_m": O.round(6).tolist(),
    "masa_duzlemi_kamerada": {"n": n.round(8).tolist(), "d": float(d), "rms_mm": round(plane_rms_mm, 2),
                              "kamera_egimi_deg": round(tilt_deg, 2), "inlier": int(best.sum())},
    "masa_z_robot_mm": float(REF_ROBOT_MM[2]),
    "robot_dogrulama": {"tcp_okunan_mm": REF_ROBOT_MM.tolist(), "J1_deg": -91.41,
                        "not": "TCP izgarada; J1=-91.4 -> kol tabandan -Y yonune bakiyor, goruntude yukari. "
                               "Buna gore +Y goruntude asagi, +X goruntude sola, +Z kameraya dogru."},
    "referans": {"piksel": [round(u_ref, 2), round(v_ref, 2)], "robot_mm": REF_ROBOT_MM.tolist(),
                 "kamera_m_duzlemden": P_ref.round(5).tolist(), "ham_derinlik_m": z_raw,
                 "duzlem_derinligi_m": float(P_ref[2])},
    "eksen_cizgisi": {"nokta_sayisi": int(len(line_px)), "uzunluk_mm": float(np.ptp(L3 @ dir3) * 1000),
                      "rms_sapma_mm": float(np.sqrt(np.mean(line_resid_mm ** 2))),
                      "referansin_cizgiye_uzakligi_mm": round(ref_off_line_mm, 2)},
    "izgara_cizgi_araliklari_mm": {"dikey": [round(x, 1) for x in spacing_v_mm],
                                   "yatay": [round(x, 1) for x in spacing_h_mm]},
    "kontrol_taban_vidalari_robot_mm": screws_robot,
    "kontrol_taban_merkezi_tahmini_robot_mm": base_center,
    "isaretler": marks,
    "intrinsics": K,
    "varsayimlar": [
        "Izgaranin orta kesisimi robotta (-0.144,-200.155,-9.335) mm (robottan okundu)",
        "Robot XY duzlemi masaya paralel, masa yuzeyi robot z=-9.3 mm",
        "Kesisimden tabana inen kirmizi cizgi robot Y ekseni (x=0), +Y tabana dogru",
        "Robot cercevesi sag elli, Z yukari: X = Y x Z",
    ],
    "durum": "ON KALIBRASYON - tek nokta + varsayimlar; refine.py ile en az 3-4 nokta ciftiyle dogrulayin",
}
with open(os.path.join(HERE, "kalibrasyon.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)

print(json.dumps({k_: out[k_] for k_ in ["referans", "masa_duzlemi_kamerada", "eksen_cizgisi",
                                          "izgara_cizgi_araliklari_mm", "kontrol_taban_vidalari_robot_mm",
                                          "kontrol_taban_merkezi_tahmini_robot_mm", "robot_orijini_kamerada_m"]},
                 indent=1, ensure_ascii=False))
print("isaretler:")
for m in marks:
    print("  ", m)
print("orijin pikseli:", project(O).round(1).tolist())
