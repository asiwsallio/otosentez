"""23 Aralik: yan kameranin konumunu, ofis oturumunun okudugu ortak masa noktalarindan yeniden coz.
Ust piksel -> robot (kalibrasyon.json, masa duzlemi), yan piksel olculen. cv2'siz, scipy ile."""
import sys, json, math
import numpy as np
from scipy.optimize import least_squares
sys.path.insert(0, sys.argv[1] + "/kalibrasyon"); sys.path.insert(0, sys.argv[1])
from robot_koordinat import Kalibrasyon
from kalibrasyon.el_goz import rodrigues
k = Kalibrasyon()
ust = [(1277,473),(1327,485),(1092,484),(1139,483),(1109,636),(1147,620),(1296,637),(1342,619),(1317,851),(1318,898)]
yan = [(1262,837),(1213,890),(1307,657),(1292,694),(1060,615),(1049,645),(944,775),(922,829),(579,700),(506,682)]
P = np.array([k.pikselden_robota(*u) for u in ust] + [k.pikselden_robota(1362,738,.8695)], float)
q = np.array(yan + [(846,306)], float)

def proj(x, P):
    R = rodrigues(x[:3]); C = x[3:6]; f = x[6]
    c = (P - C) @ R            # R: robot <- kamera, sutunlar kamera eksenleri
    return np.c_[c[:,0]/c[:,2]*f + 960, c[:,1]/c[:,2]*f + 540]

def baslangic():
    C = np.array([-435., -439., 338.]); hedef = np.array([217., -196., -9.3])
    z = hedef - C; z /= np.linalg.norm(z); x = np.cross(z, [0,0,1.]); x /= np.linalg.norm(x); y = np.cross(z, x)
    R = np.c_[x, y, z]
    from kalibrasyon.el_goz import log_so3
    return np.r_[log_so3(R), C, 1450.]

def coz(idx, f_sabit=None):
    x0 = baslangic()
    def art(x):
        xx = x.copy() if f_sabit is None else np.r_[x, f_sabit]
        return (proj(xx, P[idx]) - q[idx]).ravel()
    x0 = x0 if f_sabit is None else x0[:6]
    r = least_squares(art, x0)
    x = r.x if f_sabit is None else np.r_[r.x, f_sabit]
    e = np.linalg.norm(proj(x, P[idx]) - q[idx], axis=1)
    return x, e

def ozet(ad, x, e):
    R = rodrigues(x[:3]); C = x[3:6]; z = R[:,2]; xk = R[:,0]
    egim = math.degrees(math.asin(-z[2])); yon = math.degrees(math.atan2(z[1], z[0]))
    # yuvarlanma: kameranin x ekseninin yataydan sapmasi (+: goruntu saat yonunde doner gibi, x ekseni asagi)
    yatay_x = np.cross(z, [0,0,1.]); yatay_x /= np.linalg.norm(yatay_x)
    roll = math.degrees(math.atan2(np.dot(np.cross(yatay_x, xk), z), np.dot(yatay_x, xk)))
    t = (-9.3 - C[2]) / z[2]; ek = C + t*z
    print(f"{ad}: f={x[6]:.0f} rms={math.sqrt((e**2).mean()):.1f}px egim={egim:.1f} yon={yon:.1f} roll={roll:+.1f} "
          f"C=({C[0]:.0f},{C[1]:.0f},{C[2]:.0f}) masadan={C[2]+9.3:.0f} eksen-masa=({ek[0]:.0f},{ek[1]:.0f}) hatalar={e.round(1).tolist()}")
    return dict(f=x[6], R=R.tolist(), C=C.tolist(), egim=egim, yon=yon, roll=roll)

hepsi = list(range(len(P))); dokuz = [0,1,2,3,4,6,8,9,10]
ozet("11 nokta", *coz(hepsi))
s = ozet("9 nokta", *coz(dokuz))
ozet("9 nokta f=1730", *coz(dokuz, 1730.))
ozet("9 nokta f=1400", *coz(dokuz, 1400.))
ozet("9 nokta f=1500", *coz(dokuz, 1500.))
json.dump(s, open("/tmp/yan_cozum.json", "w"))
