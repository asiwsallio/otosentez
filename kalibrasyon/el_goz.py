"""Robot–dünya el–göz kalibrasyonu (numpy), iki kamera için.

Robot, tutucusuna takılı ChArUco tahtasını n pozda gösterir. Her pozda:
    T_g[i] : tutucunun robottaki pozu (kol kinematiğinden, bilinir)
    T_c[i] : tahtanın kameradaki pozu (görüntüden, solvePnP ile)
Bilinmeyenler:
    X : kameranın robottaki pozu  (T_robot_kamera)
    Y : tahtanın tutucudaki pozu  (T_tutucu_tahta, iki kamera için aynı)
Denklem: T_g[i] · Y = X · T_c[i]

Önce kapalı biçimde (doğrusal, SVD) çözülür; scipy varsa doğrusal olmayan en
küçük kareler ile iyileştirilir. OpenCV'deki cv2.calibrateRobotWorldHandEye aynı
problemi çözer; bu dosya onunla karşılaştırma ve cv2'siz test için.

İki kamera ayrı ayrı çözülür; Y'nin iki çözümü arasındaki fark kalibrasyonun
kendi içinde tutarlı olup olmadığını gösterir (beklenen: ≈ 1 mm, ≈ 0,3°).

Durum: sentetik verilerle test edildi; gerçek çekimle DENENMEDİ.
"""
import math

import numpy as np


# --- dönme yardımcıları -------------------------------------------------
def rodrigues(r):
    r = np.asarray(r, float)
    th = np.linalg.norm(r)
    if th < 1e-12:
        return np.eye(3)
    k = r / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def log_so3(R):
    c = max(-1.0, min(1.0, (np.trace(R) - 1) / 2))
    th = math.acos(c)
    if th < 1e-9:
        return np.zeros(3)
    if abs(th - math.pi) < 1e-6:
        # 180° yakını: köşegenden eksen
        k = np.sqrt(np.maximum((np.diag(R) + 1) / 2, 0))
        k = k * np.sign(np.array([R[2, 1] - R[1, 2] or 1, R[0, 2] - R[2, 0] or 1, R[1, 0] - R[0, 1] or 1]))
        return th * k / np.linalg.norm(k)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(th))
    return th * w


def so3_yakin(M):
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def T_yap(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def xarm_poz(x, y, z, roll, pitch, yaw):
    """xArm poz (mm, derece) -> 4x4. xArm: R = Rz(yaw)·Ry(pitch)·Rx(roll)."""
    r, p, w = (math.radians(a) for a in (roll, pitch, yaw))
    Rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    Rz = np.array([[math.cos(w), -math.sin(w), 0], [math.sin(w), math.cos(w), 0], [0, 0, 1]])
    return T_yap(Rz @ Ry @ Rx, [x, y, z])


# --- çözüm --------------------------------------------------------------
def kapali_cozum(T_g, T_c):
    """Doğrusal çözüm: (X, Y)."""
    n = len(T_g)
    if n < 3:
        raise ValueError("en az 3 poz gerekir (önerilen 20–25)")
    I3 = np.eye(3)
    satirlar = []
    for Tg, Tc in zip(T_g, T_c):
        Rg, Rc = Tg[:3, :3], Tc[:3, :3]
        # Rg·RY − RX·Rc = 0  ->  (I⊗Rg) vec(RY) − (Rcᵀ⊗I) vec(RX) = 0   (vec: sütun sırası)
        satirlar.append(np.hstack([np.kron(I3, Rg), -np.kron(Rc.T, I3)]))
    A = np.vstack(satirlar)
    _, _, Vt = np.linalg.svd(A)
    v = Vt[-1]
    RY = v[:9].reshape(3, 3, order="F")
    RX = v[9:].reshape(3, 3, order="F")
    s = np.cbrt(np.linalg.det(RX))
    if abs(s) < 1e-12:
        raise ValueError("çözüm tekil; pozlarda dönme çeşitliliği yetersiz")
    RX, RY = so3_yakin(RX / s), so3_yakin(RY / s)
    # Ötelemeler: Rg·tY + tg = RX·tc + tX  ->  [Rg, −I] [tY; tX] = RX·tc − tg
    M, b = [], []
    for Tg, Tc in zip(T_g, T_c):
        M.append(np.hstack([Tg[:3, :3], -I3]))
        b.append(RX @ Tc[:3, 3] - Tg[:3, 3])
    sol, *_ = np.linalg.lstsq(np.vstack(M), np.concatenate(b), rcond=None)
    return T_yap(RX, sol[3:]), T_yap(RY, sol[:3])


def artiklar(X, Y, T_g, T_c):
    """Her poz için dönme (derece) ve öteleme (mm) farkı: T_g·Y ile X·T_c arasında."""
    dr, dt = [], []
    for Tg, Tc in zip(T_g, T_c):
        A, B = Tg @ Y, X @ Tc
        dr.append(math.degrees(np.linalg.norm(log_so3(A[:3, :3].T @ B[:3, :3]))))
        dt.append(float(np.linalg.norm(A[:3, 3] - B[:3, 3])))
    return np.array(dr), np.array(dt)


def iyilestir(X, Y, T_g, T_c, mm_per_derece=1.0):
    """scipy varsa doğrusal olmayan en küçük kareler; yoksa girdiyi döndürür."""
    try:
        from scipy.optimize import least_squares
    except ImportError:
        return X, Y, False

    def ac(p):
        return T_yap(rodrigues(p[0:3]), p[3:6]), T_yap(rodrigues(p[6:9]), p[9:12])

    def f(p):
        Xp, Yp = ac(p)
        r = []
        for Tg, Tc in zip(T_g, T_c):
            A, B = Tg @ Yp, Xp @ Tc
            r.extend(np.degrees(log_so3(A[:3, :3].T @ B[:3, :3])) * mm_per_derece)
            r.extend(A[:3, 3] - B[:3, 3])
        return np.array(r)

    p0 = np.concatenate([log_so3(X[:3, :3]), X[:3, 3], log_so3(Y[:3, :3]), Y[:3, 3]])
    s = least_squares(f, p0, loss="soft_l1", f_scale=2.0)
    Xn, Yn = ac(s.x)
    return Xn, Yn, True


def kalibre_et(T_g, T_c):
    """Tek kamera için tam çözüm ve özet."""
    X, Y = kapali_cozum(T_g, T_c)
    X, Y, iyi = iyilestir(X, Y, T_g, T_c)
    dr, dt = artiklar(X, Y, T_g, T_c)
    return {"T_robot_kamera": X, "T_tutucu_tahta": Y, "iyilestirildi": iyi,
            "dondurme_artik_deg": {"ortanca": float(np.median(dr)), "en_buyuk": float(dr.max())},
            "oteleme_artik_mm": {"ortanca": float(np.median(dt)), "en_buyuk": float(dt.max())}}


def tahta_tutarliligi(Y1, Y2):
    """İki kameradan çıkan tahta–tutucu ofsetleri arasındaki fark (mm, derece)."""
    dt = float(np.linalg.norm(Y1[:3, 3] - Y2[:3, 3]))
    dr = math.degrees(np.linalg.norm(log_so3(Y1[:3, :3].T @ Y2[:3, :3])))
    return dt, dr


# --- poz planı ----------------------------------------------------------
# UYARI (23 Aralık): bu bağlantı tanımı tahtanın arka kenarını tutucu gövdesinin içine koyuyor
# (eksenden ~3 mm, TCP'nin 80 mm üstü); yöntem bırakıldı, iki_kamera_kalibre.py cek kapatıldı.
# Kalibrasyon masa damalarıyla yapılır (masa_kalibre.py). Aşağıdakiler yalnız eski testler için.
# Tahtanın tutucuya takılışı (ESKİ):
# tahta merkezi TCP'den tutucunun +x ekseni yönünde 60 mm, 40 mm yukarıda; yüzü tutucunun
# +x yönüne bakar ve yataydan TAHTA_EGIM_DEG kadar kalkıktır (35°: yüzün normali 55° yukarı;
# 45° denendi, iki kameraya birden daha az pozda dönük kalıyor).
# Tutucu aşağı bakarken (roll 180) tutucunun +x ekseni yatayda yaw açısı yönündedir, yani
# tahtanın yüzü yaw yönüne bakar. Bu yüzden pozlarda yaw, tahta yan kameraya dönecek seçilir.
TAHTA_MERKEZ_TCP = (60.0, 0.0, -40.0)     # tutucu çerçevesinde (z aşağı), mm
TAHTA_EGIM_DEG = 35.0
TAHTA_BOYUT = (140.0, 100.0)              # 7 x 5 kare, 20 mm
MAX_BAKIS_ACISI = 60.0                     # kameranın tahta normaline açısı en fazla


def tahta_koseleri(poz):
    """Pozdaki (x, y, z, roll, pitch, yaw) tahtanın merkezi, normali ve 4 köşesi, robot çerçevesinde."""
    T = xarm_poz(*poz)
    R, t = T[:3, :3], T[:3, 3]
    e = math.radians(TAHTA_EGIM_DEG)
    n_t = np.array([math.sin(e), 0.0, -math.cos(e)])      # yataydan e kalkık yüzün normali (tutucu çerçevesi)
    y_t = np.array([0.0, 1.0, 0.0])
    a_t = np.cross(y_t, n_t)
    m = R @ np.asarray(TAHTA_MERKEZ_TCP) + t
    n, a, b = R @ n_t, R @ a_t, R @ y_t
    w, h = TAHTA_BOYUT[0] / 2, TAHTA_BOYUT[1] / 2
    koseler = np.array([m + sa * w * a + sb * h * b for sa in (-1, 1) for sb in (-1, 1)])
    return m, n, koseler


def tahta_gorunur(poz, kamera, pay=40, max_aci=MAX_BAKIS_ACISI):
    """Tahta bu kameradan görünüyor mu: yüzü kameraya dönük, açı sınırın altında, 4 köşe karede."""
    m, n, koseler = tahta_koseleri(poz)
    d = kamera.merkez - m
    d /= np.linalg.norm(d)
    aci = math.degrees(math.acos(max(-1.0, min(1.0, float(n @ d)))))
    if aci > max_aci:
        return False, aci
    uv = kamera.izdusum(koseler)
    return bool(np.isfinite(uv).all() and all(kamera.karede_mi(q, pay) for q in uv)), aci


def kalibrasyon_pozlari(merkez=(0.0, -260.0), yaricap=90.0, zler=(100.0, 140.0, 180.0),
                        egimler=((0, 0), (15, 0), (-15, 0), (0, 15), (0, -15)), yaw_farklari=(0.0, -30.0, 30.0),
                        kameralar=None, n_en_fazla=25):
    """Tahtayı iki kameraya göstermek için çeşitli pozlar (x, y, z, roll, pitch, yaw).

    Yaw, tahtanın yüzü yan kameraya dönecek şekilde seçilir (± yaw_farklari, dönme
    çeşitliliği için). kameralar = (üst, yan) verilirse tahtanın ikisinde de göründüğü
    pozlar alınır; verilmezse üst kamera kalibrasyon.json'dan, yan kamera yan_kamera.py'den
    kurulur. Hepsi guvenlik.py sınırlarına göre süzülür. Dönme çeşitliliği el–göz çözümü
    için şarttır: aynı yönde tutulan pozlar tekil sonuç verir.

    Yaw işareti kavrama.YAW_ISARETI'nden alınır: donanımda yaw = 45 denetimi kalibrasyondan
    önce yapılmalıdır, yoksa tahta kameraya değil ters yöne dönebilir.
    """
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "robot"))
    import guvenlik as gv
    import kavrama
    if kameralar is None:
        import geometri as geo
        import yan_kamera as yk
        kameralar = (geo.Kamera.ust_kamera_json(), yk.yan_kamera()[0])
    yan_xy = kameralar[1].merkez[:2]
    pozlar = []
    noktalar = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (0.7, 0.7), (-0.7, 0.7), (0.7, -0.7), (-0.7, -0.7)]
    secenekler = [(eg, df) for df in yaw_farklari for eg in egimler]
    i = 0
    for z in zler:
        for nx, ny in noktalar:
            x, y = merkez[0] + nx * yaricap, merkez[1] + ny * yaricap
            if gv.hedef_sorunlari(x, y, z):
                continue
            kamera_yonu = math.degrees(math.atan2(yan_xy[1] - y, yan_xy[0] - x))
            for j in range(len(secenekler)):                 # sıradaki seçenek görünmüyorsa bir sonrakini dene
                (droll, dpitch), df = secenekler[(i + j) % len(secenekler)]
                yaw = (kamera_yonu + df) * kavrama.YAW_ISARETI
                yaw = (yaw + 180.0) % 360.0 - 180.0
                roll = (180.0 + droll + 180.0) % 360.0 - 180.0      # xArm aralığı: (−180, 180]
                poz = (x, y, z, 180.0 if roll == -180.0 else roll, float(dpitch), yaw)
                if all(tahta_gorunur(poz, k)[0] for k in kameralar):
                    pozlar.append(poz)
                    break
            i += 1
    return pozlar[:n_en_fazla]
