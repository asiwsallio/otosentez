# -*- coding: utf-8 -*-
"""Testler için sentetik kamera görüntüleri: masa damaları, kapaklı şişe, etiket, açık parmaklar.

Her piksel için kamera ışını (bozulma dahil) sahneyle kesiştirilir; böylece görüntüler
kodun kullandığı kamera modeliyle birebir tutarlıdır. cv2 gerekir.
"""
import math

import numpy as np

import masa_damalari as md


def _isinlar(kam, adim=1):
    import cv2  # noqa: F401  (cv2 yoksa test atlanır)
    H, W = kam.yukseklik, kam.genislik
    u, v = np.meshgrid(np.arange(0, W, adim, dtype=float), np.arange(0, H, adim, dtype=float))
    xd, yd = (u - kam.cx) / kam.fx, (v - kam.cy) / kam.fy
    x, y = xd.copy(), yd.copy()
    if np.any(kam.bozulma):
        for _ in range(15):
            bx, by = kam._boz(x, y)
            x, y = x - (bx - xd), y - (by - yd)
    R = kam.T[:3, :3]
    d = np.stack([x, y, np.ones_like(x)], -1) @ R.T
    return kam.merkez, d


def _duzlem(C, d, z):
    s = (z - C[2]) / d[..., 2]
    P = C + d * s[..., None]
    return P, s


def dama_goruntusu(cfg, ad, px_kare=40):
    import cv2
    tahta, _ = md._cv2_tahta(cfg, ad)
    nx, ny = cfg["kare_sayisi"]
    return tahta.generateImage((nx * px_kare, ny * px_kare), marginSize=0, borderBits=1), px_kare


def isle(kam, cfg, sise=None, parmak=None, ekstra_dama=None, gurultu=2.0, bulanik=0.8, seed=0, kol=None):
    """Bir kameranın görüntüsü (BGR).

    sise   : {"xyz": kapak üstü merkezi, "cap": 31, "boy": 10.5, "etiket": True/False, "etiket_mm": 20}
    parmak : {"tcp": xyz, "yaw": derece, "aciklik": 39}
    ekstra_dama: {"merkez": (x, y), "kare": 20, "ids_ilk": 0, "boyut": (7, 5)}  (yedek/küçük dama)
    kol    : (maske, onde): beyaz kol gövdesi; onde=True ise şişenin önünde (örter), değilse arkasında
    """
    import cv2
    C, d = _isinlar(kam)
    H, W = d.shape[:2]
    img = np.full((H, W, 3), 150, np.uint8)
    zmasa = cfg["masa_z"] + cfg.get("kagit_kalinligi_mm", 0.0)
    P, s = _duzlem(C, d, zmasa)
    sx, sy = cfg["kare_mm"]["x"], cfg["kare_mm"]["y"]
    nx, ny = cfg["kare_sayisi"]
    for ad, t in cfg["tahtalar"].items():
        g, pk = dama_goruntusu(cfg, ad)
        a = math.radians(t["aci_deg"])
        dx, dy = P[..., 0] - t["merkez"][0], P[..., 1] - t["merkez"][1]
        lx = math.cos(a) * dx + math.sin(a) * dy
        ly = -math.sin(a) * dx + math.cos(a) * dy
        bx, by = -lx + nx / 2 * sx, ly + ny / 2 * sy
        mx = (bx / sx * pk - 0.5).astype(np.float32)
        my = (by / sy * pk - 0.5).astype(np.float32)
        doku = cv2.remap(g, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
        ic = (bx > -8) & (bx < nx * sx + 8) & (by > -8) & (by < ny * sy + 8) & (s > 0)
        img[ic] = doku[ic][:, None]
    if ekstra_dama:
        e = ekstra_dama
        enx, eny = e.get("boyut", (7, 5))
        dz = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg["sozluk"]))
        b = cv2.aruco.CharucoBoard((enx, eny), 20.0, 15.0, dz, np.arange(e["ids_ilk"], e["ids_ilk"] + (enx * eny) // 2))
        pk = 30
        g = b.generateImage((enx * pk, eny * pk), marginSize=0, borderBits=1)
        k = e["kare"]
        bx = -(P[..., 0] - e["merkez"][0]) + enx / 2 * k
        by = (P[..., 1] - e["merkez"][1]) + eny / 2 * k
        doku = cv2.remap(g, (bx / k * pk - 0.5).astype(np.float32), (by / k * pk - 0.5).astype(np.float32), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=255)
        ic = (bx > -5) & (bx < enx * k + 5) & (by > -5) & (by < eny * k + 5)
        img[ic] = doku[ic][:, None]
    derinlik = np.where(s > 0, s, np.inf)          # ışın boyunca mesafe ölçeği (masa)
    if sise:
        c = np.asarray(sise["xyz"], float)
        r = sise.get("cap", 31.0) / 2
        h = sise.get("boy", 10.5)
        # kapak silindiri: yan yüzey
        ox, oy = C[0] - c[0], C[1] - c[1]
        A = d[..., 0] ** 2 + d[..., 1] ** 2
        B = 2 * (ox * d[..., 0] + oy * d[..., 1])
        Cc = ox ** 2 + oy ** 2 - r * r
        disk = B * B - 4 * A * Cc
        t1 = np.where(disk >= 0, (-B - np.sqrt(np.maximum(disk, 0))) / (2 * A), np.inf)
        z1 = C[2] + t1 * d[..., 2]
        yan_vurus = (disk >= 0) & (t1 > 0) & (z1 <= c[2]) & (z1 >= c[2] - h)
        # üst disk
        Pt, st = _duzlem(C, d, c[2])
        ust_vurus = (st > 0) & ((Pt[..., 0] - c[0]) ** 2 + (Pt[..., 1] - c[1]) ** 2 <= r * r)
        mavi = (yan_vurus & (t1 < derinlik)) | ust_vurus
        img[mavi] = (200, 90, 20)                   # BGR mavi
        if sise.get("etiket", True):
            em = sise.get("etiket_mm", 20.0)
            dz = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
            pk = 12
            mg = cv2.aruco.generateImageMarker(dz, sise.get("etiket_id", 1), 6 * pk)
            mg = cv2.copyMakeBorder(mg, pk, pk, pk, pk, cv2.BORDER_CONSTANT, value=255)
            tam = em * 8 / 6                         # beyaz kenarlı
            ex = -(Pt[..., 0] - c[0]) + tam / 2
            ey = (Pt[..., 1] - c[1]) + tam / 2
            doku = cv2.remap(mg, (ex / tam * 8 * pk - 0.5).astype(np.float32), (ey / tam * 8 * pk - 0.5).astype(np.float32),
                             cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            ic = ust_vurus & (ex >= 0) & (ex < tam) & (ey >= 0) & (ey < tam)
            img[ic] = doku[ic][:, None]
        derinlik = np.where(mavi, np.minimum(derinlik, np.where(ust_vurus, st, t1)), derinlik)
    if kol is not None:
        maske, onde = kol
        boya = maske > 0
        if sise and not onde:
            boya &= ~mavi
        img[boya] = (225, 225, 225)
    if parmak:
        import kavrama
        cyon = np.r_[kavrama.kapanma_yonu(parmak["yaw"]), 0.0]
        dyon = np.array([-cyon[1], cyon[0], 0.0])
        tcp = np.asarray(parmak["tcp"], float)
        ac = parmak.get("aciklik", 39.0)
        for isaret in (1, -1):
            merkez = tcp + cyon * isaret * (ac / 2 + 3.0) + [0, 0, 20.0]
            yarim = np.array([3.0, 11.0, 20.0])          # kapanma, genişlik, boy
            Rb = np.column_stack([cyon, dyon, [0, 0, 1.0]])
            o = (C - merkez) @ Rb
            dd = d @ Rb
            with np.errstate(divide="ignore", invalid="ignore"):
                t0 = (-yarim - o) / dd
                t1b = (yarim - o) / dd
            tmin = np.max(np.minimum(t0, t1b), -1)
            tmax = np.min(np.maximum(t0, t1b), -1)
            vur = (tmax >= tmin) & (tmax > 0) & (tmin < derinlik)
            img[vur] = (25, 25, 25)
    if bulanik:
        img = cv2.GaussianBlur(img, (0, 0), bulanik)
    rng = np.random.default_rng(seed)
    img = np.clip(img.astype(float) + rng.normal(0, gurultu, img.shape), 0, 255).astype(np.uint8)
    return img
