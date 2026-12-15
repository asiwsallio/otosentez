"""Kamera pikseli / kamera 3B noktasi -> xArm robot koordinati (mm).

Modul olarak:
    from robot_koordinat import Kalibrasyon
    k = Kalibrasyon()                       # kalibrasyon.json'u okur
    k.pikselden_robota(1319, 725)           # masa duzleminde (z=-10) -> [x, y, z] mm
    k.pikselden_robota(1319, 725, 0.98)     # derinlik (m) verilirse gercek 3B nokta
    k.robottan_piksele([0, -200, -10])      # ters yon

Komut satiri:
    python robot_koordinat.py 1319 725            # masa duzlemiyle
    python robot_koordinat.py 1319 725 --canli    # kameradan anlik derinlikle
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


class Kalibrasyon:
    def __init__(self, yol=os.path.join(HERE, "kalibrasyon.json")):
        c = json.load(open(yol, encoding="utf-8"))
        T = np.array(c["T_kamera_m_to_robot_mm"])
        self.R = np.array(c["R_robot_from_kamera"])          # birim, ortonormal
        self.O = np.array(c["robot_orijini_kamerada_m"])
        self.T = T
        self.n = np.array(c["masa_duzlemi_kamerada"]["n"])
        self.d = c["masa_duzlemi_kamerada"]["d"]
        K = c["intrinsics"]
        self.fx, self.fy, self.cx, self.cy = K["fx"], K["fy"], K["ppx"], K["ppy"]
        self.durum = c.get("durum", "")

    def _isin(self, u, v):
        return np.array([(u - self.cx) / self.fx, (v - self.cy) / self.fy, 1.0])

    def kameradan_robota(self, P_kamera_m):
        return (self.R @ (np.asarray(P_kamera_m, float) - self.O)) * 1000.0

    def robottan_kameraya(self, P_robot_mm):
        return self.O + self.R.T @ (np.asarray(P_robot_mm, float) / 1000.0)

    def pikselden_kameraya(self, u, v, derinlik_m=None):
        r = self._isin(u, v)
        if derinlik_m is None or derinlik_m <= 0:            # masa duzlemiyle kesistir
            return r * (-self.d / (self.n @ r))
        return r * derinlik_m

    def pikselden_robota(self, u, v, derinlik_m=None):
        return self.kameradan_robota(self.pikselden_kameraya(u, v, derinlik_m))

    def robottan_piksele(self, P_robot_mm):
        P = self.robottan_kameraya(P_robot_mm)
        return np.array([self.fx * P[0] / P[2] + self.cx, self.fy * P[1] / P[2] + self.cy])


def canli_derinlik(u, v, kare=15, yari=3):
    """Kameradan hizalanmis derinligi (m) okur: kare sayisi boyunca pencere medyani."""
    import pyrealsense2 as rs
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_stream(rs.stream.color, 1920, 1080, rs.format.bgr8, 30)
    cfg.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
    prof = pipe.start(cfg)
    try:
        sc = prof.get_device().first_depth_sensor().get_depth_scale()
        al = rs.align(rs.stream.color)
        for _ in range(30):
            pipe.wait_for_frames()
        zs = []
        for _ in range(kare):
            dfr = al.process(pipe.wait_for_frames()).get_depth_frame()
            a = np.asanyarray(dfr.get_data())[v - yari:v + yari + 1, u - yari:u + yari + 1] * sc
            if (a > 0).any():
                zs.append(np.median(a[a > 0]))
        return float(np.median(zs)) if zs else None
    finally:
        pipe.stop()


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    u, v = float(sys.argv[1]), float(sys.argv[2])
    k = Kalibrasyon()
    z = canli_derinlik(int(round(u)), int(round(v))) if "--canli" in sys.argv else None
    p = k.pikselden_robota(u, v, z)
    kaynak = f"canli derinlik {z:.4f} m" if z else "masa duzlemi"
    print(f"piksel ({u:.1f}, {v:.1f}) [{kaynak}] -> robot x={p[0]:.1f}  y={p[1]:.1f}  z={p[2]:.1f} mm")
