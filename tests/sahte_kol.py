# -*- coding: utf-8 -*-
"""xArm API'sinin, Tasiyici'nin kullandigi kismini taklit eden sahte kol (robotsuz testler icin).

Kinematik Lite 6'ninki, tutucu dik asagi bakarken (J4 = 0) kapali bicimde: 23 Aralik kayitlarindaki
eklemleri 0,5 derece icinde tutuyor. Hareketler duz cizgidir ve eklemler yol boyunca SUREKLI izlenir:
bilek en kisa yonden doner, J1 cizginin surukledigi yone gider; yani J6 gercekteki gibi sarilabilir.
Davranis secenekleri:
  check_modu   "var" | "yok" (SDK check-only desteklemiyor) | "devreye_girmez"
  probe_red    True ise kontrolcu 3 derecelik deneme hareketini reddeder
  red_etiket   check-only sirasinda bu konuma (x, y, z) gelen hareket reddedilir
  ulasilamaz   fonksiyon(poz) True donerse IK cozumu yok
  hata_ani     fonksiyon(kol, hedef xyz) -> hata kodu ya da None: gercek harekette kontrolcu hatasi
"""
import math

BASLANGIC_EKLEM = [0.0, 9.93, 31.8, 0.0, 21.87, 0.0]
_L2 = math.hypot(87.0, 227.6)
_C3 = 90.0 + math.degrees(math.atan2(227.6, 87.0))
# gercek kolda ayni eklemler (199.58, 2.28, 115.69) veriyor; anma olculeriyle (200.01, 0, 114.99)
_KACIK = (199.58 - 200.009, 2.28, 115.69 - 114.992)


def ters(x, y, z, yaw):
    """Tutucu dik asagi: J1..J6 (derece) ya da None (erisim disi)."""
    x, y, z = x - _KACIK[0], y - _KACIK[1], z - _KACIK[2]
    r, h = math.hypot(x, y), z + 85.0 + 61.5 - 243.3
    d = math.hypot(r, h)
    if d >= 200.0 + _L2 or d <= _L2 - 200.0:
        return None
    omuz = math.degrees(math.acos((200.0 ** 2 + d * d - _L2 ** 2) / (400.0 * d)) + math.atan2(h, r))
    j2 = 90.0 - omuz
    ex, ez = 200.0 * math.sin(math.radians(j2)), 200.0 * math.cos(math.radians(j2))
    j3 = math.degrees(math.atan2(h - ez, r - ex)) - omuz + _C3
    j1 = math.degrees(math.atan2(y, x))
    return [j1, j2, j3, 0.0, j3 - j2, j1 - yaw]


def ileri(q):
    j2 = math.radians(q[1])
    a = math.radians(q[2] - _C3 + 90.0 - q[1])
    r = 200.0 * math.sin(j2) + _L2 * math.cos(a)
    h = 200.0 * math.cos(j2) + _L2 * math.sin(a)
    j1 = math.radians(q[0])
    return [r * math.cos(j1) + _KACIK[0], r * math.sin(j1) + _KACIK[1], h + 243.3 - 146.5 + _KACIK[2],
            180.0, 0.0, _sar(q[0] - q[5])]


def _sar(a):
    return (a + 180.0) % 360.0 - 180.0


class SahteKol:
    def __init__(self, check_modu="var", probe_red=False, red_poz=None, ulasilamaz=None, takim_kg=0.277, hata_ani=None):
        self.check_modu = check_modu
        self.probe_red = probe_red
        self.red_poz = red_poz
        self.ulasilamaz = ulasilamaz or (lambda poz: False)
        self.hata_ani = hata_ani or (lambda kol, hedef: None)
        self.state, self.mode, self.error_code, self.warn_code = 0, 0, 0, 0
        self.connected = True
        self.tcp_load = [takim_kg, [0.0, 0.0, 30.0]]
        self.self_collision_params = [True, 0, []]
        self.collision_sensitivity = 3
        self.only_check_result = 0
        self._only_check_type = 0
        self.initial_point = (0, BASLANGIC_EKLEM + [0.0])
        self.hareketler = []          # gercek (check-only olmayan) set_position cagrilari
        self.kuru_hareketler = []     # check-only sirasindaki cagrilar
        self.parcalar = []            # gercek hareketlerin duz parcalari: ((x, y, z), (x, y, z))
        self.en_buyuk_donus = 0.0     # tek harekette en buyuk bilek donusu (derece)
        self.tutucu = []
        self.yukler = []
        self._hata_cb, self._durum_cb = [], []
        if check_modu != "yok":
            self.set_only_check_type = self._set_only_check_type
        self.konum = [200.0, -150.0, 200.0, 180.0, 0.0, -90.0]

    @property
    def konum(self):
        return self._konum

    @konum.setter
    def konum(self, p):
        """Testin kolu koydugu yer: eklemler J6 -180..180 arasinda secilir."""
        self._konum = list(p)
        q = ters(*p[:3], p[5]) or [0.0, 0.0, 90.0, 0.0, 90.0, 0.0]
        q[5] = _sar(q[5])
        self.eklem = q

    def baslangica_koy(self):
        self.konum = ileri(BASLANGIC_EKLEM)
        self.eklem = list(BASLANGIC_EKLEM)

    # baglanti / durum
    def clean_warn(self): return 0
    def clean_error(self): self.error_code = 0; return 0
    def motion_enable(self, e): return 0
    def set_mode(self, m): self.mode = m; return 0
    def set_state(self, s): self.state = 0 if s == 0 else s; return 0
    def register_error_warn_changed_callback(self, cb): self._hata_cb.append(cb)
    def register_state_changed_callback(self, cb): self._durum_cb.append(cb)
    def release_error_warn_changed_callback(self, cb): pass
    def release_state_changed_callback(self, cb): pass
    def disconnect(self): pass

    def hata_ver(self, kod):
        """Gercekteki gibi: hata kodu ve state=4 birlikte bildirilir."""
        self.error_code, self.state = kod, 4
        for cb in self._hata_cb:
            cb({"error_code": kod, "warn_code": 0})
        for cb in self._durum_cb:
            cb({"state": 4})

    def acil_durdur(self):
        """Acil durdurmaya basilip birakildi: hata ve state=4 bildirilir, sonra hata temiz gorunur."""
        self.hata_ver(2)
        self.error_code = self.state = 0

    def get_initial_point(self):
        return self.initial_point

    def _set_only_check_type(self, t):
        if self.check_modu == "devreye_girmez":
            return 0
        self._only_check_type = t
        return 0

    # kinematik
    def get_servo_angle(self):
        return 0, list(self.eklem) + [0.0]

    def get_position(self):
        return 0, list(self.konum)

    def get_inverse_kinematics(self, pose, limited=False, ref_angles=None):
        q = None if self.ulasilamaz(pose) else ters(*pose[:3], pose[5])
        return (0, q) if q else (-1, None)

    def get_forward_kinematics(self, ang):
        return 0, ileri(ang)

    # hareket
    def set_servo_angle(self, angle=None, speed=None, mvacc=None, wait=False, **kw):
        if self._only_check_type:
            self.yoklama_sayisi = getattr(self, "yoklama_sayisi", 0) + 1
            if self.probe_red is True or self.yoklama_sayisi <= int(self.probe_red):
                self.only_check_result = 24
                return 9
            return 0
        return 0

    def set_position(self, x=None, y=None, z=None, roll=None, pitch=None, yaw=None, speed=None, mvacc=None,
                     wait=True, motion_type=0, timeout=None, **kw):
        p = (x, y, z)
        if self._only_check_type:
            self.kuru_hareketler.append(p)
            if self.red_poz is not None and all(abs(a - b) < 1e-6 for a, b in zip(p, self.red_poz)):
                self.only_check_result = 24
                return 9
            return 0
        if self.error_code:
            return 1
        kod = self.hata_ani(self, p)
        if kod:
            self.hata_ver(kod)
            return 1
        yaw = self._konum[5] if yaw is None else yaw
        q = ters(x, y, z, yaw)
        self.hareketler.append(p)
        self.parcalar.append((tuple(self._konum[:3]), p))
        donus = _sar(yaw - self._konum[5])
        self.en_buyuk_donus = max(self.en_buyuk_donus, abs(donus))
        if q:
            j1 = self.eklem[0] + _sar(q[0] - self.eklem[0])
            self.eklem = [j1] + q[1:5] + [self.eklem[5] + (j1 - self.eklem[0]) - donus]
        self._konum[:3] = [x, y, z]
        self._konum[5] = yaw
        return 0

    # tutucu ve yuk
    def open_lite6_gripper(self): self.tutucu.append("ac"); return 0
    def close_lite6_gripper(self): self.tutucu.append("kapat"); return 0

    def set_tcp_load(self, kg, cg):
        self.yukler.append(kg)
        return 0
