# -*- coding: utf-8 -*-
"""xArm API'sinin, Tasiyici'nin kullandigi kismini taklit eden sahte kol (robotsuz testler icin).

Basit bir 'kinematik': eklemler = [x/10, y/10, z/10, 0, 0, 0], ileri kinematik bunun tersi.
Davranis secenekleri:
  check_modu   "var" | "yok" (SDK check-only desteklemiyor) | "devreye_girmez"
  probe_red    True ise kontrolcu 3 derecelik deneme hareketini reddeder
  red_etiket   check-only sirasinda bu konuma (x, y, z) gelen hareket reddedilir
  ulasilamaz   fonksiyon(poz) True donerse IK cozumu yok
"""


class SahteKol:
    def __init__(self, check_modu="var", probe_red=False, red_poz=None, ulasilamaz=None, takim_kg=0.277):
        self.check_modu = check_modu
        self.probe_red = probe_red
        self.red_poz = red_poz
        self.ulasilamaz = ulasilamaz or (lambda poz: False)
        self.state, self.mode, self.error_code, self.warn_code = 0, 0, 0, 0
        self.connected = True
        self.tcp_load = [takim_kg, [0.0, 0.0, 30.0]]
        self.self_collision_params = [True, 0, []]
        self.collision_sensitivity = 3
        self.only_check_result = 0
        self._only_check_type = 0
        self.konum = [200.0, -150.0, 200.0, 180.0, 0.0, -90.0]
        self.hareketler = []          # gercek (check-only olmayan) set_position cagrilari
        self.kuru_hareketler = []     # check-only sirasindaki cagrilar
        self.tutucu = []
        self.yukler = []
        if check_modu != "yok":
            self.set_only_check_type = self._set_only_check_type

    # baglanti / durum
    def clean_warn(self): return 0
    def clean_error(self): self.error_code = 0; return 0
    def motion_enable(self, e): return 0
    def set_mode(self, m): self.mode = m; return 0
    def set_state(self, s): self.state = 0 if s == 0 else s; return 0
    def register_error_warn_changed_callback(self, cb): pass
    def register_state_changed_callback(self, cb): pass
    def release_error_warn_changed_callback(self, cb): pass
    def release_state_changed_callback(self, cb): pass
    def disconnect(self): pass

    def _set_only_check_type(self, t):
        if self.check_modu == "devreye_girmez":
            return 0
        self._only_check_type = t
        return 0

    # kinematik
    def get_servo_angle(self):
        x, y, z = self.konum[:3]
        return 0, [x / 10.0, y / 10.0, z / 10.0, 0.0, 0.0, 0.0, 0.0]

    def get_position(self):
        return 0, list(self.konum)

    def get_inverse_kinematics(self, pose, limited=False, ref_angles=None):
        if self.ulasilamaz(pose):
            return -1, None
        return 0, [pose[0] / 10.0, pose[1] / 10.0, pose[2] / 10.0, 0.0, 0.0, 0.0]

    def get_forward_kinematics(self, ang):
        return 0, [ang[0] * 10.0, ang[1] * 10.0, ang[2] * 10.0, 180.0, 0.0, -90.0]

    # hareket
    def set_servo_angle(self, angle=None, speed=None, mvacc=None, wait=False, **kw):
        if self._only_check_type:
            if self.probe_red:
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
        self.hareketler.append(p)
        self.konum[:3] = [x, y, z]
        return 0

    # tutucu ve yuk
    def open_lite6_gripper(self): self.tutucu.append("ac"); return 0
    def close_lite6_gripper(self): self.tutucu.append("kapat"); return 0

    def set_tcp_load(self, kg, cg):
        self.yukler.append(kg)
        return 0
