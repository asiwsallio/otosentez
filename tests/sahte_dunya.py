# -*- coding: utf-8 -*-
"""Deneme döngüsü testleri için sahte dünya: sahte kol + masadaki şişe + iki sentetik kamera.

Tutucu kapanınca parmaklar kapağı ±2,5 mm içinde ve doğru yükseklikte yakalarsa şişe
tutucuya bağlanır ve kolla birlikte kalkar; açılınca bırakılır.
"""
import numpy as np

import kavrama
import sentetik as sn
from sahte_kol import SahteKol


class SahteDunya(SahteKol):
    def __init__(self, cfg, ust, yan, kapak_xyz, parmak_gorunur=True, **kw):
        super().__init__(**kw)
        self.cfg, self.ust_k, self.yan_k = cfg, ust, yan
        self.kapak = np.asarray(kapak_xyz, float)
        self.kapak_masada_z = float(self.kapak[2])
        self.yaw = -90.0
        self.kapali = False
        self.tutuyor = False
        self.parmak_gorunur = parmak_gorunur
        self.konum = [0.0, -260.0, 230.0, 180.0, 0.0, -90.0]

    def set_position(self, x=None, y=None, z=None, roll=None, pitch=None, yaw=None, **kw):
        kod = super().set_position(x=x, y=y, z=z, roll=roll, pitch=pitch, yaw=yaw, **kw)
        if not self._only_check_type and kod == 0:
            self.yaw = yaw if yaw is not None else self.yaw
            self.konum[5] = self.yaw
            if self.tutuyor:
                self.kapak = np.array([x, y, z + kavrama.KAVRAMA_DERINLIGI])
        return kod

    def close_lite6_gripper(self):
        super().close_lite6_gripper()
        self.kapali = True
        tcp = np.array(self.konum[:3])
        c = kavrama.kapanma_yonu(self.yaw)
        d = tcp[:2] - self.kapak[:2]
        kapanma = abs(float(d @ c))
        diger = abs(float(d @ np.array([-c[1], c[0]])))
        derinlik = self.kapak[2] - tcp[2]
        self.tutuyor = kapanma <= 2.5 and diger <= 11.0 and 3.0 <= derinlik <= 10.5
        return 0

    def open_lite6_gripper(self):
        super().open_lite6_gripper()
        self.kapali = False
        if self.tutuyor:
            self.tutuyor = False
            self.kapak[2] = self.kapak_masada_z
        return 0

    def _parmak(self):
        if not self.parmak_gorunur:
            return None
        return {"tcp": list(self.konum[:3]), "yaw": self.yaw, "aciklik": 31.0 if self.tutuyor else (8.0 if self.kapali else 39.0)}

    def kareler(self):
        sise = {"xyz": self.kapak}
        return {"ust": sn.isle(self.ust_k, self.cfg, sise=sise, gurultu=1.0),
                "yan": sn.isle(self.yan_k, self.cfg, sise=sise, parmak=self._parmak(), gurultu=1.0)}

    def yan_kare(self):
        return sn.isle(self.yan_k, self.cfg, sise={"xyz": self.kapak}, parmak=self._parmak(), gurultu=1.0)
