# -*- coding: utf-8 -*-
"""Deneme döngüsü testleri için sahte dünya: sahte kol + masadaki şişe + iki sentetik kamera.

Tutucu kapanınca parmaklar kapağı ±2,5 mm içinde ve doğru yükseklikte yakalarsa şişe
tutucuya bağlanır ve kolla birlikte kalkar; açılınca bırakılır. Kol başlangıç konumundayken
yan karede beyaz gövdesi de çizilir (gerçekte de karede).
"""
import numpy as np

import baslangic as bas
import kavrama
import sentetik as sn
from sahte_kol import SahteKol


class SahteDunya(SahteKol):
    """iska_sayisi: ilk bu kadar kavrama şişeyi tutmaz (kapak parmaklardan kaçar)."""

    def __init__(self, cfg, ust, yan, kapak_xyz, parmak_gorunur=True, iska_sayisi=0, **kw):
        super().__init__(**kw)
        self.cfg, self.ust_k, self.yan_k = cfg, ust, yan
        self.kapak = np.asarray(kapak_xyz, float)
        self.kapak_masada_z = float(self.kapak[2])
        self.kapali = False
        self.tutuyor = False
        self.parmak_gorunur = parmak_gorunur
        self.iska_sayisi = iska_sayisi
        self.sise_masaya_bastirildi = False
        self.kare_sayisi = 0
        self.kare_yerleri = []        # kareler() çağrılırken kolun yeri
        self.baslangica_koy()

    @property
    def yaw(self):
        return self.konum[5]

    def set_position(self, x=None, y=None, z=None, roll=None, pitch=None, yaw=None, **kw):
        kod = super().set_position(x=x, y=y, z=z, roll=roll, pitch=pitch, yaw=yaw, **kw)
        if not self._only_check_type and kod == 0 and self.tutuyor:
            self.kapak = np.array([x, y, z + kavrama.KAVRAMA_DERINLIGI])
            if self.kapak[2] < self.kapak_masada_z - 3.0:
                self.sise_masaya_bastirildi = True
        return kod

    def close_lite6_gripper(self):
        super().close_lite6_gripper()
        self.kapali = True
        if self.iska_sayisi > 0:
            self.iska_sayisi -= 1
            return 0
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

    def basta(self):
        return bas.konum_farki(self.konum, self.eklem) is None

    def kareler(self):
        self.kare_sayisi += 1
        self.kare_yerleri.append(tuple(self.konum[:3]))
        return {"ust": sn.isle(self.ust_k, self.cfg, sise={"xyz": self.kapak}, gurultu=1.0), "yan": self.yan_kare()}

    def yan_kare(self):
        kol = None
        if self.basta():
            cevre = np.array([self.kapak + [dx, dy, 0] for dx in (-15, 0, 15) for dy in (-15, 0, 15)])
            kol = (bas.kol_maskesi(self.yan_k), bas.kol_ortuyor(self.yan_k, cevre))
        return sn.isle(self.yan_k, self.cfg, sise={"xyz": self.kapak}, parmak=self._parmak(), gurultu=1.0, kol=kol)
