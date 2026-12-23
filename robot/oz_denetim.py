"""Açılışta öz denetim ve kamera ısınması.

1. Masa etiketi denetimi: masaya yapıştırılan sabit bir etiketin robottaki yeri
   kalibrasyonda bir kez ölçülür. Her açılışta iki kamera da etiketi görür; beklenen
   ve görülen piksel arasındaki fark eşiği aşarsa kamera oynamış demektir ve çalışma
   durur. 15 Aralık'ta yan kamera tutucusu oturum içinde iki kez ≈ 200 px kaydı.

2. Isınma izleyici: RealSense açıldıktan sonra derinlik ≈ 4 mm kayıyor. Bir ölçüm
   (ör. masa etiketinin derinliği ya da pikseli) zamanla izlenir; son pencerede eğim
   ve dalgalanma eşiğin altına inince "hazır" denir.

Durum: sentetik verilerle test edildi; kameralarla DENENMEDİ.
"""
from collections import deque

import numpy as np

ESIK_PX = {"ust": 3.0, "yan": 4.0}   # ≈ 2,3 mm üstte, ≈ 1,5 mm yanda


def masa_etiketi_denetimi(kameralar, etiket_xyz, gorulen_uv, esik_px=None):
    """kameralar: {'ust': Kamera, 'yan': Kamera}; gorulen_uv: {'ust': (u, v), ...}.

    Dönüş: (gecti_mi, ayrıntılar). Görülmeyen kamera geçmemiş sayılır.
    """
    esik_px = {**ESIK_PX, **(esik_px or {})}
    ayrinti, gecti = {}, True
    for ad, kam in kameralar.items():
        beklenen = kam.izdusum(np.asarray(etiket_xyz, float))
        uv = gorulen_uv.get(ad)
        if uv is None:
            ayrinti[ad] = {"durum": "gorulmedi", "beklenen": beklenen.tolist()}
            gecti = False
            continue
        fark = float(np.linalg.norm(np.asarray(uv, float) - beklenen))
        tamam = fark <= esik_px.get(ad, 3.0)
        gecti &= tamam
        ayrinti[ad] = {"durum": "tamam" if tamam else "kaydi", "fark_px": round(fark, 2),
                       "esik_px": esik_px.get(ad, 3.0), "beklenen": beklenen.tolist(), "gorulen": list(uv),
                       "fark_mm_yaklasik": round(fark * kam.mm_piksel(etiket_xyz), 2)}
    return gecti, ayrinti


class IsinmaIzleyici:
    """Zamanla gelen ölçümlerde kararlılığı izler.

    pencere_s içindeki doğru uydurmanın eğimi < max_egim (birim/dakika) ve
    dalgalanma (en büyük − en küçük) < max_aralik ise 'hazir' True olur.
    zaman_asimi_s dolarsa 'zaman_asimi' True olur: çağıran durmalı ya da insana sormalı.
    """

    def __init__(self, pencere_s=120.0, max_egim=0.2, max_aralik=0.6, zaman_asimi_s=1800.0, en_az_ornek=10):
        self.pencere_s, self.max_egim, self.max_aralik = pencere_s, max_egim, max_aralik
        self.zaman_asimi_s, self.en_az_ornek = zaman_asimi_s, en_az_ornek
        self.ornekler = deque()
        self.ilk_t = None

    def ekle(self, t_s, deger):
        if self.ilk_t is None:
            self.ilk_t = t_s
        self.ornekler.append((float(t_s), float(deger)))
        while self.ornekler and self.ornekler[0][0] < t_s - self.pencere_s:
            self.ornekler.popleft()
        return self.durum()

    def durum(self):
        n = len(self.ornekler)
        if n == 0:
            return {"hazir": False, "zaman_asimi": False, "egim_dk": None, "aralik": None, "gecen_s": 0.0}
        t = np.array([o[0] for o in self.ornekler])
        v = np.array([o[1] for o in self.ornekler])
        gecen = t[-1] - self.ilk_t
        dolu = (t[-1] - t[0]) >= 0.9 * self.pencere_s and n >= self.en_az_ornek
        egim = float(np.polyfit(t, v, 1)[0] * 60.0) if n >= 2 and t[-1] > t[0] else None
        aralik = float(v.max() - v.min())
        hazir = bool(dolu and egim is not None and abs(egim) < self.max_egim and aralik < self.max_aralik)
        return {"hazir": hazir, "zaman_asimi": bool(not hazir and gecen >= self.zaman_asimi_s),
                "egim_dk": egim, "aralik": aralik, "gecen_s": float(gecen)}
