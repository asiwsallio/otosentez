#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lite 6 ile tek bir kabi bir yerden alip baska bir yere tasima ornegi.

Kullanim:
  python beher_tasi.py               plan: duraklari ve kontrolleri yazar, robota BAGLANMAZ
  python beher_tasi.py --kontrol     baglanir, on kontrol + kuru calistirma yapar, HAREKET ETMEZ
  python beher_tasi.py --hava        nesnesiz gercek hareket (ilk deneme bununla yapilir)
  python beher_tasi.py --calistir    nesneyle gercek tasima (yuk bildirilir)

Guvenlik (Asama 0, robot/guvenlik.py):
  Kuru calistirma yapilamazsa kosu DURUR. Bilerek devam etmek icin:  --kuru-atla "SEBEP"
  Tutucu + nesne 600 g'i asarsa nesneli kosu baslamaz. Bilerek asmak icin:  --yuk-asimi-izni "SEBEP"
  Her calisma robot/kayitlar/<tarih>/ altina JSONL olay kaydi yazar.

Konum secenekleri (mm, robot tabani cercevesi; varsayilanlar asagidaki PARAMETRELER'de):
  --kaynak X Y | --kaynak-piksel U V     U V: kamera pikseli, kalibrasyon/ ile cevrilir
  --hedef  X Y | --hedef-piksel  U V
  --kavrama-yuksekligi MM                tutucunun kapanacagi yukseklik, masadan

Hareket mantigi (MODELBOT dokme sablonundaki guvenlik katmaninin kucuk bir kopyasi):
  1. Uc nerede olursa olsun once dik yukari TASIMA_Z'ye kalkar.
  2. Kaynagin ustune gider, dik iner, kapatir, dik kalkar.
  3. Hedefin ustune gider, dik iner, acar, dik kalkar. Tutucu hep asagi bakar,
     bilek yonu degismez, boylece bilegin 180 derece donmesi gerekmez.
  Hareketten once: her durak icin IK + FK dogrulamasi, eklem siniri, eklem sicramasi,
  erisim ve MIN_Z zemin kontrolu; sonra kontrolcunun check-only modunda kuru calistirma.
"""
import argparse
import logging
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baslangic as bas   # noqa: E402
import guvenlik as gv     # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ======================================================================
# PARAMETRELER
# ======================================================================
ARM_IP = "192.168.1.179"

MASA_Z = -9.3                    # masa yuzeyi robotta (mm), kalibrasyondan / robottan olculdu
KAYNAK_XY = (0.0, -265.0)        # varsayilan: masadaki alt "2" isareti
HEDEF_XY = (148.0, -269.0)       # varsayilan: masadaki alt "1" isareti
KAVRAMA_YUKSEKLIGI = 60.0        # masadan (mm): tutucunun kapandigi yukseklik
YAKLASMA_PAYI = 60.0             # kavrama noktasinin ustunde yavas dikey inisin basladigi yer
TASIMA_Z = 180.0                 # mutlak (mm): masadaki her seyin ustunde seyahat yuksekligi
ORI = [180.0, 0.0, -90.0]        # roll, pitch, yaw: tutucu asagi, su anki bilek yonu

MIN_Z = gv.MIN_Z                 # mutlak zemin; altindaki her hedef kosuyu durdurur (TITRABOT kurali)
MAX_YARICAP = gv.MAX_YARICAP     # tabandan erisim siniri (guvenlik.py; eskiden 420, veri r<400 gosterdi)

TCP_SPEED, TCP_ACC = 50.0, 300.0         # duz cizgi hareketler (mm/s, mm/s2) - ilk deneme icin dusuk
INIS_SPEED = 20.0                        # son yaklasma ve kavrama inisi (mm/s)
ANGLE_SPEED, ANGLE_ACC = 20.0, 200.0     # eklem hareketleri (deg/s, deg/s2)
YUK_KG = 0.10                            # --calistir'da tasinan kabin kutlesi
YOKLAMA_DENEME = 3                       # kuru calistirma yoklamasi gecici reddedilirse en cok bu kadar denenir
YOKLAMA_BEKLEME = 1.5                    # yoklamalar arasinda bekleme (s); kol bu sirada hareket etmez
GRIP_PAUSE = 1.0                         # tutucu acip kapadiktan sonra bekleme (s)
MOVE_TIMEOUT = 60.0                      # tek hareket icin azami sure (s)
MAX_RETRY = 1                            # kurtarilabilir hatada yarim hizla tekrar sayisi

JOINT_LIMITS_DEG = [(-360, 360), (-150, 150), (-3.5, 300), (-360, 360), (-124, 124), (-360, 360)]
JOINT_LIMIT_MARGIN_DEG = 5.0
JOINT_JUMP_WARN_DEG = 90.0

LOG_FILE = os.environ.get("BEHER_TASI_LOG",
                          os.path.join(os.path.dirname(os.path.abspath(__file__)), "beher_tasi.log"))
# ======================================================================

RECOVERABLE = {10, 11, 12, 13, 14, 15, 16, 17, 24, 25, 31, 35}
DURDURULDU = "kol durduruldu (acil durdurma veya baska program)"
CARPISMA_KODLARI = {31, 35}      # carpismada_dur=True iken bunlar kendiliginden temizlenip tekrarlanmaz
ERROR_HINTS = {
    21: "kinematik hata: hedefe mevcut durustan ulasilamiyor",
    22: "kendine carpma: kol kendisine carpacak",
    23: "eklem siniri asildi",
    24: "hiz siniri asildi",
    25: "planlama hatasi",
    31: "carpisma: bir sey yolu tikiyor ya da tutucu bir seye bastiriyor",
    35: "kontrolcude tanimli guvenlik sinirina carpti",
}

logging.basicConfig(filename=LOG_FILE, filemode="a", level=logging.INFO,
                    format="%(asctime)s  %(message)s", datefmt="%Y-%m-%d %H:%M:%S")


def log(*a):
    msg = " ".join(str(x) for x in a)
    print("[{}] {}".format(time.strftime("%H:%M:%S"), msg), flush=True)
    logging.info(msg)


class FloorViolation(Exception):
    pass


class KuruCalistirmaAtlandi(Exception):
    """Kuru calistirma yapilamadi ve devam icin acik izin (--kuru-atla SEBEP) verilmedi."""


def piksel_to_robot(u, v):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kalibrasyon"))
    from robot_koordinat import Kalibrasyon
    p = Kalibrasyon().pikselden_robota(u, v)
    return float(p[0]), float(p[1])


def duraklar(kaynak, hedef, baslangic_xy):
    """Tum kosunun tek tanimi: on kontrol, kuru calistirma ve gercek kosu bunu kullanir."""
    gz = MASA_Z + KAVRAMA_YUKSEKLIGI
    az = gz + YAKLASMA_PAYI
    return [
        # anahtar,        etiket,                    xy,            z,        hiz,        sonra
        ("kalk",          "dik kalkis",              baslangic_xy, TASIMA_Z, TCP_SPEED,  None),
        ("kaynak_ust",    "kaynagin ustu",           kaynak,       TASIMA_Z, TCP_SPEED,  None),
        ("kaynak_yaklas", "kaynak yaklasma",         kaynak,       az,       TCP_SPEED,  None),
        ("kaynak_kavra",  "kaynak kavrama",          kaynak,       gz,       INIS_SPEED, "kapat"),
        ("kaynak_kaldir", "kaynaktan kaldirma",      kaynak,       TASIMA_Z, INIS_SPEED, None),
        ("hedef_ust",     "hedefin ustu",            hedef,        TASIMA_Z, TCP_SPEED,  None),
        ("hedef_yaklas",  "hedef yaklasma",          hedef,        az,       TCP_SPEED,  None),
        ("hedef_birak",   "hedefe birakma",          hedef,        gz,       INIS_SPEED, "ac"),
        ("hedef_cekil",   "hedeften cekilme",        hedef,        TASIMA_Z, INIS_SPEED, None),
    ]


def geometri_kontrol(kaynak, hedef):
    sorunlar = []
    gz = MASA_Z + KAVRAMA_YUKSEKLIGI
    if gz < MIN_Z:
        sorunlar.append("kavrama z={:.1f} mm, MIN_Z={:.0f} altinda (KAVRAMA_YUKSEKLIGI'ni artirin)".format(gz, MIN_Z))
    if not (gz < gz + YAKLASMA_PAYI <= TASIMA_Z):
        sorunlar.append("yukseklik sirasi bozuk: kavrama < yaklasma <= tasima olmali")
    for ad, (x, y) in (("kaynak", kaynak), ("hedef", hedef)):
        r = math.hypot(x, y)
        if r > MAX_YARICAP:
            sorunlar.append("{} ({:.0f}, {:.0f}) tabandan {:.0f} mm: erisim siniri {:.0f} mm".format(ad, x, y, r, MAX_YARICAP))
        if r < 120:
            sorunlar.append("{} tabana cok yakin ({:.0f} mm)".format(ad, r))
    return sorunlar


def within_limits(a):
    return all(lo <= v <= hi for v, (lo, hi) in zip(a, JOINT_LIMITS_DEG))


def wrist_variants(a):
    out = []
    for flip in (False, True):
        b = list(a)
        if flip:
            b[3] += 180.0
            b[4] = -b[4]
            b[5] += 180.0
        for t4 in (-360.0, 0.0, 360.0):
            for t6 in (-360.0, 0.0, 360.0):
                c = list(b)
                c[3] += t4
                c[5] += t6
                if within_limits(c):
                    out.append(c)
    return out or [list(a)]


def durak_yaw(st):
    """Durak (anahtar, etiket, xy, z, hiz, sonra[, yaw]): 7. eleman varsa o duragin bilek yaw'i."""
    return st[6] if len(st) > 6 else None


class Tasiyici:
    def __init__(self, arm, kayit=None):
        self.arm = arm
        self.kayit = kayit            # kayit.KosuKaydi ya da None
        self.yuk_izni = None          # --yuk-asimi-izni sebebi
        self.alive = True
        self._ignore_stop = False
        self._check_only = False
        self.dry_run_skipped = None
        self._base_kg = 0.0
        self._cg = [0.0, 0.0, 0.0]
        self.carpismada_dur = False   # True: carpisma (31) ya da guvenlik siniri (35) kosuyu durdurur, tekrar yok
        self.carpisma = None
        self.mudahale = None          # carpisma, acil durdurma, kontrolcu hatasi: temizlense de unutulmaz (engel())

    def _olay(self, tur, **veri):
        if self.kayit is not None:
            try:
                self.kayit.olay(tur, **veri)
            except Exception as e:      # kayit hatasi hareketi durdurmasin, ama gorunsun
                log("UYARI: kayit yazilamadi: {}".format(e))

    # ---- baglanti ve durum ------------------------------------------
    def init(self):
        a = self.arm
        a.clean_warn()
        a.clean_error()
        a.motion_enable(True)
        a.set_mode(0)
        a.set_state(0)
        time.sleep(1.0)
        try:
            load = a.tcp_load            # kontrolcude tanimli takim (tutucu) yuku korunur
            if load and len(load) >= 2 and load[1]:
                self._base_kg = float(load[0])
                self._cg = [float(v) for v in load[1][:3]]
        except Exception:
            pass
        log("Takim yuku: {:.3f} kg, agirlik merkezi {} mm (degistirilmeyecek)".format(self._base_kg, self._cg))
        try:
            p = a.self_collision_params
            log("Carpisma ayarlari: kendine-carpma={}, takim tipi={}, model={}, hassasiyet={}".format(
                p[0], p[1], p[2], a.collision_sensitivity))
        except Exception:
            pass
        a.register_error_warn_changed_callback(self._on_error)
        a.register_state_changed_callback(self._on_state)
        log("Kontrolcu: state={}, mode={}, error={}, warn={}".format(a.state, a.mode, a.error_code, a.warn_code))
        self._olay("baglanti", state=a.state, mode=a.mode, error=a.error_code, warn=a.warn_code,
                   takim_kg=self._base_kg, takim_cg=self._cg)
        if a.error_code != 0 or a.state >= 4:
            log("UYARI: kontrolcu hazir degil (acil durdurma basili olabilir).")
            return False
        return True

    def close(self):
        try:
            self.arm.release_error_warn_changed_callback(self._on_error)
            self.arm.release_state_changed_callback(self._on_state)
        except Exception:
            pass

    def _on_error(self, d):
        if d and d.get("error_code"):
            c = d["error_code"]
            log("KONTROLCU HATASI {}: {}".format(c, ERROR_HINTS.get(c, "servo/diger, uFactory hata listesine bakin")))
            if c not in RECOVERABLE or c in CARPISMA_KODLARI:
                self.mudahale = "kontrolcu hatasi {}: {}".format(c, ERROR_HINTS.get(c, "acil durdurma, servo ya da diger"))
            self._olay("kontrolcu_hatasi", kod=c, aciklama=ERROR_HINTS.get(c))
        if d and d.get("warn_code"):
            self._olay("kontrolcu_uyarisi", kod=d["warn_code"])

    def _on_state(self, d):
        if not self._ignore_stop and d and d.get("state") == 4:
            self.alive = False
            self.mudahale = self.mudahale or DURDURULDU
            log("state=4: kol durduruldu (acil durdurma veya baska program).")

    @property
    def ok(self):
        a = self.arm
        return self.alive and a.connected and a.error_code == 0 and (self._ignore_stop or a.state < 4)

    def engel(self):
        """Kolun kendiliginden (operatore sormadan) hareket etmesine engel: sebep ya da None.

        Carpisma, acil durdurma ve kontrolcu hatasi, hata temizlenmis ya da dugme birakilmis olsa
        da engeldir: kol ancak yeni bir calistirmayla, operatorun sozuyle hareket eder.
        """
        if self.carpisma:
            return "carpisma/sinir (kod {})".format(self.carpisma)
        if self.mudahale:
            return self.mudahale
        if not self.ok:
            return "kol hazir degil (state={}, error={})".format(self.arm.state, self.arm.error_code)
        return None

    def _recover(self):
        if self.carpismada_dur and self.arm.error_code in CARPISMA_KODLARI:
            self.carpisma = self.arm.error_code
            log("!!! CARPISMA/SINIR (kod {}): {}. Kendiliginden tekrar denenmiyor; kol durdu, "
                "ne yapilacagina operator karar verir.".format(self.arm.error_code, ERROR_HINTS.get(self.arm.error_code)))
            self._olay("carpisma_durdu", kod=self.arm.error_code)
            return False
        if self.arm.error_code not in RECOVERABLE:
            return False
        log("Kurtarma: hata {} temizleniyor".format(self.arm.error_code))
        a = self.arm
        a.clean_warn(); a.clean_error(); a.motion_enable(True); a.set_mode(0); a.set_state(0)
        time.sleep(1.0)
        if a.error_code:
            return False
        self.alive = True
        if self.mudahale == DURDURULDU:     # her hata state=4 de bildirir; kurtarilan hata (or. 24) mudahale degil
            self.mudahale = None
        return True

    def _hard_reset(self, after):
        """Kuru calistirmadan sonra: durdur + yeniden etkinlestir (TITRABOT'taki 12.11.2026 hatasi)."""
        a = self.arm
        self._ignore_stop = True
        ok = False
        try:
            a.set_state(4)
            time.sleep(0.5)
            a.clean_warn(); a.clean_error(); a.motion_enable(True); a.set_mode(0); a.set_state(0)
            for _ in range(20):
                time.sleep(0.1)
                if a.state < 4 and a.error_code == 0:
                    ok = True
                    break
        finally:
            self._ignore_stop = False
        self.alive = True
        log("Kontrolcu sifirlandi ({}): state={}, {}".format(after, a.state, "tamam" if ok else "UYARI: hazir degil"))
        return ok

    def _command(self, label, func, **kw):
        attempt = 0
        while True:
            code = func(**kw)
            hedef = {k: kw[k] for k in ("x", "y", "z", "roll", "pitch", "yaw", "speed") if k in kw}
            self._olay("komut", etiket=label, kuru=self._check_only, deneme=attempt, kod=code,
                       error=self.arm.error_code, state=self.arm.state,
                       check_result=getattr(self.arm, "only_check_result", None) if self._check_only else None,
                       **hedef)
            if code == 0 and self.arm.error_code == 0:
                return True
            if self._check_only or attempt >= MAX_RETRY or not self._recover():
                log("BASARISIZ: {} kod={} state={} error={}{}".format(
                    label, code, self.arm.state, self.arm.error_code,
                    " check_result={}".format(getattr(self.arm, "only_check_result", None)) if self._check_only else ""))
                self.alive = False
                return False
            attempt += 1
            for k in ("speed", "mvacc"):
                if kw.get(k):
                    kw[k] = max(1.0, kw[k] * 0.5)
            log("Tekrar {}/{}: {} (hiz {})".format(attempt, MAX_RETRY, label, kw.get("speed")))

    # ---- hareket ----------------------------------------------------
    def _pose(self, xy, z, yaw=None):
        if z < MIN_Z - 1e-9:
            raise FloorViolation("z={:.1f} mm, MIN_Z={:.0f} altinda; hicbir sey duzeltilmedi".format(z, MIN_Z))
        ori = list(ORI)
        if yaw is not None:
            ori[2] = float(yaw)
        return [xy[0], xy[1], z] + ori

    def move(self, label, xy, z, speed, yaw=None, ivme=None):
        """Tutucu asagi bakar (ORI); yaw verilirse yalniz bu hareket icin bilek yonu o olur."""
        p = self._pose(xy, z, yaw)
        return self._command(label, self.arm.set_position, x=p[0], y=p[1], z=p[2],
                             roll=p[3], pitch=p[4], yaw=p[5], speed=speed, mvacc=ivme or TCP_ACC,
                             wait=not self._check_only, motion_type=0, timeout=MOVE_TIMEOUT)

    def grip(self, action):
        if self._check_only:
            return True
        f = self.arm.close_lite6_gripper if action == "kapat" else self.arm.open_lite6_gripper
        code = f()
        log("Tutucu: {} (kod {})".format(action, code))
        self._olay("tutucu", eylem=action, kod=code)
        time.sleep(GRIP_PAUSE)
        return code == 0

    def yuk_denetle(self, kg):
        """Tutucu + nesne 600 g sinirini asiyor mu? Asiyorsa ve izin yoksa False (hicbir sey gonderilmez)."""
        sorunlar = gv.yuk_sorunlari(self._base_kg, kg)
        if not sorunlar:
            return True
        if self.yuk_izni:
            log("!!! YUK SINIRI BILEREK ASILIYOR: {} | sebep: {}".format(sorunlar[0], self.yuk_izni))
            self._olay("yuk_asimi_izinli", sorun=sorunlar[0], sebep=self.yuk_izni)
            return True
        log("YUK SINIRI: {}. Bilerek asmak icin --yuk-asimi-izni \"SEBEP\".".format(sorunlar[0]))
        self._olay("yuk_reddedildi", sorun=sorunlar[0])
        return False

    def payload(self, kg):
        """Nesne kutlesini takim yukunun USTUNE ekler; kg=0 takim yukune geri doner."""
        if self._check_only:
            return
        if kg > 0 and not self.yuk_denetle(kg):
            raise gv.GuvenlikHatasi("yuk siniri asiliyor; run() oncesinde yuk_denetle cagrilmaliydi")
        self.arm.set_tcp_load(self._base_kg + kg, self._cg)
        self._olay("yuk", nesne_kg=kg, toplam_kg=self._base_kg + kg)
        self.arm.set_state(0)
        time.sleep(0.2)

    # ---- on kontrol -------------------------------------------------
    def _best_ik(self, pose, ref):
        best = None
        seeds = [list(ref)]
        f = list(ref); f[3] += 180; f[4] = -f[4]; f[5] += 180
        seeds += [f, []]
        for s in seeds:
            try:
                code, ang = self.arm.get_inverse_kinematics(pose, limited=False, ref_angles=s)
            except TypeError:
                code, ang = self.arm.get_inverse_kinematics(pose)
            if code != 0 or not ang:
                continue
            for c in wrist_variants(list(ang[:6])):
                k = max(abs(x - y) for x, y in zip(c, ref[:6]))
                if best is None or k < best[0]:
                    best = (k, c)
            if best and best[0] < 1.0:
                break
        return best

    def preflight(self, stations, son_eklem=None):
        """son_eklem: yolun sonunda eklemler bu olmali (TCP ayni kalip bilek bir tur sarilmis olmasin)."""
        log("On kontrol: {} durak".format(len(stations)))
        code, ref = self.arm.get_servo_angle()
        if code != 0:
            log("ON KONTROL BASARISIZ: eklem acilari okunamadi")
            return False
        ref = list(ref[:6])
        worst = 0.0
        for st in stations:
            key, label, xy, z = st[:4]
            try:
                pose = self._pose(xy, z, durak_yaw(st))
            except FloorViolation as e:
                log("ON KONTROL BASARISIZ: {}: {}".format(label, e))
                return False
            best = self._best_ik(pose, ref)
            if best is None:
                log("ON KONTROL BASARISIZ: {} icin cozum yok, poz={}".format(label, [round(v, 1) for v in pose]))
                self._olay("on_kontrol", etiket=label, poz=pose, sonuc="ik_yok")
                return False
            jump, ang = best
            fcode, back = self.arm.get_forward_kinematics(ang)
            if fcode == 0 and back:
                off = max(abs(a - b) for a, b in zip(pose[:3], back[:3]))
                if off > 2.0:
                    log("ON KONTROL BASARISIZ: {}: IK cozumu {:.1f} mm uzaga dusuyor".format(label, off))
                    self._olay("on_kontrol", etiket=label, poz=pose, sonuc="fk_uyusmuyor", sapma_mm=off)
                    return False
            for i, (v, (lo, hi)) in enumerate(zip(ang, JOINT_LIMITS_DEG)):
                if min(v - lo, hi - v) < JOINT_LIMIT_MARGIN_DEG:
                    log("ON KONTROL UYARI: {}: J{}={:.0f} sinirina yakin".format(label, i + 1, v))
            if jump > JOINT_JUMP_WARN_DEG:
                log("ON KONTROL UYARI: {}: bir eklem {:.0f} derece donuyor (konfigurasyon degisimi)".format(label, jump))
            worst = max(worst, jump)
            self._olay("on_kontrol", etiket=label, poz=pose, sonuc="tamam", eklemler=ang, en_buyuk_eklem_hareketi=jump)
            log("  ok  {:18s} x={:7.1f} y={:7.1f} z={:6.1f} r={:5.0f}  eklemler={}".format(
                label, pose[0], pose[1], pose[2], math.hypot(pose[0], pose[1]), [round(v, 1) for v in ang]))
            ref = ang
        if son_eklem is not None:
            fark = [a - b for a, b in zip(ref, son_eklem)]
            i = max(range(len(fark)), key=lambda j: abs(fark[j]))
            if abs(fark[i]) > bas.EKLEM_TOLERANS + 1.0:
                log("ON KONTROL BASARISIZ: yolun sonunda J{} beklenenden {:+.0f} derece farkli olacak (bilek sarilmis)".format(
                    i + 1, fark[i]))
                self._olay("on_kontrol", etiket="son eklemler", sonuc="eklem_uyusmuyor", fark=fark)
                return False
        log("On kontrol tamam. En buyuk tek eklem hareketi: {:.0f} derece.".format(worst))
        return True

    def dry_run(self, stations):
        """Kontrolcunun check-only modunda butun kosuyu kol hareket etmeden planlar.

        Donus: False = kontrolcu bir hareketi reddetti. True = ya kabul etti ya da kuru calistirma
        YAPILAMADI (o zaman self.dry_run_skipped sebebi tutar). Atlamayi karara baglamak icin
        guvenli_kontrol() kullanin; tek basina True 'yollar denetlendi' demek degildir.
        """
        self.dry_run_skipped = None
        sonuc = self._dry_run(stations)
        self._olay("kuru_calistirma", sonuc="red" if not sonuc else ("atlandi" if self.dry_run_skipped else "tamam"),
                   atlama_sebebi=self.dry_run_skipped)
        return sonuc

    def _yoklama(self):
        """Check-only modunda 3 derecelik hareket: None = kontrolcu denetim yapabiliyor, degilse sebep."""
        code, ang = self.arm.get_servo_angle()
        if code != 0 or not ang:
            return "eklemler okunamadi (kod {})".format(code)
        probe = list(ang[:6]); probe[0] += 3.0; probe[1] += 2.0
        kod = self.arm.set_servo_angle(angle=probe, speed=5.0, mvacc=ANGLE_ACC, wait=False)
        if kod == 0:
            return None
        return "kontrolcu 3 derecelik zararsiz bir hareketi bile reddediyor (check={}, kod={}, state={})".format(
            getattr(self.arm, "only_check_result", None), kod, getattr(self.arm, "state", None))

    def _dry_run(self, stations):
        setter = getattr(self.arm, "set_only_check_type", None)
        if setter is None:
            self.dry_run_skipped = "SDK check-only modunu desteklemiyor"
            return True
        setter(1)
        flag = None
        for h in (getattr(self.arm, "_arm", None), self.arm):
            flag = getattr(h, "_only_check_type", None) if h is not None else None
            if flag is not None:
                break
        if flag != 1:
            setter(0)
            self.dry_run_skipped = "check-only modu devreye girmedi"
            return True
        ok = True
        self._check_only = True
        try:
            # Yoklama bazen gecici olarak reddediliyor (check=24): kol hareket etmeden kontrolcu sifirlanip yeniden
            # yoklanir. Yine olmazsa kosu durur; yollar denetlenmeden hicbir hareket yapilmaz.
            for tur in range(YOKLAMA_DENEME):
                sebep = self._yoklama()
                if sebep is None:
                    break
                log("Kuru calistirma yoklamasi {}/{}: {}".format(tur + 1, YOKLAMA_DENEME, sebep))
                son = tur + 1 == YOKLAMA_DENEME
                if not son and self.engel() is None:      # acil durdurma ya da hata varsa sifirlanmaz
                    setter(0)
                    son = not self._hard_reset("yoklama")
                    time.sleep(YOKLAMA_BEKLEME)
                else:
                    son = True
                if son:
                    self.dry_run_skipped = sebep
                    return True
                setter(1)
            log("Kuru calistirma: tum kosu kol hareket etmeden planlaniyor...")
            for n, st in enumerate(stations):
                key, label, xy, z, sp = st[:5]
                if n == 1:
                    setter(3)          # ilk duraktan sonra kontrol, bir onceki kontrolun durumundan devam eder
                if not self.move(label, xy, z, sp, durak_yaw(st)):
                    log("KURU CALISTIRMA BASARISIZ: {} (check={})".format(label, getattr(self.arm, "only_check_result", None)))
                    ok = False
                    break
        finally:
            self._check_only = False
            setter(0)
            self._hard_reset("kuru calistirma")
        if ok:
            log("Kuru calistirma tamam: kontrolcu butun hareketleri kabul ediyor.")
        return ok

    def guvenli_kontrol(self, stations, kuru_atla=None, max_yaricap=None, son_eklem=None):
        """Hareketten once butun kontroller, tek yerde (Asama 0):

          1. calisma hacmi (guvenlik.py): yaricap, MIN_Z, MAX_Z; duraklar arasindaki yol da tabana yaklasmaz
          2. her durak icin IK + FK on kontrolu
          3. kontrolcuda kuru calistirma
          4. kuru calistirma YAPILAMADIYSA kosu durur; kuru_atla icinde gecerli bir sebep varsa
             (en az 5 karakter) devam edilir ve sebep loga yazilir.

        Donus: True = hareket edilebilir. False = kol hareket ettirilmemeli.
        """
        sorunlar = gv.duraklar_sorunlari(stations, max_yaricap)
        code, p = self.arm.get_position()
        if code != 0:
            sorunlar.append("kolun konumu okunamadi (kod {})".format(code))
        else:
            sorunlar += gv.parcalar_sorunlari(stations, p[:2])
        for s in sorunlar:
            log("CALISMA HACMI: " + s)
        if sorunlar:
            self._olay("calisma_hacmi", sonuc="red", sorunlar=sorunlar)
            return False
        if not self.preflight(stations, son_eklem):
            return False
        if not self.dry_run(stations):
            return False
        if self.dry_run_skipped:
            sebep = gv.izin_sebebi(kuru_atla)
            if sebep is None:
                log("!!! KURU CALISTIRMA YAPILAMADI: {}. Kosu durduruldu, kol hareket etmedi. "
                    "Yollar denetlenmeden devam etmek icin --kuru-atla \"SEBEP\" verin.".format(self.dry_run_skipped))
                self._olay("kuru_calistirma_karari", karar="dur", atlama_sebebi=self.dry_run_skipped)
                return False
            log("!!! KURU CALISTIRMA YAPILAMADI: {}. Operator izniyle devam: {}".format(self.dry_run_skipped, sebep))
            self._olay("kuru_calistirma_karari", karar="izinle_devam", atlama_sebebi=self.dry_run_skipped,
                       operator_sebebi=sebep)
        return True

    # ---- baslangic konumu (initial position, baslangic.py) ------------
    def baslangic_kaydi_sorunu(self):
        """Kontrolcudeki initial position kayitliyla ayni mi? None = ayni; degilse sebep, kol oynatilmaz."""
        oku = getattr(self.arm, "get_initial_point", None)
        if oku is None:
            return "SDK initial position'i okuyamiyor (get_initial_point yok)"
        try:
            code, q = oku()
        except Exception as e:
            return "kontrolcudeki initial position okunamadi: {}".format(e)
        if code != 0 or not q or len(q) < 6:
            return "kontrolcudeki initial position okunamadi (kod {})".format(code)
        fark = max(abs(float(a) - b) for a, b in zip(q[:6], bas.EKLEM))
        if fark > bas.KAYIT_TOLERANS:
            return ("kontrolcudeki initial position degismis: {} derece, kodda {} (en buyuk fark {:.1f}); "
                    "robot/baslangic.py guncellenmeli".format([round(float(v), 2) for v in q[:6]], list(bas.EKLEM), fark))
        code, p = self.arm.get_forward_kinematics(list(bas.EKLEM))
        if code != 0 or not p:
            return "baslangic konumunun ileri kinematigi okunamadi (kod {})".format(code)
        uzak = math.sqrt(sum((a - b) ** 2 for a, b in zip(p[:3], bas.TCP)))
        if uzak > bas.TCP_TOLERANS:
            return "ayni eklemlerde uc {:.1f} mm baska yerde: kontrolcudeki TCP payi degismis".format(uzak)
        return None

    def baslangicta_mi(self):
        """None = kol baslangic konumunda (TCP ve eklemler); degilse aciklama."""
        c1, p = self.arm.get_position()
        c2, q = self.arm.get_servo_angle()
        if c1 != 0 or c2 != 0:
            return "kolun konumu okunamadi (kod {}, {})".format(c1, c2)
        return bas.konum_farki(p, q)

    def yuk_kalintisi(self):
        """Takim yuku bos tutucudan fazlaysa kg: onceki kosu nesneyi tutarken durmus olabilir. Yoksa None."""
        return self._base_kg if self._base_kg > bas.TAKIM_KG + bas.YUK_KALINTISI else None

    def yuk_sifirla(self):
        """Operator tutucunun bos oldugunu soyledi: takim yuku bos tutucununkine doner."""
        log("Takim yuku {:.3f} -> {:.3f} kg (operator: tutucu bos)".format(self._base_kg, bas.TAKIM_KG))
        self._base_kg = bas.TAKIM_KG
        self.payload(0.0)

    def duraklari_git(self, stations):
        """Duraklari sirayla gider (tutucuya dokunmaz). None = hepsi tamam; degilse sebep, kol oldugu yerde durur."""
        for st in stations:
            e = self.engel()
            if e:
                return e
            log("-> {}".format(st[1]))
            if not self.move(st[1], st[2], st[3], st[4], durak_yaw(st)):
                return "hareket basarisiz ({}): {}".format(st[1], self.engel() or "bilinmeyen sebep")
        return None

    def baslangica_git(self, hiz, dikey_hiz, kuru_atla=None):
        """Kolu durdugu yerden baslangic konumuna goturur: dik yukari, onden dolas, dik asagi.

        Tutucunun BOS ve inilecek yerin acik oldugunu cagiran denetler. None = kol orada; degilse sebep.
        """
        sebep = self.baslangic_kaydi_sorunu()
        if sebep:
            return sebep
        if self.baslangicta_mi() is None:
            return None
        c1, p = self.arm.get_position()
        c2, q = self.arm.get_servo_angle()
        if c1 != 0 or c2 != 0:
            return "kolun konumu okunamadi (kod {}, {})".format(c1, c2)
        st, sebep = bas.buradan(p, q, hiz, dikey_hiz)
        if sebep:
            return sebep + "; Studio'dan elle getirin"
        if not self.guvenli_kontrol(st, kuru_atla=kuru_atla, son_eklem=bas.EKLEM):
            return "on kontrol ya da kuru calistirma gecmedi, kol hareket etmedi"
        return self.duraklari_git(st) or self.baslangicta_mi()

    # ---- kosu -------------------------------------------------------
    def run(self, stations, with_object, yuk_kg=None):
        kg = YUK_KG if yuk_kg is None else yuk_kg
        if with_object and not self.yuk_denetle(kg):
            log("Yuk siniri nedeniyle kosu baslamadi. Kol hareket etmedi.")
            return False
        if not self.grip("ac"):
            return False
        for st in stations:
            key, label, xy, z, sp, after = st[:6]
            if not self.ok:
                log("Kol hazir degil, durduruldu.")
                return False
            log("-> {}".format(label))
            if not self.move(label, xy, z, sp, durak_yaw(st)):
                return False
            if after == "kapat":
                if not self.grip("kapat"):
                    return False
                if with_object:
                    self.payload(kg)
            elif after == "ac":
                if not self.grip("ac"):
                    return False
                if with_object:
                    self.payload(0.0)
        log("Tasima tamamlandi.")
        return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--kontrol", action="store_true")
    g.add_argument("--hava", action="store_true")
    g.add_argument("--calistir", action="store_true")
    ap.add_argument("--kaynak", nargs=2, type=float)
    ap.add_argument("--hedef", nargs=2, type=float)
    ap.add_argument("--kaynak-piksel", nargs=2, type=float)
    ap.add_argument("--hedef-piksel", nargs=2, type=float)
    ap.add_argument("--kavrama-yuksekligi", type=float)
    ap.add_argument("--ip", default=ARM_IP)
    gv.arguman_ekle(ap)
    args = ap.parse_args()

    global KAVRAMA_YUKSEKLIGI
    if args.kavrama_yuksekligi is not None:
        KAVRAMA_YUKSEKLIGI = args.kavrama_yuksekligi
    kaynak = tuple(args.kaynak) if args.kaynak else (piksel_to_robot(*args.kaynak_piksel) if args.kaynak_piksel else KAYNAK_XY)
    hedef = tuple(args.hedef) if args.hedef else (piksel_to_robot(*args.hedef_piksel) if args.hedef_piksel else HEDEF_XY)

    mod = "kontrol" if args.kontrol else "hava" if args.hava else "calistir" if args.calistir else "plan"
    log("===== beher_tasi  mod={} =====".format(mod))
    log("Kaynak ({:.1f}, {:.1f})  ->  Hedef ({:.1f}, {:.1f}) mm | kavrama z={:.1f}, tasima z={:.0f}, MIN_Z={:.0f}".format(
        kaynak[0], kaynak[1], hedef[0], hedef[1], MASA_Z + KAVRAMA_YUKSEKLIGI, TASIMA_Z, MIN_Z))
    sorunlar = geometri_kontrol(kaynak, hedef)
    for s in sorunlar:
        log("PARAMETRE HATASI: " + s)
    if sorunlar:
        log("Robota hicbir sey gonderilmedi.")
        return 2
    if mod == "plan":
        for _, label, xy, z, sp, after in duraklar(kaynak, hedef, ("(su anki x)", "(su anki y)")):
            log("  {:18s} xy={} z={:.1f} hiz={:.0f}{}".format(label, xy, z, sp, "  + tutucu " + after if after else ""))
        log("Plan modu: robota baglanilmadi. --kontrol ile on kontrol yapin.")
        return 0

    import kayit as kayit_mod
    from xarm.wrapper import XArmAPI
    arm = XArmAPI(args.ip, is_radian=False)
    t = Tasiyici(arm, kayit=kayit_mod.KosuKaydi("beher_tasi", ek={"mod": mod, "kaynak": kaynak, "hedef": hedef}))
    t.yuk_izni = gv.izin_sebebi(args.yuk_asimi_izni)
    log("Olay kaydi: {}".format(t.kayit.yol))
    try:
        if not t.init():
            return 3
        code, pos = arm.get_position()
        if code != 0:
            log("Konum okunamadi.")
            return 3
        log("Uc su an: x={:.1f} y={:.1f} z={:.1f}".format(*pos[:3]))
        stations = duraklar(kaynak, hedef, (pos[0], pos[1]))
        if not t.guvenli_kontrol(stations, kuru_atla=args.kuru_atla):
            log("Guvenlik kontrolu gecmedi. Kol hareket etmedi.")
            return 4
        if mod == "calistir" and not t.yuk_denetle(YUK_KG):
            log("Yuk siniri nedeniyle birakildi. Kol hareket etmedi.")
            return 5
        if mod == "kontrol":
            log("Kontrol modu: her sey hazir, kol hareket ettirilmedi.")
            return 0
        log("!!! {} saniye icinde hareket basliyor. Acil durdurma elinizin altinda olsun.".format(5))
        for i in range(5, 0, -1):
            log("   {}".format(i))
            time.sleep(1)
        ok = t.run(stations, with_object=(mod == "calistir"))
        t._olay("kosu_bitti", basarili=ok)
        return 0 if ok else 6
    except FloorViolation as e:
        log("DURDU - ZEMIN: {}".format(e))
        return 7
    except KeyboardInterrupt:
        log("Kullanici durdurdu.")
        try:
            arm.set_state(4)
        except Exception:
            pass
        return 8
    finally:
        t.close()
        arm.disconnect()


if __name__ == "__main__":
    sys.exit(main())
