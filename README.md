# otosentez: xArm Lite 6 + RealSense ile CD-MOF buhar difüzyonu otomasyonu

İlk çalışma günü: 15 Aralık 2026.

Bu depo, CD-MOF sentezinin buhar difüzyonu kısmını otomatikleştirme projesinin ilk gününde yazılan kodu ve toplanan bütün veriyi içerir. Kurulumun hedefi şu: şişeler pompalarla doldurulacak, robot da şişeleri alıp ısıtıcılara koyacak.

O gün yapılanlar:

1. **Kamera ve robot eşleştirildi.** Tepeden bakan RealSense D435i ile UFactory xArm Lite 6 arasındaki koordinat eşlemesi kuruldu.
2. **Güvenli hareket katmanı yazıldı.** Daha önceki TITRABOT/MODELBOT dökme şablonundaki desenler örnek alındı. Bu katmanla nesnesiz bir taşıma koşusu hatasız yapıldı.
3. **Yan kamera ile kavrama hizalandı.** Masaya yatay bakan ikinci bir webcam eklendi. Tutucunun parmakları ile şişe kapağı aynı karede ölçülerek kavrama milimetre düzeyinde hizalandı.
4. **Şişe kaldırıldı ve taşındı.** 350 mL su içeren 0,5 L'lik bir şişe kapağından tutuldu, kaldırıldı ve yerine kondu. Sonra masanın erişim sınırına yakın bir noktadan alınıp referans noktasına (0, −200) taşındı.
5. **Kalibrasyon hataları bulundu ve ölçüldü.** Kalibrasyonun nerede, ne kadar yanıldığı sayısal olarak belirlendi. Bölüm 5'e bakın.

> Durum: Kalibrasyon hâlâ **ön kalibrasyon**. Uzak bölgede X'te yaklaşık 10 mm, Y'de 11 mm'ye varan hata ölçüldü. Bir sonraki iş, robotun nesneyi bilinen noktalara koyup kamerayla ölçtüğü çok noktalı bir yeniden kalibrasyon (bkz. [Sonraki adımlar](#9-sonraki-adımlar)).

---

## İçindekiler

1. [Donanım ve yazılım](#1-donanım-ve-yazılım)
2. [Klasör yapısı](#2-klasör-yapısı)
3. [Koordinat sistemleri](#3-koordinat-sistemleri)
4. [Kamera–robot kalibrasyonu](#4-kamerarobot-kalibrasyonu)
5. [Ölçülen hatalar ve bulgular](#5-ölçülen-hatalar-ve-bulgular)
6. [Güvenli hareket katmanı](#6-güvenli-hareket-katmanı)
7. [Betikler ve kullanım](#7-betikler-ve-kullanım)
8. [Deney günlüğü (kronolojik)](#8-deney-günlüğü-kronolojik)
9. [Sonraki adımlar](#9-sonraki-adımlar)
10. [Veri envanteri](#10-veri-envanteri)
11. [Güvenlik notları](#11-güvenlik-notları)
12. [Kaynaklar ve önceki çalışmalar](#12-kaynaklar-ve-önceki-çalışmalar)

---

## 1. Donanım ve yazılım

| Bileşen | Ayrıntı |
|---|---|
| Robot | UFactory xArm **Lite 6**, IP `192.168.1.179`, firmware v2.7.1, yük sınırı 0,6 kg, erişim 440 mm |
| SDK | `xarm-python-sdk` 1.18.4 (UFactory Studio aynı anda bağlı kalabiliyor) |
| Kontrolcü ayarları | TCP ofseti z = 85 mm (parmak uçları), takım yükü 0,277 kg, ağırlık merkezi (0, 0, 30) mm, dünya ofseti 0, çarpışma hassasiyeti 3. Kendine çarpma kontrolü açık ve takım tipi 1, ama **takım modeli tamamen 0**. |
| Tutucu | Gripper Lite (LG1000): 5 N, konum geri bildirimi yok, L biçimli iki parmak. Ölçülenler: açıkken iç aralık ≈ 38–40 mm, tam kapalı ≈ 21 mm, parmak genişliği ≈ 22 mm, parmak kalınlığı ≈ 5 mm |
| Üst kamera | Intel RealSense **D435i** (seri 244222075034). Masanın yaklaşık 1,05 m üstünde. Renk 1920×1080, derinlik 1280×720 renge hizalı. fx = 1366,56, fy = 1366,97, cx = 949,19, cy = 538,31. Fabrika bozulmayı 0 veriyor; damalardan k1 ≈ +0,03 çıkıyor ve kalibrasyonda kullanılıyor. Masada ≈ 1,29 px/mm |
| Yan kamera | A4tech FHD 1080P webcam. DirectShow sırası **1**; 0, RealSense'in RGB akışı. **23 Aralık'tan beri** robotun −X tarafında, robota göre ≈ (−436, −439) mm'de, masadan ≈ 347 mm yukarıda, 26,5° aşağı ve çapraz bakıyor (ayrıntı §6.2). 15 Aralık oturumunda (−370, −265)'te, masadan ≈ 90 mm yukarıda, +X yönüne yatay bakıyordu; o düzende görüntüde sağ = −Y, yukarı = +Z, ölçek x≈146'da ≈ 3,4 px/mm, x≈390'da ≈ 2,25 px/mm idi |
| Bilgisayar | Windows 11, Python 3, `pyrealsense2`, `opencv-python`, `numpy`, `xarm-python-sdk` |

Not: Windows Kamera uygulaması açıkken RealSense meşgul olur ("Device or resource busy").

---

## 2. Klasör yapısı

```
otosentez/
├── README.md                    bu dosya
├── kalibrasyon/                 kamera ↔ robot eşlemesi
│   ├── capture.py               RealSense renk + hizalı derinlik yakalama (N kare medyanı)
│   ├── kalibre_et.py            tek referans + masa düzlemi + eksen çizgisiyle kalibrasyon
│   ├── robot_koordinat.py       Kalibrasyon sınıfı: piksel/kamera ↔ robot dönüşümleri
│   ├── refine.py                nokta çiftleriyle yeniden kalibrasyon (2B Procrustes / 3B Kabsch)
│   ├── robot_oku.py             robottan YALNIZCA okuma (konum, eklemler, ofsetler, durum)
│   ├── grab_point.py            bir pikselde RealSense derinliğini okuma (7×7 pencere, 30 kare)
│   ├── kalibrasyon.json         geçerli kalibrasyon (dönüşüm, düzlem, doğrulama, varsayımlar)
│   └── data/                    kalibrasyonun girdisi: color.png, depth_m.npy, intrinsics.json, overlay.png
├── robot/                       hareket ve kavrama
│   ├── beher_tasi.py            güvenli al-taşı-bırak örneği + Tasiyici güvenlik sınıfı
│   ├── sise_tut.py              renkli kapaklı şişeyi bulup kavrama (ilk, kamerasız deneme)
│   ├── adim.py                  tek adım aracı: git / tutucu / foto; her adımda iki kameradan fotoğraf
│   ├── kaldir_test.py           kavra → kaldır → (taşı) → koy → bırak; yan kamerayla tutuş doğrulama
│   ├── yan_olc.py               yan kamera görüntüsünde parmakları ve kapağı ölçme
│   ├── beher_tasi.log           bütün robot koşularının günlüğü
│   ├── sise_tut_sonuc.png       ilk şişe denemesinin sonuç görüntüsü
│   └── adim_kayit/              72 fotoğraf (41 adım): her adımdan sonra yan (_yan) ve çoğunda üst (_ust) kare
└── veri/                        analiz verileri
    ├── deneyler.csv             32 satırlık kronolojik deney günlüğü (komut, konum, ölçüm, sonuç, görüntü)
    ├── olcumler.json            ölçülen bütün sayıların özeti
    ├── realsense_yakalamalari/  oturum içindeki tam RealSense yakalamaları (renk + derinlik + iç parametreler)
    ├── analiz_goruntuleri/      karar verirken bakılan kesitler ve karşılaştırmalar
    ├── kalibrasyon_ara/         kalibrasyonun ara çıktıları ve refine.py sentetik testleri
    └── yan_kamera_ilk/          yan kamera ilk takıldığında DirectShow 0/1 görüntüleri
```

Makale PDF'leri telif nedeniyle depoya konmadı (`.gitignore`); künyeleri [Bölüm 12](#12-kaynaklar-ve-önceki-çalışmalar)'de.

---

## 3. Koordinat sistemleri

- **Robot çerçevesi** (mm): robot tabanı orijinde, Z yukarı, sağ elli. Masa yüzeyi robotta **z ≈ −9,3 mm**.
- **Üst kamera görüntüsünde** (robottan okunan verilerle doğrulandı): **+X sola**, **+Y aşağıya (robot tabanına doğru)**, **+Z kameraya doğru**.
- **Operatörün tarifi** "kameraya göre sol −x, uzağa doğru +y, derine doğru −z" şeklindeydi. Bu tarif, görüntünün üst kenarı tarafında durup robota bakan biri için yukarıdakiyle aynıdır.
- **Yan kamera görüntüsünde (15 Aralık düzeni):** sağ = −Y, yukarı = +Z. Bakış yönü +X olduğu için **X'i (derinlik) göremez**. 23 Aralık'tan beri kamera çapraz baktığı için görüntü eksenleri robot eksenleriyle hizalı değil; dönüşüm `robot/yan_kamera.py`'de (§6.2).
- **Tutucu yönü:** `ORI = [roll 180, pitch 0, yaw]`, yani tutucu dik aşağı bakar.
  - `yaw = −90` (beher_tasi varsayılanı): parmaklar X yönünde kapanır.
  - `yaw = 0`: parmaklar **Y yönünde** kapanır. 15 Aralık kavramalarında bu kullanıldı, çünkü parmak açıklığı o düzende ancak bu yönde yan kamerada görünüyordu. Yeni düzende yaw, `kavrama.yaw_sec` ile kabın yerine göre seçilir (iş alanında ≈ −172° ile −104° arası).

---

## 4. Kamera–robot kalibrasyonu

### 4.1 Yöntem (`kalibrasyon/kalibre_et.py`)

Varsayımlar (A1–A4) `kalibrasyon.json` içinde de kayıtlı:

| | Varsayım | Durum |
|---|---|---|
| A1 | Masaya çizilen ızgaranın orta kesişimi robotta (−0,144, −200,155, −9,335) mm | TCP oraya götürülüp **robottan okundu** (`robot_oku.py`, J1 = −91,4°) |
| A2 | Robotun XY düzlemi masaya paralel; masa robotta z = −9,3 mm | Masa düzlemi RANSAC + SVD ile oturtuldu: RMS 2,17 mm, kamera eğimi 0,82° |
| A3 | Kesişimden tabana inen kırmızı çizgi robotun Y ekseni (x = 0); +Y tabana doğru | Çizgi 82 noktadan oturtuldu: 152 mm boy, RMS 0,77 mm, referans çizgiden 0,49 mm uzakta |
| A4 | Sağ elli çerçeve: X = Y × Z | xArm standardı |

Adımlar:

1. `capture.py` ile 20 karenin piksel bazında medyanı alınır.
2. Izgara kesişimi pikselde bulunur: (1318,95, 725,12).
3. Masa düzlemi ve eksen çizgisi oturtulur.
4. Kamera → robot dönüşümü `T_kamera_m_to_robot_mm` (4×4) yazılır.

`data/overlay.png` sonucu görsel olarak gösterir.

### 4.2 Doğrulamalar

- **Referans noktası:** Robot TCP'si okunarak doğrulandı.
- **Taban vidası kontrolü:** Görüntüdeki taban vidalarından tahmin edilen taban merkezi (−11,2, −0,1, −1,6) mm çıktı. **Y tutarlı, X ≈ 11 mm küçük.** İlk gün bu, "küçük bir dönme ya da taban geometrisi" diye not edilmişti. Bölüm 5'teki ölçümler bunun gerçek bir X hatası olduğunu gösteriyor.
- **Havada taşıma:** Son TCP (148, −269, 180), kamera görüntüsünde beklenen yerde göründü (`veri/realsense_yakalamalari/1653_hava_kosusu_sonrasi/marked.png`).
- **`refine.py` sentetik testi:** Bilinen 3° ve 2° dönmeler birebir geri bulundu (`veri/kalibrasyon_ara/test_pairs.csv`, `test3d.csv`).

### 4.3 Kullanım

```python
import sys; sys.path.insert(0, "kalibrasyon")
from robot_koordinat import Kalibrasyon
k = Kalibrasyon()
k.pikselden_robota(1319, 725)          # masa düzleminde → [x, y, z] mm
k.pikselden_robota(937, 718, 0.87)     # derinlik (m) verilirse gerçek 3B nokta
k.robottan_piksele([0, -200, -9.3])    # ters yön
```

---

## 5. Ölçülen hatalar ve bulgular

### 5.1 RealSense, küçük ve koyu kapağın yüksekliğini düşük ölçüyor

| Konum | RealSense kapak üstü z | Yan kamerayla bulunan | Fark |
|---|---|---|---|
| A (145,7, −290,1) | 166,6 | ≈ 182,4 | −15,8 mm |
| B (390,5, −165,5) | ≈ 169,5 | ≈ 183 | −13,5 mm |

Kapak yaklaşık 31 mm çapında. Derinlik pikselleri kapak kenarında masa ile karışıyor ve kapak üstü 13–16 mm alçak çıkıyor. İlk kavrama denemesinin (17:05) başlıca nedeni buydu: parmaklar gerçek kapak üstünün yaklaşık 24 mm altına, şişe omzuna doğru indi. Şişe boyu yaklaşık 192 mm.

### 5.2 Kalibrasyonun XY hatası

| Konum | RealSense XY | Yan kamerayla bulunan Y | Y hatası | X |
|---|---|---|---|---|
| A | (145,7, −290,1) | −295,5 | −5,4 mm | Doğrulanmadı; büyük olasılıkla +10 mm |
| B | (390,5, −165,5) | −176,5 | −11,0 mm | Operatör "10 mm daha uzakta" dedi; X ≈ 400 |

- **Y hatası X ile büyüyor.** Bu, referans noktası çevresinde yaklaşık 1,6–2°'lik bir dönmeye karşılık geliyor; Y ekseni olarak alınan kırmızı çizginin yönü biraz kaymış olabilir.
- **X uzak bölgede yaklaşık 10 mm küçük okunuyor.** Taban vidası kontrolündeki −11 mm de aynı yönü gösteriyor.
- B noktasında X=390'da yapılan iki kavrama tutmadı. Sonra X=396'da tuttu; bu, erişimin izin verdiği en uzak noktaydı.

### 5.3 Kavrama geometrisi

- Tutucu `yaw 0` ile Y yönünde kapanınca kapak (≈ 31 mm) açık parmakların (≈ 38–40 mm) arasına girer. Ortalanınca **her yanda yalnızca ≈ 2,5 mm** pay kalır. Bu yüzden Y'nin ±2 mm içinde hizalanması gerekir; bu da yan kamerayla yapıldı.
- **X toleransı** parmak genişliği kadardır, ≈ ±11 mm. Hata bunu aşarsa parmaklar kapağa **köşeleriyle eğik** değer. Yan kamerada parmaklar "kapak genişliğinde durmuş" görünür, ama kaldırınca kapak aralarından kayar. 17:41 ve 17:45 denemelerinde olan buydu; operatör bunu gözle de doğruladı.
- Kavrama derinliği: parmak uçları kapak üstünün ≈ 9–10 mm altında, yani mavi kapağın alt kenarına yakın.

### 5.4 Yük

- Şişe: 0,5 L PET, **350 mL su** → ≈ 0,37 kg.
- Tutucuyla birlikte **0,647 kg**. Lite 6'nın 0,6 kg sınırını %8 aşıyor.
- Kontrolcü `set_tcp_load(0.647, [0, 0, 135.8])` ayarını kabul etti.
  - Birleşik ağırlık merkezi şöyle hesaplandı: tutucu 30 mm'de, şişe flanştan ≈ 215 mm'de.
- 5 mm/s ile 20 mm ve 12 mm kaldırma sorunsuz geçti.
- Sürtünme sınırda: 5 N kavrama ile 3,6 N ağırlık taşınıyor. Bu yüzden hızlar ve ivmeler düşük tutuldu.
  - Taşıma 30 mm/s, ivme 100 mm/s².
- Not: İlk değerlendirmede şişe dolu sanılıp "≈ 800 g" denmişti; operatör 350 mL olduğunu düzeltti. **Dolum seviyesini varsaymayın, tartın.**

### 5.5 Erişim sınırı

Tutucu dik ve `yaw 0` iken IK taraması:

| Nokta | Çözüm olan z aralığı |
|---|---|
| (390, −168) | 170–215 (230'da yok) |
| (396, −176,5) | ≤ 185 |
| (398, −176,5) | yalnızca 172,5 |
| (400, −176,5), r = 437 | **hiç yok** |

- **Pratik kural:** Nesneler r < 400 mm içinde tutulmalı.
- Erişim sınırında kontrolcü, kuru çalıştırmanın başındaki küçük deneme hareketini reddediyor (check = 24). Bu durumda kuru çalıştırma atlanıyor ve yalnızca IK ön kontrolü yapılıyor; betik bunu loga UYARI olarak yazıyor.

### 5.6 Yan kamera

- Tutucusu oynak. Oturum içinde kadraj iki kez yaklaşık 200 px kaydı, aşağı eğildi ve geri geldi.
- Bu yüzden mutlak piksel kalibrasyonu yerine **aynı karede parmak–kapak göreli ölçümü** kullanıldı. Kamera kaysa da bu ölçüm etkilenmez.
- Ölçek, robotu bilinen bir miktar oynatarak her konumda yeniden bulundu: 10 mm iniş → 35 px; 4,4 mm Y kaydırma → 13 px.
- `yan_olc.py` parmakların iç kenarlarını, kapağın kenarlarını, boşlukları ve parmak ucu–kapak üstü yüksekliğini piksel olarak verir.
  - İlk sürümler parmağın aydınlık iç yüzünü saymıyordu.
  - Eşik 135'e yükseltildi ve merkez iç kenarlardan hesaplanıyor.
  - Yine de dar paylarda satır profiline elle bakmak faydalı oldu.

---

## 6. Güvenli hareket katmanı

`robot/beher_tasi.py` içindeki `Tasiyici` sınıfı. Kullanıcının MODELBOT dökme şablonundaki (`TITRABOT/.../pour_generator_template.py`) desenlerin küçük bir kopyasıdır. Bütün hareket betikleri (`sise_tut.py`, `adim.py`, `kaldir_test.py`) bu sınıfı kullanır.

1. **Ön kontrol (`preflight`).** Her durak için IK çözülür, bilek varyantları denenir ve önceki eklem açılarına en yakın çözüm seçilir. Ardından FK ile geri doğrulanır (2 mm'den fazla sapma kabul edilmez). Ayrıca:
   - eklem sınırına yakınlık kontrol edilir,
   - büyük eklem sıçramaları uyarı olarak yazılır,
   - **MIN_Z = 15 mm** zemini uygulanır; altındaki bir hedef koşuyu durdurur.
2. **Kuru çalıştırma (`dry_run`).** Kontrolcünün check-only modunda (`set_only_check_type(1)`, sonra `3`) bütün hareketler kol kıpırdamadan planlatılır. Ardından kontrolcü **sert sıfırlanır** (`set_state(4)` ve yeniden etkinleştirme). Bu, TITRABOT'taki 12.11.2026 hatasının dersidir.
3. **Koşu.** Her komut hata kodu döndürürse kurtarma denenir ve hız yarıya indirilerek tekrar edilir. `state = 4` (acil durdurma) yakalanır.
4. **Yük.** Takım yükü, kontrolcüde tanımlı tutucu yükünün **üstüne** eklenir ve bırakınca eski değerine döner.
5. **Aşama 0 eklemeleri (18.12.2026).** Sınırlar ve kurallar artık tek dosyada, `robot/guvenlik.py`. Bütün betikler `Tasiyici.guvenli_kontrol()` üzerinden geçer:
   - **Çalışma hacmi:** r < 400 mm (`--max-r` ile en fazla 420), tabandan en az 120 mm, 15 ≤ z ≤ 400 mm. Dışındaki bir hedef robota hiç gönderilmez. 24 Aralık'tan beri tabana uzaklık yalnız duraklarda değil, aralarındaki düz yol boyunca da denetlenir.
   - **Kuru çalıştırma yapılamazsa koşu durur.** 15 Aralık'ta denemelerin çoğunda sessizce atlanmıştı. Bilerek devam etmek için `--kuru-atla "SEBEP"` gerekir; sebep olay kaydına yazılır.
   - **Yük sınırı:** tutucu + nesne 600 g'ı aşarsa nesneli koşu başlamaz, tutucu kapanmaz. Bilerek aşmak için `--yuk-asimi-izni "SEBEP"`.
   - **Olay kaydı:** her çalışma `robot/kayitlar/<tarih>/<saat>_<betik>.jsonl` dosyasına satır satır yazılır: ön kontrol, kuru çalıştırma sonucu, her komutun hedefi ve hata kodu, tutucu, yük.
   - **Deneme kaydı:** `robot/kayit.py` içindeki `DenemeKaydi`, her kavrama denemesini `veri/denemeler/<tarih>/<deneme_id>/deneme.json` olarak görüntüleriyle saklar (şema dosyanın başında). Görüntüler git'e girmez ve GitHub'a yüklenmez, çünkü yan kamera laboratuvardaki insanları da görebilir.
   - **Testler:** `python -m unittest discover -s tests -v`. Sahte bir kol (`tests/sahte_kol.py`) ile robotsuz çalışır.

`kaldir_test.py` buna iki katman daha ekler:

- **Kuru çalıştırmanın zamanlaması.** Kuru çalıştırma tutucu kapanmadan önce yapılır, böylece sert sıfırlama kavranmış nesneyi etkilemez.
- **Kaldırma sonrası tutuş doğrulaması.** Yan kamerada kapak beklenen piksel kadar kalkmadıysa iki durum ayrılır:
  - Kapak hiç kalkmadıysa nesne masada kalmıştır. Tutucu yukarıda açılır ve betik durur; kapalı parmaklar kapağın üstüne indirilmez.
  - Ölçüm belirsizse kol nesneyi tutarak bekler ve karar operatöre bırakılır.

  Bu kontrol 17:41 ve 17:45'teki iki kaymayı güvenle yakaladı.

### 6.1 Aşama 1–2: iki kamera ve kendi kendine kavrama hesapları (18.12.2026, robotta denenmedi)

Bu bölümdeki kodun hesap kısmı sentetik verilerle ve 15 Aralık kayıtlarıyla test edildi (`tests/test_asama1_2.py`). **Hiçbiri robotta ya da kameralarla denenmedi.** Görüntü işleyen kısımlar (tahta ve etiket algılama) yalnızca `opencv-python` ister; ArUco/ChArUco 4.7'den beri ana pakette, `opencv-contrib-python` gerekmez.

| Dosya | Ne yapar | Durum |
|---|---|---|
| `robot/geometri.py` | Kamera modeli (bozulma dahil), piksel → ışın, iki ışından üçgenleme, bilinen yükseklikte konum, üst + yan kamerayla kapak yüksekliği | Test edildi; mevcut `kalibrasyon.json` referansı 0,5 px içinde tutuyor |
| `kalibrasyon/el_goz.py` | Robot–dünya el–göz çözümü (T_g·Y = X·T_c), 25 güvenli kalibrasyon pozu | Sentetik veriyle test edildi |
| `kalibrasyon/iki_kamera_kalibre.py` | `plan`, `cek --calistir`, `coz KLASOR`: ChArUco tahtasıyla iki kamerayı birlikte kalibre eder, `kalibrasyon/iki_kamera.json` yazar | `plan` çalışıyor; `cek` ve `coz` donanım bekliyor |
| `robot/oz_denetim.py` | Açılışta masa etiketiyle kamera kayması denetimi; RealSense ısınma izleyicisi | Sentetik veriyle test edildi |
| `robot/etiket.py`, `veri/kap_katalogu.json` | Kapaktaki ArUco 4x4 etiketinden kabı bulma, alma sırası (kameraya en yakın önce, önü kapalıysa sonra) | Geometri test edildi; algılama denenmedi |
| `robot/kavrama.py` | Tutucu yönü (kapanma yönü yan kameraya dik), duraklar, yan kamerayla kapalı döngü düzeltme | Sentetik veriyle test edildi |
| `robot/otonom_plan.py` | Tek kabın planını yazdırır ve ilk deneme için `adim.py` komutlarını verir; robota bağlanmaz | Çalışıyor |
| `robot/yan_kamera.py`, `kalibrasyon/yan_kamera_tahmini.json` | Yan kameranın konumu (kalibrasyon varsa `iki_kamera.json`, yoksa 23 Aralık tahmini) ve ondan çıkan ölçekler: kalkış px/mm, kapak arama bölgesi, kapak boy/en oranı (§6.2) | Test edildi; değerler kalibrasyona kadar tahmin |

Donanımda ilk doğrulanacaklar:

1. **Yaw işareti:** `python robot/yaw_denetle.py --calistir` ile parmakların x = −y çizgisinde kapandığı gözle doğrulanır; cevap `kalibrasyon/yaw_isareti.json`'a yazılır ve `kavrama.YAW_ISARETI` oradan okunur.
2. **Yan kamera konumu:** 23 Aralık'ta takıldı ve ölçüldü (§6.2). Kalibrasyona kadar kamera yerinden oynatılmamalı.
3. **Kalibrasyon çekimi:** ilk `cek --calistir` düşük hızla (`--hiz 15`), acil durdurma elde.
4. **Etiket boyutu:** 20 mm'lik 4x4 etiket üst kamerada ≈ 26 piksel eder; algılama gerçek görüntüyle denenmeli.

```
python kalibrasyon/iki_kamera_kalibre.py plan
python robot/otonom_plan.py --ust-piksel 1310 640 --tip 1
python -m unittest discover -s tests
```

### 6.2 Yan kameranın yeni konumu (23 Aralık, TAHMİN)

Kamera kablosu sol tarafa yetmediği için robotun önünde, sağ çaprazda sağlam bir tutucuya takıldı. Robotun sağı −X tarafı. Konum, iki kameranın da gördüğü 9 masa noktasından (üstte piksel → robot, yanda ölçülen piksel) çözüldü:

| Büyüklük | Değer |
|---|---|
| Konum (robot) | ≈ (−436, −439) mm, masadan ≈ 347 mm yukarıda (şerit metre: 45,2 cm sağ, 37 cm ileri, 35 cm yukarı) |
| Bakış | 26,5° aşağı, yatayda +X'ten +Y'ye 20,4°; optik eksen masayı ≈ (217, −196)'da keser; yuvarlanma ≈ −2,4° |
| Odak | ≈ 1450 px (1400–1500 arası belirsiz; eski varsayım 1730 bu noktalara kötü uyuyor) |
| Uyum | 9 noktada rms 2,2 px |

Değerler `kalibrasyon/yan_kamera_tahmini.json`'dadır ve ChArUco kalibrasyonu (`kalibrasyon/iki_kamera.json`) yapılana kadar **tahmindir**. Kalibrasyon dosyası oluşunca `robot/yan_kamera.py` onu kullanır.

Bu konumla (tahmin, f = 1400–1500 aralığında hepsi aynı sonucu veriyor):

- **Kapsama:** 0,5 L şişenin kapağı iş alanının (tabandan 150–380 mm, y ≤ −120) ≈ %95'inde, 5 cm'lik şişelerin kapağı ≈ %87'sinde karede. Kapak hizasında 1 px ≈ 0,17–0,6 mm.
- **Kol görüşü kapatmıyor:** yaklaşma durağında (parmak ucu kapağın 30 mm üstünde) basit kol modeliyle iş alanının hiçbir noktasında kol kapağı örtmüyor. Kavramada parmaklar kapağın sağında ve solunda kalır, çünkü kapanma yönü bakışa dik seçilir.
- **Kalkış ölçeği:** kapak 1 mm kalkınca yan kamerada kabın yerine göre 1,8–5,2 px çıkar. Eski sabit 3,4 px/mm, kameraya uzak kaplarda iyi bir tutuşu "kalkmadı" gösterebilirdi; `kaldir_test.py` artık değeri kabın yerinden hesaplar (`--yan-px-mm` ile ezilebilir).
- **Kapak bulma:** kapağın üst yüzü elips olarak görünür, boy/en oranı 0,5–0,85. Eski "boy < 0,7 × en" süzgeci ve sabit "satır < 700, sütun 500–1500" bölgesi kaldırıldı; bölge ve oran kamera konumundan hesaplanır (`kaldir_test.py`, `yan_olc.py`).
- **Kavrama yönü:** `kavrama.yaw_sec` iş alanında yaw ≈ −172° ile −104° arası verir (bileğin şu anki −90°'sine en yakın eşdeğer). Bu yüzden yaw işareti denetimi (§6.1 madde 1) her şeyden önce yapılmalı.
- **Kalibrasyon pozları:** tahta, yüzü yan kameraya dönecek şekilde tutulur. Bağlantı parçası şöyle yapılmalı: tahta merkezi TCP'den tutucunun +x yönünde 60 mm ileride ve 40 mm yukarıda, yüzü +x yönüne bakan ve yataydan **35°** kalkık (45° denendi: iki kameraya birden daha az pozda dönük kalıyor). `plan` 25 poz verir; hepsinde tahta iki kamerada da tam görünüyor, bakış açısı ≤ 60°. Tutucu z'si 100–180 mm (tahta daha yüksekte yan kameranın karesinden çıkıyor).
- **Görülmeyenler:** 23 Aralık karelerinde tutucunun siyah parmakları görünmedi; kol kaba yaklaşınca karede olup olmadıkları denetlenmeli.

### 6.3 Masa damalarıyla kalibrasyon ve kendi kendine deneme döngüsü (23–24 Aralık)

Tutucuya takılı tahta yöntemi bırakıldı (bağlantı tanımı tahtayı tutucu gövdesine sokuyordu; `iki_kamera_kalibre.py cek` kapatıldı). Yerine masaya yapıştırılmış iki A3 ChArUco daması kullanılır.

| Dosya | Ne yapar |
|---|---|
| `kalibrasyon/masa_damalari.json` | Damaların ölçüsü (kare 36,86 × 36,78 mm, cetvel: 258/7 ve 331/9), işaret aralıkları (SAĞ 0–34, SOL 35–69), yerleri ve dokunulacak köşeler. Sabit değil, veri |
| `robot/masa_damalari.py` | Köşe bulma (aynı işaret iki kez görünürse sebebini yeriyle söyler), iki kamera + damaların yeri + kare ölçüsünün ortak çözümü, kabul sınırları, beklenen hata |
| `kalibrasyon/masa_kalibre.py` | `tara`, `dokun`, `coz`, `yenile`, `denetle` |
| `robot/kameralar.py` | İki kamerayı yükler (`iki_kamera.json` varsa onu) ve kare çeker |
| `robot/sise_bul.py` | Şişeyi bulur: üstte kapaktaki etiket (yoksa mavi kapak), yanda kapağın **alt** kenarı (etiket eğik bakışta üst kenarı örtüyor); iki kameranın uyuşmasını denetler; yan kamerada açık parmakları ölçer |
| `robot/baslangic.py` | Başlangıç konumunun tek tanımı, oraya güvenli yol, kolun yan kameradaki gölgesi |
| `robot/deneme_dongusu.py` | Bul → planla → kuru çalıştır → yaklaş → ölç/düzelt → kavra → (kaldır) → bırak → kaydet → sebep → sınırlı kalibrasyon düzeltmesi |
| `tests/test_asama3.py`, `tests/test_baslangic.py`, `tests/sentetik.py`, `tests/sahte_dunya.py` | Sentetik görüntülerle ve Lite 6 kinematikli sahte kolla testler (birkaç dakika) |

**Kabul sınırları (aşılırsa kalibrasyon yazılmaz):** üst kamera ≤ 1,0 px, yan ≤ 1,5 px; dokunuşlar damalarla rms ≤ 1,5 mm, en büyük ≤ 3 mm; kare ölçüsü cetvelden ≤ %2 farklı; üstte ≥ 40, yanda ≥ 30 köşe.

**Eksik tarama:** bir kamera görüntü vermezse ya da bir damada üst kamerada 20'den, yan kamerada 12'den az köşe görülürse `tara`, `coz`, `yenile` ve `denetle` hangi kamera ya da dama olduğunu söyleyip sıfırdan farklı kodla çıkar; `masa_damalari.json`, `iki_kamera.json` yazılmaz, `son_tarama.json` eskisi gibi kalır. `deneme_dongusu` da kamera görüntüsü yoksa kolu oynatmaz; yaklaşmada yan kamera giderse kavramadan başlangıç konumuna döner. İkisinde de bir kez daha dener.

**Başlangıç konumu (24 Aralık, robotta denenmedi):** `deneme_dongusu`, `masa_kalibre dokun` ve `yaw_denetle` kolun Studio'daki "initial position"ından başlar ve orada biter. Değer kontrolcüden okundu ve `robot/baslangic.py` içinde tek yerde durur: eklemler 0 / 9,93 / 31,8 / 0 / 21,87 / 0°, uç (199,6, 2,3, 115,7) mm, yaw 0. Her çalışmada kontrolcüdekiyle karşılaştırılır; 0,5°'den fazla farklıysa kol oynamaz.
- **Yol:** konum alçakta (z 116, şişe kapağı 182). Buradan hep önce dik yukarı çıkılır, buraya en son dik aşağı inilir. Yatay geçiş 230 mm yüksekte ve tabanın önünden dolaşır, çünkü bırakma yerinden düz çizgi taban eksenine 52 mm yaklaşıyordu. Bilek en fazla 90°'lik adımlarla döner; sonunda yalnız ucun yeri değil eklemler de başlangıçtakiyle karşılaştırılır.
- **Elle dönüş:** `python robot/adim.py baslangic --tutucu-bos` (en fazla 30 mm/s). Tutucuda şişe varken inilirse şişe masaya çarpar; bu yüzden tutucuya bakılmadan (`--tutucu-bos`) kol oynamaz. `python robot/adim.py konum` kolun orada olup olmadığını yazar.
- **Boş bırakılacak yer:** şişe ya da bırakma yeri konuma 120 mm'den yakınsa kol hiç oynamaz.
- **Yan kamera:** kol buradayken iş alanında hiçbir şişeyi örtmüyor; yalnız tutucunun arkası (x > 280, y > −80) kapalı, orada yan ölçüm yapılmaz ve bu yazılır. Tabana yakın şişelerde (kabaca y > −240) parmaklar kolun başlangıç karesinde kapladığı yere düşer; orada parmak aranmaz, düzeltmesiz devam edilir.

**Dokunuşsuz ilk tahmin:** `tara` damaların yerini 15 Aralık'ta ölçülen masa noktasına bağlar (`kalibrasyon.json` → `referans`: piksel (1318,95, 725,12) = robot (−0,1, −200,2, masa)); üst kameranın eğimi köşelerden serbestçe düzelir. Eski öncül (kamera merkezi ve yönü sabit) damaları ~10 mm kaydırıyordu.

**Yan kamera seçimi:** DirectShow sırası kameralar takılıp çıkarıldıkça değişir (RealSense yokken A4tech 0 olur). `kameralar.yan_kare()` sıraları dener ve damaları yan kameradan beklenen yerde gören kamerayı seçer; RealSense'in tepeden karesi ya da başka bir kamera reddedilir, hiçbiri uymazsa sebepleriyle "YAN KAMERA BULUNAMADI" der.

**Dokunulacak köşeler:** damaların uzak köşeleri 400 mm erişim sınırının dışında kalıyor. Her damada tabandan 265–355 mm uzakta 4 iç köşe seçildi: SAĞ 18, 29, 32, 41; SOL 23, 32, 40, 48 (`masa_kalibre.py` içindeki `DOKUNULACAK`; JSON'daki liste kullanılmaz). 190–210 mm'deki eski köşelerde bilek tekilliğe giriyordu. Her köşeye yaw −90 ve +90 ile dokunulur, aradaki dönüş yaw 0'dan geçer (tam 180°'de dönüş yönü belirsiz); ortalama kalemin eksenden kaçıklığını siler. Kapalı parmaklar arasında ~21 mm kaldığı için tutucu kalemi sıkıştıramaz: kalem **tek parmağın iç yüzüne dik bantlanır**, betik tutucuyu hiç açıp kapatmaz. Ucu parmaklardan 3–4 cm aşağıda olmalı (`MIN_Z` = 15 mm TCP'ye uygulanır); yana ~20 mm kaçıklık normaldir.

**Hedefe bırakma:** `deneme_dongusu.py --calistir --kaldir --kg KÜTLE --hedef sag-alt` (ya da `--hedef X Y`): kalkış yan kamerada doğrulanırsa şişeyi 230 mm yükseklikte hedefe götürüp bırakır, başlangıç konumuna döner ve biter; doğrulanmazsa eski yerine koyar, döner ve yeniden dener (en fazla `--n`, varsayılan 3). Bütün yol, kol oynamadan önce kuru çalıştırmadan geçer. Şişenin altı taşınırken masadan ~5,5 cm yukarıdadır: hedefin ve aradaki düz yolun boş olduğunu operatör denetler.

**İlk gerçek kaldırma (23 Aralık 19:38):** şişe kapağından tutuldu ve 2 cm kalktı (fotoğrafta 46 px, beklenen 46 px), ama program yan kamerada soluk görünen kapağı bulamadığı için taşımayıp yerine koydu. Yan kameranın mavi aralığı (`YAN_MAVI_HSV`) o günün 6 karesine göre genişletildi; kapak hepsinde bulunuyor, alt kenarı beklenenden en çok 1,5 px farklı.

**Çarpışma:** `dokun` ve `deneme_dongusu` çarpışma (31) ya da güvenlik sınırı (35) hatasında kolu olduğu yerde bırakır; hareket kendiliğinden tekrarlanmaz, devam kararı operatörün. Acil durdurmada, kontrolcü hatasında ve tutucu şişeyi hâlâ tutuyor olabilirse de böyledir; hata temizlense de kol kendiliğinden dönmez.

**Yaw işareti:** `python robot/yaw_denetle.py --calistir` (KOL HAREKET EDER, tutucu boş) kolu (0, −260, 230)'a yaw −90 ve 45 ile götürüp fotoğraf çeker; operatörün cevabı `kalibrasyon/yaw_isareti.json`'a yazılır. Bu kayıt olmadan `deneme_dongusu.py --calistir` kavramaz.

**Deneme döngüsünün kuralları:**
- Fotoğraflar kol başlangıç konumundayken çekilir. Kol orada değilse koşu önce oraya gider; tutucu şişeyi tutuyor olabilirse gitmez, sebebini yazar. Parmaklar yan karede bu başlangıç karesine göre **koyulaşan** koyu leke olarak aranır (damaların siyah kareleri iki karede aynı olduğu için elenir); lekenin boyu, eni ve iki ucun arası açık tutucuya uymazsa parmak "görülmedi" sayılır ve düzeltme yapılmaz.
- Her denemenin bütün durakları ön kontrol + kuru çalıştırmadan geçer; yaklaşmadaki her küçük düzeltme de.
- Kapalı döngü yalnız kapanma yönünü düzeltir (en fazla 4 tur, adım ≤ 5 mm, toplam ≤ 15 mm); yükseklik iki kameradan ≈ 0,3 mm bulunduğu için düşey düzeltme yapılmaz (parmak ucunun düşey ölçümü ~2 mm sapıyor).
- Kalibrasyon düzeltmesi (`kalibrasyon/duzeltme.json`): kapalı döngünün bulduğu kaçıklığın yarısı; adım ≤ 1,5 mm, toplam ≤ 5 mm. Güvenlik sınırları, hızlar ve kuru çalıştırma kuralı hiçbir düzeltmeyle değişmez. Kod değişikliğini betik yapmaz.
- Olmayan deneme (şişe kalkmadı, kaydı, kalkış ölçülemedi, kuru çalıştırma reddetti, kare gelmedi): kol başlangıç konumuna kendisi döner, taze kareyle şişeyi yeniden bulur ve dener.
- Dur, kol başlangıçta: üst üste 2 başarısız deneme; şişe bulunamadı; iki kamera şişenin yerinde uyuşmadı; şişe başlangıç konumuna çok yakın; damalarla denetim 3 px'i geçti.
- Dur, kol olduğu yerde: çarpışma, acil durdurma, kontrolcü hatası ya da şişe tutucuda kalmış olabilir. Tutucuya baktıktan sonra elle dönüş komutu kullanılır.
- `--kaldir` için `--kg` zorunlu. Tutucu (≈ 0,277 kg) + şişe 0,6 kg'ı aşarsa `--yuk-asimi-izni "SEBEP"` gerekir; 0,27 kg'lık şişe sınırın içinde.

**Robotsuz ve kamerasız denenebilenler:** `python -m unittest discover -s tests`; `masa_kalibre.py tara|denetle --goruntu UST.png YAN.png`; `deneme_dongusu.py --goruntu UST.png YAN.png` (plan modu).

**Denenmeyenler (24 Aralık):** başlangıç konumundan başlama, oraya dönüş ve kendiliğinden yeniden deneme; şişeyi hedefe taşıma; parmakların gerçek görüntüde bulunması (23 Aralık karelerinde görünmediler). Masa yüksekliği −9,335 mm varsayılıyor.

---

## 7. Betikler ve kullanım

Bütün robot komutları robota **hareket gönderir**. Çalıştırmadan önce acil durdurma elinizin altında olsun, robotun erişim alanında kimse olmasın.

### Okuma ve kalibrasyon

```bash
python kalibrasyon/robot_oku.py                       # yalnızca okuma
python kalibrasyon/capture.py kalibrasyon/data 20     # yakalama
python kalibrasyon/kalibre_et.py                      # kalibrasyon.json + data/overlay.png
python kalibrasyon/robot_koordinat.py 1319 725 [--canli]
python kalibrasyon/refine.py noktalar.csv [--kaydet]  # u,v,x,y,z,derinlik_m
python kalibrasyon/grab_point.py U V cikti_klasoru    # bir pikselde derinlik
```

### Taşıma örneği (beher)

```bash
python robot/beher_tasi.py               # plan: robota bağlanmaz
python robot/beher_tasi.py --kontrol     # ön kontrol + kuru çalıştırma, hareket yok
python robot/beher_tasi.py --hava        # nesnesiz gerçek hareket
python robot/beher_tasi.py --calistir    # nesneyle
#   --kaynak X Y | --kaynak-piksel U V   --hedef X Y | --hedef-piksel U V   --kavrama-yuksekligi MM
```

### Adım adım, gözle doğrulayarak

```bash
python robot/adim.py foto [--etiket ad]
python robot/adim.py git X Y Z --hiz 5 --yaw 0 [--max-r 435]    # en fazla 30 mm/s; max-r en fazla 435
python robot/adim.py tutucu ac|kapat
python robot/adim.py konum
python robot/adim.py baslangic --tutucu-bos                      # initial position'a dön (§6.3); tutucu boş olmalı
python robot/yan_olc.py robot/adim_kayit/<zaman>_<etiket>_yan.png
```

### Kavra, kaldır, taşı

Kol kavrama yüksekliğinde ve tutucu açık olmalı.

```bash
# yerinde 20 mm kaldır-koy
python robot/kaldir_test.py --kg 0.30 --nesne-cg 215 --kalk 20
# başka yere taşı (17:50'deki komut; 0.37 kg'lık şişe 600 g sınırını aştığı için artık izin gerekir).
# 17:50'de --yan-px-mm 2.33 verilmişti; o eski kamera içindi, yeni düzende ölçek kabın yerinden hesaplanır.
python robot/kaldir_test.py --kg 0.37 --nesne-cg 215 --hedef 0 -200 --tasima-z 185 --pay 3 \
    --yuk-asimi-izni "eski sise, tek kisa tasima"
```

### İşe yarayan kavrama tarifi (yaw 0, yan kamera ile)

1. RealSense ile kapağı bulun (`sise_tut.kapak_bul`). Yükseklik için **+15 mm**, uzak bölgede X için **+10 mm** düzeltme hesaba katın.
2. `adim.py git X Y z_üst --yaw 0` ile kapağın yaklaşık 12 mm yukarısına gidin. `yan_olc.py` ile kapak ile parmak merkezi farkını ölçün ve Y'yi düzeltin. Ölçek: mm başına px ≈ (iç aralık px) / 39.
3. Parmak uçları kapak üstünün 2–3 mm yukarısındayken yeniden ölçün. Bu adım dikey ölçeği ve kapak yüksekliğini de verir.
4. Kapak üstünün yaklaşık 9 mm altına 3–5 mm/s ile inin.
5. `kaldir_test.py` ile kavrayın; tutuş doğrulamasını açık tutun.

---

## 8. Deney günlüğü (kronolojik)

Satır satır ayrıntı ve her adımın fotoğrafı: `veri/deneyler.csv` ve `robot/adim_kayit/`. Ham robot günlüğü: `robot/beher_tasi.log`.

| Saat | Deney | Ne yapıldı | Sonuç |
|---|---|---|---|
| 16:15–16:36 | D0 Kalibrasyon | Referans noktası görüntüde bulundu. TCP robottan okundu. Masa düzlemi ve Y ekseni oturtuldu. | Ön kalibrasyon. Eksen yönleri robot verisiyle doğrulandı. |
| 16:51 | D1 Havada taşıma | `beher_tasi.py --hava`: alt "2" işaretinden (0, −265) alt "1" işaretine (148, −269); kavrama z = 50,7, taşıma z = 180 | Hatasız, yaklaşık 34 s. Son konum kamerada doğrulandı. |
| 17:04–17:05 | D2 İlk şişe denemesi | `sise_tut.py`: kapak RealSense'le (295,5, −233,4, 167,1) olarak ölçüldü. Ölçülen kapak üstünün 8 mm altında kavrama, 20 mm kaldırma, +70 mm Y. | **Kavrayamadı** (operatöre göre 2–5 mm farkla). Nedenleri: yükseklik hatası (≈ 16 mm) ve Y hatası. Şişe sonra (≈150, −300)'e kondu. |
| 17:11–17:24 | D3 Yan kamerayla kavrama | `adim.py` ile adım adım ilerlendi. Kapak + 25 mm'de parmak ucu kapağın yalnızca 6 mm üstündeydi; yükseklik hatası burada görüldü. yaw 0'a geçildi. Y iki adımda düzeltildi: −290,1 → −296,2. Dikey ölçek bulundu. 173,5'e inildi, kapatıldı. | **Kavradı**, kaldırılmadı (yük belirsizdi), açılıp çekildi. |
| 17:27–17:29 | D4 Kaldırma testi | Yeniden ortalandı (y = −294,7). `kaldir_test.py --kalk 20`, takım yükü 0,647 kg. | **Başarılı.** Kapak 72 px ≈ 21 mm kalktı, kayma yok. Yerine kondu. |
| 17:35–17:46 | D5 Uzak konum | Operatör şişeyi taşıdı. RealSense (391,1, −165,2) ölçtü; nokta erişim sınırında. Y, yan kamerayla −176,5'e düzeltildi (10,5 mm). X = 390'da iki kavrama yapıldı. | İkisinde de **tutmadı**: kapak 0 / −2 px kalktı. Güvenlik kontrolü tutucuyu yukarıda açtı, şişe dik kaldı. |
| 17:47–17:48 | Teşhis | Kol çekildi, RealSense yeniden ölçtü; şişe belirgin biçimde itilmemişti. Operatör: "şişe 10 mm daha uzakta, tutamadan kayıyor". IK taraması: X = 400'e erişim yok. | X hatası ≈ +10 mm, erişim sınırı ≈ 434 mm. |
| 17:49–17:51 | D6 Taşıma | X = 390'da 172,5'e inildi. Parmaklar açıkken X'te 396'ya kaydırıldı. `kaldir_test.py --hedef 0 -200 --tasima-z 185 --pay 3`. | **Başarılı.** Kapak 29 px kalktı (beklenen 29). Şişe (0, −200)'e dik bırakıldı. |

---

## 9. Sonraki adımlar

1. **Çok noktalı yeniden kalibrasyon, kendi kendine.** Al-taşı-bırak artık çalıştığına göre robot kalibrasyonu kendisi düzeltebilir:
   - şişeyi ya da plastik bir mankeni masada 6–9 bilinen noktaya koyar (r < 400),
   - her seferinde RealSense ile ölçer,
   - nokta çiftleriyle `refine.py --kaydet` çalıştırır.

   `sise_tut.py`, bu çiftleri `kalibrasyon/noktalar_otomatik.csv` dosyasına yazacak şekilde hazırlandı.
2. **Yan kamerayı sabitlemek.** Kamerayı sağlam bir tutucuya almak gerekiyor; mümkünse **Y yönünden bakan ikinci bir yan görüş** de eklenmeli. Şu an X yalnızca RealSense'e ve operatörün gözüne kalıyor.
3. **Kavrama sürtünmesi.** Parmak iç yüzlerine kauçuk ya da silikon ped yapıştırılabilir; ya da proses kapları hafif tutulabilir. Şu an 5 N ile 3,6 N taşınıyor, sürtünme sınırda.
4. **UFactory Studio'da takım modeli.** Kendine çarpma kontrolü açık ama takım modeli sıfır. Tutucunun gerçek boyutları girilmeli.
5. **Görsel geri beslemeli kavrama betiği.** Bu oturumda elle yürütülen "ölç → düzelt → in" döngüsü (`adim.py` + `yan_olc.py`) tek bir betikte otomatikleştirilebilir.
6. **Gece boyu kendi kendine öğrenme.** Dar hedefler için mümkün:
   - kalibrasyonun sürekli güncellenmesi,
   - kavrama parametrelerinin (Y/X ofseti, derinlik, hız) Bayes optimizasyonu,
   - otomatik etiketli algı verisi toplama.

   Gerekenler:
   - başarıyı algılama (yan kamera ya da geri bildirimli tutucu),
   - kırılmaz plastik mankenler,
   - kenarlı bir tepsi,
   - yazılımsal hız ve alan sınırları,
   - ilk gecelerde gözetim.
7. **Proses mimarisi** (MINERVA'dan esinle):
   - Isıtıcı ve tutucu geometrisi JSON'da tanımlanır; yuva koordinatları buradan otomatik çıkar.
   - Görevler bir zamanlayıcıyla sıraya konur.
   - Her taşıma `Tasiyici` durak şablonu + IK ön kontrolü + kuru çalıştırma ile yapılır.

---

## 10. Veri envanteri

| Yol | İçerik |
|---|---|
| `kalibrasyon/data/` | Kalibrasyon yakalaması: `color.png` (1920×1080), `depth_m.npy` (renge hizalı derinlik, metre, 20 kare medyanı), `intrinsics.json`, `overlay.png` (ızgara, eksen, işaretler) |
| `kalibrasyon/kalibrasyon.json` | Dönüşüm matrisi, masa düzlemi, referans, eksen çizgisi istatistikleri, taban vidası kontrolü, masadaki işaretlerin robot koordinatları, varsayımlar |
| `robot/beher_tasi.log` | 16:51–17:51 arasındaki bütün koşular: ön kontrol eklem açıları, kuru çalıştırma, komutlar, hatalar |
| `robot/adim_kayit/` | 41 adım, 72 PNG: 41 yan + 31 üst. `kaldir_test.py` yükteyken yalnızca yan kareyi çeker. Ad biçimi: `SSDDss_<etiket>_ust.png` (RealSense) ve `_yan.png` (A4tech). `kt_*` etiketleri `kaldir_test.py` koşularıdır: kapalı, kalktı, bıraktı, son. |
| `robot/sise_tut_sonuc.png` | D2 sonrası üst görüntü |
| `veri/deneyler.csv` | 32 satır: saat, deney, komut, x/y/z/yaw, ölçüm, sonuç, ilgili fotoğraflar |
| `veri/olcumler.json` | Donanım parametreleri, kalibrasyon istatistikleri, ölçülen hatalar, şişe ve tutucu ölçüleri, erişim sınırı |
| `veri/realsense_yakalamalari/1634_referans_canli_derinlik` | Robot referans noktasındayken yakalama |
| `veri/realsense_yakalamalari/1647_sahne_tasima_oncesi` | D1 öncesi sahne (işaretlerin konumu) |
| `veri/realsense_yakalamalari/1653_hava_kosusu_sonrasi` | D1 sonrası; `marked.png` beklenen TCP'yi gösterir |
| `veri/realsense_yakalamalari/1701_sise_ilk_olcum` | D2'deki şişe ölçümü; `crop.png` kapak yakın planı |
| `veri/realsense_yakalamalari/1706_ilk_deneme_sonrasi` | D2 sonrası (şişe görünmüyor) |
| `veri/analiz_goruntuleri/` | Kararlarda bakılan kesitler. `kt_karsilastir.png`: D4'te kapalı / kalktı / bıraktı. `tutmadi.png`: D5'teki kayma. `su_seviye.png`: iki konumdaki şişe. `kontakt.png`: yakalamaların özeti. `*_crop.png`: adım kesitleri. |
| `veri/kalibrasyon_ara/` | Kırmızı çizgi maskesi, ızgara ve etiket kesitleri, taban görüntüleri, `refine.py` sentetik test girdileri |
| `veri/yan_kamera_ilk/` | Yan kamera takıldığında DirectShow 0 ve 1 görüntüleri (`webcam_*`, `kam_*`) |

`depth_m.npy` okumak için: `np.load(...)`. Değerler metre cinsinden, 0 geçersiz demek.

Not: Oturumun ham sohbet kaydı depoya konmadı; ölçümler, kararlar ve operatör gözlemleri bu README'ye, `deneyler.csv`'ye ve `olcumler.json`'a aktarıldı. Bazı yan kamera fotoğraflarında (17:49 sonrası) laboratuvardaki bir kişi görünüyor. Depo bu yüzden **özel (private)** tutulmalı.

---

## 11. Güvenlik notları

- **İzinsiz hareket yok.** Robot yalnızca operatörün açık isteğiyle hareket ettirildi. Her harekette ön kontrol ve kuru çalıştırma yapıldı. Hızlar düşük tutuldu: iniş 3–5 mm/s, yaklaşma ≤ 20 mm/s, taşıma 30 mm/s.
- **Yük ayarı.** Kavranmış nesneyle hareket ederken takım yükü mutlaka güncellenmeli ve bırakınca geri alınmalı (`kaldir_test.py` bunu yapıyor).
- **Erişim sınırı.** Sınıra yakın çalışırken kuru çalıştırma atlanabilir (check = 24). Nesneleri r < 400 mm'de tutun.
- **Su ve elektronik.** Dolu kaplar düşük ivmeyle (≤ 100 mm/s²) ve alçaktan taşınmalı. Kapak kapalı olmalı.
- **Acil durdurma.** Her koşuda erişilebilir olmalı. `Tasiyici`, `state = 4`'ü yakalayıp durur.

---

## 12. Kaynaklar ve önceki çalışmalar

- M. Zaki, C. Prinz, B. Ruehle, *A Self-Driving Lab for Nano- and Advanced Materials Synthesis* (MINERVA), **ACS Nano** 2025, 19, 9029–9041. DOI: 10.1021/acsnano.4c17504. xArm6 tabanlı bir otonom laboratuvar:
  - tutucu ve ısıtıcı geometrisi JSON'da, yuva koordinatları otomatik,
  - görev zamanlayıcı,
  - ısıtma bloklu ısıtıcılar.
- M. Schilling, H. Bresch, B. Bayerlein, B. Ruehle, *WeChemSynOntology: semantic modeling of wet chemical syntheses in a self-driving lab for nano- and advanced materials*, **Digital Discovery**. DOI: 10.1039/D6DD00058D. Islak sentez adımlarının makinenin anlayacağı biçimde tanımlanması.
- Kullanıcının önceki SDK çalışması: `TITRABOT/000_FINAL_MODELBOT_APPS/POUR_GENERATOR_EXE/src/pour_generator_template.py`. Bu depoya dahil değil; güvenlik katmanı (IK ön kontrolü, check-only kuru çalıştırma, MIN_Z, bilek varyantları, hata kurtarma) buradan uyarlandı.
