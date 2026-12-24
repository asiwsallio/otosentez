**Önce:** Erişim sınırları betikten betiğe farklıydı (420 ve 435 mm), kuru çalıştırma yapılamazsa koşu sessizce devam ediyordu ve 0,6 kg yük sınırı denetlenmiyordu. Konum, tek noktalı kalibrasyona dayanıyordu.

**Sonra:** Güvenlik kuralları tek dosyada (robot/guvenlik.py), bütün betikler bunu kullanıyor. Her koşu ve her kavrama denemesi kayda geçiyor. İki kamera (üstte RealSense, açılı yan kamera) için çok pozlu kalibrasyon kodu eklendi. Kapaktaki etiketten kap bulma, kavrama yönü ve yan kamerayla kapalı döngü düzeltme için hesap kodu da eklendi.

**Davranış değişiklikleri:**
- Erişim sınırı 400 mm, `--max-r` ile en fazla 420. 15 Aralık verisinde ters kinematik 400 mm'nin ötesinde başarısız oluyordu.
- Kuru çalıştırma yapılamazsa koşu durur. Bilerek geçmek için `--kuru-atla "SEBEP"` gerekir.
- Tutucu ve nesne birlikte 600 g'ı aşarsa koşu başlamaz. 0,37 kg'lık şişe için `--yuk-asimi-izni "SEBEP"` gerekir.

**Testler:** `python -m unittest discover -s tests` komutuyla 46 test geçti (22 tanesi Aşama 0, 24 tanesi Aşama 1–2). Sahte kol, sentetik veri ve 15 Aralık kayıtlarıyla çalışıyor.

**Denenmeyenler:** Robotta ve kameralarda hiçbir şey çalıştırılmadı. `adim.py`, `kaldir_test.py` ve `sise_tut.py` yalnızca sözdizimi kontrolünden geçti. Etiket ve ChArUco algılama gerçek görüntüde denenmedi. Yaw işareti ve yan kameranın iç parametreleri varsayım. İlk `cek --calistir` düşük hızda (`--hiz 15`) ve acil durdurma eldeyken yapılmalı. Ayrıntılar README'nin 6. ve 6.1. bölümlerinde.

Yeni bağımlılık yok, görüntü dosyası eklenmedi.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
