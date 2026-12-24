Başlık: Yan kameranın 23 Aralık konumuna göre güncelleme (robotta denenmedi)

**Önce:** Kod yan kameranın raporda önerilen yerde, robotun karşısında (0, −900) mm'de, 12° aşağı bakan ve 1730 px odaklı bir kamera olduğunu varsayıyordu. kaldir_test.py kalkışı sabit 3,4 px/mm ile, kapak bulma ise yatay bakan eski kameraya göre (boy < 0,7 × en, satır < 700, sütun 500–1500) yapıyordu. Kalibrasyon pozları tahtayı yan kameradan uzağa çeviriyordu.

**Sonra:** Yan kameranın konumu tek yerde: `kalibrasyon/yan_kamera_tahmini.json` ve `robot/yan_kamera.py`. 23 Aralık'ta iki kameranın da gördüğü 9 masa noktasından çözülen değerler: robota göre ≈ (−436, −439) mm, masadan 347 mm yukarıda, 26,5° aşağı, f ≈ 1450 px (9 noktada rms 2,2 px). ChArUco kalibrasyonu yapılıp `kalibrasyon/iki_kamera.json` oluşunca kod onu kullanır.
- `kaldir_test.py`: kalkış ölçeği kabın yerinden hesaplanıyor (iş alanında 1,8–5,2 px/mm); kapak, beklenen yerine, genişliğine ve boy/en oranına göre seçiliyor.
- `yan_olc.py`: arama bölgesi kamera konumundan hesaplanıyor.
- `otonom_plan.py`: eski varsayımlar kaldırıldı; odak `--yan-f` ile değiştirilebilir.
- `geometri.Kamera.bakan`: yuvarlanma açısı eklendi, f varsayılanı 1450.
- Kalibrasyon pozları: tahtanın yüzü yan kameraya dönük; yalnızca tahtanın iki kamerada da tam göründüğü 25 poz alınıyor. Tahta bağlantı parçası 35° olmalı (tanım `el_goz.py` ve README 6.2'de).

**Hesaplananlar (tahmin konumla):** 0,5 L şişe kapağı iş alanının ≈ %95'inde, 5 cm şişe kapağı ≈ %87'sinde karede; yaklaşma durağında kol kapağı hiçbir noktada örtmüyor; kavrama yaw'ı iş alanında ≈ −172° ile −104° arası.

**Testler:** `python -m unittest discover -s tests` → 51 test geçti.

**Denenmeyenler:** Robotta ve kameralarda hiçbir şey çalıştırılmadı. Kapak bulma süzgeçleri gerçek görüntüde denenmedi. Konum ve odak kalibrasyona kadar tahmin. Yaw işareti hâlâ doğrulanmadı ve kalibrasyon çekiminden önce denetlenmeli. 23 Aralık karelerinde tutucunun parmakları görünmedi.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
