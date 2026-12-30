# Notlarım

Kod çalıştıktan sonra bazı ayarları değiştirip ne oluyor diye baktım. Üç şey denedim.

**1) KATSAYI'yı 3 yaptım**

1.5 yerine 3 yazınca aykırı değerleri neredeyse hiç yakalamadı. Yaşta 101 kişi sınıra çekiliyordu, 2 kişiye düştü. Ücrette de 171'den 84'e indi. Üst yaş sınırı 74 olmuş, zaten o yaşta pek yolcu yok. Bu işe yaramadı, tekrar 1.5 yaptım.

**2) Boş yaşlara ortalama yazdım**

median yerine mean yazdım. Hata falan vermedi. Yeni yolcu tablosuna bakınca yaşı boş olan kişinin -0.10 yerine 0.03 çıktığını gördüm. Ortalama yaş 29.9, ortanca 28. Yaşlı yolcular ortalamayı biraz yukarı çekiyor. Ortancada kalmaya karar verdim.

**3) handle_unknown'ı error yaptım**

Bunda kod direkt patladı: `Found unknown categories ['X']`. Yeni yolculardan birine X diye bir liman yazmıştım, Titanic verisinde öyle bir liman yok, tanımadı. ignore'a geri alınca düzeldi. Ama şöyle bir durum var, hata vermiyor da o yolcunun limanı boşa gidiyor, hepsine 0 yazıyor.
