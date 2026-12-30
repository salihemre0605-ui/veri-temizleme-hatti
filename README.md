# Veri Temizleme Hattı (Pipeline)

BGP 215 Bulut Bilişim ve Yapay Zeka dersi, dönem sonu bireysel projesi.

## Problem

Ham veride boş hücreler, uç değerler ve yazı türünde sütunlar bulunur. Makine öğrenmesi modellerinin çoğu bu haliyle çalışmaz ya da yanlış öğrenir. Bu projede dört temizlik adımı (eksik değer doldurma, aykırı değer tespiti, kategorik kodlama, ölçekleme) scikit-learn Pipeline ile tek akışta yapılır.

## Veri kaynağı

Titanic yolcu verisi, OpenML (hesap gerektirmez): https://www.openml.org/d/40945

1309 satır. Kullanılan sütunlar: `age`, `fare`, `sex`, `embarked`, `pclass`. Hedef sütun `survived` temizlenmeden aktarılır. Yolcu adları kullanılmaz.

## Çalıştırma

```
pip install -r requirements.txt
python veri_temizleme.py
```

`ham_veri.csv` klasörde yoksa kod veriyi OpenML'den indirir. Çıktılar `outputs/` klasörüne yazılır.

## Akış şeması

![Akış şeması](akis_semasi.png)

## Sonuçlar

| Ölçüt | Önce | Sonra |
|---|---|---|
| Satır sayısı | 1309 | 1309 |
| Girdi sütunu sayısı | 5 | 10 |
| Eksik değer oranı | %4,06 | %0,00 |
| Kırpılan aykırı değer (age) | - | 101 |
| Kırpılan aykırı değer (fare) | - | 171 |

![Yaş dağılımı](outputs/dagilim_age.png)
![Ücret dağılımı](outputs/dagilim_fare.png)

## Sınırlılıklar

1. Yaşların %20'si boştu ve hepsi aynı değerle (ortanca, 28) dolduruldu. Bu yüzden "sonra" grafiğinde yapay bir tepe oluştu.
2. IQR kuralı hatalı değer ile gerçek ama nadir değeri ayıramaz. 54,5 yaşın üstündeki yolcular gerçek kişilerdir, yine de sınıra çekildi.
3. Hat tüm veriyle eğitildi. Bir model kurulacaksa veri önce eğitim/test olarak ayrılmalı, `fit` yalnızca eğitim verisinde yapılmalıdır.
4. Eğitim verisinde olmayan bir kategori gelirse (örneğin X limanı) tüm kod sütunları 0 olur, yani o bilgi kaybolur.

## Dosyalar

| Dosya | İçerik |
|---|---|
| `veri_temizleme.py` | Çalışan kod |
| `ham_veri.csv` | OpenML'den alınan ham veri |
| `outputs/temiz_veri.csv` | Temizlenmiş veri |
| `outputs/once_sonra_raporu.md` | Önce/sonra raporu |
| `outputs/dagilim_*.png` | Dağılım grafikleri |
| `outputs/yeni_veri_*.csv` | Bonus: aynı hattın yeni veriye uygulanması |
| `NOTLAR.md` | Denemeler, hatalar ve çözümler |
