# VERİ TEMİZLEME HATTI (PIPELINE)
# Veri seti: Titanic (OpenML, data_id=40945) - hesap gerektirmez
# Akış: yükle -> eksikleri doldur -> aykırıları kırp -> kodla/ölçekle -> raporla

import os                                    # klasör ve dosya işlemleri
import numpy as np                           # sayısal hesaplar (yüzdelik, kırpma)
import pandas as pd                          # tablo (satır/sütun) işlemleri
import matplotlib.pyplot as plt              # grafik çizimi
from sklearn.datasets import fetch_openml    # OpenML'den veri indirir
from sklearn.base import BaseEstimator, TransformerMixin   # kendi adımımızı yazmak için temel sınıflar
from sklearn.pipeline import Pipeline        # adımları sırayla birbirine bağlar
from sklearn.compose import ColumnTransformer    # farklı sütunlara farklı hat uygular
from sklearn.impute import SimpleImputer     # boş hücreleri doldurur
from sklearn.preprocessing import OneHotEncoder, StandardScaler   # kodlama ve ölçekleme

# ---------- AYARLAR ----------
SAYISAL = ["age", "fare"]                    # sayı olan sütunlar: yaş, bilet ücreti
KATEGORIK = ["sex", "embarked", "pclass"]    # grup bildiren sütunlar: cinsiyet, biniş limanı, bilet sınıfı
# pclass 1-2-3 diye yazılır ama miktar değil sınıf bildirir, o yüzden kategorik aldık
HEDEF = "survived"                           # hayatta kaldı mı (0/1), temizlenmez, aynen aktarılır
KATSAYI = 1.5                                # IQR katsayısı: büyürse daha AZ, küçülürse daha ÇOK değer kırpılır

os.makedirs("outputs", exist_ok=True)        # çıktı klasörünü oluştur, zaten varsa hata verme


# ---------- 1) VERİYİ YÜKLE ----------
if not os.path.exists("ham_veri.csv"):       # dosya klasörde yoksa OpenML'den indir
    titanic = fetch_openml(data_id=40945, as_frame=True).frame   # 40945: Titanic'in OpenML numarası
    titanic[SAYISAL + KATEGORIK + [HEDEF]].to_csv("ham_veri.csv", index=False)   # yalnızca gereken 6 sütunu kaydet

ham = pd.read_csv("ham_veri.csv")            # ham veriyi tabloya oku (1309 satır)
X = ham[SAYISAL + KATEGORIK]                 # temizlenecek 5 sütunu seç


# ---------- 2) AYKIRI DEĞER ADIMI ----------
# scikit-learn'de hazır IQR adımı olmadığı için küçük bir sınıf yazıyoruz.
# Pipeline'a girebilmesi için fit ve transform fonksiyonları olması gerekir.
class AykiriKirpici(BaseEstimator, TransformerMixin):
    def __init__(self, katsayi=1.5):         # sınıf oluşturulurken katsayıyı al
        self.katsayi = katsayi               # sonra kullanmak için sakla

    def fit(self, X, y=None):                # sınırları veriden ÖĞREN (veriyi değiştirmez)
        q1 = np.percentile(X, 25, axis=0)    # Q1: verinin %25'i bu değerin altında (yaşta 22)
        q3 = np.percentile(X, 75, axis=0)    # Q3: verinin %75'i bu değerin altında (yaşta 35)
        iqr = q3 - q1                        # ortadaki %50'nin genişliği (yaşta 35 - 22 = 13)
        self.alt_ = q1 - self.katsayi * iqr  # alt sınır (yaşta 22 - 1.5*13 = 2.5)
        self.ust_ = q3 + self.katsayi * iqr  # üst sınır (yaşta 35 + 1.5*13 = 54.5)
        return self                          # scikit-learn kuralı: fit kendini döndürür

    def transform(self, X):                  # öğrenilen sınırları UYGULA
        self.aykiri_sayisi_ = ((X < self.alt_) | (X > self.ust_)).sum(axis=0)   # sınır dışı kaç değer var, say
        return np.clip(X, self.alt_, self.ust_)   # taşan değeri sınıra çek (80 yaş -> 54.5), satır silinmez


# ---------- 3) HATTI KUR ----------
# Burada yalnızca adımlar tanımlanır, henüz hiçbir şey çalışmaz.
sayisal_hat = Pipeline([                                # sayısal sütunların adımları, yukarıdan aşağı çalışır
    ("doldur", SimpleImputer(strategy="median")),       # boşa ortancayı yaz; ortanca uç değerlerden az etkilenir
    ("aykiri", AykiriKirpici(katsayi=KATSAYI)),         # uç değeri sınıra çek (yukarıda yazdığımız sınıf)
    ("olcekle", StandardScaler()),                      # ortalama 0, standart sapma 1 yap; yaş ve ücret aynı ölçeğe gelir
])

kategorik_hat = Pipeline([                              # kategorik sütunların adımları
    ("doldur", SimpleImputer(strategy="most_frequent")),            # boşa en sık görülen değeri yaz (limanda S)
    ("kodla", OneHotEncoder(handle_unknown="ignore",                # her kategoriyi 0/1 sütununa çevir; tanımadığı gelirse hata verme, 0 yaz
                            sparse_output=False)),                  # sonucu normal tablo olarak ver (sıkıştırılmış değil)
])

hat = ColumnTransformer([                               # iki hattı tek akışta birleştir
    ("sayisal", sayisal_hat, SAYISAL),                  # age ve fare -> sayısal hat
    ("kategorik", kategorik_hat, KATEGORIK),            # sex, embarked, pclass -> kategorik hat
])


# ---------- 4) HATTI ÇALIŞTIR ----------
sonuc = hat.fit_transform(X)                 # fit: ortanca ve sınırları öğren, transform: veriye uygula

# Sonuç sütun adı olmadan gelir. Kodlamadan doğan adları alıyoruz (sex_female, sex_male gibi).
kod_adlari = hat.named_transformers_["kategorik"]["kodla"].get_feature_names_out(KATEGORIK)
sutunlar = SAYISAL + list(kod_adlari)        # 2 sayısal + 8 kod sütunu = 10 sütun
temiz = pd.DataFrame(sonuc, columns=sutunlar)    # sonucu sütun adlarıyla tabloya çevir
temiz[HEDEF] = ham[HEDEF]                    # survived sütununu değiştirmeden ekle
temiz.round(4).to_csv("outputs/temiz_veri.csv", index=False)   # 4 basamağa yuvarla ve kaydet


# ---------- 5) ÖNCE / SONRA RAPORU ----------
kirpici = hat.named_transformers_["sayisal"]["aykiri"]   # sınırları okumak için çalışmış kırpıcıya eriş
once_oran = X.isna().mean().mean() * 100     # isna: boş mu? 1. mean: sütun oranı, 2. mean: genel oran, *100: yüzde
sonra_oran = temiz.isna().mean().mean() * 100    # aynı hesap temiz veri için (0 çıkmalı)

# f""" """ : çok satırlı metin, {} içine değişkenin değeri yazılır. | işaretleri tablo çizer.
rapor = f"""# Önce / Sonra Raporu

| Ölçüt | Önce | Sonra |
|---|---|---|
| Satır sayısı | {len(X)} | {len(temiz)} |
| Girdi sütunu sayısı | {X.shape[1]} | {len(sutunlar)} |
| Eksik değer oranı (genel) | %{once_oran:.2f} | %{sonra_oran:.2f} |

## Sütun bazında eksik değer (önce)

| Sütun | Eksik sayı | Eksik oran |
|---|---|---|
"""
for s in X.columns:                          # her sütun için bir tablo satırı ekle
    rapor += f"| {s} | {X[s].isna().sum()} | %{X[s].isna().mean() * 100:.2f} |\n"   # boş sayısı ve yüzdesi

# aykırı değer tablosunun başlığını rapora ekle
rapor += "\n## Aykırı değerler (IQR kuralı)\n\n| Sütun | Alt sınır | Üst sınır | Kırpılan değer |\n|---|---|---|---|\n"
for i, s in enumerate(SAYISAL):              # i: sıra numarası (0, 1), s: sütun adı (age, fare)
    rapor += f"| {s} | {kirpici.alt_[i]:.2f} | {kirpici.ust_[i]:.2f} | {kirpici.aykiri_sayisi_[i]} |\n"   # sınırlar ve kırpılan sayısı

with open("outputs/once_sonra_raporu.md", "w", encoding="utf-8") as dosya:   # w: yazma, utf-8: Türkçe karakterler bozulmasın
    dosya.write(rapor)                       # raporu dosyaya yaz
print(rapor)                                 # raporu ekranda da göster


# ---------- 6) DAĞILIM GRAFİKLERİ ----------
basliklar = {"age": "Yaş (age)", "fare": "Bilet ücreti (fare)"}   # grafikte görünecek Türkçe adlar
for s in SAYISAL:                            # age ve fare için birer grafik dosyası üret
    sekil, (sol, sag) = plt.subplots(1, 2, figsize=(10, 4))   # yan yana 2 grafik: sol önce, sağ sonra
    sol.hist(X[s].dropna(), bins=30, color="#8a8f98")   # ham verinin histogramı; boşlar atılır, 30 çubuk
    sol.set_title("Önce")                    # sol grafiğin başlığı
    sol.set_xlabel(basliklar[s])             # yatay eksen adı
    sol.set_ylabel("Yolcu sayısı")           # dikey eksen adı
    sag.hist(temiz[s], bins=30, color="#1f6fb2")   # temiz verinin histogramı
    sag.set_title("Sonra")                   # sağ grafiğin başlığı
    sag.set_xlabel(basliklar[s] + " - ölçeklenmiş değer")   # değerler artık yaş/ücret birimi değil, ölçeklenmiş
    sekil.tight_layout()                     # yazılar üst üste binmesin
    sekil.savefig(f"outputs/dagilim_{s}.png", dpi=150)   # resmi kaydet
    plt.close(sekil)                         # grafiği kapat, bellek boşalsın


# ---------- 7) BONUS: YENİ GELEN VERİ ----------
yeni = pd.DataFrame({                        # elle yazılmış 3 örnek yolcu; np.nan boş hücre demek
    "age": [30, np.nan, 95],                 # 2. yolcunun yaşı boş, 3. yolcunun yaşı aykırı
    "fare": [15, 900, 8],                    # 2. yolcunun ücreti aykırı
    "sex": ["male", "female", "female"],     # cinsiyetler
    "embarked": ["S", np.nan, "X"],          # 2. yolcunun limanı boş, X limanı eğitim verisinde hiç yok
    "pclass": [3, 1, 2],                     # bilet sınıfları
})
yeni_temiz = pd.DataFrame(hat.transform(yeni), columns=sutunlar)   # fit YOK: Titanic'ten öğrenilen kuralları uygula
yeni.to_csv("outputs/yeni_veri_ham.csv", index=False)              # yeni verinin ham halini kaydet
yeni_temiz.round(4).to_csv("outputs/yeni_veri_temiz.csv", index=False)   # temiz halini kaydet
print("Yeni veri (temizlenmiş):")            # başlık yaz
print(yeni_temiz.round(2).to_string())       # temiz tabloyu ekrana tam olarak bas
