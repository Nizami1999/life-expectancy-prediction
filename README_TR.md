# 🌍 Yaşam Beklentisi Projesi

🇬🇧 [English](README.md) | 🇹🇷 **Türkçe**

[![Canlı uygulama](https://img.shields.io/badge/Canlı_uygulama-Aç-FF4B4B?logo=streamlit&logoColor=white)](https://life-expectancy-team.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.9-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-F7931E?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)

Bu proje, 193 ülkenin 2000-2015 yılları arasındaki yaşam beklentisini inceler. Üç bölümden oluşur: özgün analizi içeren bir not defteri, modelin daha adil bir testi ve etkileşimli bir uygulama.

> 🏆 **Ana sonuç:** Model, daha önce hiç görmediği ülkelerin yaşam beklentisini ortalama **1,89 yıl** hatayla tahmin eder (R² = 0,925).

👉 **Canlı uygulamayı deneyin:** https://life-expectancy-team.streamlit.app/

![Canlı uygulamadaki dünya haritası](docs/images/overview.png)

## 📑 İçindekiler

1. 🎯 [Proje](#-bölüm-1-proje)
2. 📊 [Veri](#-bölüm-2-veri)
3. 📓 [Not defteri](#-bölüm-3-not-defteri)
4. 🧪 [Yeni model testi](#-bölüm-4-yeni-model-testi)
5. 💻 [Uygulama](#-bölüm-5-uygulama)
6. 🚀 [Projeyi çalıştırma](#-bölüm-6-projeyi-çalıştırma)
7. 🔭 [Sınırlamalar ve sonraki adımlar](#-bölüm-7-sınırlamalar-ve-sonraki-adımlar)

---

## 🎯 Bölüm 1: Proje

Proje üç soruya yanıt arar:

1. Yaşam beklentisi sağlık, eğitim ve ekonomi verilerinden tahmin edilebilir mi?
2. Model için en önemli etkenler hangileridir?
3. Model, daha önce görmediği bir ülkede ne kadar iyi çalışır?

| Bölüm | Ne yapar? | Nerede? |
| --- | --- | --- |
| 📓 Not defteri | Veriyi inceler ve ilk modelleri eğitir | `Regression Random Forest Tree Algorithm project.ipynb` |
| 🧪 Model testi | Dört modeli görülmemiş ülkelerde karşılaştırır | `src/model.py` |
| 💻 Uygulama | Veriyi ve modeli tarayıcıda gösterir | `app.py`, `views/` |
| ✅ Otomatik kontroller | Veriyi, modeli ve uygulamayı sınar | `tests/` |

Özgün not defteri [Machine-Learning-Data-Science-Projects](https://github.com/Ahmadova11/Machine-Learning-Data-Science-Projects) deposundan alınmıştır. Not defterinde yapılan değişiklikler [Bölüm 3](#-bölüm-3-not-defteri) içinde listelenmiştir.

---

## 📊 Bölüm 2: Veri

`Life Expectancy Data.csv` dosyasında 2.938 satır ve 22 sütun vardır. Her satır, bir ülkenin bir yılını gösterir. Tahmin edilen değer, yıl cinsinden yaşam beklentisidir.

Diğer sütunlar şu konuları kapsar:

- 🏥 **Sağlık:** yetişkin ölümleri, bebek ve beş yaş altı ölümleri, HIV/AIDS, kızamık, aşılama oranları, beden kitle indeksi (BMI) ve zayıflık
- 💰 **Ekonomi:** kişi başına GSYH, sağlık harcamaları ve kaynakların gelir bileşimi
- 🎓 **Toplum:** eğitim süresi, alkol tüketimi ve nüfus

❗ **Verideki bilinen sorunlar:**

- Bazı değerler eksiktir. En çok eksik değer nüfus, hepatit B aşısı ve GSYH sütunlarındadır.
- On ülkenin yaşam beklentisi kayıtlı değildir. Bu nedenle model testinde kalan 183 ülke kullanılır.
- Bazı değerler hatalı görünmektedir. Örneğin İtalya'nın 2004 değeri 89 yıldır; Fransa ve Kanada ise gelişmekte olan ülke olarak etiketlenmiştir.

---

## 📓 Bölüm 3: Not defteri

Not defteri şu adımları izler:

1. Veriyi yükler ve istatistiklerini inceler.
2. Eksik değerleri sütun ortalamasıyla doldurur.
3. Sekiz etken seçer ve bunların birbiriyle ne kadar örtüştüğünü kontrol eder.
4. Uç değerleri sınırlar.
5. Satırları rastgele böler: %75 eğitim, %25 test.
6. Bir rastgele orman modeli, bunun ayarlanmış bir sürümünü ve yalnızca iki etken kullanan bir sürümünü eğitir.

| Model | Test R² | Ortalama hata |
| --- | ---: | ---: |
| **Rastgele orman, 8 etken** | **0,959** | **1,27 yıl** |
| Ayarlanmış rastgele orman, 8 etken | 0,958 | 1,28 yıl |
| Rastgele orman, 2 etken | 0,892 | 2,28 yıl |

### 🔧 Neler düzeltildi?

| Sorun | Çözüm |
| --- | --- |
| Veri, tek bir bilgisayardaki klasörden yükleniyordu | Veri dosyası depoya eklendi ve her bilgisayarda yükleniyor |
| `evaluate()`, ayarlanmış model için ilk modelin eğitim puanlarını kullanıyordu | Artık kendisine verilen modeli kullanıyor. Ayarlanmış modelin eğitim R² değeri 0,993 değil, 0,987 |
| `corr()`, pandas 2 sürümünde metin sütunlarında hata veriyor | `numeric_only=True` eklendi |
| `max_features='auto'` scikit-learn kütüphanesinden kaldırıldı | Aynı anlama gelen `1.0` kullanıldı |
| 14 hücre pandas uyarısı veriyordu | Sütun seçilirken `.copy()` eklendi |
| Son rapordaki puanlar eskiydi | Yeni sonuçlara göre güncellendi |

Test puanları öncekiyle neredeyse aynıdır (ilk modelin R² değeri önce 0,958, sonra 0,959). Küçük farkın nedeni büyük olasılıkla daha yeni kütüphane sürümleridir.

---

## 🧪 Bölüm 4: Yeni model testi

### 🤔 Neden gerekliydi?

Not defteri satırları rastgele böler. Model, Japonya'nın 2010 verisinden öğrenip Japonya'nın 2011 verisiyle test edilebilir. Bu satırlar birbirine çok benzediği için test fazla kolaydır.

Yeni testte ülkeler bütün olarak ayrılır. Bir ülke test için kullanılıyorsa model o ülkenin hiçbir yılını görmemiştir.

### 🧩 Nasıl çalışır?

1. 37 ülke son test için ayrılır.
2. Kalan 146 ülkede dört model karşılaştırılır.
3. Ortalama hatası en düşük olan model seçilir.
4. Seçilen model, ayrılan 37 ülkede bir kez test edilir.

### 🏁 Sonuçlar

146 ülkedeki ortalama hata (yıl):

| Model | Yeni ülkeler | Rastgele satırlar |
| --- | ---: | ---: |
| Her zaman ortalamayı tahmin etme | 7,75 | 7,66 |
| Doğrusal regresyon | 3,24 | 3,02 |
| **Rastgele orman (seçilen)** | **2,06** | 1,26 |
| Gradyan artırma | 2,09 | 1,24 |

🏆 **37 yeni ülkedeki son test: R² = 0,925, ortalama hata 1,89 yıl.**

### 💡 Bu ne anlama geliyor?

- Hata, not defterindeki 1,27 yıldan büyüktür. Bunun nedeni modelin daha kötü olması değil, testin daha zor olmasıdır.
- Rastgele orman ile gradyan artırmanın sonuçları neredeyse aynıdır.
- En önemli etkenler yetişkin ölümleri, kaynakların gelir bileşimi ve HIV/AIDS'tir.
- Yetişkin ölümleri, yaşam beklentisinin hesaplanma biçimiyle yakından ilişkilidir. Bu nedenle güçlü etkisi beklenen bir durumdur.

---

## 💻 Bölüm 5: Uygulama

Uygulama, veriyi ve modeli kod yazmaya gerek kalmadan tarayıcıda gösterir. Streamlit ile hazırlanmıştır. Soldaki menüden beş sayfaya ulaşılır. Uygulamanın dili İngilizcedir; bu nedenle sayfa adları aşağıda İngilizce olarak da verilmiştir.

👉 **Uygulamayı açın:** https://life-expectancy-team.streamlit.app/

Ücretsiz barındırma hizmeti, uygulamayı bir süre kullanılmadığında uyku moduna alır. Bu durumda sayfadaki düğmeye tıklayıp uygulamanın açılmasını bekleyin.

### 🌍 Sayfa 1: Genel bakış (Overview)

![Dünya haritasını gösteren genel bakış sayfası](docs/images/overview.png)

**Amaç:** dünyadaki yaşam beklentisine hızlı bir bakış sunmak.

- **Yıl kaydırıcısı:** temel sayıların, haritanın ve iki ülke listesinin yılını değiştirir.
- **Temel sayılar:** ülkelerin ortalaması, en yüksek ve en düşük ülke arasındaki fark, verisi olan ülke sayısı ve modelin ortalama hatası.
- **Dünya haritası:** koyu mavi, daha uzun yaşam beklentisi demektir. Bir ülkenin üzerine gelince değeri görünür.
- **En yüksek ve en düşük (Highest, Lowest):** seçilen yılda ilk on ve son on ülke.
- **Ülke grupları arasındaki fark:** gelişmiş ve gelişmekte olan ülkelerin 2000-2015 arasındaki değişimi. Fark 12,2 yıldan 11,0 yıla inmiştir.
- **Ana bulgular (Main findings):** en önemli sonuçların üç cümlelik özeti.

### 🔍 Sayfa 2: Keşfet (Explore)

![Eğitim süresi ile yaşam beklentisini karşılaştıran sayfa](docs/images/explore.png)

**Amaç:** verideki örüntüleri incelemek. Sayfada iki sekme vardır.

- **Ülkeleri karşılaştır (Compare countries):** en fazla beş ülke ve bir ölçüt seçilir. Grafik, ölçütün yıllar içindeki değişimini gösterir.
- **Etkenleri karşılaştır (Compare factors):** bir etken ve bir yıl seçilir. Her nokta bir ülkedir. Sayfa ayrıca sıra korelasyonunu gösterir. Bu sayı -1 ile +1 arasındadır ve iki ölçütün birlikte ne kadar güçlü değiştiğini anlatır.

İki sekmede de sayılar tablo olarak görülebilir.

### 🔮 Sayfa 3: Tahmin (Predict)

![Kaydırıcıları ve tahmini gösteren sayfa](docs/images/predict.png)

**Amaç:** modeli denemek.

1. Bir ülke ve başlangıç yılı seçilir. Kaydırıcılar o ülkenin gerçek değerlerine gelir.
2. Altı ana etkenden istenen değiştirilir: yetişkin ölümleri, kaynakların gelir bileşimi, HIV/AIDS, eğitim süresi, 5-9 yaş zayıflık oranı ve beş yaş altı ölümleri.
3. Tahmin hemen güncellenir.

Sayfada ayrıca şunlar yer alır:

- **Olası aralık (Likely range):** tahminin 3,1 yıl altı ve üstü. Yeni ülkelerde her 10 tahminden 8'i gerçek değere bu kadar yakındı.
- **Kayıtlı değer (Recorded value):** karşılaştırma için gerçek değer.
- **Etki grafiği:** yalnızca bir etken değiştiğinde tahminin nasıl değiştiği.
- **Sıfırla düğmesi (Reset):** ülkenin gerçek değerlerine döner.

Son model, yaşam beklentisi kayıtlı olan tüm ülkelerle eğitilmiştir. Bu nedenle buradaki tahminler çoğu zaman kayıtlı değerlere çok yakındır. Modelin kalitesini adil biçimde gösteren ölçü, Bölüm 4'teki 1,89 yıllık hatadır.

### 📈 Sayfa 4: Model (Model)

![Dört modeli karşılaştıran sayfa](docs/images/model.png)

**Amaç:** modelin ne kadar iyi olduğunu ve nerede yanıldığını göstermek.

- **Son test:** ortalama hata, R² ve test verisinin büyüklüğü.
- **Model karşılaştırması:** dört modelin yeni ülkelerdeki ve rastgele satırlardaki hatası.
- **Etkenlerin önemi:** bir etkenin değerleri karıştırıldığında hatanın ne kadar arttığı.
- **Tahmin edilen ve kayıtlı değerler:** kesikli çizgiye yakın noktalar iyi tahminlerdir.
- **En büyük hatalar (Largest errors):** en zayıf on tahmin. Bazıları, 2010 Haiti depremi gibi gerçek olayları yansıtır.

### 📖 Sayfa 5: Hakkında (About)

**Amaç:** projeyi uygulamanın içinde açıklamak. Veriyi, yöntemi, model ayarlarını, sınırlamaları ve kaynakları içerir.

---

## 🚀 Bölüm 6: Projeyi çalıştırma

Python 3.9 gerekir. Kurulum ve harita için internet bağlantısı da gereklidir.

**1. İndirme ve kurulum**

```bash
git clone https://github.com/Nizami1999/life-expectancy-prediction.git
cd life-expectancy-prediction
python3.9 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows'ta `source` satırı yerine `.venv\Scripts\activate` kullanın.

**2. Çalıştırılacak bölümü seçme**

| Amaç | Komut |
| --- | --- |
| 💻 Uygulamayı açmak | `streamlit run app.py` |
| 📓 Not defterini açmak | `jupyter notebook "Regression Random Forest Tree Algorithm project.ipynb"` |
| 🧪 Modelleri yeniden eğitmek (yaklaşık bir dakika) | `python -m src.model` |
| ✅ 16 otomatik kontrolü çalıştırmak | `python -m pytest` |

Uygulama http://localhost:8501 adresinde açılır. Durdurmak için terminalde `Ctrl+C` tuşlarına basın.

---

## 🔭 Bölüm 7: Sınırlamalar ve sonraki adımlar

### 🚧 Sınırlamalar

- Sonuçlar ölçütler arasındaki ilişkileri gösterir, nedenleri göstermez. Gerçek hayatta bir etkeni değiştirmek yaşam beklentisini aynı biçimde değiştirmeyebilir.
- Model gelecek yıllar için test edilmemiştir.
- Verideki şüpheli değerler düzeltilmemiştir.
- Ortalamalarda nüfusu ne olursa olsun her ülke eşit sayılır.

### 🌱 Olası sonraki adımlar

- Modeli gelecek yıllar için test etmek.
- Şüpheli değerleri özgün WHO (Dünya Sağlık Örgütü) verileriyle karşılaştırıp düzeltmek.
