# 🌍 Yaşam Beklentisi Projesi

🇬🇧 [English](README.md) | 🇹🇷 **Türkçe**

[![Canlı uygulama](https://img.shields.io/badge/Canlı_uygulama-Aç-FF4B4B?logo=streamlit&logoColor=white)](https://life-expectancy-team.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.9-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-F7931E?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)

Bu proje, 183 ülkenin 2000-2023 yılları arasındaki yaşam beklentisini resmî verilerle inceler. Üç bölümden oluşur: özgün analizi içeren bir not defteri, modelin daha adil bir testi ve etkileşimli bir uygulama.

> 🏆 **Ana sonuç:** Model, daha önce hiç görmediği ülkelerin yaşam beklentisini yalnızca yaşam koşullarına bakarak ortalama **2,53 yıl** hatayla tahmin eder (R² = 0,837).

👉 **Canlı uygulamayı deneyin:** https://life-expectancy-team.streamlit.app/

![Canlı uygulamadaki dünya haritası](docs/images/tr/overview.png)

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

1. Yaşam beklentisi sağlık, eğitim ve gelir gibi yaşam koşullarından tahmin edilebilir mi?
2. Model için en önemli etkenler hangileridir?
3. Model, daha önce görmediği bir ülkede ne kadar iyi çalışır?

| Bölüm | Ne yapar? | Nerede? |
| --- | --- | --- |
| 📓 Not defteri | Veriyi inceler ve ilk modelleri eğitir | `Regression Random Forest Tree Algorithm project.ipynb` |
| 🧪 Model testi | Dört modeli görülmemiş ülkelerde karşılaştırır | `src/model.py` |
| 💻 Uygulama | Veriyi ve modeli tarayıcıda gösterir | `app.py`, `views/`, `src/ui.py`, `src/i18n.py` |
| 📥 Veri betiği | Resmî verileri indirir | `src/data.py` |
| ✅ Otomatik kontroller | Veriyi, modeli ve uygulamayı sınar | `tests/` |

Özgün not defteri [Machine-Learning-Data-Science-Projects](https://github.com/Ahmadova11/Machine-Learning-Data-Science-Projects) deposundan alınmıştır. Not defterinde yapılan değişiklikler [Bölüm 3](#-bölüm-3-not-defteri) içinde listelenmiştir.

---

## 📊 Bölüm 2: Veri

Uygulama ve model testi, **183 ülkenin 2000-2023 yıllarına** ait resmî verilerini kullanır. `data/official_data.csv` dosyasında 4.392 satır vardır. Her satır, bir ülkenin bir yılını gösterir. Tahmin edilen değer, yıl cinsinden yaşam beklentisidir.

| Kaynak | Sağladığı veriler |
| --- | --- |
| 🏥 [Dünya Sağlık Örgütü](https://www.who.int/data/gho) | Yaşam beklentisi, yetişkin ölümleri, alkol, obezite ve zayıflık |
| 💰 [Dünya Bankası](https://data.worldbank.org) | GSYH, nüfus, sağlık harcamaları, aşılama, HIV, tüberküloz, kansızlık, içme suyu, sanitasyon, doğumlar, internet kullanımı, beş yaş altı ölümleri ve gelir grupları |
| 🎓 [BM Kalkınma Programı](https://hdr.undp.org/data-center) | Eğitim süresi |

`src/data.py` betiği bu verileri indirir ve dosyayı oluşturur.

🔄 **Veri neden değiştirildi?** İlk veri kümesi olan `Life Expectancy Data.csv` 2015'te bitiyor ve açık hatalar içeriyor. Örneğin İtalya'nın 2004 değeri bu dosyada 89 yıl, Dünya Bankası verisinde ise 80,8 yıldır. Bu dosyayı artık yalnızca not defteri kullanır.

❗ **Bilinmesi gerekenler:**

- Bazı değerler eksiktir. En çok eksik değer HIV (%22,5) ve hepatit B aşısı (%13,8) sütunlarındadır. Boşluklar aynı ülkenin diğer yıllarından doldurulur. Ülkenin hiç değeri yoksa eğitim ülkelerinin ortanca değeri kullanılır.
- Resmî değerlerin çoğu tahmindir ve sonradan güncellenebilir.

---

## 📓 Bölüm 3: Not defteri

Not defteri ilk veri kümesini (`Life Expectancy Data.csv`) kullanır. Bu nedenle sonuçları Bölüm 4 ile doğrudan karşılaştırılamaz. Not defteri şu adımları izler:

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

### ⚖️ Ölüm oranları neden kullanılmıyor?

Yaşam beklentisi, ölüm oranlarından hesaplanır. Bu oranları gören bir model büyük ölçüde yanıtı tekrar eder. Bu nedenle model, yaşam koşullarıyla ilgili 20 etken kullanır; yetişkin ve beş yaş altı ölümlerini kullanmaz.

### 🧩 Nasıl çalışır?

1. 37 ülke son test için ayrılır.
2. Kalan 146 ülkede dört model ayarlanır ve karşılaştırılır.
3. Ana model rastgele ormandır, çünkü bu projenin incelediği yöntem budur.
4. Ana model, ayrılan 37 ülkede test edilir. Bu ülkeler etken veya ayar seçiminde hiç kullanılmaz.

### 🏁 Sonuçlar

146 ülkedeki ortalama hata (yıl):

| Model | Yeni ülkeler | Rastgele satırlar | Yeni ülkeler, ölüm oranlarıyla |
| --- | ---: | ---: | ---: |
| Her zaman ortalamayı tahmin etme | 6,70 | 6,66 | 6,70 |
| Doğrusal regresyon | 2,12 | 1,90 | 0,84 |
| **Rastgele orman (ana model)** | **2,13** | 0,71 | 1,14 |
| Gradyan artırma | 2,19 | 1,14 | 0,74 |

🏆 **37 yeni ülkedeki son test: R² = 0,837, ortalama hata 2,53 yıl.**

### 💡 Bu ne anlama geliyor?

- Doğrusal regresyon, rastgele orman ve gradyan artırma yeni ülkelerde neredeyse aynı sonucu verir.
- Rastgele satırlarla test edildiğinde rastgele orman üç kat daha iyi görünür (0,71 yıl). Bu, kolay testin ne kadar yanıltıcı olduğunu gösterir.
- En önemli etkenler temel sanitasyon, temel içme suyu ve HIV'dir.
- Önceki sürümün hatası daha küçüktü (1,89 yıl), ancak o sürüm ilk veri kümesini ve ölüm oranlarını kullanıyordu.
- Tüberküloz, kansızlık, doğurganlık, ergen doğumları ve internet kullanımının eklenmesi ve boşlukların aynı ülkenin verileriyle doldurulması, yeni ülkelerdeki hatayı 2,36 yıldan 2,13 yıla indirdi.

---

## 💻 Bölüm 5: Uygulama

Uygulama, veriyi ve modeli kod yazmaya gerek kalmadan tarayıcıda gösterir. Streamlit ile hazırlanmıştır. Soldaki menüden beş sayfaya ulaşılır.

🌐 **İki dil:** Uygulama İngilizce açılır. Dili değiştirmek için menüdeki **English / Türkçe** seçeneğini kullanın veya uygulamayı doğrudan Türkçe açın: https://life-expectancy-team.streamlit.app/?lang=tr. Ülke adları, veride olduğu gibi İngilizcedir. Aşağıda parantez içinde İngilizce adlar da verilmiştir.

👉 **Uygulamayı açın:** https://life-expectancy-team.streamlit.app/

Ücretsiz barındırma hizmeti, uygulamayı bir süre kullanılmadığında uyku moduna alır. Bu durumda sayfadaki düğmeye tıklayıp uygulamanın açılmasını bekleyin.

### 🌍 Sayfa 1: Genel bakış (Overview)

![Dünya haritasını gösteren genel bakış sayfası](docs/images/tr/overview.png)

**Amaç:** dünyadaki yaşam beklentisine hızlı bir bakış sunmak.

- **Yıl kaydırıcısı:** temel sayıların, haritanın ve iki ülke listesinin yılını değiştirir.
- **Temel sayılar:** ülkelerin ortalaması, en yüksek ve en düşük ülke arasındaki fark, verisi olan ülke sayısı ve modelin ortalama hatası.
- **Dünya haritası:** koyu mavi, daha uzun yaşam beklentisi demektir. Bir ülkenin üzerine gelince değeri görünür.
- **En yüksek ve en düşük (Highest, Lowest):** seçilen yılda ilk on ve son on ülke.
- **Gelir grubuna göre yaşam beklentisi:** Dünya Bankası'nın dört gelir grubunun 2000-2023 arasındaki değişimi. Yüksek ve düşük gelirli ülkeler arasındaki fark 22,1 yıldan 15,5 yıla inmiştir. COVID-19 dönemindeki düşüş de görülür.
- **Ana bulgular (Main findings):** en önemli sonuçların kısa özeti.

### 🔍 Sayfa 2: Keşfet (Explore)

![Eğitim süresi ile yaşam beklentisini karşılaştıran sayfa](docs/images/tr/explore.png)

**Amaç:** verideki örüntüleri incelemek. Sayfada iki sekme vardır.

- **Ülkeleri karşılaştır (Compare countries):** en fazla beş ülke ve bir ölçüt seçilir. Grafik, ölçütün yıllar içindeki değişimini gösterir.
- **Etkenleri karşılaştır (Compare factors):** bir etken ve bir yıl seçilir. Her nokta bir ülkedir. Sayfa ayrıca sıra korelasyonunu gösterir. Bu sayı -1 ile +1 arasındadır ve iki ölçütün birlikte ne kadar güçlü değiştiğini anlatır.

İki sekmede de sayılar tablo olarak görülebilir.

### 🔮 Sayfa 3: Tahmin (Predict)

![Kaydırıcıları ve tahmini gösteren sayfa](docs/images/tr/predict.png)

**Amaç:** modeli denemek.

1. Bir ülke ve başlangıç yılı seçilir. Kaydırıcılar o ülkenin gerçek değerlerine gelir.
2. Altı ana etkenden istenen değiştirilir: temel sanitasyon, temel içme suyu, HIV, doğurganlık, kişi başına GSYH ve tüberküloz.
3. Tahmin hemen güncellenir.

Sayfada ayrıca şunlar yer alır:

- **Olası aralık (Likely range):** tahminin 3,5 yıl altı ve üstü. Yeni ülkelerde her 10 tahminden 8'i gerçek değere bu kadar yakındı.
- **Kayıtlı değer (Recorded value):** karşılaştırma için gerçek değer.
- **Etki grafiği:** yalnızca bir etken değiştiğinde tahminin nasıl değiştiği.
- **Sıfırla düğmesi (Reset):** ülkenin gerçek değerlerine döner.

Son model tüm ülkelerle eğitilmiştir. Bu nedenle buradaki tahminler çoğu zaman kayıtlı değerlere çok yakındır. Modelin kalitesini adil biçimde gösteren ölçü, Bölüm 4'teki 2,53 yıllık hatadır.

### 📈 Sayfa 4: Model (Model)

![Dört modeli karşılaştıran sayfa](docs/images/tr/model.png)

**Amaç:** modelin ne kadar iyi olduğunu ve nerede yanıldığını göstermek.

- **Son test:** ortalama hata, R² ve test verisinin büyüklüğü.
- **Model karşılaştırması:** dört modelin yeni ülkelerdeki ve rastgele satırlardaki hatası.
- **Ölüm oranları neden kullanılmıyor:** bu oranlarla ve bu oranlar olmadan elde edilen hata.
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
| 📥 Resmî verileri yeniden indirmek | `python -m src.data` |
| ✅ 24 otomatik kontrolü çalıştırmak | `python -m pytest` |

Uygulama http://localhost:8501 adresinde açılır. Durdurmak için terminalde `Ctrl+C` tuşlarına basın.

---

## 🔭 Bölüm 7: Sınırlamalar ve sonraki adımlar

### 🚧 Sınırlamalar

- Sonuçlar ölçütler arasındaki ilişkileri gösterir, nedenleri göstermez. Gerçek hayatta bir etkeni değiştirmek yaşam beklentisini aynı biçimde değiştirmeyebilir.
- Model gelecek yıllar için test edilmemiştir.
- Model savaş, afet ve salgın gibi ani olayları bilmez.
- Model, Esvatini gibi HIV oranı çok yüksek ülkelerde yaşam beklentisini olduğundan yüksek tahmin eder.
- Ortalamalarda nüfusu ne olursa olsun her ülke eşit sayılır.

### 🌱 Olası sonraki adımlar

- Modeli gelecek yıllar için test etmek.
- Not defterini resmî verilerle yeniden çalıştırmak.
