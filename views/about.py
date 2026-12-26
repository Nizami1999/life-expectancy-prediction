import streamlit as st

from src.i18n import t
from src.ui import get_metrics, label

metrics = get_metrics()
parameters = metrics["models"][metrics["main_model"]]["parameters"]
main_model = label(metrics["main_model"]).lower()
test_countries, training_countries = metrics["test"]["countries"], metrics["training"]["countries"]
settings = ", ".join(f"`{k} = {v}`" for k, v in parameters.items())

st.title(t("About this project", "Proje hakkında"))
english = f"""
This app presents a study of life expectancy with machine learning. It adds a fairer model test and an interactive
view to an earlier notebook.

### Data
The app uses official figures for 183 countries from 2000 to 2023:

- [World Health Organization](https://www.who.int/data/gho): life expectancy, adult mortality, alcohol, obesity and thinness
- [World Bank](https://data.worldbank.org): GDP, population, health spending, vaccination, HIV, tuberculosis, anaemia,
  water, sanitation, births, internet use, under-five mortality and income groups
- [UN Development Programme](https://hdr.undp.org/data-center): schooling

Country averages are not weighted by population. The original notebook uses an older dataset, so its results differ.

### Method
1. Set aside {test_countries} countries as a final test.
2. Tune and compare four models on the other {training_countries} countries, always testing on countries
   left out of training.
3. Test the main model, {main_model}, on the {test_countries} countries.
4. Train it again on all countries for the Predict page.

The final model is a {main_model} using {len(metrics["features"])} numeric factors.
Its settings are {settings}.

### Limitations
- The results show links between measures, not causes.
- The model does not know about sudden events such as wars, disasters and pandemics.
- The model was not tested separately on future years.
- Some values are missing, mostly for HIV and hepatitis B vaccination. Gaps are filled from
  the same country's other years, or with the middle value of all countries if it has none.
- Many official figures are estimates and can be revised.

### Credits
The original notebook comes from
[Machine-Learning-Data-Science-Projects](https://github.com/Ahmadova11/Machine-Learning-Data-Science-Projects).
The code for this version is on [GitHub](https://github.com/Nizami1999/life-expectancy-prediction).
"""

turkish = f"""
Bu uygulama, yaşam beklentisi üzerine bir makine öğrenmesi çalışmasını sunar. Daha önceki bir not defterine daha adil bir
model testi ve etkileşimli bir görünüm ekler.

### Veri
Uygulama, 183 ülkenin 2000-2023 yıllarına ait resmî verilerini kullanır:

- [Dünya Sağlık Örgütü](https://www.who.int/data/gho): yaşam beklentisi, yetişkin ölümleri, alkol, obezite ve zayıflık
- [Dünya Bankası](https://data.worldbank.org): GSYH, nüfus, sağlık harcamaları, aşılama, HIV, tüberküloz, kansızlık,
  içme suyu, sanitasyon, doğumlar, internet kullanımı, beş yaş altı ölümleri ve gelir grupları
- [BM Kalkınma Programı](https://hdr.undp.org/data-center): eğitim süresi

Ülke ortalamaları nüfusa göre ağırlıklandırılmamıştır. Özgün not defteri daha eski bir veri kümesi kullandığı için sonuçları
farklıdır.

### Yöntem
1. {test_countries} ülke son test için ayrılır.
2. Kalan {training_countries} ülkede dört model ayarlanır ve karşılaştırılır. Test her zaman eğitimde kullanılmayan ülkelerle yapılır.
3. Ana model olan {main_model}, ayrılan {test_countries} ülkede test edilir.
4. Model, Tahmin sayfası için tüm ülkelerle yeniden eğitilir.

Son model, {len(metrics["features"])} sayısal etken kullanan bir {main_model} modelidir.
Ayarları: {settings}.

### Sınırlamalar
- Sonuçlar ölçütler arasındaki ilişkileri gösterir, nedenleri göstermez.
- Model savaş, afet ve salgın gibi ani olayları bilmez.
- Model gelecek yıllar için ayrıca test edilmemiştir.
- Bazı değerler eksiktir. En çok eksik değer HIV ve hepatit B aşısındadır. Boşluklar aynı ülkenin diğer yıllarından,
  ülkenin hiç değeri yoksa tüm ülkelerin ortanca değeriyle doldurulur.
- Resmî değerlerin çoğu tahmindir ve sonradan güncellenebilir.

### Kaynaklar
Özgün not defteri
[Machine-Learning-Data-Science-Projects](https://github.com/Ahmadova11/Machine-Learning-Data-Science-Projects)
deposundan alınmıştır. Bu sürümün kodu [GitHub](https://github.com/Nizami1999/life-expectancy-prediction) üzerindedir.
"""

st.markdown(t(english, turkish))
