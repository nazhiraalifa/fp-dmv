# 🛡️ ShieldMail AI — Email Spam Detection Dashboard

Aplikasi web berbasis **Streamlit** dan **Scikit-Learn** untuk mendeteksi email spam secara *real-time* menggunakan pendekatan *Bag-of-Words* (3.000 fitur kata), transformasi **TF-IDF**, dan seleksi fitur **Chi-Square (`SelectKBest`)**.

## ✨ Fitur Utama
- **Live Email Scanner:** Analisis teks email secara instan dengan *Plotly Gauge Chart*, pengaturan *threshold* sensitivitas, dan deteksi kata kunci (*keyword pills*).
- **Model Performance & Evaluation:** Perbandingan 4 algoritma (*Multinomial Naive Bayes*, *Logistic Regression*, *Calibrated Linear SVM*, *Random Forest*) lengkap dengan *Confusion Matrix* interaktif.
- **Exploratory Data Analysis (EDA):** Visualisasi proporsi kelas *Ham vs Spam* serta Top 15 kata dominan.

## 🚀 Cara Menjalankan Secara Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
