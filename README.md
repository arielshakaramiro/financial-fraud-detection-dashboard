# Fraud Desk: card fraud scoring with explanations

A web app for setting an alert threshold by its cost, reviewing flagged card payments and seeing why each one scored high. Next.js frontend, FastAPI backend, deployable to Vercel as one project.

- **Threshold:** drag the line and see frauds caught, honest payments held and money lost.
- **Review queue:** exact TreeSHAP contributions per transaction, a short case note, block or release.
- **Score a file:** upload a CSV of up to 5,000 transactions.
- **English and Indonesian.**

## Results

Data is split by time (60% train, 20% validation, 20% test). The threshold is picked on validation.

| Model | Validation AP | Test AP | Test ROC AUC |
|---|---|---|---|
| LightGBM (served) | 0.776 | 0.785 | 0.985 |
| Random Forest | 0.769 | 0.800 | 0.946 |
| Logistic Regression | 0.637 | 0.694 | 0.973 |
| Isolation Forest (no labels) | 0.020 | 0.037 | 0.954 |

At the validated threshold the test period has 50 of 74 frauds caught and 2 false alarms.

These figures are lower than the ones in the Streamlit section below. That section uses a smaller sample with far more fraud in it and random splits.

## Design notes

The API scores trees and computes SHAP values in plain Python, so it ships without LightGBM or NumPy. Tests compare both against LightGBM's own output.

## Run locally

```bash
cd backend && pip install -r requirements.txt && uvicorn app.main:app --port 8000
cd frontend && npm ci && npm run dev   # http://localhost:3000
```

Retrain (needs the full ULB CSV, link under Dataset below):

```bash
pip install -r ml/requirements.txt && python ml/train.py path/to/creditcard.csv
```

## Deploy to Vercel

Import the repository and choose the **Services** framework preset. `vercel.json` defines the two services.

Optional environment variables: `GEMINI_API_KEY` for model-written case notes (a template is used without it) and `GEMINI_MODEL`.

## Limits

Two days of data from 2013, 74 frauds in the test period, anonymised features. A demo, not a payment control.

---

The radar backdrop, decrypted headings, count-up figures, spotlight cards and click sparks come from [React Bits](https://reactbits.dev), vendored in `frontend/components/reactbits/` under its MIT + Commons Clause licence.

# Streamlit dashboard (earlier version)

🚀 Proyek ini adalah pipeline machine learning lengkap untuk mendeteksi transaksi keuangan yang berpotensi sebagai penipuan, dengan tampilan dashboard Streamlit yang futuristik dan interaktif.

---

## 🔍 Fitur Utama

- ✅ Pembersihan data: mengisi nilai hilang dan membuang baris kembar  
- ⚙️ Rekayasa fitur: encoding, normalisasi, dan ekstraksi fitur waktu  
- 🧠 Prediksi ML: pilihan model Random Forest, XGBoost, LightGBM, CatBoost, deteksi anomali (Isolation Forest / One-Class SVM), serta AutoML (PyCaret, opsional)  
- ⚖️ Penanganan data tidak seimbang: SMOTE hanya pada data train (bebas kebocoran/leakage)  
- 📊 Visualisasi: histogram, heatmap, boxplot, animasi volume transaksi  
- 🌌 Tampilan UI modern futuristik: tema warna `#0C3B5D` dan latar kustom  
- 🧪 Evaluasi model: akurasi, presisi, recall, F1 score, ROC curve

---

## 📁 Struktur Folder

financial-fraud-detection-dashboard/
├── data/
│ ├── creditcard_fraud_real_sample.csv   # dataset bawaan (dipakai app secara default)
│ └── creditcard_fraud_real_full.csv     # dataset lengkap (arsip)
├── preprocessing/
│ ├── pipeline.py
│ ├── cleaning.py
│ └── feature_engineering.py
├── assets/
│ └── background_UI-ml1.png
├── tests/
│ └── test_preprocessing.py
├── app.py
├── evaluate.py
├── requirements.txt
├── requirements-automl.txt
└── .gitignore


---

## 📂 Dataset

Aplikasi ini memakai dataset **Credit Card Fraud Detection (ULB)** -- 284.807
transaksi kartu kredit nyata dari nasabah bank di Eropa (September 2013), dengan
492 transaksi penipuan. Kolom `V1`–`V28` adalah hasil transformasi PCA (disamarkan
demi kerahasiaan), ditambah `amount`, `transaction_time`, dan label `is_fraud`.

- `data/creditcard_fraud_real_sample.csv` — versi ringkas (12.492 baris, semua 492
  fraud + 12.000 transaksi normal). **Dipakai app secara default** supaya training
  interaktif tetap cepat. Sudah ikut di repo.
- `data/creditcard_fraud_real_full.csv` — versi lengkap (284.807 baris). Tidak ikut
  di repo karena ukurannya ~107 MB (di atas limit file GitHub); unduh sendiri dari
  sumber di bawah.

### ⬇️ Download dataset

- **Sumber resmi (Kaggle):** https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- **Unduh langsung CSV lengkap (tanpa login):**
  https://raw.githubusercontent.com/nsethi31/Kaggle-Data-Credit-Card-Fraud-Detection/master/creditcard.csv

  ```bash
  # unduh dataset lengkap langsung ke folder data/
  curl -L -o data/creditcard.csv \
    https://raw.githubusercontent.com/nsethi31/Kaggle-Data-Credit-Card-Fraud-Detection/master/creditcard.csv
  ```

  Catatan: file dari sumber di atas memakai kolom asli `Time`, `V1`–`V28`, `Amount`,
  `Class`. App mengharapkan `transaction_time`, `amount`, dan `is_fraud`, jadi ganti
  nama kolomnya (`Class` → `is_fraud`, `Amount` → `amount`, `Time` → `transaction_time`)
  sebelum dipakai, atau langsung pakai `data/creditcard_fraud_real_sample.csv` yang
  sudah disesuaikan.

Untuk memakai data sendiri, cukup unggah file CSV lewat panel di sidebar kiri
(harus punya kolom `is_fraud`; kolom `transaction_time` dan `amount` opsional
tapi dianjurkan).

---

## 🧪 Teknologi yang Digunakan

- Python, pandas, numpy, scikit-learn  
- XGBoost, LightGBM, CatBoost, imbalanced-learn (SMOTE), Optuna  
- Streamlit, Plotly, joblib

---

## 🏁 Cara Menjalankan

```bash
git clone https://github.com/arielshakaramiro/financial-fraud-detection-dashboard
cd financial-fraud-detection-dashboard
pip install -r requirements.txt
streamlit run app.py
```

Browser akan otomatis terbuka ke `http://localhost:8501`. Tanpa upload apa pun, app
langsung memakai dataset bawaan (transaksi kartu kredit asli) sehingga hasilnya bisa
langsung dilihat. Panduan setup lebih detail ada di [`SETUP.md`](SETUP.md).

---

## 📸 Dokumentasi Dashboard

Dashboard dijalankan dengan dataset bawaan (Random Forest, threshold 0.5). Alur di
bawah menunjukkan proses dari pemuatan data sampai hasil deteksi dan visualisasi.

### 1. Tampilan Utama & Ringkasan Data

Saat dibuka, app langsung memuat dataset, membersihkannya, lalu menampilkan ringkasan
label: **11.998 transaksi normal vs 473 penipuan**. Sidebar kiri berisi kontrol untuk
upload CSV, memilih algoritma, mengatur threshold, dan opsi visualisasi.

![Tampilan utama dan ringkasan data](assets/screenshots/01_overview.png)

### 2. Pelatihan Model & Evaluasi

Model dilatih otomatis (Random Forest di-tuning dengan Optuna). Metrik dihitung pada
**test set** (20% data yang tidak dilihat model saat training) supaya mencerminkan
performa sebenarnya, bukan hafalan:

| Metrik    | Nilai |
|-----------|-------|
| Accuracy  | 0.99  |
| Precision | 0.94  |
| Recall    | 0.84  |
| F1 Score  | 0.89  |

Confusion matrix memperlihatkan model menangkap **80 dari 95** transaksi penipuan di
test set, dengan **5 alarm palsu** dari 2.400 transaksi normal. Penipuan hanya ~4% pada
sample dan ~0,17% pada dataset penuh, jadi accuracy yang tinggi tidak banyak artinya di
sini; yang perlu dilihat adalah precision, recall, dan F1.

![Metrik dan confusion matrix](assets/screenshots/02_metrics_confusion.png)

### 3. ROC Curve & Transaksi Terdeteksi

ROC Curve mencapai **AUC = 0.99**: model hampir selalu memberi skor lebih tinggi pada
transaksi penipuan daripada transaksi normal. Di bawahnya, tabel
menampilkan transaksi nyata dari test set yang diprediksi sebagai penipuan.

![ROC curve dan tabel transaksi terdeteksi](assets/screenshots/03_roc_detected.png)

### 4. Visualisasi Distribusi

Histogram (dan boxplot opsional) untuk mengeksplorasi distribusi tiap kolom numerik,
plus grafik animasi jumlah transaksi per jam.

![Visualisasi histogram](assets/screenshots/04_visualizations.png)

### 5. Heatmap Korelasi

Heatmap korelasi antar kolom untuk melihat hubungan antar fitur.

![Heatmap korelasi](assets/screenshots/05_heatmap.png)

### Kenapa angkanya turun dari F1 0,96

Versi sebelumnya melaporkan F1 0,96. Angka itu terlalu tinggi karena dua hal:

1. **Data uji ikut "dibersihkan".** Transaksi normal yang nilainya tidak biasa dibuang
   (metode IQR) sebelum data dibagi, sementara semua penipuan dipertahankan. Data uji jadi
   hanya berisi penipuan dan transaksi normal yang paling biasa.
2. **Baris kembar.** Sample berisi 21 baris yang sama persis, 19 di antaranya penipuan,
   sehingga transaksi yang sama bisa muncul di data latih dan data uji sekaligus.

Random Forest dengan pengaturan tetap, lima pembagian acak:

| Data uji | F1 | Alarm palsu |
|---|---|---|
| Transaksi normal yang tidak biasa dibuang (versi lama) | 0.94 – 0.97 | 1 – 4 |
| Pelatihan versi lama, data uji dibiarkan utuh | 0.28 – 0.30 | 428 – 455 |
| Tanpa pembuangan outlier dan tanpa baris kembar (versi sekarang) | 0.86 – 0.94 | 3 – 9 |

### Ringkasan performa semua model (rata-rata lima pembagian acak)

| Model | Precision | Recall | F1 (terendah – tertinggi) | ROC AUC |
|---|---|---|---|---|
| Random Forest | 0.94 | 0.86 | **0.90** (0.86 – 0.94) | 0.99 |
| XGBoost       | 0.89 | 0.88 | 0.88 (0.84 – 0.92) | 0.99 |
| LightGBM      | 0.89 | 0.87 | 0.88 (0.81 – 0.91) | 0.98 |
| CatBoost      | 0.89 | 0.86 | 0.88 (0.83 – 0.93) | 0.98 |

Isolation Forest dan One-Class SVM tidak memakai label, jadi tidak ikut dibandingkan.
Rentang antar-model saling tumpang tindih, sehingga data ini belum cukup untuk menyebut
salah satunya pemenang.

Ulangi pengukurannya:

```bash
python evaluate.py
```

### Batasan

- Sample memuat hampir semua penipuan bersama hanya 12.000 transaksi normal. Pada dataset
  penuh, penipuan jauh lebih jarang, sehingga alarm palsu akan jauh lebih banyak dan
  precision lebih rendah.
- Hyperparameter Random Forest di app dipilih dari skor data latih, bukan cross-validation,
  supaya tuning tetap cepat.

