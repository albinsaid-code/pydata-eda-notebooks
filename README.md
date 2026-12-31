# pydata-eda-notebooks

Kumpulan notebook **EDA + visualisasi** untuk tiga dataset seaborn: **Titanic**, **Taxis**, dan **Penguins**. Tiap dataset diangkat dalam **satu notebook utuh** yang terbagi dua bagian:

- **Bagian A** eksplorasi & statistik: audit kualitas data otomatis, pola nilai hilang (asumsi MAR/MNAR), analisis univariat/bivariat/multivariat, uji formal (chi-square + Cramér's V, ANOVA, uji-t Welch), penanganan outlier berbasis IQR dan batas domain, lalu penyimpanan data bersih.
- **Bagian B** visualisasi penjelasan: grafik storytelling dengan satu warna aksen konsisten, anotasi angka langsung pada elemen visual, judul berupa kalimat kesimpulan, dan satu dashboard gabungan per dataset.

Kode yang dipakai ulang lintas notebook ada di dua modul: `src/utils.py` (audit & statistik) dan `src/viz.py` (tema, palet, dan helper plot), sehingga notebook tetap ramping dan gaya grafik seragam antar dataset.

## Struktur proyek

```
pydata-eda-notebooks/
├── data/
│   ├── raw/                  # Dataset mentah (kosong: data diambil langsung via seaborn)
│   └── processed/            # Data bersih hasil Bagian A tiap notebook
├── notebooks/
│   ├── 01-titanic-eda.ipynb     # EDA + visualisasi Titanic
│   ├── 02-taxis-eda.ipynb       # EDA + visualisasi Taxis
│   └── 03-penguins-eda.ipynb    # EDA + visualisasi Penguins
├── reports/
│   └── figures/              # Grafik hasil Bagian B (.png), dipakai di README
├── src/
│   ├── utils.py              # Audit kualitas data, ringkasan statistik, uji asosiasi
│   └── viz.py                # Tema visual, palet, helper plot, penyimpanan figur
├── .gitignore
├── requirements.txt
└── README.md
```

## Cara menjalankan

1. (Disarankan) buat dan aktifkan virtual environment:

   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

2. Instal dependensi:

   ```powershell
   pip install -r requirements.txt
   ```

3. Jalankan Jupyter dan buka notebook di `notebooks/` secara berurutan:

   ```powershell
   jupyter lab
   ```

Dataset dimuat di dalam notebook lewat `sns.load_dataset(...)`, jadi tidak ada file CSV yang perlu diunduh manual; cukup koneksi internet saat sel pemuatan dijalankan pertama kali. Modul di `src/` diimpor lewat `sys.path.append("../src")` yang sudah disiapkan di sel setup tiap notebook.

## Ringkasan temuan

- **Titanic** (`01-titanic-eda.ipynb`): jenis kelamin adalah prediktor asosiasi terkuat keselamatan, disusul kelas penumpang; missing `age` bersifat MAR terhadap kelas sehingga diimputasi median per kelas; outlier tarif bermakna (kelas 1) dan dipertahankan lewat transformasi log.
- **Taxis** (`02-taxis-eda.ipynb`): tarif ditentukan terutama oleh jarak; permintaan terkonsentrasi jam kerja siang-sore; perjalanan dengan kecepatan/durasi tak wajar dipangkas dengan batas domain, bukan hanya statistik.
- **Penguins** (`03-penguins-eda.ipynb`): korelasi paruh global terbalik akibat efek Simpson dan harus dibaca per spesies; `bill_length` dan `flipper_length` memisahkan spesies paling bersih; jantan lebih berat untuk semua spesies.

Dashboard gabungan tiap dataset tersimpan sebagai `*-dashboard.png` di `reports/figures/`.
