# 🎬 CineMatch

Aplikasi web rekomendasi film dengan User-Based Collaborative Filtering dan aljabar matriks, dibuat dengan Python, Streamlit, NumPy, dan Pandas.

## Cara menjalankan

```bash
pip install -r requirements.txt
streamlit run app.py
```

Jalankan dari folder proyek agar tema di `.streamlit/config.toml` terbaca. Diuji dengan Streamlit 1.69.

## Poster film (opsional)

Tanpa pengaturan apa pun, aplikasi menampilkan emoji.

- **Otomatis (TMDB):** buat akun di themoviedb.org, ambil **API Key** di pengaturan akun bagian API, lalu buat file `.streamlit/secrets.toml` berisi `TMDB_API_KEY = "key_kamu"`. Jangan unggah file ini ke GitHub.
- **Manual:** taruh gambar di folder `posters/` dengan nama `F1.jpg` sampai `F10.jpg`, sesuai urutan kolom film. Foto manual didahulukan.

This product uses the TMDB API but is not endorsed or certified by TMDB.

## Data

`dataset_anonim.csv` berisi hasil survei yang dianonimkan:

- 15 responden (U01–U15) dan 10 film, format wide.
- Rating 1–5. Sel kosong (NaN) berarti belum menonton, bukan 0.
- 137 rating terisi dan 13 kosong.

## Fitur utama

- **🍿 Cari film:** beri bintang (minimal 3 film) atau pilih contoh responden, lalu lihat hingga 3 rekomendasi beserta rincian hitungannya.
- **👯 Nonton bareng:** gabungkan selera dua responden dengan kombinasi linier `g = t·u + (1−t)·v`.
- **📊 Statistik:** rata-rata rating dan jumlah penonton tiap film.

## Modul eksplorasi (tab 🧮 Perhitungan)

- **Cara kerja & uji:** rumus dan uji otomatis `gauss_jordan` serta `determinan`.
- **Matriks:** matriks rating R, transpose, dan operasi pada submatriks 2×2.
- **SPL & OBE:** mencari bobot `A·w = b` dengan Gauss-Jordan, lengkap dengan tiap operasi baris.
- **Eigen:** eigenvalue dominan matriks kovarians 3 film dengan power iteration.

Fungsi inti (transpose, perkalian, determinan, Gauss-Jordan, cosine terpusat, power iteration) ditulis manual. NumPy dipakai untuk mengolah data dan sebagai pembanding.

## Cara menghitung rekomendasi

1. Kemiripan dihitung dengan centered cosine similarity pada film yang sama-sama dirating.
2. Rating diprediksi dari maksimal *k* tetangga dengan kemiripan positif.
3. Skor akhir `= F · w`, dengan F berisi prediksi, rata-rata film, dan popularitas.

## Batasan

- Data hanya 15 responden, sehingga hasilnya belum bisa digeneralisasi. Sebagian prediksi hanya didukung satu tetangga.
- Target `b` pada SPL adalah asumsi skenario, bukan data survei.
- Kolom genre pada survei belum dipakai.
- Akurasi rekomendasi belum dievaluasi terhadap data uji.
- Determinan dengan ekspansi kofaktor hanya praktis untuk matriks kecil.
- Rating yang dimasukkan di aplikasi tidak disimpan ke dataset.
