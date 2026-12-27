# CineMatch
Implementasi Aljabar Matriks pada Sistem Rekomendasi Film Berdasarkan Preferensi Pengguna.

## Menjalankan
    pip install -r requirements.txt
    streamlit run app.py

## Data
Survei Google Form, 15 responden x 10 film, nama dianonimkan. NaN = belum menonton (bukan 0).

## Fitur utama
Matriks rating, cosine similarity terpusat, bobot dari SPL (Gauss-Jordan), skor = F.w

## Modul eksplorasi
Transpose dan operasi matriks, determinan, eigen (power iteration).

## Batasan
Data kecil; target b pada SPL adalah asumsi skenario; kolom genre belum dipakai.
