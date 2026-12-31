"""CineMatch - sistem rekomendasi film (User-Based Collaborative Filtering).

Inti aljabar matriks ditulis manual dengan list dan loop Python. NumPy dipakai
untuk mengolah data (termasuk sel kosong/NaN) dan sebagai pembanding hasil.
"""

import base64
import html
import json
import os
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

PATH_DATA = Path(__file__).parent / "dataset_anonim.csv"
EPS = 1e-10  # batas angka yang dianggap nol


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def muat_data(path=PATH_DATA):
    """Baca CSV format wide. Sel kosong tetap NaN (belum menonton), BUKAN 0."""
    return pd.read_csv(path, index_col="user")


# ---------------------------------------------------------------------------
# Aljabar matriks
# ---------------------------------------------------------------------------
def _validasi_matriks(A, nama="A"):
    """Pastikan matriks tidak kosong dan semua barisnya sama panjang."""
    if len(A) == 0 or len(A[0]) == 0:
        raise ValueError(f"Matriks {nama} tidak boleh kosong.")
    if any(len(baris) != len(A[0]) for baris in A):
        raise ValueError(f"Panjang baris matriks {nama} tidak seragam.")


def transpose(A):
    """Ubah baris menjadi kolom: (m x n) -> (n x m)."""
    _validasi_matriks(A)
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]


def kali(A, B):
    """Perkalian matriks (m x n)(n x p) -> (m x p)."""
    _validasi_matriks(A, "A")
    _validasi_matriks(B, "B")
    m, n = len(A), len(A[0])
    p = len(B[0])
    if n != len(B):
        raise ValueError(f"Ordo tidak cocok: ({m}x{n}) dan ({len(B)}x{p}).")

    hasil = [[0.0] * p for _ in range(m)]
    for i in range(m):
        for j in range(p):
            for k in range(n):
                hasil[i][j] += A[i][k] * B[k][j]
    return hasil


def determinan(A):
    """Determinan dengan ekspansi kofaktor baris pertama.

    Kompleksitas O(n!), jadi hanya cocok untuk matriks kecil (n <= 8).
    """
    _validasi_matriks(A)
    n = len(A)
    if n != len(A[0]):
        raise ValueError("Determinan hanya untuk matriks persegi.")
    if n == 1:
        return A[0][0]
    if n == 2:
        return A[0][0] * A[1][1] - A[0][1] * A[1][0]

    total = 0.0
    for j in range(n):
        if A[0][j] == 0:
            continue  # suku bernilai nol, lewati
        # Minor: buang baris ke-0 dan kolom ke-j
        minor = [baris[:j] + baris[j + 1:] for baris in A[1:]]
        total += (-1) ** j * A[0][j] * determinan(minor)
    return total


def gauss_jordan(A, b):
    """Selesaikan Ax = b dengan OBE pada [A|b] sampai RREF.

    Mengembalikan (jenis_solusi, x, langkah):
      - "solusi tunggal"             : x berisi solusi
      - "tak hingga banyak solusi"   : x berisi satu solusi khusus (variabel bebas = 0)
      - "tidak ada solusi"           : x = None
    """
    _validasi_matriks(A)
    if len(b) != len(A):
        raise ValueError("Panjang b harus sama dengan jumlah baris A.")

    m, n = len(A), len(A[0])
    M = [[float(v) for v in A[i]] + [float(b[i])] for i in range(m)]  # augmented
    langkah = []
    kolom_pivot = []
    r = 0  # baris pivot saat ini

    def catat(operasi):
        langkah.append({"operasi": operasi, "matriks": [baris[:] for baris in M]})

    catat("Matriks augmented awal [A|b]")

    for c in range(n):
        if r == m:
            break
        # Pivot parsial: pilih nilai mutlak terbesar agar lebih stabil
        p = max(range(r, m), key=lambda i: abs(M[i][c]))
        if abs(M[p][c]) < EPS:
            continue  # tidak ada pivot di kolom ini

        if p != r:
            M[r], M[p] = M[p], M[r]
            catat(f"Tukar B{r + 1} <-> B{p + 1}")

        pivot = M[r][c]
        if pivot != 1:
            M[r] = [v / pivot for v in M[r]]
            catat(f"B{r + 1} <- B{r + 1} / ({pivot:.4g})")

        # Nolkan elemen lain di kolom pivot (atas dan bawah)
        for i in range(m):
            faktor = M[i][c]
            if i != r and abs(faktor) >= EPS:
                M[i] = [a - faktor * q for a, q in zip(M[i], M[r])]
                M[i] = [0.0 if abs(v) < EPS else v for v in M[i]]
                catat(f"B{i + 1} <- B{i + 1} - ({faktor:.4g}) B{r + 1}")

        kolom_pivot.append(c)
        r += 1

    # Baris [0 ... 0 | c] dengan c != 0 berarti sistem tidak konsisten
    if any(abs(M[i][n]) >= EPS for i in range(r, m)):
        return "tidak ada solusi", None, langkah

    x = [0.0] * n
    for i, c in enumerate(kolom_pivot):
        x[c] = M[i][n]

    if len(kolom_pivot) < n:
        return "tak hingga banyak solusi", x, langkah
    return "solusi tunggal", x, langkah


# ---------------------------------------------------------------------------
# Kemiripan pengguna
# ---------------------------------------------------------------------------
def cosine_terpusat(u, v):
    """Centered cosine similarity pada film yang sama-sama dirating."""
    if len(u) != len(v):
        raise ValueError("Panjang vektor u dan v harus sama.")

    irisan = [(a, b) for a, b in zip(u, v) if not (np.isnan(a) or np.isnan(b))]
    if len(irisan) < 2:
        return 0.0

    rata_u = sum(a for a, _ in irisan) / len(irisan)
    rata_v = sum(b for _, b in irisan) / len(irisan)

    titik = sum((a - rata_u) * (b - rata_v) for a, b in irisan)
    norm_u = sum((a - rata_u) ** 2 for a, _ in irisan) ** 0.5
    norm_v = sum((b - rata_v) ** 2 for _, b in irisan) ** 0.5

    if norm_u < EPS or norm_v < EPS:
        return 0.0  # rating seragam: arah vektor tidak terdefinisi
    return float(titik / (norm_u * norm_v))


# ---------------------------------------------------------------------------
# Eigen
# ---------------------------------------------------------------------------
def power_iteration(A, iterasi=500):
    """Cari (eigenvalue dominan, eigenvector satuan) dari matriks persegi.

    Konvergen bila ada satu eigenvalue real dengan nilai mutlak terbesar.
    """
    _validasi_matriks(A)
    n = len(A)
    if n != len(A[0]):
        raise ValueError("Power iteration hanya untuk matriks persegi.")

    def normalisasi(x):
        panjang = sum(t * t for t in x) ** 0.5
        return [t / panjang for t in x]

    def A_kali(x):
        return [baris[0] for baris in kali(A, [[t] for t in x])]

    # Vektor awal tidak seragam, agar kecil kemungkinan tegak lurus eigenvector dominan
    v = normalisasi([1.0 / (i + 1) for i in range(n)])
    for _ in range(iterasi):
        w = A_kali(v)
        if sum(t * t for t in w) ** 0.5 < EPS:
            return 0.0, v  # Av = 0, v adalah eigenvector untuk eigenvalue 0
        v = normalisasi(w)

    # Rayleigh quotient (v sudah bernorma 1)
    nilai = sum(a * b for a, b in zip(v, A_kali(v)))

    # Samakan tanda: komponen terbesar dibuat positif
    if max(v, key=abs) < 0:
        v = [-t for t in v]
    return float(nilai), v


# ---------------------------------------------------------------------------
# Mesin rekomendasi (User-Based Collaborative Filtering)
# ---------------------------------------------------------------------------
def rekomendasi(R, target, w, lewati=None, k=15):
    """Beri skor semua film yang belum ditonton oleh target.

    R      : matriks rating responden x film (NaN = belum menonton)
    target : vektor rating pengguna yang akan diberi rekomendasi
    w      : bobot [w_prediksi, w_rata_film, w_populer]
    lewati : index baris target di R (bila ia salah satu responden)
    k      : jumlah tetangga maksimal

    Mengembalikan (indeks, F, skor, mirip, pakai):
      indeks : index kolom film yang belum ditonton target
      F      : matriks fitur, satu baris [pred, rata_film, populer] per film
      skor   : skor akhir per film (urutannya sama dengan indeks)
      mirip  : kemiripan target terhadap setiap responden
      pakai  : index responden yang terpilih sebagai tetangga
    """
    R = np.asarray(R, dtype=float)
    target = np.asarray(target, dtype=float)
    if R.ndim != 2 or target.shape != (R.shape[1],):
        raise ValueError("Panjang target harus sama dengan jumlah film di R.")
    if len(w) != 3:
        raise ValueError("Bobot w harus berisi 3 angka.")

    # 1. Kemiripan target dengan setiap responden
    mirip = [cosine_terpusat(target, baris) for baris in R]
    if lewati is not None:
        mirip[lewati] = 0.0  # jangan mencocokkan diri sendiri

    # 2. Ambil maksimal k tetangga dengan kemiripan positif tertinggi
    kandidat = [v for v in range(len(R)) if mirip[v] > 0]
    pakai = sorted(kandidat, key=lambda v: mirip[v], reverse=True)[:k]

    # Rata-rata dihitung dari semua film yang pernah dirating masing-masing
    rata_u = None if np.isnan(target).all() else float(np.nanmean(target))
    rata_v = {v: float(np.nanmean(R[v])) for v in pakai}

    indeks, F = [], []
    for j in range(R.shape[1]):
        if not np.isnan(target[j]):
            continue  # sudah ditonton

        penonton = [float(r) for r in R[:, j] if not np.isnan(r)]
        # Film tanpa penonton: pakai nilai tengah skala
        rata_film = float(np.nanmean(R[:, j])) if penonton else 3.0
        populer = 5 * len(penonton) / len(R)

        # 3. Prediksi rating dari tetangga yang sudah menonton film j
        tetangga = [v for v in pakai if not np.isnan(R[v, j])]
        if tetangga:
            atas = sum(mirip[v] * (float(R[v, j]) - rata_v[v]) for v in tetangga)
            bawah = sum(mirip[v] for v in tetangga)
            pred = min(5.0, max(1.0, rata_u + atas / bawah))
        else:
            pred = rata_film

        indeks.append(j)
        F.append([pred, rata_film, populer])

    # 4. Skor akhir: (n x 3) . (3 x 1) = (n x 1)
    skor = [baris[0] for baris in kali(F, [[b] for b in w])] if F else []

    return indeks, F, skor, mirip, pakai


# ---------------------------------------------------------------------------
# Sub-tab SPL & OBE: mencari bobot kriteria
# ---------------------------------------------------------------------------
KOLOM_SPL = ["prediksi", "rata-rata", "populer", "b"]
SPL_AWAL = [  # asumsi skenario, bukan data survei
    [5.0, 4.0, 3.0, 4.3],
    [3.0, 5.0, 4.0, 3.8],
    [4.0, 3.0, 5.0, 3.9],
]
W_CADANGAN = [0.5, 0.3, 0.2]  # solusi SPL_AWAL, dipakai bila w tidak tunggal


def format_matriks(M):
    """Ubah matriks augmented menjadi teks, b dipisahkan garis tegak."""
    def angka(v):
        return f"{0.0 if abs(v) < EPS else v:9.4f}"

    return "\n".join(
        "[ " + " ".join(angka(v) for v in baris[:-1]) + " | " + angka(baris[-1]) + " ]"
        for baris in M
    )


def bagian_spl():
    """Tampilkan SPL A.w = b dan kembalikan bobot w untuk tab lain."""
    st.subheader("Mencari bobot kriteria: A·w = b")
    st.write(
        "Kolom A adalah **prediksi kemiripan**, **rata-rata film**, dan "
        "**popularitas**. Vektor b adalah **skor target**. Keduanya asumsi "
        "skenario, bukan data survei. Angka di tabel bisa diubah langsung."
    )

    awal = pd.DataFrame(
        SPL_AWAL, columns=KOLOM_SPL, index=["Baris 1", "Baris 2", "Baris 3"]
    )
    data = st.data_editor(awal, key="editor_spl", num_rows="fixed")
    nilai = data.to_numpy(dtype=float)

    if not np.isfinite(nilai).all():
        st.error("Ada sel yang kosong. Isi semua angka pada tabel.")
        st.stop()

    A = nilai[:, :3].tolist()
    b = nilai[:, 3].tolist()

    det = determinan(A)
    if abs(det) < EPS:
        st.write("det(A) = 0, jadi A **singular** (tidak punya invers).")
    else:
        st.write(f"det(A) = {det:.4g}, jadi A **non-singular** (punya invers).")

    jenis, x, langkah = gauss_jordan(A, b)
    st.write(f"Jenis solusi: **{jenis}**")

    st.markdown("**Langkah OBE (Gauss-Jordan)**")
    for nomor, item in enumerate(langkah):
        st.text(
            f"Langkah {nomor}: {item['operasi']}\n{format_matriks(item['matriks'])}"
        )

    if jenis != "solusi tunggal":
        st.warning(
            "Bobot tidak bisa ditentukan secara tunggal. Rekomendasi memakai "
            f"bobot cadangan w = {W_CADANGAN}."
        )
        return list(W_CADANGAN)

    st.success(
        f"w prediksi = {x[0]:.4f}, w rata-rata = {x[1]:.4f}, "
        f"w populer = {x[2]:.4f}. Jumlah bobot = {sum(x):.4f}"
    )
    if any(v < -EPS for v in x):
        st.warning(
            "Ada bobot negatif: kriteria tersebut justru mengurangi skor film. "
            "Periksa lagi angka skenarionya."
        )
    return x


# ---------------------------------------------------------------------------
# Tab "Cari film"
# ---------------------------------------------------------------------------
EMOJI_FILM = {
    "Agak Laen: Menyala Pantiku! (2025)": "😂",
    "Jumbo (2025)": "🐘",
    "3726 MDPL (2026)": "⛰️",
    "KKN di Desa Penari (2022)": "👻",
    "Agak Laen (2024)": "🤣",
    "Ghost in the Cell (2026)": "🔒",
    "Pengabdi Setan 2: Communion (2022)": "🕯️",
    "Miracle in Cell No. 7 (2022)": "🥹",
    "Spider-Man: No Way Home (2021)": "🕷️",
    "Avatar: The Way of Water (2022)": "🌊",
}


# ---------------------------------------------------------------------------
# Poster film
# ---------------------------------------------------------------------------
FOLDER_POSTER = Path(__file__).parent / "posters"  # foto manual: F1.jpg, F2.png, ...


def kunci_tmdb():
    """API key dari .streamlit/secrets.toml atau variabel lingkungan."""
    try:
        return st.secrets["TMDB_API_KEY"]
    except Exception:  # secrets belum dibuat
        return os.environ.get("TMDB_API_KEY")


@st.cache_data(ttl=3600, show_spinner=False)
def cari_poster_tmdb(judul, kunci):
    """Cari URL poster di TMDB berdasarkan "Judul (Tahun)". None bila gagal."""
    nama, _, tahun = judul.rpartition(" (")
    parameter = urllib.parse.urlencode(
        {"api_key": kunci, "query": nama, "primary_release_year": tahun.rstrip(")")}
    )
    try:
        url = f"https://api.themoviedb.org/3/search/movie?{parameter}"
        with urllib.request.urlopen(url, timeout=5) as respons:
            hasil = [f for f in json.load(respons)["results"] if f.get("poster_path")]
    except (OSError, ValueError, KeyError):
        return None
    if not hasil:
        return None

    # Utamakan judul yang persis sama
    cocok = [
        f for f in hasil
        if nama.casefold() in (f.get("title", "").casefold(),
                               f.get("original_title", "").casefold())
    ]
    return "https://image.tmdb.org/t/p/w342" + (cocok or hasil)[0]["poster_path"]


def sumber_poster(judul, nomor):
    """Sumber gambar: foto manual lebih dulu, lalu TMDB, selain itu None."""
    for akhiran, jenis in (("jpg", "jpeg"), ("jpeg", "jpeg"), ("png", "png"),
                           ("webp", "webp")):
        berkas = FOLDER_POSTER / f"F{nomor + 1}.{akhiran}"
        if berkas.is_file():
            isi = base64.b64encode(berkas.read_bytes()).decode()
            return f"data:image/{jenis};base64,{isi}"
    kunci = kunci_tmdb()
    return cari_poster_tmdb(judul, kunci) if kunci else None


def gambar_poster(judul, nomor, lebar="100%"):
    """HTML poster; bila tidak ada gambar, tampilkan emoji film."""
    sumber = sumber_poster(judul, nomor)
    if sumber is None:
        return (
            '<div style="font-size:2.6rem;text-align:center">'
            f'{EMOJI_FILM.get(judul, "🎬")}</div>'
        )
    return (
        f'<img src="{html.escape(sumber)}" alt="Poster {html.escape(judul)}" '
        f'style="width:{lebar};border-radius:8px;display:block;margin:0 auto 0.5rem">'
    )


def pertahankan_rating(jumlah_film):
    """Cegah Streamlit menghapus bintang saat grid sedang tidak ditampilkan."""
    for j in range(jumlah_film):
        kunci = f"rating_{j}"
        if kunci in st.session_state:
            st.session_state[kunci] = st.session_state[kunci]


def input_bintang(film):
    """Grid 2 kolom berisi pilihan bintang. Film yang dilewati menjadi NaN."""
    target = np.full(len(film), np.nan)
    kolom = st.columns(2)
    for j, judul in enumerate(film):
        with kolom[j % 2].container(border=True):
            foto, pilihan = st.columns([1, 4])
            foto.markdown(gambar_poster(judul, j), unsafe_allow_html=True)
            bintang = pilihan.pills(
                judul,
                [1, 2, 3, 4, 5],
                format_func=lambda x: f"{x} ★",
                key=f"rating_{j}",
            )
        if bintang is not None:
            target[j] = bintang

    jumlah = int((~np.isnan(target)).sum())
    st.progress(jumlah / len(film), text=f"{jumlah} dari {len(film)} film dirating")
    return target


def rincian_peringkat_satu(R, user, target, w, j, fitur, skor, mirip, pakai):
    """Jabarkan asal angka prediksi dan skor untuk film peringkat pertama."""
    pred, rata_film, populer = fitur
    tetangga = [v for v in pakai if not np.isnan(R[v, j])]

    if not tetangga:
        st.write(
            "Tidak ada penonton berselera mirip yang menonton film ini, jadi "
            f"pred = rata-rata film = **{rata_film:.3f}**."
        )
    else:
        tabel = []
        for v in tetangga:
            rata_v = float(np.nanmean(R[v]))
            tabel.append(
                {
                    "penonton": user[v],
                    "kemiripan": mirip[v],
                    "ratingnya": R[v, j],
                    "rata-ratanya": rata_v,
                    "sumbangan": mirip[v] * (R[v, j] - rata_v),
                }
            )
        st.dataframe(pd.DataFrame(tabel).round(3), hide_index=True)

        rata_u = float(np.nanmean(target))
        atas = sum(baris["sumbangan"] for baris in tabel)
        bawah = sum(baris["kemiripan"] for baris in tabel)
        mentah = rata_u + atas / bawah
        teks = (
            "pred = rata_u + Σ sumbangan / Σ kemiripan\n"
            f"     = {rata_u:.3f} + ({atas:.3f}) / {bawah:.3f}\n"
            f"     = {mentah:.3f}"
        )
        if abs(mentah - pred) > EPS:
            teks += f"\n     dibatasi ke rentang 1-5 menjadi {pred:.3f}"
        st.text(teks)

    st.text(
        "Skor = F · w\n"
        f"     = [pred, rata_film, populer] · [{w[0]:.3f}, {w[1]:.3f}, {w[2]:.3f}]\n"
        f"     = ({pred:.3f})({w[0]:.3f}) + ({rata_film:.3f})({w[1]:.3f})"
        f" + ({populer:.3f})({w[2]:.3f})\n"
        f"     = {skor:.3f}"
    )


def bagian_cari(R, film, user, w, k_mirip):
    """Isi tab Cari film. Memakai return (bukan st.stop) agar tab lain tetap jalan."""
    st.subheader("Langkah 1: beri bintang")
    mode = st.radio(
        "Siapa yang mau dicarikan film?",
        ["Aku sendiri", "Contoh dari survei"],
        horizontal=True,
    )

    lewati = None
    if mode == "Contoh dari survei":
        nama = st.selectbox("Pilih responden", user)
        lewati = user.index(nama)
        target = R[lewati].copy()
    else:
        nama = "Kamu"
        target = input_bintang(film)

    with st.expander("Lihat profil ratingmu dalam bentuk vektor"):
        st.dataframe(pd.DataFrame([target], columns=film, index=[nama]))
        st.caption("Sel kosong berarti belum ditonton (NaN), bukan 0.")

    # Validasi
    if not w:
        st.error("Bobot w belum tersedia. Periksa sub-tab SPL & OBE.")
        return
    dirating = int((~np.isnan(target)).sum())
    if dirating < 3:
        st.info("Beri bintang minimal 3 film dulu, ya, supaya seleramu terbaca. ⭐")
        return
    if dirating == len(film):
        st.info("Semua film sudah ditonton, jadi tidak ada lagi yang bisa disarankan.")
        return

    indeks, F, skor, mirip, pakai = rekomendasi(R, target, w, lewati, k_mirip)
    urutan = sorted(range(len(indeks)), key=lambda i: skor[i], reverse=True)

    st.subheader("Langkah 2: tonton salah satu dari ini 🎉")
    if not pakai:
        st.info(
            "Belum ada penonton berselera mirip (misalnya karena semua bintangmu "
            "sama). Saran di bawah bertumpu pada rata-rata dan popularitas film."
        )
    if abs(sum(w) - 1) > 0.01 or min(w) < 0:
        st.caption(
            "Catatan: bobot w saat ini tidak berjumlah 1 atau ada yang negatif, "
            "jadi skor bisa berada di luar skala 1-5."
        )

    kolom = st.columns(3)
    for peringkat, i in enumerate(urutan[:3]):
        j = indeks[i]
        nilai = [R[v, j] for v in pakai if not np.isnan(R[v, j])]
        if nilai:
            alasan = (
                f"{len(nilai)} penonton berselera mirip memberi rata-rata "
                f"{np.mean(nilai):.1f} ★"
            )
        else:
            alasan = (
                "Belum ditonton penonton berselera mirip. "
                f"Rata-rata semua penonton {F[i][1]:.1f} ★"
            )
        kolom[peringkat].markdown(
            f'<div class="poster p{peringkat + 1}">'
            f'<div style="font-size:2.6rem">{"🥇🥈🥉"[peringkat]}</div>'
            f"{gambar_poster(film[j], j, '150px')}"
            f'<div style="font-size:1.3rem;font-weight:700">{html.escape(film[j])}</div>'
            f'<div style="color:#ffc247;font-size:1.3rem">{skor[i]:.2f} / 5</div>'
            f"<p>{alasan}</p></div>",
            unsafe_allow_html=True,
        )

    terbaik = urutan[0]
    with st.expander("🔍 Bongkar hitungan"):
        st.markdown(f"**Peringkat 1: {film[indeks[terbaik]]}**")
        rincian_peringkat_satu(
            R, user, target, w, indeks[terbaik], F[terbaik], skor[terbaik],
            mirip, pakai,
        )

    with st.expander("📋 Lihat tabel dan grafik lengkap"):
        st.markdown("**Skor semua film kandidat**")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "film": film[indeks[i]],
                        "pred": F[i][0],
                        "rata_film": F[i][1],
                        "populer": F[i][2],
                        "skor": skor[i],
                    }
                    for i in urutan
                ]
            ).round(3),
            hide_index=True,
        )

        st.markdown("**Kemiripan seluruh responden**")
        st.bar_chart(pd.DataFrame({"kemiripan": mirip}, index=user), color="#ffc247")

        peringkat_mirip = sorted(range(len(user)), key=lambda v: mirip[v], reverse=True)
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "responden": user[v],
                        "kemiripan": round(mirip[v], 3),
                        "status": "dilewati (diri sendiri)" if v == lewati
                        else "dipakai" if v in pakai
                        else "tidak dipakai",
                    }
                    for v in peringkat_mirip
                ]
            ),
            hide_index=True,
        )


# ---------------------------------------------------------------------------
# Tab "Nonton bareng"
# ---------------------------------------------------------------------------
def lengkapi_rating(R, i, w, k_mirip):
    """Isi film yang belum ditonton responden i dengan prediksi ratingnya."""
    lengkap = R[i].copy()
    indeks, F, _, _, _ = rekomendasi(R, R[i], w, lewati=i, k=k_mirip)
    for j, fitur in zip(indeks, F):
        lengkap[j] = fitur[0]  # kolom pred
    return lengkap


def bagian_bareng(R, film, user, w, k_mirip):
    """Gabungkan selera dua penonton lewat kombinasi linier."""
    st.subheader("Cari film yang cocok untuk berdua")
    kiri, kanan = st.columns(2)
    a = kiri.selectbox("Penonton pertama", range(len(user)), index=0,
                       format_func=lambda i: user[i])
    b = kanan.selectbox("Penonton kedua", range(len(user)), index=1,
                        format_func=lambda i: user[i])
    t = st.slider("Porsi selera penonton pertama (t)", 0.0, 1.0, 0.5, 0.1)

    if not w or len(w) != 3 or not np.isfinite(w).all():
        st.error("Bobot w belum valid. Periksa sub-tab SPL & OBE.")
        return
    if a == b:
        st.caption("Kedua penonton sama, jadi hasilnya selera satu orang saja.")

    u = lengkapi_rating(R, a, w, k_mirip)
    v = lengkapi_rating(R, b, w, k_mirip)

    # g = [u v] . [t, 1-t]  ->  (n x 2)(2 x 1) = (n x 1)
    G = kali(transpose([u.tolist(), v.tolist()]), [[t], [1 - t]])
    g = [baris[0] for baris in G]

    st.latex(rf"g = t\,u + (1-t)\,v = {t:.1f}\,u + {1 - t:.1f}\,v")
    st.caption(
        f"u = rating {user[a]}, v = rating {user[b]}. Film yang belum ditonton "
        "diisi dengan prediksi."
    )

    st.metric("Kecocokan selera kalian", f"{cosine_terpusat(R[a], R[b]):.2f}")
    st.caption(
        "Dihitung dari rating asli pada film yang sama-sama ditonton. "
        "Rentang -1 (berlawanan) sampai 1 (sangat mirip)."
    )

    def keterangan(j):
        belum = [user[i] for i in dict.fromkeys([a, b]) if np.isnan(R[i, j])]
        return "belum ditonton " + " & ".join(belum) if belum else "sudah ditonton"

    urutan = sorted(range(len(film)), key=lambda j: g[j], reverse=True)

    st.subheader("Top 3 untuk ditonton bareng")
    for medali, kolom, j in zip("🥇🥈🥉", st.columns(3), urutan[:3]):
        kolom.markdown(gambar_poster(film[j], j, "130px"), unsafe_allow_html=True)
        kolom.metric(f"{medali} {film[j]}", f"{g[j]:.2f} ★", border=True)
        kolom.caption(keterangan(j))

    st.dataframe(
        pd.DataFrame(
            [
                {
                    "film": film[j],
                    f"penonton 1 ({user[a]})": u[j],
                    f"penonton 2 ({user[b]})": v[j],
                    "bareng": g[j],
                    "keterangan": keterangan(j),
                }
                for j in urutan
            ]
        ).round(2),
        hide_index=True,
    )


# ---------------------------------------------------------------------------
# Tab "Statistik"
# ---------------------------------------------------------------------------
NAMA_PENDEK = {  # label grafik agar tidak terpotong
    "Agak Laen: Menyala Pantiku! (2025)": "Menyala Pantiku",
    "Jumbo (2025)": "Jumbo",
    "3726 MDPL (2026)": "3726 MDPL",
    "KKN di Desa Penari (2022)": "KKN Desa Penari",
    "Agak Laen (2024)": "Agak Laen",
    "Ghost in the Cell (2026)": "Ghost in Cell",
    "Pengabdi Setan 2: Communion (2022)": "Pengabdi Setan 2",
    "Miracle in Cell No. 7 (2022)": "Miracle Cell 7",
    "Spider-Man: No Way Home (2021)": "Spider-Man NWH",
    "Avatar: The Way of Water (2022)": "Avatar 2",
}


def bagian_statistik(df):
    """Ringkasan dataset survei."""
    terisi = int(df.notna().sum().sum())

    kolom = st.columns(4)
    kolom[0].metric("Responden", len(df), border=True)
    kolom[1].metric("Film", len(df.columns), border=True)
    kolom[2].metric("Rating terisi", terisi, border=True)
    kolom[3].metric("Belum ditonton", df.size - terisi, border=True)

    ringkasan = pd.DataFrame(
        {"rata-rata": df.mean(), "jumlah penonton": df.count()}
    ).rename_axis("film")

    grafik = ringkasan.rename(index=NAMA_PENDEK)

    st.subheader("Rata-rata rating tiap film")
    st.bar_chart(grafik["rata-rata"], color="#ff4f8b", horizontal=True)

    st.subheader("Jumlah penonton tiap film")
    st.bar_chart(grafik["jumlah penonton"], color="#ffc247", horizontal=True)

    st.subheader("Ringkasan")
    st.dataframe(ringkasan.sort_values("rata-rata", ascending=False).round(2))


# ---------------------------------------------------------------------------
# Sub-tab "Cara kerja & uji"
# ---------------------------------------------------------------------------
def jalankan_uji():
    """Uji gauss_jordan dan determinan pada tiga skenario."""
    A_normal = [[5, 4, 3], [3, 5, 4], [4, 3, 5]]
    A_singular = [[5, 4, 3], [5, 4, 3], [4, 3, 5]]
    skenario = [
        ("a) Normal", A_normal, [4.3, 3.8, 3.9], "solusi tunggal", 36),
        ("b) Singular, b konsisten", A_singular, [4.3, 4.3, 3.9],
         "tak hingga banyak solusi", 0),
        ("c) Singular, b bertentangan", A_singular, [4.3, 3.8, 3.9],
         "tidak ada solusi", 0),
    ]

    hasil = []
    for nama, A, b, jenis_harapan, det_harapan in skenario:
        det = determinan(A)
        jenis, x, _ = gauss_jordan(A, b)
        lulus = jenis == jenis_harapan and abs(det - det_harapan) < 1e-9
        if x is not None:  # solusi yang dikembalikan harus memenuhi A.x = b
            Ax = [baris[0] for baris in kali(A, [[v] for v in x])]
            lulus = lulus and max(abs(p - q) for p, q in zip(Ax, b)) < 1e-9
        hasil.append(
            {
                "skenario": nama,
                "det(A)": round(det, 4) + 0.0,
                "jenis solusi": jenis,
                "x": "-" if x is None else ", ".join(f"{v:.4f}" for v in x),
                "status": "✅ lulus" if lulus else "❌ gagal",
            }
        )
    return hasil


def bagian_cara_kerja():
    """Rangkuman rumus, uji otomatis, dan batasan."""
    st.subheader("Alur perhitungan")

    st.markdown("**1. Matriks rating** (15 responden × 10 film, kosong = NaN)")
    st.latex(r"R = [r_{vj}] \in \mathbb{R}^{15 \times 10}")

    st.markdown("**2. Centered cosine similarity** pada film irisan $I$ (minimal 2)")
    st.latex(
        r"sim(u,v) = \frac{\sum_{j \in I} (r_{uj}-\bar r_u^{I})(r_{vj}-\bar r_v^{I})}"
        r"{\sqrt{\sum_{j \in I} (r_{uj}-\bar r_u^{I})^2}\,"
        r"\sqrt{\sum_{j \in I} (r_{vj}-\bar r_v^{I})^2}}"
    )

    st.markdown("**3. Prediksi rating** dari tetangga $N$, dibatasi 1 sampai 5")
    st.latex(
        r"pred_{uj} = \bar r_u + \frac{\sum_{v \in N} sim(u,v)\,(r_{vj}-\bar r_v)}"
        r"{\sum_{v \in N} sim(u,v)}"
    )

    st.markdown("**4. Bobot kriteria** dari SPL, diselesaikan dengan Gauss-Jordan")
    st.latex(r"A \cdot w = b")

    st.markdown("**5. Skor akhir**, dengan kolom F = [pred, rata-rata film, populer]")
    st.latex(r"skor = F \cdot w")

    st.subheader("Uji otomatis")
    st.dataframe(pd.DataFrame(jalankan_uji()), hide_index=True)

    x_numpy = np.linalg.solve(
        np.array([[5, 4, 3], [3, 5, 4], [4, 3, 5]], dtype=float),
        np.array([4.3, 3.8, 3.9]),
    )
    st.write(
        "Pembanding kasus normal, `np.linalg.solve`: "
        + ", ".join(f"{v:.4f}" for v in x_numpy)
    )

    st.subheader("Batasan")
    st.markdown(
        "- Data hanya 15 responden, sehingga hasilnya belum bisa digeneralisasi.\n"
        "- Target `b` pada SPL adalah asumsi skenario, bukan data survei.\n"
        "- Kolom genre pada survei belum dipakai."
    )


# ---------------------------------------------------------------------------
# Sub-tab "Matriks"
# ---------------------------------------------------------------------------
WARNA_RATING = {1: "#3b2057", 2: "#5b2a7a", 3: "#8e3f8f", 4: "#d6507f", 5: "#ffc247"}


def tabel_gradasi(M, label_baris, label_kolom):
    """Tabel HTML berwarna sesuai rating; NaN ditampilkan sebagai tanda –."""
    gaya = "padding:6px 8px;text-align:center;border:1px solid #160a24"
    kepala = "".join(
        f'<th style="{gaya}">{html.escape(str(k))}</th>' for k in label_kolom
    )
    isi = []
    for label, baris in zip(label_baris, M):
        sel = []
        for v in baris:
            if np.isnan(v):
                sel.append(f'<td style="{gaya}">–</td>')
                continue
            latar = WARNA_RATING[min(5, max(1, int(round(v))))]
            huruf = "#2b1035" if latar == "#ffc247" else "#ffffff"
            sel.append(
                f'<td style="{gaya};background:{latar};color:{huruf}">{v:g}</td>'
            )
        isi.append(
            f'<tr><th style="{gaya}">{html.escape(str(label))}</th>{"".join(sel)}</tr>'
        )
    return (
        '<div style="overflow-x:auto"><table style="width:100%;border-collapse:collapse">'
        f'<tr><th style="{gaya}"></th>{kepala}</tr>{"".join(isi)}</table></div>'
    )


def bagian_matriks(R, film, user):
    """Matriks rating, transpose, dan operasi dasar pada submatriks."""
    kode = [f"F{j + 1}" for j in range(len(film))]

    st.subheader(f"Matriks rating R ({len(user)}×{len(film)})")
    st.markdown(tabel_gradasi(R.tolist(), user, kode), unsafe_allow_html=True)
    st.caption(" · ".join(f"{k} = {judul}" for k, judul in zip(kode, film)))

    st.subheader(f"Transpose Rᵀ ({len(film)}×{len(user)})")
    st.markdown(
        tabel_gradasi(transpose(R.tolist()), kode, user), unsafe_allow_html=True
    )

    st.subheader("Operasi pada submatriks S")
    st.write(f"S diambil dari baris {user[0]}-{user[1]} dan kolom F1-F2.")
    S = R[:2, :2].tolist()
    if np.isnan(S).any():
        st.warning("S memuat NaN, jadi operasinya tidak bisa dihitung.")
        return

    def tampil(judul, M):
        st.markdown(f"**{judul}**")
        st.text(
            "\n".join("[ " + " ".join(f"{v:6g}" for v in baris) + " ]" for baris in M)
        )

    kiri, tengah = st.columns(2)
    with kiri:
        tampil("S", S)
        tampil("S + S", [[a + b for a, b in zip(p, q)] for p, q in zip(S, S)])
    with tengah:
        tampil("2 · S", [[2 * a for a in baris] for baris in S])
        tampil("S · Sᵀ", kali(S, transpose(S)))
    st.write(f"det(S) = **{determinan(S):g}**")


# ---------------------------------------------------------------------------
# Sub-tab "Eigen"
# ---------------------------------------------------------------------------
def kovarians(X):
    """Matriks kovarians sampel: C = Xpusatᵀ · Xpusat / (n - 1)."""
    n = len(X)
    rata = [sum(kolom) / n for kolom in transpose(X)]
    pusat = [[v - m for v, m in zip(baris, rata)] for baris in X]
    return [[v / (n - 1) for v in baris] for baris in kali(transpose(pusat), pusat)]


def bagian_eigen(R, film):
    """Eigenvalue dominan dari kovarians rating tiga film."""
    st.subheader("Eigenvalue dominan matriks kovarians")
    pilihan = st.multiselect(
        "Pilih tepat 3 film",
        range(len(film)),
        default=[0, 6, 9],
        format_func=lambda j: film[j],
        max_selections=3,
    )
    if len(pilihan) != 3:
        st.info("Pilih tepat 3 film untuk melihat hasilnya.")
        return

    data = R[:, pilihan]
    X = data[~np.isnan(data).any(axis=1)].tolist()
    if len(X) < 2:
        st.warning("Responden yang menonton ketiga film ini kurang dari 2.")
        return
    st.caption(f"{len(X)} responden menonton ketiga film tersebut.")

    C = kovarians(X)
    nilai, v = power_iteration(C)
    Av = [baris[0] for baris in kali(C, [[a] for a in v])]
    lv = [nilai * a for a in v]
    galat = max(abs(p - q) for p, q in zip(Av, lv))

    nama = [film[j] for j in pilihan]
    st.markdown("**Matriks kovarians C**")
    st.dataframe(pd.DataFrame(C, index=nama, columns=nama).round(4))
    st.write(f"λ dominan = **{nilai:.6f}**")
    st.dataframe(
        pd.DataFrame({"v": v, "A·v": Av, "λ·v": lv}, index=nama).round(6)
    )
    st.caption("Di sini A adalah matriks kovarians C.")
    st.write(f"Galat maksimum |A·v − λ·v| = {galat:.2e}")
    st.write(f"Pembanding `np.linalg.eigvalsh(C)[-1]` = {np.linalg.eigvalsh(C)[-1]:.6f}")
    if galat > 1e-6:
        st.warning(
            "Galat masih besar: dua eigenvalue terbesar terlalu berdekatan "
            "sehingga power iteration lambat konvergen."
        )


# ---------------------------------------------------------------------------
# Tampilan: tema bioskop retro
# ---------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Limelight&display=swap');

/* Latar ungu gelap sinematik */
.stApp {
    background:
        radial-gradient(circle at 12% 8%, #5b1f6e 0%, transparent 45%),
        radial-gradient(circle at 90% 85%, #7a1f4d 0%, transparent 45%),
        #160a24;
    background-attachment: fixed;
    color: #f6ecff;
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { background: #1f0d31; }

/* Papan marquee */
.marquee {
    background: #2b1035;
    border: 6px dotted #ffc247;
    border-radius: 18px;
    padding: 1.4rem 1rem;
    margin-bottom: 1.2rem;
    text-align: center;
    box-shadow: 0 0 28px rgba(255, 194, 71, 0.25);
}
.marquee .judul {
    font-family: 'Limelight', cursive;
    font-size: clamp(2.2rem, 7vw, 4rem);
    line-height: 1.15;
    color: #ffc247;
    text-shadow: 0 0 14px rgba(255, 194, 71, 0.6);
}
.marquee .subjudul { color: #f6ecff; margin-top: 0.4rem; }

/* Kartu poster peringkat: .p1 emas, .p2 perak, .p3 perunggu */
.poster {
    background: linear-gradient(160deg, #3a1650, #2b1035);
    border: 2px solid #7a4a8c;
    border-radius: 14px;
    padding: 1.2rem 1rem;
    min-height: 220px;
    margin-bottom: 1rem;
    text-align: center;
    color: #f6ecff;
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.45);
}
.p1 { border-color: #ffc247; box-shadow: 0 0 24px rgba(255, 194, 71, 0.45); }
.p2 { border-color: #d5d9e0; }
.p3 { border-color: #cd8a52; }

/* Tombol pills yang aktif berwarna emas (selektor versi baru dan lama) */
button[data-variant="pills"][data-selected="true"],
[data-testid="stBaseButton-pillsActive"] {
    background: #ffc247 !important;
    border-color: #ffc247 !important;
}
button[data-variant="pills"][data-selected="true"] *,
[data-testid="stBaseButton-pillsActive"] * { color: #2b1035 !important; }

/* Huruf monospace agar kolom matriks di st.text sejajar */
[data-testid="stText"], [data-testid="stText"] * {
    font-family: monospace !important;
    white-space: pre;
}
[data-testid="stText"] { overflow-x: auto; }

/* Judul film panjang di st.metric boleh turun baris */
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {
    white-space: normal !important;
    overflow: visible !important;
}

/* Daftar tab di tengah */
[data-baseweb="tab-list"], [role="tablist"] { justify-content: center; }
</style>
"""

HEADER = """
<div class="marquee">
    <div class="judul">CineMatch</div>
    <div class="subjudul">Beri bintang pada film yang pernah kamu tonton,
    lalu lihat film yang cocok untukmu</div>
</div>
"""


def main():
    # Harus menjadi perintah Streamlit pertama
    st.set_page_config(
        page_title="CineMatch",
        page_icon="🎬",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(HEADER, unsafe_allow_html=True)

    # Data: R = matriks rating, film = nama kolom, user = id responden
    df = muat_data()
    R = df.to_numpy(dtype=float)
    film = df.columns.tolist()
    user = df.index.tolist()
    pertahankan_rating(len(film))

    k_mirip = st.sidebar.slider("Jumlah penonton mirip yang dipakai", 1, 15, 15)
    st.sidebar.caption(
        "Batas maksimal responden berselera mirip yang dipakai untuk menebak "
        "ratingmu. Hanya yang kemiripannya positif yang dihitung."
    )

    tab_cari, tab_bareng, tab_statistik, tab_hitung = st.tabs(
        ["🍿 Cari film", "👯 Nonton bareng", "📊 Statistik", "🧮 Perhitungan"]
    )

    # Urutan pengisian sengaja tidak sama dengan urutan tab: w dihitung di
    # sub-tab SPL, jadi harus diisi sebelum "Cari film" dan "Nonton bareng".
    with tab_statistik:
        bagian_statistik(df)

    with tab_hitung:
        st.info(
            "Bagian ini berisi rumus dan hitungan matriks "
            "untuk penjelasan ke dosen."
        )
        sub_uji, sub_matriks, sub_spl, sub_eigen = st.tabs(
            ["Cara kerja & uji", "Matriks", "SPL & OBE", "Eigen"]
        )
        with sub_uji:
            bagian_cara_kerja()
        with sub_matriks:
            bagian_matriks(R, film, user)
        with sub_eigen:
            bagian_eigen(R, film)
        with sub_spl:
            w = bagian_spl()  # bobot [prediksi, rata-rata, populer]

    if kunci_tmdb():
        st.caption(
            "Poster dari TMDB. This product uses the TMDB API "
            "but is not endorsed or certified by TMDB."
        )

    with tab_cari:
        bagian_cari(R, film, user, w, k_mirip)

    with tab_bareng:
        bagian_bareng(R, film, user, w, k_mirip)


if __name__ == "__main__":
    main()