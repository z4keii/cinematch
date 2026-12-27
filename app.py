"""CineMatch: rekomendasi film dengan Aljabar Matriks."""
from pathlib import Path
from html import escape
import numpy as np
import pandas as pd
import streamlit as st

# ================= ALGORITMA MANUAL =================
def transpose(A):
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]

def kali(A, B):
    """Perkalian matriks: C[i][j] = jumlah A[i][k] * B[k][j]."""
    if len(A[0]) != len(B):
        raise ValueError("Ordo matriks tidak cocok")
    return [[sum(A[i][k] * B[k][j] for k in range(len(B)))
             for j in range(len(B[0]))] for i in range(len(A))]

def determinan(A):
    """Ekspansi kofaktor sepanjang baris pertama."""
    if len(A) == 1:
        return A[0][0]
    total = 0
    for j in range(len(A)):
        minor = [baris[:j] + baris[j + 1:] for baris in A[1:]]
        total += (-1) ** j * A[0][j] * determinan(minor)
    return total

def gauss_jordan(A, b):
    """OBE pada [A|b] sampai RREF. Hasil: (jenis solusi, x, langkah)."""
    M = [[float(v) for v in baris] + [float(b[i])] for i, baris in enumerate(A)]
    m, n = len(M), len(A[0])
    langkah = [("Matriks augmented awal", np.array(M))]
    r = 0
    for c in range(n):
        if r == m:
            break
        p = max(range(r, m), key=lambda i: abs(M[i][c]))
        if abs(M[p][c]) < 1e-10:
            continue
        if p != r:
            M[r], M[p] = M[p], M[r]
            langkah.append((f"Tukar B{r+1} dengan B{p+1}", np.array(M)))
        pivot = M[r][c]
        M[r] = [v / pivot for v in M[r]]
        langkah.append((f"B{r+1} = B{r+1} / ({pivot:.4f})", np.array(M)))
        for i in range(m):
            f = M[i][c]
            if i != r and abs(f) > 1e-10:
                M[i] = [a - f * p_ for a, p_ in zip(M[i], M[r])]
                langkah.append((f"B{i+1} = B{i+1} - ({f:.4f}) B{r+1}", np.array(M)))
        r += 1
    if any(all(abs(v) < 1e-9 for v in row[:n]) and abs(row[n]) > 1e-9 for row in M):
        return "tidak ada solusi", None, langkah
    if r < n:
        return "tak hingga banyak solusi", None, langkah
    return "solusi tunggal", [M[i][n] for i in range(n)], langkah

def cosine_terpusat(u, v):
    """Cosine similarity pada film yang sama-sama dirating, dikurangi rata-rata."""
    sama = ~np.isnan(u) & ~np.isnan(v)
    if sama.sum() < 2:
        return 0.0
    a = u[sama] - u[sama].mean()
    b = v[sama] - v[sama].mean()
    penyebut = sum(a * a) ** 0.5 * sum(b * b) ** 0.5
    return 0.0 if penyebut == 0 else float(sum(a * b) / penyebut)

def power_iteration(A, iterasi=500):
    """Eigenvalue dominan dan eigenvector-nya."""
    v = [[1.0]] + [[0.5 / (i + 1)] for i in range(len(A) - 1)]
    for _ in range(iterasi):
        w = kali(A, v)
        norma = sum(x[0] ** 2 for x in w) ** 0.5
        if norma == 0:
            return 0.0, v
        v = [[x[0] / norma] for x in w]
    Av = kali(A, v)
    lam = sum(v[i][0] * Av[i][0] for i in range(len(v))) / sum(x[0] ** 2 for x in v)
    return lam, v

# ================= MESIN REKOMENDASI =================
def rekomendasi(R, target, w, lewati=None, k=15):
    """Fitur tiap film: [prediksi tetangga, rata-rata, popularitas]; skor = F.w"""
    rata_u = np.nanmean(target)
    mirip = [cosine_terpusat(target, R[i]) if i != lewati else 0 for i in range(len(R))]
    teratas = sorted(range(len(R)), key=lambda i: mirip[i], reverse=True)[:k]
    pakai = [m if i in teratas and m > 0 else 0 for i, m in enumerate(mirip)]
    indeks, F = [], []
    for j in np.where(np.isnan(target))[0]:
        atas = bawah = 0.0
        for i, s in enumerate(pakai):
            if s > 0 and not np.isnan(R[i, j]):
                atas += s * (R[i, j] - np.nanmean(R[i]))
                bawah += s
        rata_film = np.nanmean(R[:, j])
        pred = float(np.clip(rata_u + atas / bawah, 1, 5)) if bawah else rata_film
        populer = 5 * np.sum(~np.isnan(R[:, j])) / len(R)
        indeks.append(j)
        F.append([float(pred), float(rata_film), float(populer)])
    skor = [x[0] for x in kali(F, [[v] for v in w])] if F else []
    return indeks, F, skor, mirip, pakai

# ================= TAMPILAN =================
st.set_page_config(page_title="CineMatch", page_icon="🎬", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Limelight&display=swap');
.marquee{background:#2b1035;border:5px dotted #ffc247;border-radius:18px;padding:14px;text-align:center}
.marquee h1{font-family:'Limelight',Georgia,serif;color:#ffc247;margin:0;font-size:clamp(2.2rem,7vw,4rem)}
.marquee p{color:#fff;margin:6px 0 0}
.tiket{display:flex;background:#fff4d6;color:#2b1035;border-radius:14px;margin:12px 0;overflow:hidden}
.nomor{background:#b3243b;color:#fff;font:2rem 'Limelight',serif;padding:18px 22px;border-right:4px dashed #fff4d6;display:flex;align-items:center}
.isi{padding:14px 20px;flex:1}.isi b{font-size:1.15rem}
.bar{background:#e8d6a8;border-radius:9px;height:9px;margin-top:8px}
.bar div{background:#b3243b;border-radius:9px;height:9px}
.stTabs [data-baseweb="tab"]{font-size:1.05rem;padding:8px 18px}
.stApp{background:radial-gradient(circle at 15% 0%,#5b1f6e 0,transparent 45%),radial-gradient(circle at 90% 10%,#7a1f4d 0,transparent 40%),#160a24}
[data-testid="stHeader"]{background:transparent}
.marquee{box-shadow:0 0 35px #ffc24766}
.stTabs [data-baseweb="tab-list"]{justify-content:center}
[class*="st-key-r"] [data-testid="stWidgetLabel"] p{font-weight:700;font-size:1.02rem}
.poster{border-radius:20px;padding:22px 16px;text-align:center;min-height:270px;margin-bottom:14px;border:2px solid #ffffff40}
.p1{background:linear-gradient(160deg,#ff4f8b,#6a1b9a)}
.p2{background:linear-gradient(160deg,#7b5cff,#1b2a78)}
.p3{background:linear-gradient(160deg,#c4581c,#6e1836)}
.poster .medali{font-size:3rem}.poster h4{color:#fff;min-height:70px}
.poster .angka{font:3rem 'Limelight',serif;color:#ffe29a}
[data-testid="stBaseButton-pillsActive"]{background:#ffc247!important;border-color:#ffc247!important}
[data-testid="stBaseButton-pillsActive"] p{color:#2b1035!important;font-weight:700}
[data-testid="stBaseButton-pills"]:hover{border-color:#ffc247}
.alasan{margin-top:10px;font-size:.92rem;color:#fff}
</style>
<div class="marquee"><h1>CineMatch</h1>
<p>Beri bintang pada film yang pernah kamu tonton, lalu lihat film yang cocok untukmu</p></div>""",
            unsafe_allow_html=True)

data = pd.read_csv(Path(__file__).parent / "dataset_anonim.csv", index_col="user")
R = data.to_numpy(dtype=float)
film, user = list(data.columns), list(data.index)

k_mirip = st.sidebar.slider("Jumlah penonton mirip yang dipakai", 1, 15, 15)
st.sidebar.caption("Makin kecil, makin hanya selera terdekat yang didengar.")

t1, t7, t5, hitung = st.tabs(["🍿 Cari film", "👯 Nonton bareng", "📊 Statistik",
                              "🧮 Perhitungan"])
with hitung:
    st.info("Bagian ini berisi rumus dan hitungan matriks, untuk penjelasan ke dosen.")
    t6, t2, t3, t4 = st.tabs(["Cara kerja & uji", "Matriks", "SPL & OBE", "Eigen"])

with t3:
    st.subheader("Mencari bobot kriteria: A·w = b")
    st.write("Kolom A: prediksi kemiripan, rata-rata film, popularitas. "
             "b adalah skor target. Keduanya contoh skenario (asumsi), bukan data survei.")
    awal = pd.DataFrame([[5, 4, 3, 4.3], [3, 5, 4, 3.8], [4, 3, 5, 3.9]],
                        columns=["prediksi", "rata-rata", "populer", "b"], dtype=float)
    spl = st.data_editor(awal).to_numpy(dtype=float)
    if np.isnan(spl).any():
        st.error("Semua sel harus diisi.")
        st.stop()
    A, b = spl[:, :3].tolist(), spl[:, 3].tolist()
    det = determinan(A)
    st.write(f"det(A) = **{det:.4f}** → {'singular' if abs(det) < 1e-9 else 'non-singular'}")
    jenis, w, langkah = gauss_jordan(A, b)
    st.write("Jenis solusi:", jenis)
    for nama, M in langkah:
        st.text(nama + "\n" + str(np.round(M, 4)))
    if w:
        st.success(f"w = {np.round(w, 4).tolist()} | jumlah = {sum(w):.4f}")
        if min(w) < 0:
            st.warning("Ada bobot negatif, sehingga sulit ditafsirkan.")

with t1:
    st.subheader("Langkah 1: beri bintang")
    mode = st.radio("Siapa yang mau dicarikan film?", ["Aku sendiri", "Contoh dari survei"], horizontal=True)
    if mode == "Contoh dari survei":
        nama = st.selectbox("Pilih responden", user)
        lewati = user.index(nama)
        target = R[lewati].copy()
    else:
        lewati = None
        st.write("Pilih minimal 3 film. 1 ★ = tidak suka, 5 ★ = sangat suka. Belum nonton? Lewati saja.")
        kolom = st.columns(2)
        isi = []
        for j, f in enumerate(film):
            with kolom[j % 2].container(border=True):
                ikon = ["😂", "🐘", "⛰️", "👻", "🤣", "🔒", "🕯️", "🥹", "🕷️", "🌊"][j]
                isi.append(st.pills(f"{ikon} {f}", [1, 2, 3, 4, 5], format_func=lambda x: f"{x} ★", key=f"r{j}"))
        target = np.array([np.nan if x is None else float(x) for x in isi])
        st.progress(sum(x is not None for x in isi) / len(film),
                    text=f"{sum(x is not None for x in isi)} dari {len(film)} film dirating")
    with st.expander("Lihat profil ratingmu dalam bentuk vektor"):
        st.dataframe(pd.DataFrame([target], columns=film))
    if not w:
        st.error("Bobot belum bisa dihitung. Perbaiki SPL di tab SPL & OBE.")
    elif np.sum(~np.isnan(target)) < 3:
        st.info("👆 Beri bintang minimal 3 film, hasilnya langsung muncul di sini.")
    else:
        indeks, F, skor, mirip, pakai = rekomendasi(R, target, w, lewati, k_mirip)
        if not indeks:
            st.info("Penonton ini sudah menonton semua film. Pilih orang lain atau 'Aku sendiri'.")
        else:
            hasil = pd.DataFrame(F, columns=["prediksi", "rata-rata", "populer"],
                                 index=[film[j] for j in indeks])
            hasil["skor"] = skor
            st.subheader("Langkah 2: tonton salah satu dari ini 🎉")
            top = hasil.sort_values("skor", ascending=False).head(3)
            kartu = st.columns(3)
            for n, (judul, baris) in enumerate(top.iterrows()):
                j = film.index(judul)
                nilai = [R[i, j] for i, m in enumerate(pakai) if m > 0 and not np.isnan(R[i, j])]
                alasan = (f"{len(nilai)} penonton berselera mirip memberi rata-rata {np.mean(nilai):.1f} ★"
                          if nilai else "Belum ada penonton mirip, jadi memakai rata-rata semua penonton")
                kartu[n].markdown(
                    f'<div class="poster p{n+1}"><div class="medali">{"🥇🥈🥉"[n]}</div>'
                    f'<h4>{escape(judul)}</h4><div class="angka">{baris["skor"]:.2f}</div>'
                    f'skor dari 5<div class="alasan">{alasan}</div></div>', unsafe_allow_html=True)
            if len(indeks) < 3:
                st.caption(f"Hanya {len(indeks)} film yang belum ditonton.")
            juara = top.index[0]
            j = film.index(juara)
            with st.expander(f"🔍 Bongkar hitungan: kenapa {juara} mendapat skor itu?"):
                rinci = [{"penonton": user[i], "kemiripan": m, "ratingnya": R[i, j],
                          "rata-ratanya": np.nanmean(R[i]),
                          "sumbangan": m * (R[i, j] - np.nanmean(R[i]))}
                         for i, m in enumerate(pakai) if m > 0 and not np.isnan(R[i, j])]
                if rinci:
                    t = pd.DataFrame(rinci)
                    st.dataframe(t.round(3), hide_index=True)
                    st.write(f"Prediksi = {np.nanmean(target):.3f} + ({t['sumbangan'].sum():.3f} / "
                             f"{t['kemiripan'].sum():.3f}), dibatasi 1 sampai 5")
                f = hasil.loc[juara]
                st.write(f"Skor = {w[0]:.2f} × {f['prediksi']:.3f} + {w[1]:.2f} × "
                         f"{f['rata-rata']:.3f} + {w[2]:.2f} × {f['populer']:.3f} = **{f['skor']:.3f}**")

            with st.expander("📋 Lihat tabel dan grafik lengkap"):
                st.write("Langkah: skor = F · w, dengan w =", np.round(w, 3).tolist())
                st.dataframe(hasil.round(3))
                st.subheader("Seberapa mirip seleramu dengan responden?")
                st.bar_chart(pd.DataFrame({"kemiripan": mirip}, index=user), color="#ffc247")
                st.caption("Cosine similarity terpusat: mendekati 1 berarti mirip, negatif berarti berlawanan.")
                st.dataframe(pd.DataFrame({"kemiripan": mirip}, index=user)
                             .sort_values("kemiripan", ascending=False).round(3))

with t2:
    st.write(f"Matriks R berordo {R.shape[0]}×{R.shape[1]} (kosong = belum menonton)")
    warna = {1: "#3b2057", 2: "#5b2a7a", 3: "#8e3f8f", 4: "#d6507f", 5: "#ffc247"}
    tabel = "<table style='width:100%;text-align:center'><tr><th></th>"
    tabel += "".join(f"<th>F{j+1}</th>" for j in range(len(film))) + "</tr>"
    for i, u in enumerate(user):
        tabel += f"<tr><th>{u}</th>" + "".join(
            "<td>–</td>" if np.isnan(x) else
            f"<td style='background:{warna[int(x)]};color:{'#2b1035' if x == 5 else '#fff'}'>{int(x)}</td>"
            for x in R[i]) + "</tr>"
    st.markdown(tabel + "</table>", unsafe_allow_html=True)
    st.caption(" | ".join(f"F{j+1} = {f}" for j, f in enumerate(film)))
    st.write("Transpose Rᵀ")
    st.dataframe(pd.DataFrame(transpose(R.tolist()), index=film, columns=user))
    S = [[R[0, 0], R[0, 1]], [R[1, 0], R[1, 1]]]
    st.write("Contoh submatriks S (U01–U02, 2 film pertama):", np.array(S))
    st.write("S + S:", np.array(S) + np.array(S))
    st.write("2 × S:", 2 * np.array(S))
    st.write("S · Sᵀ (manual):", np.array(kali(S, transpose(S))))
    st.write(f"det(S) = {determinan(S):.4f} (hanya sifat matriks, bukan skor kualitas)")

with t4:
    st.write("Modul eksplorasi: matriks kovarians 3 film.")
    pilih = st.multiselect("Pilih 3 film", film, default=[film[0], film[6], film[9]],
                           max_selections=3)
    if len(pilih) == 3:
        X = data[pilih].dropna().to_numpy(dtype=float)
        Z = (X - X.mean(axis=0)).tolist()
        C = [[v / (len(X) - 1) for v in row] for row in kali(transpose(Z), Z)]
        lam, v = power_iteration(C)
        st.write("C =", np.array(C))
        st.write(f"λ dominan = {lam:.5f}")
        st.write("v =", np.array(v))
        st.write("A·v =", np.array(kali(C, v)))
        st.write("λ·v =", lam * np.array(v))
        galat = np.abs(np.array(kali(C, v)) - lam * np.array(v)).max()
        st.write(f"Galat maksimum = {galat:.2e}")
        st.write("Pembanding NumPy (λ terbesar):", float(np.linalg.eigvalsh(C)[-1]))

with t5:
    st.subheader("Ringkasan data survei")
    k = st.columns(4)
    k[0].metric("Responden", R.shape[0])
    k[1].metric("Film", R.shape[1])
    k[2].metric("Rating terisi", int((~np.isnan(R)).sum()))
    k[3].metric("Belum ditonton", int(np.isnan(R).sum()))
    ringkas = pd.DataFrame({"rata-rata": data.mean(), "jumlah penonton": data.count()})
    st.write("Rata-rata rating tiap film")
    st.bar_chart(ringkas["rata-rata"], horizontal=True, color="#ff4f8b")
    st.write("Jumlah penonton tiap film")
    st.bar_chart(ringkas["jumlah penonton"], horizontal=True, color="#ffc247")
    st.dataframe(ringkas.sort_values("rata-rata", ascending=False).round(2))

with t6:
    st.subheader("Alur perhitungan")
    st.markdown("**1. Matriks rating** berordo 15×10. Sel kosong berarti belum menonton, bukan 0.")
    st.markdown("**2. Kemiripan** dihitung pada film yang sama-sama dirating:")
    st.latex(r"sim(u,v)=\frac{(u-\bar u)\cdot(v-\bar v)}{\|u-\bar u\|\,\|v-\bar v\|}")
    st.markdown("**3. Prediksi rating** dari penonton yang kemiripannya positif:")
    st.latex(r"\hat r_{u,j}=\bar r_u+\frac{\sum_v sim(u,v)\,(r_{v,j}-\bar r_v)}{\sum_v sim(u,v)}")
    st.markdown("**4. Bobot** dicari dari SPL dengan Gauss-Jordan, lalu "
                "**5. transformasi linier** dari 3 fitur menjadi 1 skor:")
    st.latex(r"A\mathbf w=\mathbf b,\qquad \mathbf{skor}=F\,\mathbf w")

    st.subheader("Uji kasus SPL")
    dasar = [[5, 4, 3], [3, 5, 4], [4, 3, 5]]
    kembar = [dasar[0], dasar[0], dasar[2]]
    for nama, A_uji, b_uji in [("Normal", dasar, [4.3, 3.8, 3.9]),
                               ("Singular, b konsisten", kembar, [4.3, 4.3, 3.9]),
                               ("Singular, b bertentangan", kembar, [4.3, 3.8, 3.9])]:
        jenis_uji, x, _ = gauss_jordan(A_uji, b_uji)
        hasil_x = f", w = {np.round(x, 4).tolist()}" if x else ""
        st.write(f"**{nama}**: det = {determinan(A_uji):.2f}, {jenis_uji}{hasil_x}")
    st.write("Pembanding NumPy untuk kasus normal:",
             np.round(np.linalg.solve(dasar, [4.3, 3.8, 3.9]), 4))

    st.subheader("Batasan")
    st.write("Data hanya 15 responden. Target b adalah asumsi skenario. "
             "Kolom genre pada survei belum dipakai.")

with t7:
    st.subheader("Mau nonton berdua? Cari film yang pas untuk dua selera")
    c1, c2 = st.columns(2)
    a1 = c1.selectbox("Penonton pertama", user, index=0)
    a2 = c2.selectbox("Penonton kedua", user, index=1)
    porsi = st.slider("Porsi selera penonton pertama", 0.0, 1.0, 0.5, 0.1)
    if not w:
        st.error("Perbaiki dulu SPL di tab SPL & OBE.")
    else:
        lengkap = []
        for nama in (a1, a2):
            i = user.index(nama)
            v = R[i].copy()
            idx, Fx, *_ = rekomendasi(R, R[i], w, i, k_mirip)
            for jj, fitur in zip(idx, Fx):
                v[jj] = fitur[0]
            lengkap.append(v)
        bareng = porsi * lengkap[0] + (1 - porsi) * lengkap[1]
        st.latex(r"\mathbf g = t\,\mathbf u + (1-t)\,\mathbf v")
        st.metric("Kecocokan selera kalian",
                  f"{cosine_terpusat(R[user.index(a1)], R[user.index(a2)]):.2f}")
        urut = pd.DataFrame({a1: lengkap[0], a2: lengkap[1], "bareng": bareng},
                            index=film).sort_values("bareng", ascending=False)
        for kol, ikon, (judul, baris) in zip(st.columns(3), "🥇🥈🥉", urut.head(3).iterrows()):
            kol.metric(f"{ikon} {judul}", f"{baris['bareng']:.2f}")
        st.dataframe(urut.round(2))
        st.caption("Termasuk film yang sudah ditonton. Nilai yang belum ditonton adalah prediksi.")