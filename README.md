# Simulasi Rute Kurir Pengantar Paket Cerdas

Proyek **Tugas Besar Praktikum Kecerdasan Buatan** (Karya Bebas: Membangun Sistem Agen Cerdas Terpadu) dengan tema **Kurir Pengantar Paket di Kota**.

**Identitas:** Fahmi Nuril Hasani • NIM `101102400024` • Kelas `CE-07-02`  
**Institusi:** Program Studi Teknik Komputer, Fakultas Teknik Elektro, Telkom University Surabaya (2026)

## Modul yang Digunakan
1. **Pencarian Jalur (Pathfinding)** — ditulis mandiri:
   - **A\*** dengan heuristik `Manhattan * biaya_langkah_minimum` (*admissible* pada grid 4 arah).
   - **Breadth-First Search (BFS)** (pembanding langkah minimum tak berbobot).
   - **Greedy Best-First Search** (pembanding berbasis heuristik murni).
   - Verifikasi otomatis menggunakan **NetworkX** (hanya untuk memeriksa hasil).
2. **Logika Fuzzy (Mamdani)** — ditulis mandiri:
   - 2 Masukan: **Urgensi Pengiriman (0–100)** dan **Kepadatan Lalu Lintas (0–100)** (masing-masing 3 himpunan).
   - 1 Keluaran: **Skor Prioritas Pengiriman (0–100)** (3 himpunan).
   - 9 aturan lengkap (`3 × 3`) dengan defuzzifikasi *centroid*.
3. **Genetic Algorithm (GA)** — ditulis mandiri:
   - Kromosom permutasi 8 tujuan pengiriman (`P1`–`P8`), *Tournament Selection*, *Order Crossover (OX1)*, mutasi gabungan *Swap / Inversion*, dan *Elitism*.
   - Fungsi objektif menggabungkan total biaya jalur + penalti keterlambatan berbasis skor prioritas Fuzzy.
   - Dilengkapi pembanding **Brute Force** (`8! = 40.320` permutasi).

## Struktur Berkas
- `app.py` — Aplikasi web interaktif berbasis **Streamlit** (Opsi A).
- `index.html` — Halaman web statis + simulator interaktif browser (Canvas 2D + JS) untuk **GitHub Pages** (Opsi B).
- `main.py` — Program utama (GUI Tkinter, CLI, dan runner eksperimen).
- `gui.py` — Antarmuka visual desktop Tkinter + Matplotlib.
- `config.json` — Konfigurasi peta kota `20×20`, titik depo, 8 alamat paket, dan parameter GA/Fuzzy.
- `environment.py` — Pembaca konfigurasi dan model grid berbobot (`0` gedung, `1` lancar, `3` macet, `5` rusak/banjir).
- `pathfinding.py` — Implementasi mandiri BFS, Greedy Best-First Search, A\*, dan verifikasi NetworkX.
- `fuzzy_logic.py` — Implementasi sistem inferensi Fuzzy Mamdani + grafik fungsi keanggotaan.
- `genetic_algorithm.py` — Implementasi mandiri Genetic Algorithm + Brute Force.
- `simulator.py` — Penghubung seluruh modul menjadi satu alur terpadu.
- `experiments.py` — Skrip pengujian otomatis sesuai Bagian V modul (hasil tersimpan di `outputs/`).
- `outputs/` — Tabel CSV, laporan ringkasan Markdown, dan 4 grafik PNG hasil eksperimen.
- `requirements.txt` — Daftar pustaka Python (termasuk `streamlit`).
- `.gitignore` & `.nojekyll` — Konfigurasi repositori GitHub dan GitHub Pages.

## Cara Menjalankan secara Lokal

1. **Instalasi pustaka**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Aplikasi GUI Desktop (Tkinter + Matplotlib)**:
   ```bash
   python main.py
   ```
3. **Aplikasi Web Streamlit (Opsi A)**:
   ```bash
   streamlit run app.py
   ```
4. **Halaman Web Browser / GitHub Pages (Opsi B)**:
   - Cukup klik dua kali `index.html` untuk langsung mencoba simulator interaktif di browser dan melihat seluruh grafik hasil eksperimen.
5. **Menjalankan Seluruh Eksperimen Laporan (Bagian V)**:
   ```bash
   python main.py --experiments
   ```
   Seluruh tabel (`.csv`), grafik (`.png`), dan ringkasan (`experiments_report.md`) tersimpan di folder `outputs/`.
6. **Mode Terminal (CLI)**:
   ```bash
   python main.py --cli --algo A* --brute-force
   ```

---

## Panduan Unggah ke GitHub & Jadikan Web (Tanpa Perlu Install Git)

### 1. Buat Repositori GitHub & Unggah Berkas
1. Buka [github.com](https://github.com) lalu masuk/daftar akun.
2. Klik **New repository**, isi nama misalnya `kurir-paket-cerdas`, pilih **Public**, lalu klik **Create repository**.
3. Di halaman repositori baru, klik tautan **uploading an existing file** (atau **Add file → Upload files**).
4. Seret seluruh isi folder `SIMULASI` (termasuk folder `outputs/`, `app.py`, `index.html`, `requirements.txt`, dan `.nojekyll`; **jangan** ikutkan `__pycache__/`).
5. Tulis pesan commit singkat misalnya `Upload proyek Tubes AI`, lalu klik **Commit changes**.

### 2. Aktifkan GitHub Pages (Opsi B — Web Statis + Simulator Canvas JS)
1. Di halaman repositori GitHub, buka tab **Settings** → menu **Pages** (di sebelah kiri).
2. Pada bagian **Build and deployment → Source**, pilih **Deploy from a branch**.
3. Pilih branch **`main`** dan folder **`/ (root)`**, lalu klik **Save**.
4. Tunggu sekitar 1–2 menit lalu refresh halaman tersebut. Tautan web akan muncul dalam format:
   ```
   https://<username>.github.io/kurir-paket-cerdas/
   ```

### 3. Deploy ke Streamlit Community Cloud (Opsi A — Web Python Asli)
1. Buka [share.streamlit.io](https://share.streamlit.io) lalu masuk menggunakan akun GitHub Anda.
2. Klik **Create app** → **Deploy a public app from GitHub**.
3. Isi:
   - **Repository:** `<username>/kurir-paket-cerdas`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Klik **Deploy!** dan tunggu proses instalasi pustaka dari `requirements.txt` selesai. Anda akan mendapatkan tautan web publik misalnya:
   ```
   https://kurir-paket-cerdas.streamlit.app
   ```
5. Cantumkan tautan repositori GitHub (dan tautan web/video demo) pada **Lampiran B** laporan Anda.
