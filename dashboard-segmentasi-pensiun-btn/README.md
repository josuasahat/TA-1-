# Dashboard Segmentasi & Prioritas Layanan Nasabah Pensiun

**Bank BTN KC Pematang Siantar · K-Means + Random Forest + SAW (tahap *Deployment* CRISP-DM)**

Dashboard analitis Streamlit yang menyajikan hasil segmentasi nasabah pensiun, variabel penentu segmen,
matriks prioritas layanan (SAW), dan simulasi penempatan nasabah. Repositori ini disiapkan untuk
di-*deploy* langsung dari GitHub ke **Streamlit Community Cloud** (gratis), jadi dashboard punya link tetap
dan tidak bergantung pada sesi Colab atau cloudflared.

## Struktur

```
├── app.py                       # dashboard Streamlit (5 halaman)
├── train.py                     # pipeline analisis: data → K-Means → Random Forest → artefak
├── requirements.txt             # versi pustaka (dikunci agar model terbaca di server)
├── .streamlit/config.toml       # tema warna dashboard
├── artefak/                     # hasil train.py, dibaca dashboard (di-commit ke GitHub)
├── data/                        # taruh DATASET_RAW_CORE_BANKING.xlsx di sini (diabaikan git)
├── rahasia/                     # kunci pseudonim ID ↔ CIF (dibuat train.py, diabaikan git)
└── notebooks/latih_model_colab.ipynb   # menjalankan train.py di Google Colab
```

## Alur kerja

```
DATASET_RAW_CORE_BANKING.xlsx ──► train.py ──► artefak/ ──► git push ──► Streamlit Cloud (link publik)
        (tidak di-commit)                    (di-commit)
```

### 1. Buat artefak model

**Pilihan A, di komputer sendiri** (Python 3.12):

```bash
pip install -r requirements.txt
```

```bash
python train.py data/DATASET_RAW_CORE_BANKING.xlsx
```

Tambahkan `--cepat` untuk grid hyperparameter kecil (uji cepat). Pencarian lengkap (162 konfigurasi × 5 *fold*) memakan sekitar 10–30 menit.

**Pilihan B, di Google Colab:** buka `notebooks/latih_model_colab.ipynb`, isi `REPO_URL`, lalu `Runtime → Run all`.
Unduh `artefak.zip`, ekstrak, lalu unggah isinya ke folder `artefak/` di GitHub (*Add file → Upload files*).

Konfigurasi penelitian (tanggal referensi, rentang k, `K_TERPILIH`, `NAMA_SEGMEN`, dll.) ada di bagian atas `train.py`.

Nama segmen yang tampil di dashboard diatur lewat `NAMA_SEGMEN` di bagian atas `app.py` (tidak perlu melatih ulang model). Nomor segmen mengikuti urutan ukuran (Segmen 1 = terbesar). Jika model dilatih ulang dengan data lain, periksa lagi apakah nama masih cocok dengan profilnya.

### 2. Push ke GitHub

```bash
git add artefak && git commit -m "Perbarui artefak model"
```

```bash
git push
```

### 3. Deploy ke Streamlit Community Cloud (sekali saja)

1. Masuk ke [share.streamlit.io](https://share.streamlit.io) dengan akun GitHub.
2. Klik **Create app → Deploy a public app from GitHub**.
3. Pilih repositori ini, branch `main`, *main file path* `app.py`.
4. Di **Advanced settings**, pilih Python **3.12**.
5. Klik **Deploy**. Link `https://<nama-app>.streamlit.app` akan aktif dalam beberapa menit.

Setiap kali ada `git push` (misalnya artefak baru), Streamlit Cloud memperbarui dashboard secara otomatis.

## Privasi data

- Data mentah (`*.xlsx`) dan `KUNCI_PSEUDONIM_RAHASIA.csv` **tidak pernah** masuk ke GitHub (lihat `.gitignore`).
- `artefak/data_segmen.csv` berisi data tingkat nasabah yang **sudah dianonimkan** (ID samaran `NSB-xxxxx`), tetapi tetap memuat usia, saldo, dan outlet.
  Karena itu, **gunakan repositori private** di GitHub. Streamlit Community Cloud mendukung repositori private, dan aksesnya dapat dibatasi
  ke email tertentu lewat **Settings → Sharing** pada aplikasi.

## Catatan teknis

- `model_rf.joblib` hanya bisa dibaca dengan versi scikit-learn yang sama dengan saat pelatihan. Karena itu versi pustaka dikunci di
  `requirements.txt`, dan dashboard menampilkan peringatan bila versinya berbeda. Selalu latih model dengan `requirements.txt` yang sama.
- Batas ukuran file GitHub adalah 100 MB. Model disimpan dengan kompresi sehingga biasanya jauh di bawah batas itu.
- Menjalankan dashboard secara lokal:

```bash
streamlit run app.py
```
