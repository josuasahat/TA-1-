# Dasbor segmentasi nasabah pensiun

Aplikasi Streamlit menampilkan ringkasan analisis, profil segmen, evaluasi model dan kepentingan fitur, prioritas layanan SAW, serta simulasi klasifikasi nasabah.

## Menjalankan aplikasi

Jalankan perintah ini dari folder yang berisi app.py menggunakan Python 3.12.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Jalur aplikasi dari akar repositori adalah `dashboard-segmentasi-pensiun-btn/app.py`. Pertahankan versi scikit-learn yang dipakai saat pelatihan. Gunakan hanya model yang tepercaya.

## Membaca hasil

Nomor segmen mengikuti jumlah anggota. Urutan prioritas layanan dihitung terpisah dengan metode SAW dan dapat berubah ketika bobot diubah. Label pada `segmen.py` mendeskripsikan ciri kelompok. Untuk hasil penelitian ini, S1 adalah Nasabah Senior, S2 Nasabah Relatif Muda, S3 Saldo Mengendap Tinggi dan S4 Mutasi Kredit Tinggi. Tinjau kembali label setelah pelatihan ulang. Probabilitas prediksi pada simulasi berlaku untuk profil yang dimasukkan. Akurasi pengujian mengukur kecocokan dengan label klaster pada keseluruhan data uji.

## Pengelolaan data

Versi publik menggunakan ringkasan per segmen dan model yang sudah tersedia. Rincian outlet, kuartil dan komposisi kategori hanya tampil jika tersedia rekap tambahan di lingkungan privat. Gunakan profil fiktif saat simulasi. Hindari mengunggah data individu, kunci pseudonim, rekap kelompok kecil, atau hasil pelatihan ke repositori publik. Berkas yang dikeluarkan dari versi aktif dapat tetap ada dalam riwayat Git.

Pelatihan ulang bersifat opsional. Jalankan `python train.py "data/Dataset Bank.xlsx"` hanya di lingkungan privat yang diizinkan. Proses ini mengganti model dan tabel setempat. Jangan mengunggah seluruh folder artefak atau arsip keluaran notebook ke GitHub.
