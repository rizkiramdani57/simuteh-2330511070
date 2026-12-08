# SIMUTEH – Sistem Pemeriksaan Mutu Daun Teh Berbasis Citra
Evaluasi Hasil Belajar Praktikum Computer Vision (Pertemuan 1 – 12)  
Program Studi Teknik Informatika, Fakultas Sains dan Teknologi  
Universitas Muhammadiyah Sukabumi (UMMI)

---

## Identitas Mahasiswa
- **Nama**: Mochamad Rizki Ramdani
- **NIM**: 2330511070
- **SEED**: 1070 (4 digit terakhir NIM)
- **Tag Rilis**:
  - `v0.1-praproses` (Pertemuan 1–4)
  - `v0.2-tepi` (Pertemuan 5: Deteksi Tepi)
  - `v0.3-morfologi` (Pertemuan 6: Morfologi & Komponen Terhubung)
  - `v0.4-segmentasi` (Pertemuan 7: Segmentasi Citra & Progress Report Pra-UTS)
  - `v0.5-fitur` (Pertemuan 9: Ekstraksi Fitur Bentuk, Warna, Tekstur & Titik Kunci)
  - `v0.6-geometri` (Pertemuan 10: Transformasi Geometri & Pencocokan Citra)
  - `v0.7-klasifikasi` (Pertemuan 11: Klasifikasi Citra Berbasis Fitur Rekayasa — KNN & SVM)
  - `v0.8-cnn` (Pertemuan 12: CNN Sederhana & Transfer Learning MobileNetV2)

---

## Deskripsi Singkat Kasus
SIMUTEH dirancang untuk membantu kelompok tani teh rakyat di Kabupaten Sukabumi dalam menyortir mutu daun teh berdasarkan tingkat keparahan penyakit cacar daun (*blister blight* yang disebabkan jamur *Exobasidium vexans*). Sistem memproses foto daun di atas nampan sortir dari kamera telepon genggam untuk menghasilkan rekomendasi kelas mutu (**Sehat**, **Bercak Ringan**, atau **Bercak Berat**) secara objektif di bawah variasi pencahayaan lapangan (normal, gelap, terang, kontras rendah, bayangan).

---

## Struktur Repositori
```text
simuteh-2330511070/
├── data/
│   └── sintetis/              # Dataset citra sintetis (60 citra x 4 varian + label.csv)
│       ├── citra/             # Citra masukan lapangan (gangguan cahaya + derau)
│       ├── bersih/            # Citra acuan tanpa gangguan
│       ├── mask_daun/         # Mask biner area daun
│       └── mask_bercak/       # Mask biner area bercak
├── notebook/
│   ├── B1_lingkungan.ipynb    # P1: Verifikasi lingkungan & formulasi masalah
│   ├── B2_citra_warna.ipynb   # P2: Lembar hitung optik, ruang warna & KB kanal
│   ├── B3_histogram.ipynb     # P3: Diagnosis histogram & perbaikan titik (CLAHE)
│   ├── B4_penapisan.ipynb     # P4: Konvolusi spasial, penapisan derau & PSNR
│   ├── B5_praproses.ipynb     # P4: Integrasi rangkaian praproses & justifikasi
│   ├── P05_Tepi_2330511070.ipynb        # P5: Gradien citra, 4 operator tepi & algoritma Canny
│   ├── P06_Morfologi_2330511070.ipynb   # P6: Morfologi, komponen terhubung & modul bercak
│   ├── P07_Segmentasi_2330511070.ipynb  # P7: Segmentasi citra, watershed & progress report pra-UTS
│   ├── P09_Fitur_2330511070.ipynb       # P9: Ekstraksi fitur bentuk, warna, tekstur, ORB/SIFT & Fisher
│   ├── P10_Geometri_2330511070.ipynb    # P10: Transformasi geometri, pencocokan RANSAC, panorama & split P11
│   ├── P11_Klasifikasi_2330511070.ipynb # P11: Klasifikasi KNN & SVM, uji kebocoran, evaluasi & model joblib
│   └── P12_CNN_2330511070.ipynb         # P12: CNN dari awal, augmentasi, TL MobileNetV2, peta oklusi & keputusan akhir
├── src/
│   ├── buat_dataset_sintetis.py # Pembangkit dataset sintetis (SEED=1070)
│   ├── utils_cv.py              # Fungsi bantu dasar (baca, tampil, kontras_bercak)
│   ├── praproses.py             # Modul rangkaian praproses SIMUTEH (v0.1)
│   ├── utils_tepi.py            # Evaluasi tepi acuan, skor_tepi, IoU, mask awal
│   ├── bercak.py                # Modul analisis bercak & klasifikasi mutu (v0.3)
│   ├── utils_segmentasi.py      # Fungsi bantu evaluasi segmentasi (IoU, Dice, overlay)
│   ├── segmentasi.py            # Modul segmentasi daun & watershed pemisah bercak (v0.4)
│   ├── fitur.py                 # Modul ekstraksi fitur bentuk, warna, GLCM, LBP, HOG, ORB/SIFT (v0.5)
│   ├── geometri.py              # Modul transformasi geometri, pencocokan RANSAC & penjajaran (v0.6)
│   ├── simulasi.py              # Generator foto ulang berperspektif untuk uji kebocoran & augmentasi
│   └── klasifikasi.py           # Modul pembagian data, ekstraksi tabel fitur & inferensi model SVM (v0.7)
├── hasil/                     # Seluruh berkas keluaran (.csv, .png, .json)
├── laporan/                   # Laporan PDF dan slide presentasi PPTX
├── requirements.txt           # Daftar pustaka Python yang dibutuhkan
└── README.md                  # Dokumentasi reprodusibilitas proyek
```

---

## Cara Menjalankan Proyek

### 1. Persiapan Lingkungan & Pustaka
Pastikan Python versi 3.10 atau yang lebih baru telah terpasang:
```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
source .venv/bin/activate
```
Pasang seluruh dependensi:
```bash
pip install -r requirements.txt
```

### 2. Pembangkitan Dataset Sintetis
Jalankan generator dataset dengan SEED 1070:
```bash
python src/buat_dataset_sintetis.py
```

### 3. Eksekusi Notebook
Jalankan Jupyter Notebook dan eksekusi secara berurutan (*Restart & Run All*):
1. `notebook/B1_lingkungan.ipynb`
2. `notebook/B2_citra_warna.ipynb`
3. `notebook/B3_histogram.ipynb`
4. `notebook/B4_penapisan.ipynb`
5. `notebook/B5_praproses.ipynb`
6. `notebook/P05_Tepi_2330511070.ipynb`
7. `notebook/P06_Morfologi_2330511070.ipynb`
8. `notebook/P07_Segmentasi_2330511070.ipynb`
9. `notebook/P09_Fitur_2330511070.ipynb`
10. `notebook/P10_Geometri_2330511070.ipynb`
11. `notebook/P11_Klasifikasi_2330511070.ipynb`
12. `notebook/P12_CNN_2330511070.ipynb`

---

## Cara Menggunakan Modul Analisis Daun (`src/bercak.py`)

Modul `bercak.py` menerima citra daun teh hasil praproses (`praproses.py`) dan mengembalikan kamus hasil analisis:
```python
import cv2, json
from utils_cv import baca
from praproses import praproses
import bercak

# 1. Muat citra dan parameter
img = baca("data/sintetis/citra/teh_041.png")
param_pra = json.load(open("hasil/param_praproses.json"))

# 2. Rangkaian praproses
img_pra = praproses(img, param_pra)

# 3. Analisis bercak dan estimasi kelas mutu
hasil = bercak.analisis_daun(img_pra)

print("Jumlah bercak :", hasil["jumlah_bercak"])
print("Persen bercak :", hasil["persen_bercak"], "%")
print("Kelas mutu    :", hasil["kelas"])  # Sehat, Bercak Ringan, atau Bercak Berat
```

---

## Ringkasan Hasil Evaluasi

### Pertemuan 1–4: Akuisisi & Rangkaian Praproses (`v0.1-praproses`)
- **Kanal Terpilih**: Kanal **R (Red)** menghasilkan Kontras Bercak (KB) tertinggi (rata-rata KB R > 7.0) karena bercak cokelat-kekuningan memiliki perbedaan nilai merah signifikan dibanding daun hijau pekat.
- **Rangkaian Praproses Baku**: Resize 640 piksel $\to$ Gamma $\to$ CLAHE kanal V $\to$ Penapis Median 3×3. Rata-rata KB meningkat **+30.75%** tanpa menciptakan bercak semu pada daun sehat.

### Pertemuan 5: Deteksi Tepi (`v0.2-tepi`)
- **Lembar Hitung Manual (1.1 & 2.1)**:
  - Respons Sobel Kx = 534 jauh lebih besar dari Ky = 22 karena tepi vertikal memisahkan area daun gelap di kiri dan bercak terang di kanan.
  - Arah gradien $\theta \approx 2.4^\circ$, tegak lurus dengan arah tepi $\approx 92.4^\circ$.
  - Non-Maximum Suppression (NMS) membandingkan piksel dengan tetangga searah gradien (puncak lokal).
  - Hysteresis thresholding menjaga kontinuitas tepi lemah yang tersambung ke tepi kuat.
- **Perbandingan Operator Tepi**:
  - Canny pada kanal R sesudah praproses meraih **F1 = 0.965** (Presisi 0.945, Recall 0.991), mengungguli Sobel (F1 = 0.575), Prewitt (F1 = 0.619), dan LoG (F1 = 0.898).
- **Perbaikan Ambang Otomatis**:
  - Ambang otomatis berbasis median intensitas gagal pada kontras rendah karena intensitas tidak merepresentasikan besaran gradien.
  - Diperbaiki dengan `canny_persentil` (persentil ke-98 magnitudo Sobel) yang tahan perubahan kontras (F1 mencapai 0.95–0.98).
- **Keputusan Pemakaian Tepi**: Deteksi tepi **tidak dipakai langsung untuk segmentasi/pengisian wilayah bercak** karena tidak menghasilkan mask area tertutup secara efisien, melainkan disimpan sebagai kandidat fitur bentuk/kontur bercak pada Pertemuan 9.

### Pertemuan 6: Morfologi & Komponen Terhubung (`v0.3-morfologi`)
- **Operasi Morfologi**:
  - `opening` (erosi lalu dilasi) efektif membuang titik derau dan tepian tipis daun.
  - `closing` (dilasi lalu erosi) menutup lubang pada bercak, namun berisiko menyatukan dua bercak yang berdekatan.
  - Structuring Element terpilih: **elips 5×5** (korelasi bentuk organik terbaik, IoU bercak berat 0.65 dan galat jumlah minimal).
- **Komponen Terhubung & Penyaringan**:
  - Aturan penyaringan bentuk: `luas >= 20 px`, `kebulatan >= 0.5`, dan `rasio_aspek <= 1.8`.
  - Berhasil mereduksi bercak palsu (potongan tulang daun dengan kebulatan < 0.4 dan rasio > 3.0) serta menekan galat jumlah daun sehat mendekati 0.
- **Kinerja Modul `bercak.py` (60 Citra)**:
  - **Akurasi Kelas Mutu**: **90.0%** (54/60 daun terklasifikasi tepat).
  - **Korelasi Persen Prediksi vs Acuan**: **0.945** (sangat kuat).
  - **Galat Absolut Rerata Persen Bercak**: **0.617%**.
  - Seluruh daun sehat (20/20) terdeteksi **100% Sehat** (tanpa *false positive*).
  - Kesalahan tersisa terpusat pada kondisi kontras rendah di mana kontras intensitas daun dan bercak sangat samar (menjadi agenda perbaikan pada segmentasi P7).

### Pertemuan 7: Segmentasi Citra & Progress Report Pra-UTS (`v0.4-segmentasi`)
- **Perbandingan Metode Mask Daun (60 Citra, Sesudah Praproses)**:
  - **`Otsu S + dirapikan`** (`segmentasi.mask_daun`) menjadi metode terbaik dengan **rerata IoU = 0.994**, **rerata Dice = 0.997**, **IoU kondisi terburuk (`kontras_rendah`) = 0.983**, dan waktu komputasi cepat **4.13 ms/citra**.
  - Mengungguli `Otsu S` mentah (0.979), `adaptif S 401` (0.947), `region growing S tol=25` (0.906), `Otsu Gray` (0.873), `adaptif Gray 401` (0.824), `K-means HS K=3` (0.761), dan `global Gray 127` (0.587).
- **Pemisahan Bercak Bertumpuk (`watershed_jarak`)**:
  - Watershed berbasis puncak lokal *distance transform* (`jarak_min = 5`) menurunkan MAE penghitungan bercak pada 40 citra berbercak dari **0.82** (komponen terhubung P6) menjadi **0.52** (MAE kelas berat turun dari **1.55** menjadi **1.00**).
- **Evaluasi Rangkaian Terintegrasi P1–P7 (`src/segmentasi.py`)**:
  - **Akurasi Kelas Mutu**: naik dari **95.0%** (P6) menjadi **98.3%** (P7, 59/60 citra tepat).
  - **Galat Absolut Persen Bercak**: turun dari **0.298%** menjadi **0.207%**.
  - **Galat Jumlah Bercak**: turun separuh dari **0.567** menjadi **0.283** (pada `kontras_rendah` turun dari **1.62** menjadi **0.50**).
  - **IoU Mask Daun / Mask Bercak**: **0.994** / **0.819**.
  - **Penyetelan Latih–Uji (Ganjil/Genap)**: parameter terpilih `jarak_min=5, se_tutup_daun=21` mencapai akurasi uji **0.967** dan galat jumlah uji **0.133**.
- **Luaran Tambahan**: Overlay validasi mitra (`hasil/p7_overlay_panel.png`), Progress Report Pra-UTS (`laporan/p7_progress_report.md`), Logbook (`laporan/logbook.csv`), dan paket kode (`Kode_P7_2330511070.zip`).

### Pertemuan 9: Ekstraksi Fitur — Bentuk, Warna, Tekstur, dan Titik Kunci (`v0.5-fitur`)
- **Ekstraksi Fitur Global (53 Fitur pada 60 Citra di Dalam `mask_daun`)**:
  - **Bentuk**: luas, keliling, rasio aspek, kebulatan, soliditas, dan 7 momen Hu (log).
  - **Warna**: statistik HSV (6 angka), statistik kanal R, proporsi piksel Hue bercak (`prop_hue_bercak`), dan histogram Hue 16 bin.
  - **Tekstur**: GLCM (4 sifat, 32 level, rerata 4 sudut), LBP uniform ($P=8, R=1$, 10 bin), dan verifikasi HOG $64 \times 128$ (3.780 dimensi).
- **Keterpisahan Antarkelas (Rasio Fisher)**:
  - Fitur paling diskriminatif (rerata 3 pasangan kelas): `jumlah_bercak_p7` (**F = 11.368**), `persen_bercak_p7` (**F = 6.241**), `prop_hue_bercak` (**F = 5.817**), `hist_H_02` (**F = 4.807**), `hist_H_01` (**F = 3.328**), `std_R` (**F = 2.201**), dan `std_H` (**F = 2.163**).
  - Fitur bentuk daun tidak diskriminatif (`luas_daun` F = **0.032**, `kebulatan` F = **0.017**) sehingga tidak dipakai untuk klasifikasi mutu bercak.
- **Standardisasi Tanpa Kebocoran Data**: 13 fitur terpilih distandardisasi dengan $\mu$ dan $\sigma$ yang dihitung **hanya dari 30 citra latih (bernomor ganjil)** dan disimpan ke `hasil/param_fitur.json` untuk Pertemuan 11.
- **Titik Kunci Lokal (ORB & SIFT)**: Titik kunci dan deskriptor 15 citra sampel proyek disimpan ke `hasil/p9_titik_kunci_simuteh.npz` untuk pencocokan citra pada Pertemuan 10.
- **Luaran Tambahan**: Tabel kandidat & keputusan fitur proyek (`laporan/p9_tabel_fitur_proyek.md`, `hasil/p9_tabel_fitur_proyek.csv`), pembaruan `laporan/logbook.csv`, dan arsip kode (`Kode_P9_2330511070.zip`).

### Pertemuan 10: Transformasi Geometri & Pencocokan Citra (`v0.6-geometri`)
- **Transformasi Dasar & Interpolasi**:
  - Translasi, rotasi terhadap pusat citra, koreksi perspektif 4 titik (`getPerspectiveTransform`), dan bukti empiris bahwa rotasi mask biner wajib memakai `INTER_NEAREST` (nilai unik tetap `[0, 255]`), sedangkan `INTER_LINEAR` merusak **1.223 piksel** tepi mask menjadi nilai pecahan (1..254).
- **Pencocokan Titik Kunci, RANSAC & Penjajaran Berkala (`src/geometri.py`)**:
  - **ORB** (`NORM_HAMMING`, rasio 0.75, RANSAC 5 px): **153/154 inlier (99.4%)**, galat reproyeksi **0.904 px**, rerata selisih turun dari **22.52 → 17.86**.
  - **SIFT** (`NORM_L2`, rasio 0.75, RANSAC 5 px): **47/57 inlier (82.5%)**, galat reproyeksi **0.165 px**, rerata selisih turun dari **22.57 → 17.63**, menyorot 2 bercak baru secara jelas pada citra selisih.
  - **Panorama Sederhana**: SIFT + RANSAC mencapai **22/25 inlier (88.0%)** dengan galat **0.19 px** dan blending linear mulus.
  - Parameter audit tersimpan di `hasil/p10_audit_penjajaran.json`.
- **Keputusan Normalisasi Geometri & Persiapan P11**:
  - Penyeragaman ukuran (640 px) sudah berjalan di `praproses.py`; normalisasi orientasi tidak wajib untuk P11 karena 13 fitur terpilih P9 sudah tahan rotasi; koreksi perspektif & penjajaran berkala siap pakai untuk foto lapangan (`laporan/p10_keputusan_normalisasi.md`).
  - Data latih & uji seimbang (30 ganjil / 30 genap; 10 per kelas) tersimpan di `hasil/p10_data_latih.csv` dan `hasil/p10_data_uji.csv` untuk Pertemuan 11.

### Pertemuan 11: Klasifikasi Citra Berbasis Fitur Rekayasa (`v0.7-klasifikasi`)
- **Dataset Tahap 2 & Pembagian Berstrata**: 300 citra baru (`SEED + 1 = 1071`, 100 per kelas) dibagi berstrata 60/20/20 (`180 latih / 60 validasi / 60 uji`) dan disimpan di `hasil/pembagian_data.csv`; 60 citra P1–P10 dipakai sebagai uji tambahan terpisah.
- **Uji Kebocoran Data**: Pada 144 foto ulang dari 36 daun, pembagian acak per foto memberi selisih akurasi palsu hingga **+0.311** (54 fitur, KNN $k=1$: `0.896` vs `0.585` bagi per daun), membuktikan wajibnya pembagian per objek (`StratifiedGroupKFold`).
- **Seleksi Model (`GridSearchCV` 5-Fold CV pada 6 Fitur Terpilih P9)**:
  - **SVM terbaik** (`kernel='linear', C=10`): **F1 makro CV = 0.996 (±0.008)**, waktu prediksi **0.0039 ms/citra**.
  - **KNN terbaik** (`k=1, metric='manhattan', weights='uniform'`): **F1 makro CV = 0.988 (±0.017)**, waktu prediksi **0.0088 ms/citra**.
  - Mengungguli seluruh set fitur lain (`semua 54 fitur` SVM 0.920, `histogram hue` 0.890, `tekstur GLCM+LBP` 0.623, `bentuk` 0.474, `warna rerata` 0.348).
- **Evaluasi Data Uji (Dibuka Satu Kali)**:
  - **Uji Tahap 2 (60 citra)**: Akurasi **1.000**, F1 makro **1.000** (60/60 benar).
  - **Uji Tambahan 60 Citra P1–P10**: Akurasi **0.983**, F1 makro **0.983** (59/60 benar; 1 kekeliruan pada `teh_059.png` kondisi `kontras_rendah`: aktual `berat` diprediksi `ringan` karena pemudaran warna kuning).
- **Ketidakseimbangan Kelas**: Pada data latih timpang (8 daun `ringan`), baik `class_weight="balanced"` maupun augmentasi 5× khusus data latih berhasil memulihkan recall `ringan` dari **0.95 → 1.00** dan F1 makro dari **0.983 → 1.000**.
- **Luaran Tersimpan**: `hasil/model_svm_p11.joblib`, `hasil/param_klasifikasi.json`, `hasil/pembagian_data.csv`, `hasil/pedoman_anotasi.md`, `hasil/p11_matriks_kekeliruan.png`, `hasil/p11_batas_keputusan.png`, dan `Kode_P11_2330511070.zip`.

### Pertemuan 12: Jaringan Saraf Konvolusi & Transfer Learning (`v0.8-cnn`)
- **Perbandingan Adil 5 Model pada Data Uji Tahap 2 (60 Citra) & Uji 60 Citra P1–P10 (`hasil/p12_perbandingan.csv`)**:
  - **SVM Fitur Rekayasa (P11)**: F1 uji **1.000**, F1 P1–P10 **1.000**, 312 param, waktu latih **0.7 detik**.
  - **TL MobileNetV2 Fine-Tuning (`lr=1e-5`, 30 lapisan dibuka)**: F1 uji **0.983**, F1 P1–P10 **0.983**, 1.530.243 param, **38.9 detik**.
  - **TL MobileNetV2 Kepala Saja**: F1 uji **0.983**, F1 P1–P10 **0.915**, 3.843 param, **20.9 detik**.
  - **CNN + Augmentasi**: F1 uji **0.664**, F1 P1–P10 **0.695**, 103.395 param, **17.5 detik** (menutup jurang overfitting dari `0.306` menjadi `-0.039`).
  - **CNN dari Awal**: F1 uji **0.428**, F1 P1–P10 **0.551**, 103.395 param, **9.3 detik** (overfitting berat).
- **Kurva Kebutuhan Data**: Pada 10 daun latih/kelas, SVM sudah meraih F1 **0.983**, TL kepala **0.933**, sementara CNN+aug hanya **0.167**.
- **Keputusan Pendekatan Akhir Proyek (`hasil/p12_keputusan_pendekatan.csv`)**: Memilih **Fitur Rekayasa + SVM (P11)** sebagai model utama SIMUTEH (hemat data, ringan di CPU, sangat interpretabel bagi petani), dengan **TL MobileNetV2 (`hasil/model_tl_p12.keras`)** disimpan sebagai cadangan apabila dataset foto nyata berkembang hingga ribuan citra.
- **Luaran Tersimpan**: `hasil/model_tl_p12.keras`, `hasil/p12_perbandingan.csv`, `hasil/p12_keputusan_pendekatan.csv`, `hasil/p12_matriks_kekeliruan.png`, `hasil/p12_kebutuhan_data.png`, `hasil/p12_peta_oklusi.png`, dan `Kode_P12_2330511070.zip`.
