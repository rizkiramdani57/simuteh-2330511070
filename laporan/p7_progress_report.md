# Progress Report Pra-UTS SIMUTEH | Mochamad Rizki Ramdani (2330511070)

1. Masalah dan pengguna: penilaian mutu daun teh oleh petugas sortir kelompok tani teh rakyat di Kabupaten Sukabumi; keluaran berupa kelas mutu (Sehat, Bercak Ringan, Bercak Berat), persen luas bercak, dan jumlah bercak per helai daun.
2. Data citra dan izinnya: 60 citra sintetis (SEED 1070), 3 kelas x 5 kondisi cahaya (normal, gelap, terang, kontras_rendah, bayangan); rencana akuisisi foto nyata pasca-UTS mencakup pengambilan 100-150 foto daun teh di kebun/gudang mitra dengan alas nampan seragam, disertai surat izin tertulis dari ketua kelompok tani dan penyamaran wajah/identitas sebelum presentasi.
3. Rangkaian praproses: {"lebar": 640, "gamma": "auto", "clahe_clip": 1.0, "clahe_tile": 4, "clahe_otomatis": true, "batas_tidak_rata": 0.65, "penapis": "median", "kernel": 3, "sigma": 1.0, "tajam_k": 0.0}
4. Hasil segmentasi: metode mask daun terbaik = Otsu S + dirapikan (rerata IoU 0.994,
   kondisi terburuk kontras_rendah = 0.983, waktu 3.50 ms);
   rangkaian P7: akurasi kelas 0.983, galat persen bercak 0.207%,
   galat jumlah bercak 0.28, IoU daun 0.994, IoU bercak 0.819.
   Penyetelan latih-uji (ganjil/genap) memilih jarak_min=5 dan se_tutup_daun=21 dengan akurasi uji 0.967 dan galat jumlah uji 0.133.
5. Umpan balik mitra atas overlay (hasil/p7_overlay_panel.png): garis batas daun (hijau) dan pemisahan bercak (merah) dinilai mudah dibaca langsung oleh petugas sortir; mitra menyarankan verifikasi ulang ambang kelas Bercak Ringan (0.1%) dan Bercak Berat (2.0%) pada daun teh asli agar sesuai standar harga jual kelompok tani.
6. Risiko dan rencana sesudah UTS: risiko utama adalah perbedaan tekstur latar nyata, pantulan embun, dan kondisi kontras rendah ekstrem pada foto lapangan; rencana pasca-UTS meliputi validasi modul praproses.py dan segmentasi.py pada foto nyata, ekstraksi fitur bentuk/warna/tekstur (P9-P10), serta pelatihan model klasifikasi (P11-P13).
