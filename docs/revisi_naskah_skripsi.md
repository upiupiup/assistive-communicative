# Daftar revisi naskah skripsi

Dicocokkan dengan naskah `Skripsi_Aufii Fathin Nabila_011226.pdf` (versi 1 Desember 2026) terhadap kode dan hasil di repo per 2 Desember 2026. Halaman merujuk nomor halaman cetak di naskah.

Sumber perubahan utama:
- **Pelatihan Tahap 3 direvisi** setelah pelatihan pertama overfitting (`11a1_tahap3_analisis_overfitting.ipynb`). Model yang diuji adalah hasil `11c_tahap3_v2_latih.ipynb`, bukan konfigurasi 35 epoch yang tertulis di naskah.
- **Pelatihan dijalankan di GPU server** (NVIDIA L40), bukan di laptop Tabel 3.2. Inferensi, metrik, dan RTF tetap di laptop.
- **Analisis pendamping baru di 11d**: WER/TTER tanpa pemisahan kata dan ejaan mirip, serta ringkasan istilah yang ada dan tidak ada di data latih.
- **Tidak ada pelabelan manual.** Kolom `golongan` dan `halusinasi` hanya disediakan, tidak diisi.

Angka konfigurasi revisi (dari `data/output/tahap3_v2/latih/konfigurasi.json` dan `run_meta_latih.json`):

| Butir | Naskah sekarang | Yang benar (v2) |
|---|---|---|
| Epoch | 35 | 15 sebagai batas atas, dengan berhenti dini |
| Berhenti dini | tidak ada | patience 4 evaluasi WER validasi |
| Pemanasan | 10% | 2% (76 langkah dari 3.765) |
| Evaluasi validasi | tiap 200 langkah | tiap 100 langkah, ditambah langkah 0 dan langkah terakhir |
| Dropout LoRA | 0 | 0,05 |
| SpecAugment | tidak disebut | `mask_time_prob` 0,05 (penyamaran sumbu waktu) |
| Weight decay AdamW | hanya di Bab 5 | 0,01, sebaiknya ikut masuk Tabel 3.6 |
| Gradient checkpointing | "diaktifkan bila perlu" | aktif |
| Hasil | - | berhenti dini di langkah 600 (epoch 2,39); checkpoint terbaik langkah 200 (epoch 0,80), WER validasi 5,70% |
| Perangkat dan waktu | laptop | NVIDIA L40 46 GB, Debian Linux, satu sesi 0,78 jam, puncak VRAM dicadangkan 7.712 MB |

---

## Halaman awal

- [ ] **Pengesahan (hlm. 2)**: NIM tertulis `2325150200111002`, sedangkan di sampul dan Pernyataan Orisinalitas `235150200111002`.
- [ ] Tanggal, NIK/NIP, Ketua Jurusan, Prakata, Abstrak, dan Abstract masih isi templat (teks merah).
- [ ] **Daftar Tabel dan Daftar Gambar (hlm. 10-11)** tidak cocok dengan nomor di isi. Contoh: daftar menyebut "Tabel 2.1 Rincian arsitektur", padahal di isi Tabel 2.1 adalah perbandingan penelitian terdahulu dan arsitektur adalah Tabel 2.2. Perbarui setelah semua bab final.
- [ ] Daftar Isi Bab 6 masih judul templat ("Subbab Dua Satu" dan seterusnya).

## Bab 1

- [ ] **Batasan Masalah nomor 5 (hlm. 4)** berbunyi seluruh pengukuran pada perangkat kelas konsumen. Tambahkan bahwa pelatihan LoRA dijalankan di GPU server, sedangkan seluruh pengukuran metrik dan RTF tetap di perangkat kelas konsumen. Tanpa kalimat ini, penguji bisa menganggapnya pelanggaran batasan sendiri.

## Bab 2

- [ ] **Landasan untuk penanganan overfitting.** Bab 3 akan memakai berhenti dini, dropout, dan SpecAugment, tetapi Bab 2 belum membahas ketiganya. Usul: satu subsubbab pendek di 2.7.3 atau sesudah 2.6.3, dengan rujukan:
  - Prechelt, L., 1998. Early stopping—but when? Dalam: G.B. Orr & K.-R. Müller, eds., *Neural Networks: Tricks of the Trade*. LNCS 1524. Berlin: Springer, pp.55-69.
  - Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I. & Salakhutdinov, R., 2014. Dropout: a simple way to prevent neural networks from overfitting. *Journal of Machine Learning Research*, 15, pp.1929-1958.
  - Park, D.S., Chan, W., Zhang, Y., Chiu, C.-C., Zoph, B., Cubuk, E.D. & Le, Q.V., 2019. SpecAugment: a simple data augmentation method for automatic speech recognition. *Interspeech 2019*, pp.2613-2617.
- [ ] Bila memakai istilah *loss* validasi di Bab 6 (kurva overfitting), definisikan singkat loss yang dipakai (cross-entropy token dengan teacher forcing).

## Bab 3

- [ ] **Tabel 3.1 (hlm. 27), baris Kontrol**: perangkat keras tetap kontrol untuk pengukuran. Tambahkan bahwa pelatihan di perangkat lain dan tidak memengaruhi pengukuran.
- [ ] **3.3.2 Penyusunan Transkrip Acuan (hlm. 30)**: naskah hanya menyebut draf dari Whisper large-v3 lalu dikoreksi. Kenyataannya sebagian rekaman berangkat dari draf wav2vec2 dan disusun dua orang. Cukup satu kalimat faktual tanpa dianalisis (sesuai saran dosen, jangan ditonjolkan), atau tanyakan ke dosen apakah perlu disebut.
- [ ] **3.4 butir 5 (hlm. 31)**:
  - Kandidat halusinasi di kode juga mencakup **segmen hipotesis di luar acuan**, bukan hanya penyisipan beruntun. Bab 5.9 sudah menyebutnya, Bab 3 belum.
  - Bila Bab 6 melaporkan **WER/TTER tanpa pemisahan kata dan ejaan mirip** dan **ringkasan istilah di data latih atau tidak**, deklarasikan sebagai analisis pendamping di sini supaya tidak terlihat ditambahkan setelah melihat hasil. Sebutkan bahwa metrik utama dan kamus tetap tidak berubah.
- [ ] **3.4 butir 6**: waktu pelatihan dan puncak memori GPU berasal dari server, sehingga tidak sebanding dengan uji kelayakan di laptop. Tulis sebagai catatan.
- [ ] **3.5 Peralatan Pendukung (hlm. 32)**: kalimat "Seluruh pengukuran dan pelatihan dijalankan pada perangkat ini" salah. Tambahkan spesifikasi server: NVIDIA L40 46 GB, Debian Linux (kernel 6.1), Python 3.12.4, torch 2.4.1+cu121, dengan pustaka pelatihan sama dengan Tabel 3.3. Sebutkan alasannya, misalnya waktu: uji kelayakan memperkirakan pelatihan di laptop sangat lama.
- [ ] **3.6.2 butir 5 (hlm. 33)**: validasi kini dipakai untuk memilih checkpoint **dan** menentukan berhenti dini.
- [ ] **3.6.5 (hlm. 36)**: uji kelayakan tetap syarat pemilihan varian. Tambahkan bahwa pelatihan sebenarnya kemudian dijalankan di server (rujuk 3.5).
- [ ] **3.6.7 dan Tabel 3.6 (hlm. 37-38)**: ganti nilai sesuai tabel di atas. Kolom Keterangan untuk baris yang berubah: "Berbeda dari rujukan: direvisi setelah pelatihan pertama menunjukkan overfitting (Bab 6)". Tambahkan baris SpecAugment, berhenti dini, dan weight decay. Paragraf penjelas perlu satu paragraf baru tentang revisi: pelatihan pertama dengan konfigurasi rujukan dijalankan, overfitting, lalu konfigurasi direvisi, dan hanya hasil revisi yang dijalankan pada data uji.
- [ ] Kalimat "Laju belajar 1 × 10⁻⁵ tetap mengikuti rujukan … Karena itu, kurva loss dan WER validasi dipantau" (hlm. 38-39) masih berlaku.

## Bab 4

- [ ] **4.6 (hlm. 48)**: estimasi waktu Tahap 3 dihitung "× 35 epoch". Sesuaikan dengan 15 epoch, atau tulis bahwa estimasi ini dipakai untuk menilai kelayakan di laptop sebelum revisi.
- [ ] **4.8 dan Gambar 4.8 (hlm. 50)**:
  - "kelipatan 200 langkah" menjadi 100, ditambah evaluasi langkah 0 sebagai pembanding model dasar.
  - "berhenti setelah epoch ke-35" menjadi: berhenti bila WER validasi tidak membaik selama 4 evaluasi berturut-turut, atau setelah epoch ke-15.
  - Gambar 4.8 perlu kotak keputusan baru "WER validasi tidak membaik 4 kali berturut-turut?" sebelum "Epoch ke-15 selesai?".
  - Sebutkan SpecAugment pada langkah "hitung loss".
- [ ] **Gambar 4.10 (hlm. 52)**: salah ketik "haluasinasi". Bila analisis pendamping dideklarasikan di 3.4, tambahkan kotak "Kelompokkan kesalahan menurut sifat".
- [ ] **Tabel 4.3**: sudah sesuai. Isinya kini ditulis otomatis oleh 11d ke `tahap3_v2/tabel_hasil_akhir.csv`. Untuk T2, parameter terlatih dan waktu pelatihan 0, sedangkan memori GPU pelatihan dan ukuran adapter "–".

## Bab 5

- [ ] **5.7 (hlm. 73-76)**:
  - Penjelasan Tabel 5.10 butir 4 menyebut "dropout 0" menjadi 0,05. Tambahkan penjelasan parameter `spec_augment` yang ada di tanda tangan fungsi (baris 5) tetapi belum dijelaskan.
  - Penjelasan Tabel 5.11 butir 5: "eval_tiap, yaitu 200" menjadi 100, dan "35 epoch" menjadi 15 epoch atau sampai berhenti dini.
  - Tabel 5.11 memakai variabel `gagal` (baris 2) tanpa menunjukkan logika berhenti dini. Tambahkan cuplikan penghitung patience dan penjelasannya.
- [ ] **5.9 (hlm. 82-83)**: dua kalimat yang menyebut pelabelan manual:
  - "…mengambil kemunculan yang salah beserta jumlah S, D, dan I-nya **untuk dilabeli manual**, …" → hapus frasa yang ditebalkan.
  - Penjelasan Tabel 5.16 butir 5: "Kolom `halusinasi` dibiarkan kosong untuk diisi manual dengan ya atau tidak, sebab penentuan halusinasi memerlukan penilaian manusia." → misalnya "Kolom `halusinasi` disediakan untuk penelaahan lanjutan, sedangkan Bab 6 melaporkan jumlah dan contoh kandidat sesuai subbab 3.4."
- [ ] Bila analisis pendamping dipakai, tambahkan uraian singkat fungsi `sifat_kesalahan` di `src/analisis.py` (aturan sama dengan 11a1 Bagian 4c).

## Bab 6 (placeholder)

Usulan urutan beserta berkas sumber angkanya:

| Subbab | Isi | Sumber |
|---|---|---|
| Tahap 1 | Metrik enam varian, ambang, uji kelayakan, pemilihan varian | `tahap1/metrik_varian.csv`, `statistik_deskriptif.csv`, `ambang.csv`, `uji_kelayakan.csv`, `pemilihan_varian.json` |
| Tahap 2 | T2 terhadap T1-E, perubahan istilah | `tahap2/metrik_t2.csv`, `wilcoxon.csv`, `perubahan_istilah_entri.csv` |
| Tahap 3: pelatihan pertama dan overfitting | Kurva loss/WER, penyebab, dasar revisi | 11a1, `tahap3/latih/analisis_overfitting/` |
| Tahap 3: pelatihan revisi | Kurva v2, berhenti dini, uji penanganan tanpa berhenti dini | 11c, 11c0 (`tahap3_v2/tanpa_berhenti_dini/`, setelah run server) |
| Tahap 3: kesetaraan konversi dan hasil uji | Kesetaraan, metrik T3, Wilcoxon terhadap T1-E dan T2 | `tahap3_v2/kesetaraan/`, `metrik_t3.csv`, `wilcoxon.csv` |
| Perbandingan dua strategi (RM 2) | Tabel 4.3 | `tahap3_v2/tabel_hasil_akhir.csv` |
| Analisis kesalahan istilah | S/D/I, istilah paling sering salah dan diperbaiki, istilah di data latih, kandidat halusinasi, sifat kesalahan | `kesalahan_istilah.csv`, `perubahan_istilah_entri.csv`, `istilah_data_latih.csv`, `kandidat_halusinasi.csv`, `sifat_kesalahan_ringkas.csv` |
| Sumber daya | Parameter terlatih, waktu, memori, ukuran adapter, selisih RTF | `tahap3_v2/sumber_daya.csv` |
| Keterbatasan | Lihat di bawah | - |

Keterbatasan yang perlu ditulis:
- Konvensi penulisan acuan tidak seragam, sehingga sebagian WER berupa beda bentuk tulisan (dilaporkan lewat WER tanpa pemisahan kata dan ejaan mirip).
- Satu seed pelatihan.
- Dropout 0,05 dan `mask_time_prob` 0,05 tergolong regularisasi ringan. Butir revisi diubah sekaligus, sehingga yang dinilai pengaruh gabungannya.
- Pelatihan di server yang juga dipakai proses lain (GPU lain di mesin sama sedang terpakai), sehingga waktu pelatihan bersifat indikatif dan tidak sebanding dengan perkiraan di laptop.
- RTF diukur di laptop. Selisih RTF T3 terhadap T1-E seharusnya mendekati nol karena bobot digabung, sehingga selisih besar menandakan kondisi mesin, bukan model.

## Bab 7

- [ ] Masih templat. Kesimpulan menjawab RM 1 (Tahap 1) dan RM 2 (Tabel 4.3). Saran dapat memuat penyeragaman pedoman ejaan acuan, beberapa seed, dan regularisasi yang lebih kuat.
