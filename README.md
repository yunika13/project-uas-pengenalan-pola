# PROPOSAL KLASIFIKASI PENYAKIT DAUN TOMAT TROPIS MENGGUNAKAN TRANSFER LEARNING RESNET-18

**Mata Kuliah:** Pengenalan Pola (SK5C)

**Anggota Kelompok:**
* Yunika
* Athirah Rahmadani
* Hayati Toffir
* Reva Panglogana
* Meysah Amanda Dira Cantika

---

## 1. LATAR BELAKANG DAN RUMUSAN MASALAH

Tomat (*Solanum lycopersicum*) merupakan tanaman hortikultura bernilai ekonomi. Penyakit daun dapat menyebar dan menurunkan produktivitas (Anandh et al., 2024). *Deep learning*, khususnya *Convolutional Neural Network* (CNN), dapat mempelajari pola visual citra daun untuk identifikasi penyakit (Ferentinos, 2018). *Transfer learning* memanfaatkan pengetahuan dari pelatihan sebelumnya; pendekatan ResNet juga telah diterapkan untuk identifikasi penyakit daun tomat (Zhang et al., 2018). Penelitian ini menerapkan **ResNet-18** dengan *transfer learning* untuk mengklasifikasikan tujuh kelas kondisi daun tomat dan mengevaluasi kinerja saat kualitas citra berubah.

### Rumusan Masalah
1. Bagaimana kinerja ResNet-18 *transfer learning* dalam mengklasifikasikan tujuh kelas kondisi daun tomat berdasarkan **Macro-F1** dan **akurasi**?
2. Berapa besar penurunan kinerja ketika citra mengalami **perubahan kecerahan**, **penambahan derau (*noise*)**, dan **efek buram (*blur*)**?

---

## 2. DATASET

Dataset *Tomato leaf diseases* diperoleh dari [Mendeley Data](https://doi.org/10.17632/93h9p62kg4.1) (Hossain et al., 2025; DOI: `10.17632/93h9p62kg4.1`), berlisensi **CC BY 4.0**. Dataset dipublikasikan oleh *Daffodil International University*, Bangladesh, dan memuat lebih dari 2.600 citra daun tomat yang diambil di lahan pertanian dekat universitas dalam cahaya alami menggunakan kamera utama iPhone 11 (12 MP), lalu dilabeli ahli. Varietas tomat tidak dicantumkan. 

Penelitian ini menggunakan **tujuh dari sepuluh kelas**; *Insect Damage*, *Leaf Miner*, dan *Spider Mites* tidak digunakan karena merupakan kerusakan akibat serangga.

| Kelas | Jumlah Gambar |
| :--- | :---: |
| **Tomato Leaf Curl Virus** | 394 |
| **Bacterial Spot** | 376 |
| **Early Blight** | 204 |
| **Late Blight** | 166 |
| **Cercospora leaf mold** | 156 |
| **Healthy** | 103 |
| **Leaf Mold** | 66 |
| **Total** | **1.465** |

---

## 3. PROTOKOL EVALUASI

* **Pembagian Data:** Sebanyak 1.465 citra dibagi secara *stratified* per kelas menjadi **70% latih (1.025 citra)**, **15% validasi (220 citra)**, dan **15% uji (220 citra)**, dengan `random_state=42`. Pembagian yang sama digunakan untuk *majority baseline*, ResNet-18 tahap 1 dan 2, serta skenario perubahan data.
* **Alur Penggunaan Data:** Data latih digunakan untuk pelatihan; validasi untuk pemilihan hiperparameter, penghentian pelatihan, dan pemilihan model berdasarkan Macro-F1; data uji hanya dievaluasi satu kali pada akhir, dalam versi asli dan tiga versi terdistorsi. Augmentasi (*flip*, *random crop*, kecerahan) dan transformasi adaptasi (kecerahan, derau, *blur*) hanya diterapkan pada data latih setelah pembagian.
* **Metrik Evaluasi:** Metrik utama adalah **Macro-F1** dan **akurasi**, dilengkapi *confusion matrix*. Karena kelas terbesar sekitar enam kali kelas terkecil, akurasi saja dapat menyesatkan; Macro-F1 memberi bobot sama pada tiap kelas (He & Garcia, 2009). Penurunan kinerja dihitung dari selisih Macro-F1 data uji asli dan terdistorsi, sebelum dan sesudah adaptasi. Akurasi dilaporkan bersama galat baku $\sqrt{p(1-p)/n}$, $n=220$. Protokol ditetapkan sebelum melihat hasil data uji.

---

## 4. RENCANA MODEL BASELINE DAN TRANSFER LEARNING

* **Model Baseline:** Menggunakan *majority baseline*, yaitu model yang selalu memprediksi kelas dengan jumlah data terbanyak.
* **Model Utama:** Menggunakan **ResNet-18** berbobot pralatih ImageNet melalui *transfer learning*. ResNet-18 menerapkan *residual learning* untuk membantu pembelajaran jaringan dan mempercepat konvergensi (He et al., 2016).
* **Tahapan Pelatihan:**
  1. **Tahap 1 (Ekstraksi Fitur):** Membekukan seluruh parameter *backbone* dan melatih *classification head* untuk tujuh kelas.
  2. **Tahap 2 (*Fine-Tuning*):** Membuka blok `layer4` menggunakan *learning rate* yang lebih kecil.
* **Konfigurasi Pelatihan:**
  * **Optimizer:** Adam
  * **Epoch:** 10–15 epoch per tahap
  * **Learning Rate:** `0.001` (Tahap 1) dan `0.0001` (Tahap 2)
  * **Batch Size:** `16`
  * **Augmentasi Data Latih:** *Horizontal flip*, *random crop*, dan perubahan kecerahan

---

## 5. RENCANA SKENARIO PERUBAHAN DATA

Perbedaan kondisi pengambilan gambar dapat menyebabkan pergeseran distribusi masukan (*virtual drift* atau *covariate shift*) dan menurunkan kinerja model. Pengujian dilakukan dengan tiga perubahan citra secara terpisah:
1. **Kecerahan:** Mensimulasikan cahaya terlalu terang/redup.
2. **Gaussian Noise:** Merepresentasikan gangguan sensor kamera.
3. **Gaussian Blur:** Mensimulasikan fokus kamera yang kurang tajam.

Dampak dinilai dengan membandingkan Macro-F1 pada data uji asli dan terdistorsi. Adaptasi dilakukan melalui *fine-tuning* ulang ResNet-18 menggunakan sebagian citra latih yang diberi transformasi kecerahan, derau, dan *blur* secara terkontrol. Model hasil adaptasi diuji kembali pada data uji terdistorsi; Macro-F1 sebelum dan sesudah adaptasi dibandingkan.

---

## 6. PLATFORM TARGET DAN PEMBAGIAN TUGAS ANGGOTA

Model klasifikasi terbaik diintegrasikan sebagai layanan API menggunakan **FastAPI** pada **Google Colab**. API menerima unggahan foto daun tomat melalui *endpoint* HTTP dan mengembalikan prediksi kelas serta *confidence score* dalam format `JSON`. Kinerja operasional diukur melalui latensi inferensi **p50 (median)** dan **p95**.

Implementasi kode dan penyusunan laporan dilakukan secara kolaboratif. Setiap anggota bertanggung jawab pada bagian teknis dan laporan serta melakukan *peer review* terhadap bagian anggota lain.

### Pembagian Tugas

| Anggota | Bagian yang Dipegang |
| :--- | :--- |
| **Yunika** | Data dan protokol evaluasi |
| **Athirah Rahmadani** | Pelatihan tahap 1 |
| **Hayati Toffir** | Pelatihan tahap 2 dan evaluasi akhir |
| **Reva Panglogana** | Skenario perubahan data dan analisis galat |
| **Meysah Amanda Dira Cantika** | FastAPI, latensi, dan penyatuan laporan |

---

## 7. DAFTAR PUSTAKA AWAL

* Attallah, O. (2023). Tomato leaf disease classification via compact convolutional neural networks with transfer learning and feature selection. *Horticulturae*, 9(2), 149. https://doi.org/10.3390/horticulturae9020149
* Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., & Bouchachia, A. (2014). A survey on concept drift adaptation. *ACM Computing Surveys*, 46(4), 1–37. https://doi.org/10.1145/2523813
* He, H., & Garcia, E. A. (2009). Learning from imbalanced data. *IEEE Transactions on Knowledge and Data Engineering*, 21(9), 1263–1284. https://doi.org/10.1109/TKDE.2008.239
* He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 770–778.
* Hendrycks, D., & Dietterich, T. (2019). Benchmarking neural network robustness to common corruptions and perturbations. *International Conference on Learning Representations (ICLR)*. https://arxiv.org/abs/1903.12261
* Hossain, I., Haque, K. R., Rafi, A. A., & Talukder, M. Z. I. (2025). *Tomato leaf diseases* (Version 1) [Data set]. Mendeley Data. https://doi.org/10.17632/93h9p62kg4.1
* Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). Using deep learning for image-based plant disease detection. *Frontiers in Plant Science*, 7, 1419. https://doi.org/10.3389/fpls.2016.01419
* Nawaz, M., Nazir, T., Javed, A., Masood, M., Rashid, J., Kim, J., & Hussain, A. (2022). A robust deep learning approach for tomato plant leaf disease localization and classification. *Scientific Reports*, 12, 18568. https://doi.org/10.1038/s41598-022-21498-5
* Ullah, N., Khan, J. A., Almakdi, S., Alshehri, M. S., Al Qathrady, M., Aldakheel, E. A., & Khafaga, D. S. (2023). A lightweight deep learning-based model for tomato leaf disease classification. *Computers, Materials & Continua*, 77(3), 3969–3992. https://doi.org/10.32604/cmc.2023.041819
* Zhang, K., Wu, Q., Liu, A., & Meng, X. (2018). Can deep learning identify tomato leaf disease? *Advances in Multimedia*, 2018, Article 6710865. https://doi.org/10.1155/2018/6710865
