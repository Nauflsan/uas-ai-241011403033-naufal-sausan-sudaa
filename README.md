# GitBot - Chatbot Asisten Git & GitHub

GitBot adalah aplikasi chatbot asisten Git & GitHub berbasis pengetahuan terstruktur (*retrieval* berbasis kemiripan makna / *cosine similarity*) untuk tugas Ujian Akhir Semester (UAS) Kecerdasan Buatan Unpam (Kategori D). Seluruh pemrosesan berjalan lokal di komputer (CPU-only) tanpa memanggil API AI eksternal.

## Identitas dan deskripsi

| | |
|---|---|
| Nama | Naufal Sausan Su'daa |
| NIM | 241011403033 |
| Kelas | 05TPLP012 |
| Mata kuliah | Kecerdasan Buatan |

## Fitur

- **Pilihan metode pencocokan**: TF-IDF (*baseline*), MiniLM (`paraphrase-multilingual-MiniLM-L12-v2`), dan IndoBERT (`indobenchmark/indobert-base-p1`).
- **Slider threshold**: Pengaturan ambang batas kemiripan minimum secara dinamis pada antarmuka web.
- **Tiga kandidat teratas**: Menampilkan hingga 3 intent kandidat terdekat beserta skor kemiripannya.
- **Mekanisme fallback**: Mengalihkan ke jawaban *fallback* bila skor teratas berada di bawah *threshold*.
- **Validasi input**: Menolak masukan kosong/spasi saja, tanpa huruf atau angka (hanya simbol/emoji), serta teks lebih dari 300 karakter.
- **Tombol reset percakapan**: Menghapus riwayat obrolan pada sesi aktif Streamlit.

## Data

- `data/knowledge_base.json` — basis pengetahuan: 18 intent, masing-masing 8 contoh kalimat, jawaban, perintah Git, dan sumber, ditambah jawaban *fallback*.
- `data/test_questions.csv` — 40 pertanyaan uji berlabel (normal 10, gaul 10, typo 7, ambigu 5, di luar topik 8), terpisah dari contoh KB.

## Cara Mendapatkan Kode

Pilih salah satu:

1. **Clone dari GitHub**
   ```bash
   git clone https://github.com/Nauflsan/uas-ai-241011403033-naufal-sausan-sudaa
   ```
2. **Unduh ZIP langsung dari GitHub**: buka halaman repositori, klik **Code → Download ZIP**, lalu ekstrak.
3. **Unduh ZIP dari Google Drive**: https://drive.google.com/drive/folders/1KqwS3SmUkelvIqe7OqrJrOB2SU8JJccO?usp=sharing, masuk ke folder gitbot-uas, unduh zip, Ekstrak, lalu buka terminal di folder hasil ekstrak.

Ketiganya menghasilkan isi yang sama. Lanjutkan ke bagian Instalasi.

## Instalasi

Dibutuhkan Python (diuji dengan Python 3.14.2; versi lain belum diuji) dan koneksi internet untuk pemasangan awal.

**Windows (PowerShell):**

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

**Linux / macOS:**

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**Catatan model**: Model MiniLM dan IndoBERT akan diunduh dari Hugging Face saat pertama kali dipakai (memerlukan koneksi internet sekali di awal), dan setelah itu berjalan secara lokal dari *cache*. Model tidak disertakan di repositori. Metode TF-IDF tidak memerlukan unduhan model.

## Cara Menjalankan

Pastikan *virtual environment* sudah aktif:

- **Antarmuka web Streamlit** (buka http://localhost:8501):
  ```
  streamlit run app.py
  ```
**Catatan** : Setelah menjalankan streamlit run app.py pertama kali dan tidak muncul apapun, lakukan hal ini di terminal:
- buka terminal yang tadi menjalankan streamlit pertama kali
- tekan ctrl+c
- lalu jalankan ulang streamlit nya dengan perintah yang sama streamlit run app.py

 

- **Chatbot mode terminal (CLI)**:
  ```
  python -m src.chatbot
  ```
- **Skrip evaluasi komparatif**:
  ```
  python -m src.evaluate
  ```
- **Pengujian otomatis (pytest)**:
  ```
  python -m pytest tests -q
  ```

## Contoh Input

- Bagaimana cara membuat branch baru dan langsung berpindah ke branch tersebut?
- Bagaimana cara membatalkan commit terakhir yang belum di-push tanpa menghapus perubahan pada file?
- Gw tanpa sengaja push file .env yang berisi password ke GitHub. Bagaimana cara mengatasinya?

## Struktur Folder

Struktur berikut disesuaikan dengan daftar berkas terlacak (`git ls-files`):

```text
.
├── .gitignore
├── .streamlit/
│   └── config.toml
├── AGENTS.md
├── README.md
├── requirements.txt
├── app.py
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── knowledge_base.py
│   ├── preprocessing.py
│   ├── matcher.py
│   ├── chatbot.py
│   ├── evaluate.py
│   └── style.py
├── data/
│   ├── knowledge_base.json
│   └── test_questions.csv
├── tests/
│   ├── test_app.py
│   ├── test_chatbot.py
│   ├── test_evaluate.py
│   ├── test_knowledge_base.py
│   ├── test_matcher.py
│   └── test_preprocessing.py
└── hasil/
    ├── cm_embedding.png
    ├── cm_indobert.png
    ├── cm_tfidf.png
    ├── hasil_evaluasi.csv
    ├── ringkasan.csv
    ├── sweep_threshold.csv
    └── sweep_threshold.png
```

## Hasil Evaluasi

Ringkasan metrik dari `hasil/ringkasan.csv`:

| Metode | Threshold | Akurasi | Fallback Rate | Rata-rata Waktu (ms) |
| --- | --- | --- | --- | --- |
| `tfidf` | `0.2` | `0.525` | `0.0` | `3.8966` |
| `embedding` | `0.5` | `0.625` | `0.175` | `126.1885` |
| `indobert` | `0.6` | `0.325` | `0.125` | `237.3306` |

Catatan evaluasi:
- Evaluasi dijalankan pada 40 pertanyaan uji (`data/test_questions.csv`).
- *Threshold* IndoBERT (`0.6`) dituning pada *test set* yang sama.
- Waktu respons diukur di satu laptop, satu pengukuran per run, dan bervariasi antar-run (dua run: TF-IDF 3.9-5.5 ms, MiniLM 85-126 ms, IndoBERT 223-237 ms). Tabel menampilkan run terakhir..

## Keterbatasan

- Jawaban bersifat tetap dari *knowledge base* (bukan model generatif).
- Tidak memiliki memori percakapan (*stateless* per pertanyaan).
- Performa cenderung lemah pada pertanyaan yang sangat pendek.
- Cakupan pengetahuan terbatas pada 18 intent seputar Git & GitHub.

## Lingkungan Uji

- **Sistem Operasi**: Windows
- **Versi Python**: 3.14.2
- **Catatan peringatan**: `DeprecationWarning` dari `sentence_transformers.models` diketahui dan tidak memengaruhi hasil.

