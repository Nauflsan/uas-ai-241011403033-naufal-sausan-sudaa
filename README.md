# GitBot — Chatbot Asisten Git & GitHub

GitBot adalah aplikasi chatbot asisten Git & GitHub berbasis pengetahuan terstruktur (*retrieval* berbasis kemiripan makna / *cosine similarity*) untuk tugas Ujian Akhir Semester (UAS) Kecerdasan Buatan Unpam (Kategori D). Seluruh pemrosesan berjalan lokal di komputer (CPU-only) tanpa memanggil API AI eksternal.

## Fitur

- **Pilihan metode pencocokan**: TF-IDF (*baseline*), MiniLM (`paraphrase-multilingual-MiniLM-L12-v2`), dan IndoBERT (`indobenchmark/indobert-base-p1`).
- **Slider threshold**: Pengaturan ambang batas kemiripan minimum secara dinamis pada antarmuka web.
- **Tiga kandidat teratas**: Menampilkan hingga 3 intent kandidat terdekat beserta skor kemiripannya.
- **Mekanisme fallback**: Mengalihkan ke jawaban *fallback* bila skor teratas berada di bawah *threshold*.
- **Validasi input**: Menolak masukan kosong/spasi saja, tanpa huruf atau angka (hanya simbol/emoji), serta teks lebih dari 300 karakter.
- **Tombol reset percakapan**: Menghapus riwayat obrolan pada sesi aktif Streamlit.

## Instalasi (Windows)

Buka terminal pada direktori proyek, buat dan aktifkan *virtual environment*, lalu pasang dependensi:

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

**Catatan model**: Model MiniLM dan IndoBERT akan diunduh dari Hugging Face saat pertama kali dipakai (memerlukan koneksi internet sekali di awal), dan setelah itu berjalan secara lokal dari *cache*.

## Cara Menjalankan

Pastikan *virtual environment* sudah aktif:

- **Antarmuka web Streamlit**:
  ```powershell
  streamlit run app.py
  ```
- **Chatbot mode terminal (CLI)**:
  ```powershell
  python -m src.chatbot
  ```
- **Skrip evaluasi komparatif**:
  ```powershell
  python -m src.evaluate
  ```
- **Pengujian otomatis (pytest)**:
  ```powershell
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

