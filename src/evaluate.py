"""Modul evaluasi performa model GitBot.

Modul ini menjalankan pengujian komparatif tiga metode matcher (TF-IDF,
MiniLM embedding, dan IndoBERT) terhadap dataset pertanyaan uji, menghitung
metrik performa (akurasi keseluruhan dan per kategori, fallback rate, jumlah
error, rata-rata waktu respons), serta menyimpan hasil evaluasi CSV dan grafik
confusion matrix PNG ke folder hasil/.
"""

import csv
from pathlib import Path
import sys
import time
from typing import Any, Optional, Sequence, Union

import matplotlib

# Gunakan backend non-interaktif Agg agar penyimpanan PNG berjalan tanpa GUI
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

from src.chatbot import GitBot, _buat_matcher
from src.config import BASE_DIR, PATH_KB, PATH_TEST, THRESHOLD
from src.knowledge_base import KBError, daftar_contoh, muat_kb

# Nama folder untuk menyimpan seluruh berkas keluaran evaluasi
# Artinya: Subdirektori di root proyek tempat CSV evaluasi dan gambar PNG disimpan.
# Alasan nilai: 'hasil' mengikuti struktur tetap proyek di AGENTS.md dan PLAN-KODE.md.
NAMA_FOLDER_HASIL = "hasil"

# Path lengkap direktori keluaran evaluasi
# Artinya: Lokasi direktori keluaran evaluasi yang disusun dari root proyek BASE_DIR.
# Alasan nilai: Menggunakan pola BASE_DIR / ... seperti PATH_KB di src/config.py agar lokasi konsisten dari direktori mana pun skrip dijalankan.
PATH_HASIL = BASE_DIR / NAMA_FOLDER_HASIL

# Urutan tetap metode matcher yang dievaluasi secara komparatif
# Artinya: Daftar kode metode yang diuji berurutan dari baseline hingga model pembanding.
# Alasan nilai: Sesuai spesifikasi Tahap 10: tfidf sebagai baseline, embedding sebagai mesin utama, lalu indobert sebagai pembanding.
URUTAN_METODE = ("tfidf", "embedding", "indobert")

# Daftar nama kolom wajib yang harus tersedia pada berkas test set CSV
# Artinya: Tiga kolom minimal skema dataset uji untuk mencocokkan pertanyaan, label benar, dan kategori.
# Alasan nilai: Mengikuti skema baku data/test_questions.csv di PLAN-KODE.md.
KOLOM_TEST_WAJIB = ("pertanyaan", "intent_benar", "kategori")

# Daftar kategori pertanyaan uji untuk pelaporan akurasi terperinci
# Artinya: Lima kelompok kategori pertanyaan pada dataset pengujian.
# Alasan nilai: Sesuai skema kategori di PLAN-KODE.md agar ringkasan.csv memuat kolom per kategori secara konsisten.
KATEGORI_UJI = ("normal", "gaul", "typo", "ambigu", "di_luar_topik")

# Urutan kolom baku pada berkas hasil_evaluasi.csv
# Artinya: Susunan header kolom detail prediksi untuk setiap pasangan (metode, pertanyaan).
# Alasan nilai: Memudahkan analisis kesalahan dan simulasi threshold offline pada Tahap 11.
KOLOM_HASIL_EVALUASI = (
    "metode",
    "pertanyaan",
    "kategori",
    "intent_benar",
    "intent_prediksi",
    "status",
    "skor",
    "intent_top1",
    "skor_top1",
    "kandidat",
    "benar",
    "waktu_ms",
)

# Urutan kolom baku pada berkas ringkasan.csv
# Artinya: Susunan header kolom metrik ringkas per metode pencocokan.
# Alasan nilai: Menyajikan metrik akurasi total, akurasi tiap kategori, fallback rate, jumlah error, dan rata-rata waktu.
KOLOM_RINGKASAN = (
    "metode",
    "threshold",
    "jumlah_uji",
    "akurasi",
    "fallback_rate",
    "jumlah_error",
    "akurasi_normal",
    "akurasi_gaul",
    "akurasi_typo",
    "akurasi_ambigu",
    "akurasi_di_luar_topik",
    "rata_waktu_ms",
)


def validasi_kolom_csv(fieldnames: Optional[Sequence[str]]) -> None:
    """Memvalidasi keberadaan kolom wajib pada header berkas CSV test set.

    Input    : fieldnames (Optional[Sequence[str]]) daftar nama kolom header CSV
    Output   : None jika lengkap; melempar ValueError jika kosong atau ada kolom hilang
    Memanggil: str.join() untuk menyusun pesan kolom yang hilang
    Dipanggil: muat_test_set(), tests/test_evaluate.py
    """
    if not fieldnames:
        raise ValueError("Berkas test set CSV kosong atau tidak memiliki header kolom.")
    hilang = [kolom for kolom in KOLOM_TEST_WAJIB if kolom not in fieldnames]
    if hilang:
        daftar = ", ".join(hilang)
        raise ValueError(f"Kolom wajib CSV tidak ditemukan: {daftar}.")


def _ekstrak_baris_csv(pembaca: csv.DictReader) -> list[dict[str, str]]:
    """Membaca seluruh baris pertanyaan uji dari DictReader dan memeriksa kelengkapannya.

    Input    : pembaca (csv.DictReader) objek pembaca CSV yang header-nya sudah valid
    Output   : list[dict[str, str]] daftar baris uji berisi pertanyaan, intent_benar, kategori
    Memanggil: any(), dict.get(), str.strip()
    Dipanggil: muat_test_set()
    """
    daftar: list[dict[str, str]] = []
    for idx, baris in enumerate(pembaca, start=2):
        # Baris CSV yang kurang kolomnya menghasilkan nilai None pada DictReader
        if any(baris.get(kolom) is None for kolom in KOLOM_TEST_WAJIB):
            raise ValueError(f"Baris ke-{idx} pada berkas CSV tidak memiliki kolom lengkap.")
        daftar.append(
            {
                "pertanyaan": baris["pertanyaan"],
                "intent_benar": baris["intent_benar"].strip(),
                "kategori": baris["kategori"].strip(),
            }
        )
    if not daftar:
        raise ValueError("Berkas test set CSV tidak memiliki baris pertanyaan uji.")
    return daftar


def muat_test_set(path: Union[str, Path]) -> list[dict[str, str]]:
    """Memuat dan memvalidasi dataset pertanyaan uji dari berkas CSV UTF-8-SIG.

    Input    : path (Union[str, Path]) lokasi berkas CSV pertanyaan uji
    Output   : list[dict[str, str]] daftar pertanyaan beserta intent_benar dan kategori
    Memanggil: Path(), open(), csv.DictReader(), validasi_kolom_csv(), _ekstrak_baris_csv()
    Dipanggil: _muat_data_evaluasi(), tests/test_evaluate.py
    """
    path_obj = Path(path)
    try:
        # Encoding utf-8-sig otomatis menghapus karakter BOM jika berkas disimpan dari Excel
        with open(path_obj, "r", encoding="utf-8-sig", newline="") as berkas:
            pembaca = csv.DictReader(berkas)
            validasi_kolom_csv(pembaca.fieldnames)
            return _ekstrak_baris_csv(pembaca)
    except (UnicodeDecodeError, csv.Error) as err:
        raise ValueError(f"Format atau encoding berkas test set tidak valid: {err}") from err


def _muat_data_evaluasi() -> Optional[tuple[dict, list[dict[str, str]]]]:
    """Memuat knowledge base dan dataset test set dengan penanganan galat eksplisit.

    Input    : None
    Output   : Optional[tuple[dict, list[dict[str, str]]]] pasangan (kb, daftar_uji) atau None jika gagal
    Memanggil: muat_kb(), muat_test_set(), print()
    Dipanggil: main()
    """
    try:
        kb = muat_kb(PATH_KB)
        daftar_uji = muat_test_set(PATH_TEST)
        return kb, daftar_uji
    except KBError as err:
        print(f"Gagal memuat knowledge base: {err}", file=sys.stderr)
    except FileNotFoundError as err:
        print(f"Berkas test set tidak ditemukan ({PATH_TEST}): {err}", file=sys.stderr)
    except PermissionError as err:
        print(f"Izin ditolak saat membaca berkas test set ({PATH_TEST}): {err}", file=sys.stderr)
    except (ValueError, OSError) as err:
        print(f"Gagal memuat berkas test set ({PATH_TEST}): {err}", file=sys.stderr)
    return None


def tentukan_label_prediksi(hasil: dict) -> str:
    """Menentukan label prediksi tunggal dari dictionary respons GitBot.jawab.

    Input    : hasil (dict) keluaran dari GitBot.jawab()
    Output   : str label prediksi ('<intent_id>', 'fallback', atau 'error')
    Memanggil: dict.get()
    Dipanggil: _evaluasi_satu_pertanyaan(), tests/test_evaluate.py
    """
    status = hasil.get("status")
    if status == "ok":
        intent = hasil.get("intent")
        return str(intent) if intent else "error"
    if status == "fallback":
        return "fallback"
    return "error"


def apakah_prediksi_benar(label_prediksi: str, intent_benar: str, kategori: str) -> bool:
    """Memeriksa kebenaran label prediksi terhadap label target dan kategori soal.

    Input    : label_prediksi (str), intent_benar (str), kategori (str)
    Output   : bool True jika prediksi dianggap benar, False jika salah
    Memanggil: tidak memanggil fungsi eksternal (fungsi murni)
    Dipanggil: _evaluasi_satu_pertanyaan(), tests/test_evaluate.py
    """
    # Prediksi berstatus error selalu dihitung salah pada seluruh kategori
    if label_prediksi == "error":
        return False
    # Pertanyaan di luar topik hanya benar jika chatbot mengembalikan respons fallback
    if kategori == "di_luar_topik":
        return label_prediksi == "fallback"
    return label_prediksi == intent_benar


def ekstrak_top1(kandidat: Sequence[tuple[str, float]]) -> tuple[str, Union[float, str]]:
    """Mengambil intent dan skor kandidat peringkat pertama terlepas dari threshold.

    Input    : kandidat (Sequence[tuple[str, float]]) daftar kandidat hasil GitBot.jawab()
    Output   : tuple[str, Union[float, str]] pasangan (intent_top1, skor_top1) atau ("", "")
    Memanggil: round(), float()
    Dipanggil: _evaluasi_satu_pertanyaan(), tests/test_evaluate.py
    """
    if not kandidat:
        return "", ""
    # Menyimpan kandidat teratas agar batas threshold dapat disimulasikan offline di Tahap 11
    intent_top1, skor_top1 = kandidat[0]
    return str(intent_top1), round(float(skor_top1), 4)


def format_kandidat(kandidat: Sequence[tuple[str, float]]) -> str:
    """Memformat daftar kandidat menjadi string ringkas 'id:skor|id:skor|id:skor'.

    Input    : kandidat (Sequence[tuple[str, float]]) daftar pasangan (intent_id, skor)
    Output   : str teks kandidat terformat atau string kosong jika tidak ada kandidat
    Memanggil: str.join(), float()
    Dipanggil: _evaluasi_satu_pertanyaan(), tests/test_evaluate.py
    """
    if not kandidat:
        return ""
    return "|".join(f"{cid}:{float(cskor):.4f}" for cid, cskor in kandidat)


def hitung_akurasi(baris: Sequence[dict]) -> Union[float, str]:
    """Menghitung rasio akurasi (0-1, 4 desimal) atau string kosong jika baris kosong.

    Input    : baris (Sequence[dict]) daftar baris evaluasi yang memiliki kunci 'benar'
    Output   : Union[float, str] akurasi 4 desimal atau "" bila tidak ada baris uji
    Memanggil: sum(), len(), round()
    Dipanggil: buat_ringkasan_metode(), tests/test_evaluate.py
    """
    if not baris:
        return ""
    jumlah_benar = sum(1 for item in baris if item["benar"])
    return round(jumlah_benar / len(baris), 4)


def hitung_fallback_rate(baris: Sequence[dict]) -> float:
    """Menghitung rasio prediksi fallback terhadap seluruh jumlah pertanyaan uji.

    Input    : baris (Sequence[dict]) daftar baris evaluasi suatu metode
    Output   : float rasio fallback dalam rentang [0.0, 1.0] dibulatkan 4 desimal
    Memanggil: sum(), len(), round()
    Dipanggil: buat_ringkasan_metode(), tests/test_evaluate.py
    """
    if not baris:
        return 0.0
    jumlah_fallback = sum(1 for item in baris if item["intent_prediksi"] == "fallback")
    return round(jumlah_fallback / len(baris), 4)


def buat_ringkasan_metode(metode: str, threshold: float, baris_metode: Sequence[dict]) -> dict:
    """Menyusun satu baris metrik ringkasan evaluasi untuk sebuah metode pencocokan.

    Input    : metode (str), threshold (float), baris_metode (Sequence[dict])
    Output   : dict berisi seluruh kolom ringkasan.csv untuk metode tersebut
    Memanggil: hitung_akurasi(), hitung_fallback_rate(), sum(), len(), round()
    Dipanggil: _evaluasi_semua_metode(), tests/test_evaluate.py
    """
    jumlah_uji = len(baris_metode)
    akurasi_total = hitung_akurasi(baris_metode)
    total_ms = sum(item["waktu_ms"] for item in baris_metode)
    ringkasan: dict[str, Any] = {
        "metode": metode,
        "threshold": threshold,
        "jumlah_uji": jumlah_uji,
        "akurasi": akurasi_total if akurasi_total != "" else 0.0,
        "fallback_rate": hitung_fallback_rate(baris_metode),
        "jumlah_error": sum(1 for item in baris_metode if item["intent_prediksi"] == "error"),
        "rata_waktu_ms": round(total_ms / jumlah_uji, 4) if jumlah_uji else 0.0,
    }
    for kat in KATEGORI_UJI:
        baris_kat = [item for item in baris_metode if item["kategori"] == kat]
        ringkasan[f"akurasi_{kat}"] = hitung_akurasi(baris_kat)
    return ringkasan


def susun_label_cm(kb: dict, y_true: Sequence[str], y_pred: Sequence[str]) -> list[str]:
    """Menyusun daftar urutan label confusion matrix sesuai urutan KB, fallback, lalu error.

    Input    : kb (dict), y_true (Sequence[str]), y_pred (Sequence[str])
    Output   : list[str] daftar label terurut untuk sumbu confusion matrix
    Memanggil: dict.get(), list.append()
    Dipanggil: _simpan_semua_keluaran(), tests/test_evaluate.py
    """
    labels = [
        item["id"]
        for item in kb.get("intents", [])
        if isinstance(item, dict) and item.get("id")
    ]
    if "fallback" not in labels:
        labels.append("fallback")
    # Label error ditambahkan hanya jika muncul pada hasil prediksi atau label target
    if ("error" in y_pred or "error" in y_true) and "error" not in labels:
        labels.append("error")
    return labels


def _siapkan_bot(metode: str, kb: dict, contoh: list[tuple[str, str]]) -> Optional[GitBot]:
    """Membangun matcher, melatih pada contoh KB, dan membungkusnya ke dalam GitBot.

    Input    : metode (str), kb (dict), contoh (list[tuple[str, str]])
    Output   : Optional[GitBot] instansi GitBot siap pakai atau None bila gagal dimuat
    Memanggil: _buat_matcher(), matcher.fit(), GitBot(), print()
    Dipanggil: _evaluasi_semua_metode()
    """
    print(f"Memuat dan melatih metode '{metode}'...")
    try:
        matcher = _buat_matcher(metode)
        matcher.fit(contoh)
        return GitBot(kb, matcher, float(THRESHOLD[metode]))
    except (RuntimeError, ValueError, TypeError, OSError) as err:
        pesan = f"[PERINGATAN] Metode '{metode}' dilewati karena gagal dimuat/dilatih: {err}"
        if metode == "indobert":
            pesan += "\nCatatan: Pastikan model IndoBERT sudah ter-cache atau koneksi internet aktif."
        print(pesan, file=sys.stderr)
        return None


def _evaluasi_satu_pertanyaan(bot: GitBot, metode: str, item: dict[str, str]) -> dict:
    """Menjalankan satu pertanyaan uji pada GitBot dan mencatat hasil serta waktunya.

    Input    : bot (GitBot), metode (str), item (dict[str, str])
    Output   : dict satu baris lengkap untuk berkas hasil_evaluasi.csv
    Memanggil: time.perf_counter(), bot.jawab(), tentukan_label_prediksi(), ekstrak_top1(), format_kandidat(), apakah_prediksi_benar()
    Dipanggil: _jalankan_evaluasi_metode()
    """
    # Hanya waktu inferensi per pertanyaan yang diukur; muat model dan fit tidak termasuk
    t_mulai = time.perf_counter()
    hasil = bot.jawab(item["pertanyaan"])
    waktu_ms = round((time.perf_counter() - t_mulai) * 1000.0, 4)
    prediksi = tentukan_label_prediksi(hasil)
    kandidat = hasil.get("kandidat") or []
    intent_top1, skor_top1 = ekstrak_top1(kandidat)
    benar = apakah_prediksi_benar(prediksi, item["intent_benar"], item["kategori"])
    return {
        "metode": metode, "pertanyaan": item["pertanyaan"],
        "kategori": item["kategori"], "intent_benar": item["intent_benar"],
        "intent_prediksi": prediksi, "status": hasil.get("status", "error"),
        "skor": round(float(hasil.get("skor", 0.0)), 4),
        "intent_top1": intent_top1, "skor_top1": skor_top1,
        "kandidat": format_kandidat(kandidat), "benar": benar, "waktu_ms": waktu_ms,
    }


def _jalankan_evaluasi_metode(
    metode: str, bot: GitBot, daftar_uji: list[dict[str, str]]
) -> list[dict]:
    """Menjalankan pemanasan lalu mengevaluasi seluruh pertanyaan uji untuk satu metode.

    Input    : metode (str), bot (GitBot), daftar_uji (list[dict[str, str]])
    Output   : list[dict] daftar baris hasil evaluasi metode tersebut
    Memanggil: bot.jawab(), _evaluasi_satu_pertanyaan()
    Dipanggil: _evaluasi_semua_metode()
    """
    # Satu panggilan pemanasan pada pertanyaan pertama agar inisialisasi awal tidak merusak rata-rata waktu
    if daftar_uji:
        bot.jawab(daftar_uji[0]["pertanyaan"])
    return [_evaluasi_satu_pertanyaan(bot, metode, item) for item in daftar_uji]


def _evaluasi_semua_metode(
    kb: dict, daftar_uji: list[dict[str, str]]
) -> Optional[tuple[list[dict], list[dict], dict[str, tuple[list[str], list[str]]]]]:
    """Menjalankan evaluasi untuk seluruh metode pada URUTAN_METODE yang tersedia.

    Input    : kb (dict), daftar_uji (list[dict[str, str]])
    Output   : Optional[tuple] berisi (semua_baris, ringkasan_semua, data_cm) atau None
    Memanggil: daftar_contoh(), _siapkan_bot(), _jalankan_evaluasi_metode(), buat_ringkasan_metode()
    Dipanggil: main()
    """
    contoh_kb = daftar_contoh(kb)
    if not contoh_kb:
        print("Knowledge base tidak memiliki contoh kalimat untuk melatih matcher.", file=sys.stderr)
        return None
    semua_baris, ringkasan_semua, data_cm = [], [], {}
    for metode in URUTAN_METODE:
        bot = _siapkan_bot(metode, kb, contoh_kb)
        if bot is None:
            continue
        baris_m = _jalankan_evaluasi_metode(metode, bot, daftar_uji)
        semua_baris.extend(baris_m)
        ringkasan_semua.append(buat_ringkasan_metode(metode, float(THRESHOLD[metode]), baris_m))
        data_cm[metode] = ([b["intent_benar"] for b in baris_m], [b["intent_prediksi"] for b in baris_m])
    if not ringkasan_semua:
        print("Tidak ada metode matcher yang berhasil dievaluasi.", file=sys.stderr)
        return None
    return semua_baris, ringkasan_semua, data_cm


def simpan_csv(path: Union[str, Path], fieldnames: Sequence[str], rows: Sequence[dict]) -> None:
    """Menyimpan daftar dictionary ke berkas CSV dengan encoding UTF-8-SIG.

    Input    : path (Union[str, Path]), fieldnames (Sequence[str]), rows (Sequence[dict])
    Output   : None
    Memanggil: Path(), Path.mkdir(), open(), csv.DictWriter()
    Dipanggil: _simpan_semua_keluaran()
    """
    path_obj = Path(path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)
    with open(path_obj, "w", encoding="utf-8-sig", newline="") as berkas:
        penulis = csv.DictWriter(berkas, fieldnames=list(fieldnames))
        penulis.writeheader()
        penulis.writerows(rows)


def _anotasi_sel_cm(ax: Any, cm: Any) -> None:
    """Menuliskan angka jumlah prediksi pada tiap sel non-nol matriks kebingungan.

    Input    : ax (Any) objek Axes matplotlib, cm (Any) matriks confusion_matrix 2D
    Output   : None
    Memanggil: ax.text()
    Dipanggil: simpan_confusion_matrix()
    """
    ambang = cm.max() / 2.0 if cm.size > 0 else 0.0
    for baris in range(cm.shape[0]):
        for kolom in range(cm.shape[1]):
            nilai = int(cm[baris, kolom])
            # Sel bernilai 0 dibiarkan kosong agar pola kesalahan lebih mudah dibaca
            if nilai != 0:
                warna = "white" if nilai > ambang else "black"
                ax.text(kolom, baris, str(nilai), ha="center", va="center", color=warna, fontsize=8)


def _atur_tampilan_cm(fig: Any, ax: Any, im: Any, labels: Sequence[str], metode: str) -> None:
    """Mengatur skala warna, label sumbu terputar, dan judul grafik confusion matrix.

    Input    : fig, ax, im, labels (Sequence[str]), metode (str)
    Output   : None
    Memanggil: fig.colorbar(), ax.set_xticks(), ax.set_yticks(), ax.set_xticklabels(), ax.set_yticklabels(), ax.set_title()
    Dipanggil: simpan_confusion_matrix()
    """
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    indeks = list(range(len(labels)))
    ax.set_xticks(indeks)
    ax.set_yticks(indeks)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Benar")
    ax.set_title(f"Confusion Matrix - {metode}")


def simpan_confusion_matrix(
    path_gambar: Union[str, Path], y_true: Sequence[str], y_pred: Sequence[str],
    labels: Sequence[str], metode: str,
) -> None:
    """Membuat dan menyimpan gambar confusion matrix PNG untuk satu metode evaluasi.

    Input    : path_gambar, y_true, y_pred, labels, metode (str)
    Output   : None
    Memanggil: confusion_matrix(), plt.subplots(), ax.imshow(), _atur_tampilan_cm(), _anotasi_sel_cm(), fig.savefig(), plt.close()
    Dipanggil: _simpan_semua_keluaran()
    """
    path_obj = Path(path_gambar)
    path_obj.parent.mkdir(parents=True, exist_ok=True)
    # Baris mewakili label benar (y_true) dan kolom mewakili label prediksi (y_pred)
    cm = confusion_matrix(list(y_true), list(y_pred), labels=list(labels))
    fig, ax = plt.subplots(figsize=(12, 10))
    try:
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        _atur_tampilan_cm(fig, ax, im, labels, metode)
        _anotasi_sel_cm(ax, cm)
        fig.tight_layout()
        fig.savefig(path_obj, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)


def _simpan_semua_keluaran(
    kb: dict, semua_baris: Sequence[dict], ringkasan_semua: Sequence[dict],
    data_cm: dict[str, tuple[list[str], list[str]]],
) -> Optional[list[Path]]:
    """Menyimpan CSV evaluasi, ringkasan, dan PNG confusion matrix ke folder hasil/.

    Input    : kb, semua_baris, ringkasan_semua, data_cm
    Output   : Optional[list[Path]] daftar path berkas tersimpan atau None jika gagal tulis
    Memanggil: PATH_HASIL.mkdir(), simpan_csv(), susun_label_cm(), simpan_confusion_matrix()
    Dipanggil: main()
    """
    tersimpan: list[Path] = [PATH_HASIL / "hasil_evaluasi.csv", PATH_HASIL / "ringkasan.csv"]
    try:
        PATH_HASIL.mkdir(parents=True, exist_ok=True)
        simpan_csv(tersimpan[0], KOLOM_HASIL_EVALUASI, semua_baris)
        simpan_csv(tersimpan[1], KOLOM_RINGKASAN, ringkasan_semua)
        for metode, (y_true, y_pred) in data_cm.items():
            path_cm = PATH_HASIL / f"cm_{metode}.png"
            simpan_confusion_matrix(path_cm, y_true, y_pred, susun_label_cm(kb, y_true, y_pred), metode)
            tersimpan.append(path_cm)
        return tersimpan
    except PermissionError as err:
        print(f"Gagal menulis berkas (tutup berkas jika sedang dibuka di Excel): {err}", file=sys.stderr)
    except OSError as err:
        print(f"Gagal menyimpan berkas keluaran ke '{PATH_HASIL}': {err}", file=sys.stderr)
    return None


def _cetak_ringkasan(ringkasan_semua: Sequence[dict], berkas_tersimpan: Sequence[Path]) -> None:
    """Mencetak tabel ringkasan metrik evaluasi dan lokasi berkas keluaran ke terminal.

    Input    : ringkasan_semua (Sequence[dict]), berkas_tersimpan (Sequence[Path])
    Output   : None
    Memanggil: print()
    Dipanggil: main()
    """
    print("\n=== Ringkasan Hasil Evaluasi GitBot ===")
    print("Metode     | Threshold | Uji | Akurasi | Fallback | Error | Rata Waktu (ms)")
    print("-" * 77)
    for row in ringkasan_semua:
        print(
            f"{row['metode']:<10} | {row['threshold']:>9.2f} | {row['jumlah_uji']:>3} | "
            f"{row['akurasi']:>7.4f} | {row['fallback_rate']:>8.4f} | "
            f"{row['jumlah_error']:>5} | {row['rata_waktu_ms']:>15.4f}"
        )
    print("\nLokasi berkas keluaran:")
    for berkas in berkas_tersimpan:
        print(f"- {berkas}")


def main() -> int:
    """Titik masuk utama eksekusi skrip evaluasi komparatif tiga metode GitBot.

    Input    : None
    Output   : int kode keluar (0 jika sukses, 1 jika terjadi kegagalan fatal)
    Memanggil: _muat_data_evaluasi(), _evaluasi_semua_metode(), _simpan_semua_keluaran(), _cetak_ringkasan()
    Dipanggil: modul evaluate (__main__)
    """
    data = _muat_data_evaluasi()
    if data is None:
        return 1
    kb, daftar_uji = data
    hasil_eval = _evaluasi_semua_metode(kb, daftar_uji)
    if hasil_eval is None:
        return 1
    semua_baris, ringkasan_semua, data_cm = hasil_eval
    berkas = _simpan_semua_keluaran(kb, semua_baris, ringkasan_semua, data_cm)
    if berkas is None:
        return 1
    _cetak_ringkasan(ringkasan_semua, berkas)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
