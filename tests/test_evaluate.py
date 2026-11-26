"""Modul pengujian unit murni untuk modul evaluasi performa GitBot.

Pengujian ini menguji fungsi-fungsi murni pada src/evaluate.py serta validasi
pembacaan CSV menggunakan data uji kecil dan berkas sementara (tmp_path)
tanpa memuat model NLP maupun memanggil layanan eksternal.
"""

from pathlib import Path
import pytest

from src.evaluate import (
    apakah_prediksi_benar,
    buat_ringkasan_metode,
    ekstrak_top1,
    format_kandidat,
    hitung_akurasi,
    hitung_fallback_rate,
    muat_test_set,
    susun_label_cm,
    tentukan_label_prediksi,
    validasi_kolom_csv,
)


def test_tentukan_label_prediksi_semua_status() -> None:
    """Menguji konversi status respons GitBot menjadi label prediksi tunggal.

    Input    : None
    Output   : None
    Memanggil: tentukan_label_prediksi()
    Dipanggil: pytest
    """
    assert tentukan_label_prediksi({"status": "ok", "intent": "push_pertama"}) == "push_pertama"
    assert tentukan_label_prediksi({"status": "fallback", "intent": None}) == "fallback"
    assert tentukan_label_prediksi({"status": "error", "intent": None}) == "error"
    assert tentukan_label_prediksi({"status": "ok", "intent": None}) == "error"


def test_apakah_prediksi_benar_kasus_normal_dan_khusus() -> None:
    """Menguji penentuan kebenaran prediksi untuk kategori normal, di_luar_topik, dan error.

    Input    : None
    Output   : None
    Memanggil: apakah_prediksi_benar()
    Dipanggil: pytest
    """
    assert apakah_prediksi_benar("setup_awal", "setup_awal", "normal") is True
    assert apakah_prediksi_benar("clone_repo", "setup_awal", "normal") is False
    assert apakah_prediksi_benar("fallback", "fallback", "di_luar_topik") is True
    assert apakah_prediksi_benar("stash", "fallback", "di_luar_topik") is False
    # Prediksi error selalu dihitung salah apa pun target maupun kategorinya
    assert apakah_prediksi_benar("error", "fallback", "di_luar_topik") is False
    assert apakah_prediksi_benar("error", "error", "normal") is False


def test_ekstrak_top1_ada_dan_kosong() -> None:
    """Menguji pengambilan intent_top1 dan skor_top1 terlepas dari threshold.

    Input    : None
    Output   : None
    Memanggil: ekstrak_top1()
    Dipanggil: pytest
    """
    kandidat = [("push_pertama", 0.43219), ("stash", 0.21)]
    assert ekstrak_top1(kandidat) == ("push_pertama", 0.4322)
    assert ekstrak_top1([]) == ("", "")


def test_format_kandidat_ada_dan_kosong() -> None:
    """Menguji pemformatan daftar kandidat menjadi teks dipisah tanda pipa.

    Input    : None
    Output   : None
    Memanggil: format_kandidat()
    Dipanggil: pytest
    """
    kandidat = [("setup_awal", 0.85), ("clone_repo", 0.5), ("stash", 0.12346)]
    assert format_kandidat(kandidat) == "setup_awal:0.8500|clone_repo:0.5000|stash:0.1235"
    assert format_kandidat([]) == ""


def test_hitung_akurasi_dan_fallback_rate() -> None:
    """Menguji perhitungan rasio akurasi dan fallback_rate beserta batas baris kosong.

    Input    : None
    Output   : None
    Memanggil: hitung_akurasi(), hitung_fallback_rate()
    Dipanggil: pytest
    """
    baris_uji = [
        {"benar": True, "intent_prediksi": "setup_awal"},
        {"benar": True, "intent_prediksi": "fallback"},
        {"benar": False, "intent_prediksi": "clone_repo"},
    ]
    assert hitung_akurasi(baris_uji) == 0.6667
    assert hitung_akurasi([]) == ""
    assert hitung_fallback_rate(baris_uji) == 0.3333
    assert hitung_fallback_rate([]) == 0.0


def test_buat_ringkasan_metode_termasuk_kategori_kosong() -> None:
    """Menguji penyusunan ringkasan metrik per metode saat ada kategori tanpa baris uji.

    Input    : None
    Output   : None
    Memanggil: buat_ringkasan_metode()
    Dipanggil: pytest
    """
    baris_metode = [
        {"kategori": "normal", "intent_prediksi": "setup_awal", "benar": True, "waktu_ms": 2.0},
        {"kategori": "normal", "intent_prediksi": "stash", "benar": False, "waktu_ms": 4.0},
        {"kategori": "gaul", "intent_prediksi": "error", "benar": False, "waktu_ms": 1.0},
        {"kategori": "di_luar_topik", "intent_prediksi": "fallback", "benar": True, "waktu_ms": 5.0},
    ]
    ringkas = buat_ringkasan_metode("tfidf", 0.2, baris_metode)
    assert ringkas["metode"] == "tfidf"
    assert ringkas["jumlah_uji"] == 4
    assert ringkas["akurasi"] == 0.5
    assert ringkas["fallback_rate"] == 0.25
    assert ringkas["jumlah_error"] == 1
    assert ringkas["akurasi_normal"] == 0.5
    assert ringkas["akurasi_gaul"] == 0.0
    assert ringkas["akurasi_di_luar_topik"] == 1.0
    # Kategori tanpa baris harus dikosongkan tanpa memicu ZeroDivisionError
    assert ringkas["akurasi_typo"] == ""
    assert ringkas["akurasi_ambigu"] == ""
    assert ringkas["rata_waktu_ms"] == 3.0


def test_susun_label_cm_dengan_dan_tanpa_error() -> None:
    """Menguji urutan label confusion matrix dari KB, fallback, lalu error opsional.

    Input    : None
    Output   : None
    Memanggil: susun_label_cm()
    Dipanggil: pytest
    """
    kb_kecil = {"intents": [{"id": "setup_awal"}, {"id": "stash"}]}
    tanpa_err = susun_label_cm(kb_kecil, ["setup_awal", "fallback"], ["setup_awal", "fallback"])
    assert tanpa_err == ["setup_awal", "stash", "fallback"]

    dengan_err = susun_label_cm(kb_kecil, ["setup_awal"], ["error"])
    assert dengan_err == ["setup_awal", "stash", "fallback", "error"]


def test_validasi_kolom_csv_valid_dan_kurang() -> None:
    """Menguji validasi daftar nama kolom wajib pada header berkas CSV.

    Input    : None
    Output   : None
    Memanggil: validasi_kolom_csv()
    Dipanggil: pytest
    """
    validasi_kolom_csv(["pertanyaan", "intent_benar", "kategori"])
    validasi_kolom_csv(["kategori", "pertanyaan", "intent_benar", "catatan"])

    with pytest.raises(ValueError, match="header"):
        validasi_kolom_csv(None)
    with pytest.raises(ValueError, match="header"):
        validasi_kolom_csv([])
    with pytest.raises(ValueError, match="kategori"):
        validasi_kolom_csv(["pertanyaan", "intent_benar"])


def test_muat_test_set_valid_dengan_utf8_sig(tmp_path: Path) -> None:
    """Menguji pembacaan berkas CSV ber-BOM UTF-8-SIG menggunakan berkas sementara.

    Input    : tmp_path (Path) direktori sementara bawaan pytest
    Output   : None
    Memanggil: muat_test_set()
    Dipanggil: pytest
    """
    berkas = tmp_path / "uji_valid.csv"
    isi = (
        "pertanyaan,intent_benar,kategori\n"
        "cara setel nama git, setup_awal , normal \n"
        "resep nasi goreng,fallback,di_luar_topik\n"
    )
    berkas.write_text(isi, encoding="utf-8-sig")

    hasil = muat_test_set(berkas)
    assert len(hasil) == 2
    assert hasil[0] == {
        "pertanyaan": "cara setel nama git",
        "intent_benar": "setup_awal",
        "kategori": "normal",
    }
    assert hasil[1]["intent_benar"] == "fallback"


def test_muat_test_set_gagal_file_hilang_kolom_salah_atau_kosong(tmp_path: Path) -> None:
    """Menguji penolakan berkas CSV hilang, kolom salah, kosong, atau baris tak lengkap.

    Input    : tmp_path (Path) direktori sementara bawaan pytest
    Output   : None
    Memanggil: muat_test_set()
    Dipanggil: pytest
    """
    with pytest.raises(FileNotFoundError):
        muat_test_set(tmp_path / "tidak_ada.csv")

    csv_kolom_salah = tmp_path / "kolom_salah.csv"
    csv_kolom_salah.write_text("pertanyaan,intent_benar\nhalo,setup_awal\n", encoding="utf-8-sig")
    with pytest.raises(ValueError, match="kategori"):
        muat_test_set(csv_kolom_salah)

    csv_tanpa_baris = tmp_path / "tanpa_baris.csv"
    csv_tanpa_baris.write_text("pertanyaan,intent_benar,kategori\n", encoding="utf-8-sig")
    with pytest.raises(ValueError, match="tidak memiliki baris"):
        muat_test_set(csv_tanpa_baris)

    csv_baris_rusak = tmp_path / "baris_rusak.csv"
    csv_baris_rusak.write_text("pertanyaan,intent_benar,kategori\nhalo_saja\n", encoding="utf-8-sig")
    with pytest.raises(ValueError, match="tidak memiliki kolom lengkap"):
        muat_test_set(csv_baris_rusak)
