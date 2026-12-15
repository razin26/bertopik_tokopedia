"""Fungsi bantu untuk halaman Prediksi Batch (upload CSV ulasan baru)."""
import io

import pandas as pd


def read_csv_flexible(file) -> pd.DataFrame:
    """Baca CSV dari upload. Mendeteksi pemisah (; , tab |) dan menghapus BOM,
    sama seperti cara notebook membaca dataset PRDECT-ID."""
    raw = file.read() if hasattr(file, "read") else file
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    lines = text.splitlines()
    header = lines[0] if lines else ""
    sep = max([";", ",", "\t", "|"], key=header.count)
    return pd.read_csv(io.StringIO(text), sep=sep)


def guess_text_column(df: pd.DataFrame) -> tuple[list[str], int]:
    """Kembalikan (daftar kolom teks, indeks kolom yang paling mungkin berisi ulasan)."""
    text_cols = [c for c in df.columns if pd.api.types.is_string_dtype(df[c]) or df[c].dtype == object]
    if not text_cols:
        return [], 0
    if "Customer Review" in text_cols:
        return text_cols, text_cols.index("Customer Review")
    mean_len = {c: df[c].dropna().astype(str).str.len().mean() for c in text_cols}
    best = max(mean_len, key=lambda c: mean_len[c] if pd.notna(mean_len[c]) else -1)
    return text_cols, text_cols.index(best)


def prepare_batch(df: pd.DataFrame, text_col: str, normalize_fn, min_words: int = 4, max_rows: int = 1000):
    """Bersihkan data upload dengan aturan yang sama seperti notebook:
    buang kosong, normalisasi, buang ulasan < min_words kata, buang duplikat.
    Mengembalikan (DataFrame siap prediksi, dict log jumlah baris)."""
    log = {"dibaca": len(df), "dipotong": max(0, len(df) - max_rows)}
    work = df.head(max_rows).copy()

    n0 = len(work)
    work = work[work[text_col].notna()].copy()
    log["kosong"] = n0 - len(work)

    work["teks_bersih"] = work[text_col].astype(str).map(normalize_fn)
    n1 = len(work)
    work = work[work["teks_bersih"].str.split().str.len() >= min_words].copy()
    log["pendek"] = n1 - len(work)

    n2 = len(work)
    work = work.drop_duplicates(subset="teks_bersih", keep="first").copy()
    log["duplikat"] = n2 - len(work)

    log["dianalisis"] = len(work)
    return work, log


def predict_in_batches(model, texts: list[str], batch_size: int = 64, on_progress=None) -> list[int]:
    """Prediksi topik per batch kecil supaya memori aman dan progress bisa ditampilkan."""
    topics: list[int] = []
    total = len(texts)
    for i in range(0, total, batch_size):
        chunk = texts[i : i + batch_size]
        pred, _ = model.transform(chunk)
        topics.extend(int(t) for t in pred)
        if on_progress:
            on_progress(min(i + batch_size, total), total)
    return topics
