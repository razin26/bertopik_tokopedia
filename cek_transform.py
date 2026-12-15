"""Cek apakah model yang dimuat di app memberi topik yang sama dengan notebook.

Butuh di folder yang sama:
  - bertopic_model.zip
  - hasil_bertopic_testing.csv
"""
import os
import shutil
import zipfile

import pandas as pd
from bertopic import BERTopic

ZIP_PATH = "bertopic_model.zip"
EXTRACT_DIR = "bertopic_model_cek"
CSV_PATH = "hasil_bertopic_testing.csv"
N_SAMPLE = 200

# 1. Muat model dengan cara yang sama seperti app.py
shutil.rmtree(EXTRACT_DIR, ignore_errors=True)
with zipfile.ZipFile(ZIP_PATH) as z:
    z.extractall(EXTRACT_DIR)
subfolders = [f.path for f in os.scandir(EXTRACT_DIR) if f.is_dir()]
path = subfolders[0] if subfolders and not os.path.exists(os.path.join(EXTRACT_DIR, "config.json")) else EXTRACT_DIR
model = BERTopic.load(path)

print("\n=== Komponen model setelah dimuat ===")
print("umap_model    :", type(getattr(model, "umap_model", None)).__name__)
print("hdbscan_model :", type(getattr(model, "hdbscan_model", None)).__name__)

# 2. Ambil sampel data testing (teks sudah dinormalisasi di kolom text_clean)
df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
sample = df.sample(N_SAMPLE, random_state=42).reset_index(drop=True)

# 3. Prediksi ulang dengan model yang dimuat
pred, _ = model.transform(sample["text_clean"].tolist())
sample["topic_app"] = pred

# 4. Bandingkan dengan topik dari notebook
match = (sample["topic"] == sample["topic_app"]).mean()
print("\n=== Hasil perbandingan ===")
print(f"Kecocokan topik notebook vs app : {match:.1%}")
print(f"Outlier (-1) di notebook        : {(sample['topic'] == -1).sum()} dari {N_SAMPLE}")
print(f"Outlier (-1) di app (transform) : {(sample['topic_app'] == -1).sum()} dari {N_SAMPLE}")

beda = sample[sample["topic"] != sample["topic_app"]]
print(f"\nJumlah yang berbeda: {len(beda)}")
if len(beda):
    print(pd.crosstab(beda["topic"], beda["topic_app"], rownames=["notebook"], colnames=["app"]))
    print("\nContoh yang berbeda:")
    print(beda[["text_clean", "topic", "topic_app"]].head(8).to_string(max_colwidth=70))
