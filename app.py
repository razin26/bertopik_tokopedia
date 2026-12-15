import os
import re
import shutil
import zipfile

import pandas as pd
import plotly.express as px
import streamlit as st
from bertopic import BERTopic

import batch_utils as bu
import ui_components as ui

# 1. Konfigurasi Halaman & Tema Desain
st.set_page_config(
    page_title="Analisis Topik & Emosi Tokopedia",
    layout="wide",
    initial_sidebar_state="expanded",
)
ui.load_css()

# 2. Preprocessing Teks (Sesuai Bagian 3.1 Notebook)
SLANG = {
    "yg": "yang", "yng": "yang", "dgn": "dengan", "dg": "dengan", "dlm": "dalam",
    "tdk": "tidak", "gak": "tidak", "ga": "tidak", "gk": "tidak", "ngga": "tidak",
    "nggak": "tidak", "enggak": "tidak", "gx": "tidak", "gaada": "tidak ada", "gada": "tidak ada",
    "bgt": "banget", "bngt": "banget", "bgtt": "banget", "sgt": "sangat",
    "sdh": "sudah", "udh": "sudah", "udah": "sudah", "uda": "sudah", "dah": "sudah",
    "jg": "juga", "krn": "karena", "utk": "untuk", "dr": "dari", "sy": "saya",
    "tp": "tapi", "tpi": "tapi", "sm": "sama", "dpt": "dapat", "blm": "belum",
    "lbh": "lebih", "lg": "lagi", "skrg": "sekarang", "knp": "kenapa", "bs": "bisa",
    "kyk": "kayak", "spt": "seperti", "hrg": "harga", "jd": "jadi", "lgsg": "langsung",
    "cpt": "cepat", "hrs": "harus", "sampe": "sampai", "smpe": "sampai",
    "klo": "kalau", "kalo": "kalau", "pake": "pakai",
    "brg": "barang", "brng": "barang", "brgnya": "barangnya",
    "thx": "terima kasih", "thanks": "terima kasih", "trims": "terima kasih",
    "mksh": "terima kasih", "makasih": "terima kasih", "makasi": "terima kasih", "trmksh": "terima kasih",
    "recomended": "rekomendasi", "rekomended": "rekomendasi", "recomend": "rekomendasi",
    "recommended": "rekomendasi", "recommend": "rekomendasi", "rekomen": "rekomendasi",
}


def normalize_text(s: str) -> str:
    s = str(s).lower().replace("\ufffd", " ")
    s = re.sub(r"https?://\S+|www\.\S+", " ", s)
    s = re.sub(r"([a-z])\1{2,}", r"\1", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return " ".join(SLANG.get(t, t) for t in s.split())


# 3. Load Model & CSV dengan Cache
@st.cache_resource
def load_bertopic_model(zip_path: str = "bertopic_model.zip", extract_dir: str = "bertopic_model"):
    # Ekstrak ke folder sementara lalu rename, supaya ekstraksi yang terputus
    # tidak meninggalkan folder setengah jadi yang dianggap valid.
    if not os.path.exists(extract_dir):
        if not os.path.exists(zip_path):
            return None
        tmp_dir = extract_dir + "_tmp"
        shutil.rmtree(tmp_dir, ignore_errors=True)
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(tmp_dir)
        os.replace(tmp_dir, extract_dir)
    subfolders = [f.path for f in os.scandir(extract_dir) if f.is_dir()]
    model_path = (
        subfolders[0]
        if subfolders and not os.path.exists(os.path.join(extract_dir, "config.json"))
        else extract_dir
    )
    return BERTopic.load(model_path)


@st.cache_data
def load_csv_data() -> dict:
    files = {
        "ringkasan": "ringkasan_topik.csv",
        "emosi": "emosi_per_topik.csv",
        "training": "hasil_bertopic_training.csv",
        "testing": "hasil_bertopic_testing.csv",
        "tuning": "hasil_tuning.csv",
    }
    data = {k: pd.read_csv(v) if os.path.exists(v) else None for k, v in files.items()}
    if data["ringkasan"] is not None:
        data["ringkasan"] = ui.enrich_ringkasan_df(data["ringkasan"])
    return data


MAX_OUTLIER = 0.50  # aturan pemilihan model terbaik di notebook (bagian 4.4)
MIN_TOPICS = 5
MIN_WORDS = 4       # sama dengan MIN_WORDS di notebook


def pick_best_tuning(df: pd.DataFrame) -> pd.Series:
    """Pilih kombinasi terbaik dengan aturan yang sama seperti notebook:
    outlier <= 50% dan topik >= 5, lalu c_v tertinggi."""
    cand = df[(df["outlier_ratio"] <= MAX_OUTLIER) & (df["n_topics"] >= MIN_TOPICS)]
    if cand.empty:
        cand = df
    return cand.sort_values("c_v", ascending=False).iloc[0]


model = load_bertopic_model()
datasets = load_csv_data()
df_ringkasan = datasets["ringkasan"]
df_emosi = datasets["emosi"]
df_tuning = datasets["tuning"]
TOPIC_LABELS = (
    {int(r["Topic"]): r["Label Singkat"] for _, r in df_ringkasan.iterrows()}
    if df_ringkasan is not None
    else {}
)

# 4. Header & Navigasi Sidebar
with st.sidebar:
    ui.render_sidebar_brand()
    menu = st.radio(
        "Halaman",
        [
            "Ringkasan & Peta Emosi",
            "Eksplorasi Ulasan",
            "Simulasi Prediksi Topik",
            "Prediksi Batch (Upload CSV)",
            "Evaluasi Tuning Model",
        ],
    )
    st.divider()
    n_valid = int((df_ringkasan["Topic"] != -1).sum()) if df_ringkasan is not None else 0
    total_train = int(df_ringkasan["Count"].sum()) if df_ringkasan is not None else 0
    ui.render_sidebar_info(model is not None, total_train, n_valid)

ui.render_hero_header()

# ==========================================
# HALAMAN 1: RINGKASAN TOPIK & PETA EMOSI
# ==========================================
if menu == "Ringkasan & Peta Emosi":
    if df_ringkasan is None:
        st.warning("File `ringkasan_topik.csv` tidak ditemukan.")
    else:
        valid_topics = df_ringkasan[df_ringkasan["Topic"] != -1].sort_values("Count", ascending=False)
        total_docs = int(df_ringkasan["Count"].sum())
        outlier_cnt = int(df_ringkasan.loc[df_ringkasan["Topic"] == -1, "Count"].sum())
        clustered_pct = ((total_docs - outlier_cnt) / total_docs * 100) if total_docs else 0.0
        top_main = valid_topics.iloc[0] if not valid_topics.empty else None
        has_tuning = df_tuning is not None and not df_tuning.empty and "c_v" in df_tuning.columns
        best_tune = pick_best_tuning(df_tuning) if has_tuning else None
        best_cv = float(best_tune["c_v"]) if best_tune is not None else None
        best_params = (
            f"Grid search · n_neighbors={int(best_tune['n_neighbors'])} · min_cluster={int(best_tune['min_cluster_size'])}"
            if best_tune is not None else "Data tuning tidak tersedia"
        )

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            ui.render_kpi("Total Ulasan Training", f"{total_docs:,}", f"{clustered_pct:.1f}% terklaster · {outlier_cnt} outlier")
        with k2:
            ui.render_kpi("Topik Valid Terbentuk", f"{len(valid_topics)} Topik", "Di luar klaster outlier (-1)", muted=True)
        with k3:
            if top_main is not None:
                ui.render_kpi("Klaster Terbesar", f"Topik {int(top_main['Topic'])} ({int(top_main['Count']):,})", f"{top_main['Proporsi (%)']:.1f}% · {top_main['Tema']}")
        with k4:
            ui.render_kpi("c_v Terbaik (Grid Search)", f"{best_cv:.3f}" if best_cv is not None else "N/A", best_params, muted=True)

        st.write("")
        tab_dist, tab_emo, tab_detail = st.tabs(
            ["Distribusi & Daftar Topik", "Peta Emosi & Indeks Lift", "Inspeksi Topik & Contoh Ulasan"]
        )

        with tab_dist:
            with st.container(border=True):
                c_hdr, c_opt = st.columns([3, 2])
                with c_hdr:
                    ui.render_section_header("Distribusi Volume Ulasan per Topik", "Warna batang menunjukkan emosi dominan di masing-masing klaster.")
                with c_opt:
                    hide_t0 = st.toggle("Fokus topik keluhan (sembunyikan Topik 0)", value=False)

                plot_df = valid_topics[valid_topics["Topic"] != 0].copy() if hide_t0 else valid_topics.copy()
                if df_emosi is not None and "topic" in df_emosi.columns:
                    plot_df = plot_df.merge(df_emosi[["topic", "Emosi dominan"]], left_on="Topic", right_on="topic", how="left")
                else:
                    plot_df["Emosi dominan"] = "Happy"

                plot_df = plot_df.sort_values("Count", ascending=True)
                fig_dist = px.bar(
                    plot_df, x="Count", y="Label Singkat", color="Emosi dominan", orientation="h",
                    text="Count", color_discrete_map=ui.EMOTION_COLORS,
                    hover_data={"Label Singkat": False, "Count": ":,", "Proporsi (%)": True, "Kata Kunci Utama": True},
                )
                fig_dist.update_traces(textposition="outside", cliponaxis=False, marker_line_width=0)
                ui.style_plotly(fig_dist, height=max(380, len(plot_df) * 34 + 90)).update_layout(xaxis_title="Jumlah Ulasan", yaxis_title="")
                st.plotly_chart(fig_dist, width="stretch")

            with st.container(border=True):
                ui.render_section_header("Tabel Ringkasan Klaster Topik", "Kata kunci utama (KeyBERT/c-TF-IDF) dan diversitas kata (MMR).")
                table_r = df_ringkasan[["Topic", "Tema", "Count", "Proporsi (%)", "Kata Kunci Utama", "Kata Kunci MMR"]]
                st.dataframe(
                    table_r, width="stretch", hide_index=True,
                    column_config={
                        "Topic": st.column_config.NumberColumn("ID", format="%d", width="small"),
                        "Tema": st.column_config.TextColumn("Interpretasi Topik", width="medium"),
                        "Count": st.column_config.NumberColumn("Ulasan", format="%d", width="small"),
                        "Proporsi (%)": st.column_config.ProgressColumn("Proporsi", format="%.1f%%", min_value=0, max_value=float(max(table_r["Proporsi (%)"].max(), 1.0))),
                    },
                )

        with tab_emo:
            if df_emosi is None:
                st.info("File `emosi_per_topik.csv` tidak ditemukan.")
            else:
                df_e = df_emosi.copy()
                df_e["Label Singkat"] = df_e["topic"].map(lambda t: TOPIC_LABELS.get(int(t), f"Topik {t}"))
                c_left, c_right = st.columns([6, 5])

                with c_left:
                    with st.container(border=True):
                        ui.render_section_header("Komposisi Emosi (%) per Topik", "Distribusi proporsi 5 emosi pelanggan di setiap topik.")
                        pct_cols = [c for c in df_e.columns if c.endswith("(%)")]
                        if pct_cols:
                            df_melt = df_e.melt(id_vars=["topic", "Label Singkat"], value_vars=pct_cols, var_name="Emosi", value_name="Persentase")
                            df_melt["Emosi"] = df_melt["Emosi"].str.replace(" (%)", "", regex=False)
                            order_labels = df_e.sort_values("topic", ascending=False)["Label Singkat"].tolist()
                            fig_emo = px.bar(
                                df_melt, x="Persentase", y="Label Singkat", color="Emosi", orientation="h",
                                color_discrete_map=ui.EMOTION_COLORS,
                                category_orders={"Label Singkat": order_labels, "Emosi": ["Happy", "Love", "Sadness", "Fear", "Anger"]},
                            )
                            ui.style_plotly(fig_emo, height=500).update_layout(barmode="stack", xaxis_title="Persentase (%)", yaxis_title="", xaxis=dict(range=[0, 100]))
                            st.plotly_chart(fig_emo, width="stretch")

                with c_right:
                    with st.container(border=True):
                        ui.render_section_header("Heatmap Indeks Lift Emosi", "Nilai <strong>Lift &gt; 1.0x</strong> menandakan emosi lebih khas pada topik tersebut.")
                        lift_cols = [c for c in df_e.columns if c.endswith("(lift)")]
                        if lift_cols:
                            heat_df = df_e.sort_values("topic", ascending=True)
                            fig_lift = px.imshow(
                                heat_df[lift_cols].values,
                                x=[c.replace(" (lift)", "") for c in lift_cols],
                                y=[f"T{int(t)}" for t in heat_df["topic"]],
                                text_auto=".2f", aspect="auto", color_continuous_scale="YlGnBu",
                            )
                            ui.style_plotly(fig_lift, height=500).update_layout(coloraxis_showscale=False, xaxis_title="Kelas Emosi", yaxis_title="ID Topik")
                            fig_lift.update_xaxes(showgrid=False)
                            st.plotly_chart(fig_lift, width="stretch")

                with st.container(border=True):
                    ui.render_section_header("Tabel Detail Dominasi & Lift Emosi")
                    st.dataframe(
                        df_e[["topic", "Label Singkat", "Jumlah", "Emosi dominan", "% dominan", "Emosi paling khas (lift)", "Lift"]],
                        width="stretch", hide_index=True,
                        column_config={
                            "topic": st.column_config.NumberColumn("ID", format="%d", width="small"),
                            "% dominan": st.column_config.ProgressColumn("Porsi Dominan", format="%.1f%%", min_value=0, max_value=100),
                            "Lift": st.column_config.NumberColumn("Indeks Lift", format="%.2fx"),
                        },
                    )

        with tab_detail:
            with st.container(border=True):
                topic_opts = df_ringkasan["Topic"].astype(int).tolist()
                selected_tid = st.selectbox(
                    "Pilih Topik untuk Melihat Profil Lengkap & Contoh Ulasan Representatif:",
                    options=topic_opts, index=topic_opts.index(0) if 0 in topic_opts else 0,
                    format_func=lambda t: f"{TOPIC_LABELS.get(t, f'Topik {t}')} ({int(df_ringkasan.loc[df_ringkasan['Topic'] == t, 'Count'].iloc[0]):,} ulasan)",
                )
                row_t = df_ringkasan[df_ringkasan["Topic"] == selected_tid].iloc[0]
                p_left, p_right = st.columns([3, 2])

                with p_left:
                    st.subheader(row_t["Label Singkat"])
                    st.caption(f"Mencakup **{int(row_t['Count']):,} ulasan** ({row_t['Proporsi (%)']:.2f}% dari data training)")
                    st.markdown("**Kata Kunci Utama:**")
                    ui.render_pills(row_t["kw_list"])
                    if row_t["mmr_list"]:
                        st.markdown("**Kata Kunci Diversitas (MMR):**")
                        ui.render_pills(row_t["mmr_list"], alt=True)

                with p_right:
                    if df_emosi is not None and selected_tid in df_emosi["topic"].values:
                        erow = df_emosi[df_emosi["topic"] == selected_tid].iloc[0]
                        dom_b = ui.render_emotion_badge(erow["Emosi dominan"], f"{erow['% dominan']}%")
                        lift_b = ui.render_emotion_badge(erow["Emosi paling khas (lift)"], f"Lift {erow['Lift']}x")
                        st.markdown("**Profil Emosi Klaster:**")
                        st.markdown(f"Dominan: {dom_b}<br/><br/>Paling Khas: {lift_b}", unsafe_allow_html=True)
                    else:
                        st.info("Statistik emosi hanya tersedia untuk topik valid (T0–T13).")

                st.divider()
                st.markdown("**Contoh Ulasan Representatif:**")
                for i, doc in enumerate(row_t["docs_list"][:3], start=1):
                    ui.render_quote_card(i, doc)

# ==========================================
# HALAMAN 2: EKSPLORASI ULASAN PELANGGAN
# ==========================================
elif menu == "Eksplorasi Ulasan":
    sources = [n for n, k in [("Data Training", "training"), ("Data Testing", "testing")] if datasets.get(k) is not None]
    if not sources:
        st.warning("File CSV data ulasan tidak ditemukan.")
    else:
        with st.container(border=True):
            ui.render_section_header("Filter Pencarian Ulasan Pelanggan")
            f1, f2, f3, f4 = st.columns([1.2, 2.2, 1.3, 1.6])
            with f1:
                sumber = st.selectbox("Sumber Data", sources)
            df_ulasan = datasets["training"] if sumber == "Data Training" else datasets["testing"]
            with f2:
                raw_topics = sorted(df_ulasan["topic"].dropna().astype(int).unique().tolist())
                pilih_topik = st.selectbox("Filter Topik", ["Semua"] + raw_topics, format_func=lambda x: "Semua Topik" if x == "Semua" else TOPIC_LABELS.get(int(x), f"Topik {x}"))
            with f3:
                pilih_emo = st.selectbox("Filter Emosi", ["Semua"] + sorted(df_ulasan["Emotion"].dropna().unique().tolist()))
            with f4:
                pilih_kat = st.selectbox("Kategori Produk", ["Semua"] + sorted(df_ulasan["Category"].dropna().unique().tolist()))

            c_search, c_view, c_limit = st.columns([3, 1.4, 1.2])
            with c_search:
                kata_cari = st.text_input("Cari kata kunci di dalam ulasan atau nama produk", placeholder="Ketik mis. bubble wrap, baterai, tipis, lambat...")
            with c_view:
                mode_tampil = st.radio("Mode Tampilan", ["Kartu", "Tabel"], horizontal=True)
            with c_limit:
                batas_tampil = st.selectbox("Tampilkan", [12, 24, 48, 100, 250], index=0)

        hasil = df_ulasan.copy()
        if pilih_topik != "Semua":
            hasil = hasil[hasil["topic"] == pilih_topik]
        if pilih_emo != "Semua":
            hasil = hasil[hasil["Emotion"] == pilih_emo]
        if pilih_kat != "Semua":
            hasil = hasil[hasil["Category"] == pilih_kat]
        if kata_cari.strip():
            q = kata_cari.strip()
            mask_r = hasil["Customer Review"].astype(str).str.contains(q, case=False, na=False, regex=False)
            mask_p = hasil["Product Name"].astype(str).str.contains(q, case=False, na=False, regex=False) if "Product Name" in hasil.columns else False
            hasil = hasil[mask_r | mask_p]

        m1, m2, m3 = st.columns(3)
        with m1:
            ui.render_kpi("Ulasan Ditemukan", f"{len(hasil):,}", f"Dari total {len(df_ulasan):,} ulasan ({sumber})")
        with m2:
            ui.render_kpi("Emosi Terbanyak", str(hasil["Emotion"].mode().iloc[0]) if not hasil.empty else "-", "Pada hasil filter saat ini", muted=True)
        with m3:
            ui.render_kpi("Kategori Teratas", str(hasil["Category"].mode().iloc[0]) if not hasil.empty else "-", "Kategori produk paling sering muncul", muted=True)

        st.write("")
        if hasil.empty:
            st.info("Tidak ada ulasan yang cocok dengan kombinasi filter tersebut.")
        elif mode_tampil == "Kartu":
            col_a, col_b = st.columns(2)
            for idx, (_, row_u) in enumerate(hasil.head(batas_tampil).iterrows()):
                tid_u = int(row_u["topic"]) if pd.notna(row_u.get("topic")) else -1
                with (col_a if idx % 2 == 0 else col_b):
                    ui.render_review_card(
                        str(row_u.get("Category", "-")), str(row_u.get("Emotion", "-")),
                        str(row_u.get("Product Name", "Produk Tokopedia")),
                        str(row_u.get("Customer Review", "")), TOPIC_LABELS.get(tid_u, f"Topik {tid_u}"),
                    )
        else:
            with st.container(border=True):
                cols_show = [c for c in ["topic", "Emotion", "Category", "Product Name", "Customer Review"] if c in hasil.columns]
                st.dataframe(hasil[cols_show].head(batas_tampil), width="stretch", hide_index=True)

# ==========================================
# HALAMAN 3: SIMULASI PREDIKSI ULASAN BARU
# ==========================================
elif menu == "Simulasi Prediksi Topik":
    if model is None:
        st.error("File `bertopic_model.zip` tidak ditemukan di direktori aplikasi.")
    else:
        EXAMPLES = {
            "Puas & Cepat": "Produk sesuai deskripsi, kualitas mantap bgt! Pengiriman super cepat dan packaging rapi aman, makasih seller recomended!",
            "Pengiriman Lambat": "Kecewa berat pesanan lama banget dikirimnya, tanya penjual lewat chat tidak pernah dibalas dan komplain tidak ditanggapi.",
            "Tanpa Bubble Wrap": "Kardus datang penyok parah karena cuma dibungkus plastik tipis tidak pakai bubble wrap sama sekali, untung isinya masih selamat.",
            "Bahan Tipis / Warna": "Minta warna hitam malah dikirim warna biru, mana bahannya tipis banget dan jahitan celananya kurang rapi.",
        }
        if "sim_input_text" not in st.session_state:
            st.session_state["sim_input_text"] = ""

        def _set_sim_text(val: str) -> None:
            st.session_state["sim_input_text"] = val

        with st.container(border=True):
            ui.render_section_header("Simulasi Deteksi Topik Ulasan Baru", "Masukkan teks ulasan Tokopedia atau pilih salah satu contoh di bawah.")
            st.caption("Contoh ulasan cepat:")
            for col_btn, (lbl, txt) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
                with col_btn:
                    st.button(lbl, width="stretch", on_click=_set_sim_text, args=(txt,))

            ulasan_baru = st.text_area("Teks Ulasan Pelanggan:", key="sim_input_text", height=115)
            b1, b2, _ = st.columns([1.4, 1, 4])
            with b1:
                run_pred = st.button("Analisis Topik", type="primary", width="stretch")
            with b2:
                st.button("Bersihkan", width="stretch", on_click=_set_sim_text, args=("",))

        if run_pred:
            if not ulasan_baru.strip():
                st.warning("Teks ulasan tidak boleh kosong.")
            else:
                teks_bersih = normalize_text(ulasan_baru)
                if len(teks_bersih.split()) < MIN_WORDS:
                    st.warning(
                        f"Ulasan hanya {len(teks_bersih.split())} kata. Saat training, ulasan di bawah "
                        f"{MIN_WORDS} kata dibuang, jadi hasil prediksi untuk teks sependek ini kurang andal."
                    )
                with st.spinner("Memprediksi topik..."):
                    topics, _ = model.transform([teks_bersih])
                    pred_tid = int(topics[0])

                res_l, res_r = st.columns([3, 2])
                with res_l:
                    with st.container(border=True):
                        ui.render_section_header("Hasil Klasifikasi Topik")
                        st.caption(
                            "Catatan: prediksi memakai kemiripan cosine ke topik terdekat, sehingga hasilnya "
                            "bisa sedikit berbeda dari penetapan topik di notebook (yang memakai HDBSCAN)."
                        )
                        if pred_tid == -1:
                            st.info("**Outlier (Topik -1)** — Ulasan tidak masuk ke klaster topik spesifik mana pun.")
                        else:
                            st.success(f"**Terdeteksi sebagai: {TOPIC_LABELS.get(pred_tid, f'Topik {pred_tid}')}**")
                            topic_words = model.get_topic(pred_tid) or []
                            st.markdown("**Kata Kunci Klaster:**")
                            ui.render_pills([w for w, _ in topic_words[:8]])
                        st.markdown("**Teks Setelah Normalisasi:**")
                        st.code(teks_bersih, language=None)

                with res_r:
                    with st.container(border=True):
                        ui.render_section_header("Kecenderungan Emosi Klaster")
                        if pred_tid != -1 and df_emosi is not None and pred_tid in df_emosi["topic"].values:
                            row_e = df_emosi[df_emosi["topic"] == pred_tid].iloc[0]
                            dom_b = ui.render_emotion_badge(row_e["Emosi dominan"], f"{row_e['% dominan']}%")
                            lift_b = ui.render_emotion_badge(row_e["Emosi paling khas (lift)"], f"Lift {row_e['Lift']}x")
                            st.markdown(f"Dominan: {dom_b}<br/><br/>Paling Khas: {lift_b}", unsafe_allow_html=True)
                            pct_cols = [c for c in df_emosi.columns if c.endswith("(%)")]
                            if pct_cols:
                                emo_dist = pd.DataFrame({"Emosi": [c.replace(" (%)", "") for c in pct_cols], "Persentase": [float(row_e[c]) for c in pct_cols]})
                                fig_ed = px.pie(emo_dist, names="Emosi", values="Persentase", hole=0.58, color="Emosi", color_discrete_map=ui.EMOTION_COLORS)
                                st.plotly_chart(ui.style_plotly(fig_ed, height=240), width="stretch")
                        else:
                            st.caption("Profil emosi historis hanya tersedia untuk klaster topik valid (T0–T13).")

# ==========================================
# HALAMAN 4: PREDIKSI BATCH (UPLOAD CSV BARU)
# ==========================================
elif menu == "Prediksi Batch (Upload CSV)":
    MAX_ROWS = 1000
    if model is None:
        st.error("File `bertopic_model.zip` tidak ditemukan di direktori aplikasi.")
    else:
        df_up, col, run_batch, sig = None, None, False, None

        with st.container(border=True):
            ui.render_section_header(
                "Prediksi Topik untuk Dataset Ulasan Baru",
                f"Unggah file CSV berisi ulasan (maksimal {MAX_ROWS:,} baris diproses). "
                "Data hanya diproses di memori dan tidak disimpan.",
            )
            up = st.file_uploader("Unggah file CSV", type=["csv"])
            if up is not None:
                try:
                    df_up = bu.read_csv_flexible(up)
                except Exception as e:
                    st.error(f"File tidak bisa dibaca sebagai CSV: {e}")

            if df_up is not None:
                text_cols, default_idx = bu.guess_text_column(df_up)
                if df_up.empty or not text_cols:
                    st.warning("File kosong atau tidak memiliki kolom teks.")
                    df_up = None
                else:
                    col = st.selectbox("Kolom yang berisi teks ulasan", text_cols, index=default_idx)
                    st.caption(f"{len(df_up):,} baris terbaca. Pratinjau 5 baris pertama:")
                    st.dataframe(df_up[[col]].head(5), hide_index=True, width="stretch")
                    run_batch = st.button("Jalankan Prediksi", type="primary")
                    sig = (up.name, up.size, col)

        if run_batch:
            prepared, log = bu.prepare_batch(df_up, col, normalize_text, min_words=MIN_WORDS, max_rows=MAX_ROWS)
            if prepared.empty:
                st.warning("Tidak ada ulasan yang tersisa setelah pembersihan (kosong, terlalu pendek, atau duplikat).")
            else:
                prog = st.progress(0.0, text="Memulai prediksi...")
                topics_pred = bu.predict_in_batches(
                    model,
                    prepared["teks_bersih"].tolist(),
                    on_progress=lambda done, total: prog.progress(done / total, text=f"Memprediksi {done:,} dari {total:,} ulasan"),
                )
                prog.empty()
                res = prepared.copy()
                res["prediksi_topik"] = topics_pred
                res["prediksi_label_topik"] = res["prediksi_topik"].map(lambda t: TOPIC_LABELS.get(int(t), f"Topik {t}"))
                if df_emosi is not None and "topic" in df_emosi.columns:
                    emo_map = df_emosi.set_index("topic")["Emosi dominan"]
                    res["emosi_dominan_klaster"] = res["prediksi_topik"].map(emo_map)
                st.session_state["batch_result"] = {"sig": sig, "res": res, "log": log, "col": col}

        stored = st.session_state.get("batch_result")
        if stored is not None and sig is not None and stored["sig"] == sig:
            res, log, col_txt = stored["res"], stored["log"], stored["col"]
            n_topik = int((res["prediksi_topik"].drop_duplicates() != -1).sum())
            top_row = res[res["prediksi_topik"] != -1]["prediksi_label_topik"].value_counts()
            dibuang = log["kosong"] + log["pendek"] + log["duplikat"]

            st.write("")
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                ui.render_kpi("Ulasan Dianalisis", f"{log['dianalisis']:,}", f"Dari {log['dibaca']:,} baris terbaca")
            with k2:
                ui.render_kpi("Dibuang", f"{dibuang:,}", f"Pendek {log['pendek']} · duplikat {log['duplikat']} · kosong {log['kosong']}", muted=True)
            with k3:
                ui.render_kpi("Topik Terdeteksi", f"{n_topik} Topik", "Di luar outlier (-1)", muted=True)
            with k4:
                ui.render_kpi("Topik Terbanyak", top_row.index[0].split(" · ")[0] if not top_row.empty else "-", f"{int(top_row.iloc[0]):,} ulasan" if not top_row.empty else "", muted=True)
            if log["dipotong"] > 0:
                st.info(f"File berisi lebih dari {MAX_ROWS:,} baris. {log['dipotong']:,} baris terakhir tidak diproses.")

            with st.container(border=True):
                ui.render_section_header("Distribusi Topik pada Dataset yang Diunggah", "Warna batang menunjukkan emosi dominan historis klaster (dari data training), bukan emosi tiap ulasan.")
                cnt = res.groupby(["prediksi_topik", "prediksi_label_topik"]).size().reset_index(name="Jumlah")
                if df_emosi is not None and "topic" in df_emosi.columns:
                    cnt = cnt.merge(df_emosi[["topic", "Emosi dominan"]], left_on="prediksi_topik", right_on="topic", how="left")
                else:
                    cnt["Emosi dominan"] = None
                cnt["Emosi dominan"] = cnt["Emosi dominan"].fillna("Outlier")
                cnt = cnt.sort_values("Jumlah", ascending=True)
                fig_b = px.bar(
                    cnt, x="Jumlah", y="prediksi_label_topik", color="Emosi dominan", orientation="h", text="Jumlah",
                    color_discrete_map={**ui.EMOTION_COLORS, "Outlier": "#94A3B8"},
                )
                fig_b.update_traces(textposition="outside", cliponaxis=False, marker_line_width=0)
                ui.style_plotly(fig_b, height=max(320, len(cnt) * 34 + 90)).update_layout(xaxis_title="Jumlah Ulasan", yaxis_title="")
                st.plotly_chart(fig_b, width="stretch")

            with st.container(border=True):
                ui.render_section_header("Tabel Hasil Prediksi")
                st.caption(
                    "Prediksi memakai kemiripan cosine ke topik terdekat, sehingga bisa sedikit berbeda "
                    "dari penetapan topik di notebook (yang memakai HDBSCAN)."
                )
                show_cols = [c for c in [col_txt, "prediksi_topik", "prediksi_label_topik", "emosi_dominan_klaster"] if c in res.columns]
                st.dataframe(res[show_cols], hide_index=True, width="stretch")
                st.download_button(
                    "Unduh Hasil (CSV)",
                    data=res.to_csv(index=False).encode("utf-8-sig"),
                    file_name="hasil_prediksi_topik.csv",
                    mime="text/csv",
                )

# ==========================================
# HALAMAN 5: EVALUASI HYPERPARAMETER TUNING
# ==========================================
elif menu == "Evaluasi Tuning Model":
    if df_tuning is None:
        st.info("File `hasil_tuning.csv` tidak ditemukan.")
    else:
        df_t = df_tuning.sort_values("c_v", ascending=False).reset_index(drop=True).copy()
        df_t["outlier_pct"] = (df_t["outlier_ratio"] * 100).round(2)
        best = pick_best_tuning(df_t)

        b1, b2, b3, b4 = st.columns(4)
        with b1:
            ui.render_kpi("Skor Coherence Terbaik", f"{best['c_v']:.4f}", f"n_neighbors={int(best['n_neighbors'])} · min_cluster={int(best['min_cluster_size'])}")
        with b2:
            ui.render_kpi("Topic Diversity", f"{best['diversity']:.3f}", "Keunikan kata kunci antar-topik", muted=True)
        with b3:
            ui.render_kpi("Jumlah Topik Optimal", f"{int(best['n_topics'])} Topik", "Granularitas klaster seimbang", muted=True)
        with b4:
            ui.render_kpi("Outlier Ratio", f"{best['outlier_pct']:.1f}%", f"NPMI: {best['c_npmi']:.4f}", muted=True)

        st.write("")
        ch1, ch2 = st.columns(2)
        with ch1:
            with st.container(border=True):
                ui.render_section_header("Heatmap Coherence (c_v) Grid Search")
                piv = df_t.pivot(index="n_neighbors", columns="min_cluster_size", values="c_v")
                fig_hm = px.imshow(piv.values, x=[str(c) for c in piv.columns], y=[str(i) for i in piv.index], text_auto=".4f", aspect="auto", color_continuous_scale="Emrld")
                ui.style_plotly(fig_hm, height=320).update_layout(coloraxis_showscale=False, xaxis_title="HDBSCAN min_cluster_size", yaxis_title="UMAP n_neighbors")
                fig_hm.update_xaxes(showgrid=False)
                st.plotly_chart(fig_hm, width="stretch")

        with ch2:
            with st.container(border=True):
                ui.render_section_header("Trade-off Coherence vs Outlier Ratio")
                df_t["n_neighbors_str"] = "n_neighbors = " + df_t["n_neighbors"].astype(str)
                fig_sc = px.scatter(df_t, x="outlier_pct", y="c_v", size="n_topics", color="n_neighbors_str", color_discrete_sequence=["#00AA5B", "#3B82F6", "#8B5CF6"], size_max=32)
                ui.style_plotly(fig_sc, height=320).update_layout(xaxis_title="Outlier Ratio (%)", yaxis_title="Coherence Score (c_v)")
                st.plotly_chart(fig_sc, width="stretch")

        with st.container(border=True):
            ui.render_section_header("Peringkat Lengkap Eksperimen Hyperparameter")
            st.dataframe(
                df_t[["n_neighbors", "min_cluster_size", "n_topics", "c_v", "diversity", "outlier_pct", "c_npmi"]],
                width="stretch", hide_index=True,
                column_config={
                    "c_v": st.column_config.ProgressColumn("Coherence (c_v)", format="%.4f", min_value=0.0, max_value=0.6),
                    "diversity": st.column_config.ProgressColumn("Topic Diversity", format="%.3f", min_value=0.0, max_value=1.0),
                    "outlier_pct": st.column_config.ProgressColumn("Outlier Ratio", format="%.1f%%", min_value=0.0, max_value=100.0),
                },
            )
