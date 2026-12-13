# StrokeLens - Dashboard Stroke Prediction
# Jalankan: streamlit run app.py

import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, fbeta_score,
    matthews_corrcoef, average_precision_score, roc_auc_score, ConfusionMatrixDisplay
)

st.set_page_config(page_title="StrokeLens", page_icon="🔎", layout="wide")

# lokasi file hasil notebook (ubah kalau letaknya berbeda)
FILE_PREDIKSI = "artifacts/prediksi_semua_kombinasi.csv"
FILE_THRESHOLD = "artifacts/threshold_semua_kombinasi.csv"
FILE_MODEL = "artifacts/best_model.joblib"
FILE_META = "artifacts/meta.json"


# =====================================================
# TAMPILAN (CSS) - hanya untuk styling
# =====================================================
st.markdown("""
<style>
.stApp { background: #F3F8F5; }
[data-testid="stToolbar"], footer { display: none; }
.block-container { padding-top: 2.2rem; max-width: 1250px; }

/* sidebar */
[data-testid="stSidebar"] { background: #FFFFFF; box-shadow: 0 0 30px rgba(60,140,100,0.08); }
.logo { display: flex; align-items: center; gap: 10px; font-size: 1.5rem; font-weight: 800; color: #1F3B4D; margin: 0.5rem 0 1.8rem; }
.logo span { background: #4CB88A; color: #FFFFFF; width: 38px; height: 38px; border-radius: 50%;
             display: flex; align-items: center; justify-content: center; font-size: 1.1rem; }
[data-testid="stSidebar"] div[role="radiogroup"] { gap: 6px; }
[data-testid="stSidebar"] label[data-baseweb="radio"] { padding: 11px 16px; border-radius: 12px; width: 100%; }
[data-testid="stSidebar"] label[data-baseweb="radio"] > div:first-child { display: none; }
[data-testid="stSidebar"] label[data-baseweb="radio"] p { margin: 0; color: #5B6B75; }
[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) { background: #4CB88A; }
[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) p { color: #FFFFFF; font-weight: 600; }
.catatan { background: linear-gradient(135deg, #DDF3E8, #B9E4CF); border-radius: 18px; padding: 18px; margin-top: 2.5rem;
           color: #1F5E43; font-size: 0.85rem; }
.catatan b { display: block; font-size: 1rem; margin-bottom: 4px; }

/* judul halaman */
.judul { font-size: 2rem; font-weight: 800; color: #1F3B4D; margin: 0; }
.sub { color: #7A8B94; margin-bottom: 1.4rem; }

/* kartu putih */
[class*="st-key-kartu"] { background: #FFFFFF; border-radius: 20px; padding: 20px 24px;
                          box-shadow: 0 6px 22px rgba(60,140,100,0.08); margin-bottom: 14px; }
[data-testid="stForm"] { border: none; padding: 0; }
[data-baseweb="select"] > div, [data-baseweb="input"] > div, [data-baseweb="base-input"] {
    background: #F3F8F5; border-radius: 12px; }
[data-baseweb="tag"] { background: #DDF3E8; border-radius: 8px; }
[data-baseweb="tag"] span { color: #1F6F4A; }
.stButton button, [data-testid="stFormSubmitButton"] button { border-radius: 12px; padding: 0.5rem 1.6rem; }

/* panel kanan */
.panel { background: #FFFFFF; border-radius: 20px; padding: 22px; box-shadow: 0 6px 22px rgba(60,140,100,0.08); }
.panel-judul { color: #7A8B94; font-size: 0.85rem; }
.panel-nama { font-weight: 700; color: #1F3B4D; margin-top: 4px; }
.panel-angka { font-size: 2.8rem; font-weight: 800; color: #4CB88A; line-height: 1.1; margin-top: 12px; }
.panel-hasil { font-size: 2rem; font-weight: 800; color: #4CB88A; margin-top: 12px; }
.panel-ket { color: #7A8B94; font-size: 0.85rem; margin-bottom: 12px; }
.baris { display: flex; justify-content: space-between; padding: 9px 0; border-top: 1px solid #EEF3F0; color: #5B6B75; }
.baris b { color: #1F3B4D; }
.bar { background: #E6F2EB; border-radius: 10px; height: 10px; margin: 10px 0 4px; }
.bar div { background: #4CB88A; height: 10px; border-radius: 10px; }
.stroke .panel-hasil { color: #E8871E; }
.stroke .bar div { background: #F2A65A; }
</style>
""", unsafe_allow_html=True)


# =====================================================
# LOAD DATA
# =====================================================
@st.cache_data
def load_data():
    pred = pd.read_csv(FILE_PREDIKSI)
    thr = pd.read_csv(FILE_THRESHOLD).set_index("Kombinasi")
    with open(FILE_META) as f:
        meta = json.load(f)
    return pred, thr, meta


@st.cache_resource
def load_model():
    return joblib.load(FILE_MODEL)


pred, thr_tuned, meta = load_data()
y_true = pred["y_true"]
semua_kombinasi = [k for k in pred.columns if k != "y_true"]


# =====================================================
# SIDEBAR
# =====================================================
with st.sidebar:
    st.markdown("<div class='logo'><span>S</span>StrokeLens</div>", unsafe_allow_html=True)
    halaman = st.radio("Menu", ["📊  Evaluasi Model", "🩺  Prediksi Stroke"], label_visibility="collapsed")
    st.markdown(
        "<div class='catatan'><b>Catatan</b>Bukan alat diagnosis medis. Untuk keperluan akademik.</div>",
        unsafe_allow_html=True
    )


# =====================================================
# HALAMAN 1: EVALUASI MODEL
# =====================================================
if halaman == "📊  Evaluasi Model":
    st.markdown(
        "<div class='judul'>Evaluasi Model</div><div class='sub'>Bandingkan model dan metode resampling</div>",
        unsafe_allow_html=True
    )

    kiri, kanan = st.columns([2.6, 1])

    with kiri:
        # pilihan kombinasi
        with st.container(key="kartu_pilih"):
            pilihan = st.multiselect(
                "Pilih model + metode resampling",
                semua_kombinasi,
                default=["RF__ClassWeight"],
                format_func=lambda x: x.replace("__", " + ")
            )
            k1, k2 = st.columns(2)
            with k1:
                pakai_thr = st.radio("Threshold", ["Default (0,5)", "Tuned"], horizontal=True)
            with k2:
                kriteria = st.selectbox("Kombinasi terbaik berdasarkan", ["MCC", "F2", "PR-AUC", "Recall"])

        if len(pilihan) == 0:
            st.info("Pilih minimal satu kombinasi.")
            st.stop()

        # hitung metrik tiap kombinasi
        hasil = []
        prediksi = {}

        for kunci in pilihan:
            thr = 0.5 if pakai_thr == "Default (0,5)" else thr_tuned.loc[kunci, "Threshold"]
            prediksi[kunci] = (pred[kunci] >= thr).astype(int)

            hasil.append({
                "Kombinasi": kunci.replace("__", " + "),
                "Threshold": thr,
                "Accuracy": accuracy_score(y_true, prediksi[kunci]),
                "Precision": precision_score(y_true, prediksi[kunci], zero_division=0),
                "Recall": recall_score(y_true, prediksi[kunci]),
                "Specificity": recall_score(y_true, prediksi[kunci], pos_label=0),
                "F1": f1_score(y_true, prediksi[kunci], zero_division=0),
                "F2": fbeta_score(y_true, prediksi[kunci], beta=2),
                "MCC": matthews_corrcoef(y_true, prediksi[kunci]),
                "PR-AUC": average_precision_score(y_true, pred[kunci]),
                "ROC-AUC": roc_auc_score(y_true, pred[kunci])
            })

        hasil = pd.DataFrame(hasil).set_index("Kombinasi")
        terbaik = hasil[kriteria].idxmax()
        kolom_metrik = [c for c in hasil.columns if c != "Threshold"]

        # tabel metrik
        with st.container(key="kartu_tabel"):
            st.markdown("**Metrik evaluasi**")
            st.dataframe(
                hasil.style.format("{:.3f}").background_gradient(cmap="Greens", subset=kolom_metrik, vmin=0, vmax=1)
            )

            if len(pilihan) > 1:
                fig, ax = plt.subplots(figsize=(7, 0.45 * len(pilihan) + 1.5))
                hasil[kriteria].sort_values().plot(kind="barh", color="#8CCFAE", ax=ax)
                ax.set_xlabel(kriteria)
                ax.set_ylabel("")
                st.pyplot(fig)
                plt.close(fig)

        # confusion matrix
        with st.container(key="kartu_cm"):
            st.markdown("**Confusion matrix**")
            kolom = st.columns(3)

            for i, kunci in enumerate(pilihan):
                with kolom[i % 3]:
                    fig, ax = plt.subplots(figsize=(3.5, 3))
                    ConfusionMatrixDisplay.from_predictions(
                        y_true, prediksi[kunci],
                        display_labels=["Non-stroke", "Stroke"],
                        cmap="Greens", colorbar=False, ax=ax
                    )
                    ax.set_title(kunci.replace("__", " + "), fontsize=10)
                    st.pyplot(fig)
                    plt.close(fig)

            st.caption("Evaluasi pada data testing, bersifat eksploratif.")

    # panel kanan: kombinasi terbaik
    with kanan:
        judul_panel = "Kombinasi terbaik" if len(pilihan) > 1 else "Kombinasi dipilih"
        baris = "".join(
            f"<div class='baris'><span>{m}</span><b>{hasil.loc[terbaik, m]:.3f}</b></div>"
            for m in ["Recall", "Precision", "F2", "F1", "PR-AUC", "ROC-AUC"]
        )
        st.markdown(
            f"<div class='panel'>"
            f"<div class='panel-judul'>{judul_panel}</div>"
            f"<div class='panel-nama'>{terbaik}</div>"
            f"<div class='panel-angka'>{hasil.loc[terbaik, kriteria]:.3f}</div>"
            f"<div class='panel-ket'>{kriteria}</div>"
            f"{baris}"
            f"</div>",
            unsafe_allow_html=True
        )


# =====================================================
# HALAMAN 2: PREDIKSI STROKE
# =====================================================
else:
    st.markdown(
        "<div class='judul'>Prediksi Stroke</div><div class='sub'>Masukkan data untuk melihat hasil prediksi</div>",
        unsafe_allow_html=True
    )

    kiri, kanan = st.columns([2, 1])

    rentang = meta["rentang_num"]
    ya_tidak = {0: "Tidak", 1: "Ya"}
    nama_model = f"{meta['model_terbaik']} + {meta['metode resampling']}"

    with kiri:
        with st.container(key="kartu_form"):
            with st.form("form_prediksi"):
                c1, c2 = st.columns(2)

                with c1:
                    gender = st.selectbox("Gender", meta["kategori"]["gender"])
                    age = st.number_input("Usia (tahun)", min_value=float(rentang["age"][0]),
                                          max_value=float(rentang["age"][1]), value=float(rentang["age"][2]))
                    hipertensi = st.selectbox("Hipertensi", [0, 1], format_func=lambda x: ya_tidak[x])
                    jantung = st.selectbox("Penyakit jantung", [0, 1], format_func=lambda x: ya_tidak[x])
                    menikah = st.selectbox("Pernah menikah", meta["kategori"]["ever_married"])

                with c2:
                    pekerjaan = st.selectbox("Tipe pekerjaan", meta["kategori"]["work_type"])
                    tempat = st.selectbox("Tempat tinggal", meta["kategori"]["Residence_type"])
                    glukosa = st.number_input("Rata-rata glukosa (mg/dL)", min_value=float(rentang["avg_glucose_level"][0]),
                                              max_value=float(rentang["avg_glucose_level"][1]),
                                              value=float(rentang["avg_glucose_level"][2]))
                    bmi = st.number_input("BMI", min_value=float(rentang["bmi"][0]),
                                          max_value=float(rentang["bmi"][1]), value=float(rentang["bmi"][2]))
                    rokok = st.selectbox("Status merokok", meta["kategori"]["smoking_status"])

                pakai_thr2 = st.radio("Threshold", ["Default (0,5)", "Tuned"], horizontal=True)
                tombol = st.form_submit_button("Prediksi", type="primary")

    # panel kanan: hasil
    with kanan:
        if tombol:
            data_input = pd.DataFrame([{
                "gender": gender,
                "age": age,
                "hypertension": hipertensi,
                "heart_disease": jantung,
                "ever_married": menikah,
                "work_type": pekerjaan,
                "Residence_type": tempat,
                "avg_glucose_level": glukosa,
                "bmi": bmi,
                "smoking_status": rokok
            }])

            skor = load_model().predict_proba(data_input)[0, 1]
            thr = 0.5 if pakai_thr2 == "Default (0,5)" else meta["threshold"]
            label = "Stroke" if skor >= thr else "Non-stroke"
            kelas = "stroke" if skor >= thr else "aman"

            st.markdown(
                f"<div class='panel {kelas}'>"
                f"<div class='panel-judul'>Hasil prediksi</div>"
                f"<div class='panel-hasil'>{label}</div>"
                f"<div class='bar'><div style='width:{min(skor, 1) * 100:.0f}%'></div></div>"
                f"<div class='panel-ket'>Skor model {skor * 100:.1f}% (threshold {thr * 100:.1f}%)</div>"
                f"<div class='baris'><span>Model</span><b>{nama_model}</b></div>"
                f"</div>",
                unsafe_allow_html=True
            )
            st.caption("Skor bukan probabilitas risiko sebenarnya.")
        else:
            st.markdown(
                f"<div class='panel'>"
                f"<div class='panel-judul'>Hasil prediksi</div>"
                f"<div class='panel-ket' style='margin-top:10px'>Isi data lalu klik Prediksi.</div>"
                f"<div class='baris'><span>Model</span><b>{nama_model}</b></div>"
                f"</div>",
                unsafe_allow_html=True
            )
