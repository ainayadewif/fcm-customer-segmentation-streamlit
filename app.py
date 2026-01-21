import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from src.fcm import fuzzy_c_means

# =============================
# FUNGSI INTERPRETASI CLUSTER
# =============================
def interpret_customer(row):
    income = row["Annual Income (k$)"]
    spending = row["Spending Score (1-100)"]

    if income > 70 and spending > 60:
        return "High Value Customer (Loyal)"
    elif income > 70 and spending <= 60:
        return "Potential Customer (Upselling Target)"
    elif income <= 70 and spending > 60:
        return "Impulse Buyer"
    else:
        return "Low Priority Customer"

# =============================
# KONFIGURASI HALAMAN
# =============================
st.set_page_config(
    page_title="Smart Customer Segmentation",
    layout="centered"
)

st.title("Smart Customer Segmentation System")
st.write(
    "Aplikasi sistem pendukung keputusan untuk segmentasi pelanggan "
    "menggunakan algoritma **Fuzzy C-Means**."
)

# =============================
# UPLOAD DATASET
# =============================
uploaded_file = st.file_uploader(
    "Upload Dataset CSV (Mall Customers)",
    type=["csv"]
)

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)

    st.subheader("Preview Dataset")
    st.dataframe(data.head())

    numeric_data = data.select_dtypes(include=np.number)

    st.subheader("Pengaturan Clustering")
    c = st.slider("Jumlah Cluster", min_value=2, max_value=6, value=3)

    if st.button("Proses Clustering"):
        X = numeric_data.values

        centers, U = fuzzy_c_means(X, c)
        labels = np.argmax(U, axis=1)

        data["Cluster"] = labels
        data["Customer Profile"] = data.apply(interpret_customer, axis=1)

        # =============================
        # HASIL CLUSTER
        # =============================
        st.subheader("Hasil Clustering")
        st.dataframe(data.head())
        st.success("Clustering selesai!")

        # =============================
        # VISUALISASI
        # =============================
        st.subheader("Visualisasi Hasil Clustering")

        x_feature = st.selectbox(
            "Pilih sumbu X",
            numeric_data.columns,
            index=0
        )

        y_feature = st.selectbox(
            "Pilih sumbu Y",
            numeric_data.columns,
            index=1
        )

        fig, ax = plt.subplots()
        scatter = ax.scatter(
            data[x_feature],
            data[y_feature],
            c=data["Cluster"],
            cmap="viridis"
        )

        ax.set_xlabel(x_feature)
        ax.set_ylabel(y_feature)
        ax.set_title("Visualisasi Cluster Pelanggan")

        st.pyplot(fig)

        # =============================
        # RINGKASAN STATISTIK
        # =============================
        st.subheader("Ringkasan Statistik per Cluster")
        summary = data.groupby("Cluster").mean(numeric_only=True)
        st.dataframe(summary)

        # =============================
        # PROFIL PELANGGAN (DECISION SUPPORT)
        # =============================
        st.subheader("Profil Pelanggan Berdasarkan AI")
        profile_summary = (
            data[["Cluster", "Customer Profile"]]
            .value_counts()
            .reset_index(name="Jumlah")
        )
        st.dataframe(profile_summary)
