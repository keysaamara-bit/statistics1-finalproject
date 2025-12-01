import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import shapiro, spearmanr, pearsonr

st.title("statistics 1 – social media usage & study productivity")
st.write("app ini dibuat untuk tugas survey statistics 1 (keysa amara, ie class 1).")

# upload file
uploaded_file = st.file_uploader("upload dataset (.xlsx atau .csv)", type=["xlsx", "csv"])

if uploaded_file is not None:
    # ===================== 0. BACA DATA =====================
    if uploaded_file.name.endswith(".xlsx"):
        df = pd.read_excel(uploaded_file)
    else:
        df = pd.read_csv(uploaded_file)

    # kolom usia (sesuaikan dengan nama di file kamu)
    age_col = "Usia (Age)"

    # anggap 12 kolom terakhir = 6 item X + 6 item Y
    likert_cols = df.columns[-12:]
    X_cols = likert_cols[:6]
    Y_cols = likert_cols[6:]

    # pastikan numerik
    df[X_cols] = df[X_cols].apply(pd.to_numeric, errors="coerce")
    df[Y_cols] = df[Y_cols].apply(pd.to_numeric, errors="coerce")

    # buat skor total
    df["X_total"] = df[X_cols].sum(axis=1)
    df["Y_total"] = df[Y_cols].sum(axis=1)

    # ===================== 1. PREVIEW DATA =====================
    st.header("1. preview data")
    st.dataframe(df.head())

    st.write("jumlah responden:", len(df))

    # ===================== 2. ANALISIS DESKRIPTIF =====================
    st.header("2. descriptive statistics")

    def descriptive_table(data, cols):
        stats = data[cols].agg(["mean", "median", "min", "max", "std"]).T
        # mode pakai pandas
        modes = []
        for c in cols:
            m = data[c].mode()
            if len(m) > 0:
                modes.append(m.iloc[0])
            else:
                modes.append(np.nan)
        stats["mode"] = modes
        # urutkan kolom
        stats = stats[["mean", "median", "mode", "min", "max", "std"]]
        return stats

    st.subheader("2.1 descriptive – setiap item X (social media usage)")
    st.dataframe(descriptive_table(df, X_cols))

    st.subheader("2.2 descriptive – setiap item Y (study productivity)")
    st.dataframe(descriptive_table(df, Y_cols))

    st.subheader("2.3 descriptive – skor total X dan Y")
    total_stats = pd.DataFrame(
        {
            "variable": ["X_total", "Y_total"],
            "mean": [df["X_total"].mean(), df["Y_total"].mean()],
            "median": [df["X_total"].median(), df["Y_total"].median()],
            "min": [df["X_total"].min(), df["Y_total"].min()],
            "max": [df["X_total"].max(), df["Y_total"].max()],
            "std": [df["X_total"].std(), df["Y_total"].std()],
        }
    )
    st.dataframe(total_stats)

    # ===================== 3. DISTRIBUSI DATA & OUTLIER =====================
    st.header("3. data distribution & outliers")

    # 3.1 histogram usia
    st.subheader("3.1 age distribution (histogram)")
    if age_col in df.columns:
        fig, ax = plt.subplots()
        ax.hist(df[age_col].dropna(), bins=5, edgecolor="black")
        ax.set_xlabel("age")
        ax.set_ylabel("frequency")
        ax.set_title("age distribution of respondents")
        st.pyplot(fig)
    else:
        st.warning(f"kolom usia '{age_col}' tidak ditemukan di dataset.")

    # 3.2 boxplot untuk cek outlier (pilih variabel)
    st.subheader("3.2 boxplot for outlier detection")

    box_vars = ["X_total", "Y_total"] + list(X_cols) + list(Y_cols)
    box_var = st.selectbox("pilih variabel untuk boxplot:", box_vars)

    fig2, ax2 = plt.subplots()
    ax2.boxplot(df[box_var].dropna(), vert=True)
    ax2.set_xticklabels([box_var], rotation=0)
    ax2.set_ylabel("value")
    ax2.set_title(f"boxplot of {box_var}")
    st.pyplot(fig2)

    st.write("catatan: titik di luar whisker boxplot dapat dianggap sebagai outlier.")

    # ===================== 4. ANALISIS ASOSIASI (PEARSON vs SPEARMAN) =====================
    st.header("4. association analysis (pearson vs spearman)")

    # mapping nama variabel ke series
    var_dict = {
        "X_total": df["X_total"],
        "Y_total": df["Y_total"],
    }
    # tambahkan item-item individu
    for i, c in enumerate(X_cols, start=1):
        var_dict[f"X{i}"] = df[c]
    for i, c in enumerate(Y_cols, start=1):
        var_dict[f"Y{i}"] = df[c]

    var1_name = st.selectbox("variable 1:", list(var_dict.keys()), index=0)
    var2_name = st.selectbox("variable 2:", list(var_dict.keys()), index=1)

    if st.button("run association analysis"):
        x = var_dict[var1_name].dropna()
        y = var_dict[var2_name].dropna()

        # samakan panjang (jaga-jaga kalau ada missing)
        n = min(len(x), len(y))
        x = x.iloc[:n]
        y = y.iloc[:n]

        # ---------- 4.1 normality test ----------
        st.subheader("4.1 normality test (shapiro-wilk)")

        stat_x, p_x = shapiro(x)
        stat_y, p_y = shapiro(y)

        st.write(f"{var1_name} – W = {stat_x:.4f}, p-value = {p_x:.4f}")
        if p_x > 0.05:
            st.write("→ data cenderung **normal** (p > 0.05)")
        else:
            st.write("→ data **tidak normal** (p ≤ 0.05)")

        st.write(f"{var2_name} – W = {stat_y:.4f}, p-value = {p_y:.4f}")
        if p_y > 0.05:
            st.write("→ data cenderung **normal** (p > 0.05)")
        else:
            st.write("→ data **tidak normal** (p ≤ 0.05)")

        both_normal = (p_x > 0.05) and (p_y > 0.05)

        # ---------- 4.2 pearson correlation ----------
        st.subheader("4.2 pearson correlation (assuming normality)")
        try:
            r_pearson, p_pearson = pearsonr(x, y)
            st.write(f"pearson r: {r_pearson:.4f}")
            st.write(f"p-value: {p_pearson:.4f}")
        except Exception as e:
            r_pearson, p_pearson = np.nan, np.nan
            st.error(f"pearson gagal dihitung: {e}")

        # ---------- 4.3 spearman correlation ----------
        st.subheader("4.3 spearman correlation (non-parametric)")
        rho_spear, p_spear = spearmanr(x, y)
        st.write(f"spearman rho: {rho_spear:.4f}")
        st.write(f"p-value: {p_spear:.4f}")

        # ---------- 4.4 rekomendasi metode ----------
        st.subheader("4.4 recommended method")

        if both_normal and not np.isnan(r_pearson):
            recommended = "Pearson"
            reason = (
                "kedua variabel lulus uji normalitas (p > 0.05), "
                "sehingga korelasi Pearson lebih tepat digunakan."
            )
        else:
            recommended = "Spearman"
            reason = (
                "setidaknya salah satu variabel tidak normal (p ≤ 0.05) "
                "atau datanya ordinal/likert, sehingga korelasi Spearman lebih aman."
            )

        st.write(f"**recommended method: {recommended} correlation**")
        st.write(reason)

        # ---------- 4.5 kesimpulan singkat ----------
        st.subheader("4.5 conclusion (summary)")

        if recommended == "Pearson":
            r_val = r_pearson
            p_val = p_pearson
            method_name = "Pearson"
        else:
            r_val = rho_spear
            p_val = p_spear
            method_name = "Spearman"

        if not np.isnan(r_val):
            # arah & kekuatan
            if r_val > 0:
                arah = "positif"
            elif r_val < 0:
                arah = "negatif"
            else:
                arah = "tidak ada (mendekati nol)"

            abs_r = abs(r_val)
            if abs_r < 0.2:
                strength = "sangat lemah"
            elif abs_r < 0.4:
                strength = "lemah"
            elif abs_r < 0.6:
                strength = "sedang"
            elif abs_r < 0.8:
                strength = "kuat"
            else:
                strength = "sangat kuat"

            if p_val < 0.05:
                signif_text = "signifikan (p < 0.05)"
            else:
                signif_text = "tidak signifikan (p ≥ 0.05)"

            st.write(
                f"menggunakan **{method_name} correlation**, antara **{var1_name}** "
                f"dan **{var2_name}** terdapat korelasi {arah} dengan kekuatan {strength}, "
                f"dan hubungan tersebut {signif_text}."
            )
        else:
            st.write("korelasi tidak dapat dihitung karena error atau data tidak valid.")

        # ---------- 4.6 scatterplot ----------
        st.subheader("4.6 scatterplot of selected variables")
        scatter_df = pd.DataFrame({var1_name: x, var2_name: y})
        st.scatter_chart(scatter_df)
