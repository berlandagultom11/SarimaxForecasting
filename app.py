
import os
import re
import itertools
import warnings

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from scipy import stats

warnings.filterwarnings("ignore")

# ============================================================
# KONFIGURASI APLIKASI
# ============================================================

st.set_page_config(
    page_title="SARIMAX Wisatawan Bali 2026",
    page_icon="📈",
    layout="wide"
)

FOLDER = os.path.dirname(os.path.abspath(__file__))

st.markdown("""
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    div[data-testid="stMetric"] {
        background-color: rgba(128,128,128,0.08);
        padding: 15px;
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# 1. PEMBACA DATASET
# ============================================================

KATA_KUNCI = {
    "tanggal": ["waktu", "tanggal", "date", "periode", "tgl", "time"],
    "jumlah": ["wisatawan", "kunjungan", "total", "jumlah"],
    "libur": ["libur", "holiday", "cuti"]
}

BULAN_MAP = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4,
    "may": 5, "mei": 5, "jun": 6, "jul": 7,
    "aug": 8, "agu": 8, "ags": 8, "sep": 9,
    "oct": 10, "okt": 10, "nov": 11, "nop": 11,
    "dec": 12, "des": 12
}


def parse_satu_tanggal(v):

    if pd.isna(v):
        return pd.NaT

    if isinstance(v, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(v)

    if isinstance(v, (int, float, np.integer, np.floating)):

        v = float(v)

        if 30000 < v < 80000:
            return (
                pd.Timestamp("1899-12-30")
                + pd.Timedelta(days=v)
            )

        v = str(int(v))

    s = str(v).strip().lower()

    if not s:
        return pd.NaT

    # Format YYYYMM
    if re.fullmatch(r"\d{6}", s):

        tahun = int(s[:4])
        bulan = int(s[4:])

        if 1 <= bulan <= 12:
            return pd.Timestamp(tahun, bulan, 1)

    # Format YYYY-MM
    m = re.match(r"^(\d{4})\D+(\d{1,2})$", s)

    if m:

        tahun = int(m.group(1))
        bulan = int(m.group(2))

        if 1 <= bulan <= 12:
            return pd.Timestamp(tahun, bulan, 1)

    # Format MM-YYYY
    m = re.match(r"^(\d{1,2})\D+(\d{4})$", s)

    if m:

        bulan = int(m.group(1))
        tahun = int(m.group(2))

        if 1 <= bulan <= 12:
            return pd.Timestamp(tahun, bulan, 1)

    # Format nama bulan, contoh Jan 2020
    m = re.match(r"^([a-z]{3})[a-z]*\D*(\d{4})$", s)

    if m and m.group(1) in BULAN_MAP:

        return pd.Timestamp(
            int(m.group(2)),
            BULAN_MAP[m.group(1)],
            1
        )

    # Format umum
    return pd.to_datetime(
        s,
        errors="coerce",
        dayfirst=True
    )


def parse_tanggal(seri):

    if pd.api.types.is_datetime64_any_dtype(seri):
        return pd.to_datetime(seri)

    hasil = seri.map(parse_satu_tanggal)

    if hasil.isna().any():

        contoh = seri[hasil.isna()].head(5).tolist()

        raise ValueError(
            f"Terdapat tanggal yang tidak dapat dibaca: {contoh}"
        )

    return pd.to_datetime(hasil)


def ke_angka(seri):

    if pd.api.types.is_numeric_dtype(seri):
        return pd.to_numeric(seri, errors="coerce").astype(float)

    s = (
        seri.astype(str)
        .str.strip()
        .replace({
            "": np.nan,
            "nan": np.nan,
            "None": np.nan,
            "-": np.nan
        })
        .str.replace(".", "", regex=False)
        .str.replace(",", ".", regex=False)
    )

    return pd.to_numeric(s, errors="coerce")


def cari_kolom(raw, kata_kunci, abaikan=()):

    for c in raw.columns:

        if c in abaikan:
            continue

        nama = c.lower().strip()

        if any(k in nama for k in kata_kunci):
            return c

    return None


def baca_file(sumber, nama):

    if nama.lower().endswith((".xlsx", ".xls")):

        raw = pd.read_excel(sumber)

    else:

        raw = pd.read_csv(
            sumber,
            sep=None,
            engine="python",
            encoding="utf-8-sig"
        )

    raw.columns = [
        str(c).strip()
        for c in raw.columns
    ]

    raw = raw.dropna(how="all")

    kolom_asli = list(raw.columns)

    # Prioritaskan nama kolom wisatawan
    c_jumlah = cari_kolom(
        raw,
        ["wisatawan", "kunjungan", "total"]
    )

    if c_jumlah is None:

        c_jumlah = cari_kolom(
            raw,
            ["jumlah"],
            abaikan=[
                c for c in raw.columns
                if any(k in c.lower() for k in ["libur", "holiday", "cuti"])
            ]
        )

    c_libur = cari_kolom(
        raw,
        ["libur", "holiday", "cuti"],
        abaikan=[c_jumlah]
    )

    c_tanggal = cari_kolom(
        raw,
        KATA_KUNCI["tanggal"],
        abaikan=[c_jumlah, c_libur]
    )

    # Jika tahun dan bulan terpisah
    if c_tanggal is None:

        c_tahun = cari_kolom(
            raw,
            ["tahun", "year", "thn"],
            abaikan=[c_jumlah, c_libur]
        )

        c_bulan = cari_kolom(
            raw,
            ["bulan", "month", "bln"],
            abaikan=[c_jumlah, c_libur, c_tahun]
        )

        if c_tahun and c_bulan:

            raw["__tanggal"] = (
                raw[c_tahun].astype(str)
                + "-"
                + raw[c_bulan].astype(str)
            )

            c_tanggal = "__tanggal"

        elif len(kolom_asli) >= 3:

            c_tanggal = kolom_asli[0]

    kurang = []

    if c_tanggal is None:
        kurang.append("Tanggal/waktu")

    if c_jumlah is None:
        kurang.append("Wisatawan (Y)")

    if c_libur is None:
        kurang.append("Libur (X)")

    if kurang:

        raise ValueError(
            f"Kolom tidak ditemukan: {kurang}. "
            f"Kolom tersedia: {kolom_asli}"
        )

    out = pd.DataFrame({

        "tanggal": raw[c_tanggal],

        "Y": raw[c_jumlah],

        "X": raw[c_libur]

    })

    out = out.dropna(subset=["tanggal"])

    out["tanggal"] = parse_tanggal(out["tanggal"])

    out["Y"] = ke_angka(out["Y"])

    out["X"] = ke_angka(out["X"])

    out = out.dropna(subset=["tanggal"])

    out = out.set_index("tanggal").sort_index()

    # Semua observasi menjadi periode bulanan
    out.index = out.index.to_period("M").to_timestamp()

    # Jika ada duplikasi bulan, hentikan agar data tidak diam-diam hilang
    if out.index.duplicated().any():

        raise ValueError(
            "Terdapat lebih dari satu baris pada bulan yang sama. "
            "Gabungkan data terlebih dahulu menjadi satu observasi per bulan."
        )

    return out.asfreq("MS")


def pisah_historis_dan_depan(full):

    ada_y = full["Y"].notna()

    if not ada_y.any():

        raise ValueError(
            "Kolom Wisatawan (Y) tidak memiliki data."
        )

    terakhir = full.index[ada_y][-1]

    historis = full.loc[:terakhir].copy()

    masa_depan = full.loc[
        full.index > terakhir, "X"
    ]

    if historis["Y"].isna().any():

        bulan_kosong = historis.index[
            historis["Y"].isna()
        ]

        raise ValueError(
            "Terdapat data wisatawan kosong di tengah data historis: "
            + ", ".join(
                t.strftime("%b %Y")
                for t in bulan_kosong[:6]
            )
        )

    if historis["X"].isna().any():

        raise ValueError(
            "Variabel Libur (X) harus terisi pada semua bulan historis."
        )

    if (historis["X"] < 0).any():

        raise ValueError(
            "Jumlah hari libur tidak boleh negatif."
        )

    if (historis["Y"] <= 0).any():

        raise ValueError(
            "Jumlah wisatawan harus lebih besar dari nol."
        )

    return historis, masa_depan


# ============================================================
# 2. MODEL SARIMAX
# ============================================================

def fit_model(
    y,
    x,
    order,
    seasonal_order
):

    model = SARIMAX(

        endog=y,

        exog=x,

        order=order,

        seasonal_order=seasonal_order,

        trend="n",

        enforce_stationarity=False,

        enforce_invertibility=False

    )

    return model.fit(
        disp=False,
        maxiter=500
    )


def transformasi(y, pakai_log):

    if pakai_log:
        return np.log(y)

    return y


def inverse_transformasi(y, pakai_log):

    if pakai_log:
        return np.exp(y)

    return y


def hitung_mape(aktual, prediksi):

    aktual = np.asarray(aktual, dtype=float)

    prediksi = np.asarray(prediksi, dtype=float)

    valid = (
        np.isfinite(aktual)
        & np.isfinite(prediksi)
        & (aktual != 0)
    )

    if not valid.any():
        return np.nan

    return np.mean(
        np.abs(
            (aktual[valid] - prediksi[valid])
            / aktual[valid]
        )
    ) * 100


def hitung_rmse(aktual, prediksi):

    aktual = np.asarray(aktual)

    prediksi = np.asarray(prediksi)

    return np.sqrt(
        np.mean((aktual - prediksi) ** 2)
    )


def grid_search(
    y_fit,
    x_fit,
    y_val,
    x_val,
    daftar_d,
    daftar_D,
    s,
    maks_pq,
    maks_PQ,
    lag_lb,
    pakai_log
):

    hasil = []

    aktual = inverse_transformasi(
        y_val,
        pakai_log
    )

    kombinasi = itertools.product(

        daftar_d,

        daftar_D,

        range(maks_pq + 1),

        range(maks_pq + 1),

        range(maks_PQ + 1),

        range(maks_PQ + 1)

    )

    for d, D, p, q, P, Q in kombinasi:

        order = (p, d, q)

        seasonal_order = (P, D, Q, s)

        try:

            res = fit_model(
                y_fit,
                x_fit,
                order,
                seasonal_order
            )

            pred = res.get_forecast(

                steps=len(y_val),

                exog=x_val

            ).predicted_mean

            pred_asli = inverse_transformasi(
                pred,
                pakai_log
            )

            nilai_mape = hitung_mape(
                aktual,
                pred_asli
            )

            # Uji Ljung-Box
            burn = d + s * D

            residual = res.resid.iloc[burn:].dropna()

            df_model = p + q + P + Q

            if (
                len(residual) <= lag_lb + df_model
                or lag_lb <= df_model
            ):
                continue

            lb = acorr_ljungbox(

                residual,

                lags=[lag_lb],

                model_df=df_model,

                return_df=True

            )

            nilai_lb = float(
                lb["lb_pvalue"].iloc[0]
            )

            if not np.isfinite(nilai_mape):
                continue

            if not np.isfinite(res.aic):
                continue

            hasil.append({

                "order": order,

                "seasonal_order": seasonal_order,

                "AIC": float(res.aic),

                "MAPE_validasi": float(nilai_mape),

                "Ljung_Box_p": nilai_lb

            })

        except Exception:
            continue

    return pd.DataFrame(hasil)


# ============================================================
# 3. FUNGSI VISUALISASI INTERAKTIF PLOTLY
# ============================================================

def grafik_time_series(df):

    fig = go.Figure()

    fig.add_trace(

        go.Scatter(

            x=df.index,

            y=df["Y"],

            mode="lines+markers",

            name="Jumlah wisatawan",

            line=dict(width=2),

            hovertemplate=(
                "Bulan: %{x|%B %Y}<br>"
                "Wisatawan: %{y:,.0f}"
                "<extra></extra>"
            )

        )

    )

    fig.update_layout(

        title="Perkembangan Jumlah Wisatawan Domestik Bali",

        xaxis_title="Periode",

        yaxis_title="Jumlah wisatawan",

        hovermode="x unified",

        template="plotly_white",

        height=480,

        legend=dict(
            orientation="h",
            y=1.1
        )

    )

    return fig


def grafik_dua_variabel(df):

    fig = make_subplots(

        rows=2,

        cols=1,

        shared_xaxes=True,

        vertical_spacing=0.12,

        subplot_titles=(

            "Jumlah Wisatawan (Y)",

            "Jumlah Hari Libur (X)"

        )

    )

    fig.add_trace(

        go.Scatter(

            x=df.index,

            y=df["Y"],

            name="Wisatawan",

            mode="lines+markers"

        ),

        row=1,

        col=1

    )

    fig.add_trace(

        go.Bar(

            x=df.index,

            y=df["X"],

            name="Hari libur",

            marker=dict(opacity=0.7)

        ),

        row=2,

        col=1

    )

    fig.update_layout(

        height=650,

        template="plotly_white",

        hovermode="x unified"

    )

    fig.update_yaxes(
        title_text="Jumlah wisatawan",
        row=1,
        col=1
    )

    fig.update_yaxes(
        title_text="Hari libur",
        row=2,
        col=1
    )

    return fig


def grafik_boxplot(seri, nama):

    fig = go.Figure()

    fig.add_trace(

        go.Box(

            y=seri,

            name=nama,

            boxpoints="outliers",

            marker=dict(size=6)

        )

    )

    fig.update_layout(

        title=f"Boxplot {nama}",

        template="plotly_white",

        height=400,

        yaxis_title="Nilai"

    )

    return fig


def grafik_acf_pacf(seri, nlag):

    nilai_acf = acf(
        seri,
        nlags=nlag,
        fft=True
    )

    nilai_pacf = pacf(
        seri,
        nlags=nlag,
        method="ywm"
    )

    batas = 1.96 / np.sqrt(len(seri))

    fig = make_subplots(

        rows=1,

        cols=2,

        subplot_titles=("ACF", "PACF")

    )

    for col, nilai, nama in [

        (1, nilai_acf, "ACF"),

        (2, nilai_pacf, "PACF")

    ]:

        fig.add_trace(

            go.Bar(

                x=list(range(len(nilai))),

                y=nilai,

                name=nama

            ),

            row=1,

            col=col

        )

        fig.add_hline(

            y=batas,

            line_dash="dash",

            line_color="red",

            row=1,

            col=col

        )

        fig.add_hline(

            y=-batas,

            line_dash="dash",

            line_color="red",

            row=1,

            col=col

        )

    fig.update_layout(

        template="plotly_white",

        height=430,

        showlegend=False

    )

    return fig


def grafik_prediksi(
    historis,
    prediksi,
    batas,
    judul
):

    fig = go.Figure()

    fig.add_trace(

        go.Scatter(

            x=historis.index,

            y=historis.values,

            name="Data aktual",

            mode="lines",

            line=dict(width=2)

        )

    )

    fig.add_trace(

        go.Scatter(

            x=prediksi.index,

            y=prediksi.values,

            name="Prediksi SARIMAX",

            mode="lines+markers",

            line=dict(
                color="red",
                width=2,
                dash="dash"
            )

        )

    )

    fig.add_trace(

        go.Scatter(

            x=list(prediksi.index)
            + list(prediksi.index[::-1]),

            y=list(batas.iloc[:, 1])
            + list(batas.iloc[:, 0][::-1]),

            fill="toself",

            fillcolor="rgba(255,0,0,0.12)",

            line=dict(color="rgba(255,255,255,0)"),

            name="Interval kepercayaan 95%",

            hoverinfo="skip"

        )

    )

    fig.update_layout(

        title=judul,

        xaxis_title="Bulan",

        yaxis_title="Jumlah wisatawan",

        template="plotly_white",

        hovermode="x unified",

        height=500

    )

    return fig


def grafik_residual(res):

    residual = pd.Series(
        res.resid
    ).dropna()

    fig = make_subplots(

        rows=2,

        cols=2,

        subplot_titles=(

            "Residual terhadap waktu",

            "Distribusi residual",

            "Normal Q-Q Plot",

            "Residual ACF"

        )

    )

    # Residual terhadap waktu
    fig.add_trace(

        go.Scatter(

            x=residual.index,

            y=residual.values,

            mode="lines",

            name="Residual"

        ),

        row=1,

        col=1

    )

    # Histogram
    fig.add_trace(

        go.Histogram(

            x=residual,

            name="Histogram",

            nbinsx=25

        ),

        row=1,

        col=2

    )

    # Q-Q Plot
    qq = stats.probplot(
        residual,
        dist="norm"
    )

    fig.add_trace(

        go.Scatter(

            x=qq[0][0],

            y=qq[0][1],

            mode="markers",

            name="Q-Q"

        ),

        row=2,

        col=1

    )

    fig.add_trace(

        go.Scatter(

            x=qq[0][0],

            y=qq[0][0] * qq[1][0] + qq[1][1],

            mode="lines",

            name="Garis normal"

        ),

        row=2,

        col=1

    )

    # ACF residual
    nlag = min(
        20,
        max(1, len(residual) // 2 - 1)
    )

    nilai = acf(
        residual,
        nlags=nlag,
        fft=True
    )

    fig.add_trace(

        go.Bar(

            x=list(range(len(nilai))),

            y=nilai,

            name="ACF residual"

        ),

        row=2,

        col=2

    )

    fig.update_layout(

        height=750,

        template="plotly_white",

        showlegend=False

    )

    return fig


# ============================================================
# 4. SIDEBAR: DATASET
# ============================================================

st.sidebar.title("📂 Dataset")

upload = st.sidebar.file_uploader(

    "Upload dataset",

    type=["csv", "txt", "xlsx", "xls"]

)

path_in = st.sidebar.text_input(

    "Atau path file",

    "dataset.csv"

)

sumber = None

nama_file = None

if upload is not None:

    sumber = upload

    nama_file = upload.name

else:

    kandidat = [

        path_in,

        os.path.join(FOLDER, path_in),

        os.path.join(FOLDER, "dataset.csv"),

        os.path.join(FOLDER, "dataset.xlsx")

    ]

    for p in kandidat:

        if p and os.path.isfile(p):

            sumber = p

            nama_file = os.path.basename(p)

            break


st.title(
    "📈 Dashboard Peramalan Wisatawan Domestik Bali"
)

st.caption(
    "Metode Seasonal ARIMA with Exogenous Variables (SARIMAX)"
)

if sumber is None:

    st.warning("Dataset belum dimuat.")

    st.markdown("""
    Format dataset yang diperlukan:

    - waktu
    - Wisatawan (Y)
    - Libur X

    Upload dataset melalui sidebar untuk memulai.
    """)

    st.code(
        "waktu,Wisatawan (Y),Libur X\n"
        "2020-01-01,879702,2\n"
        "2020-02-01,721105,0\n"
        "2020-03-01,650000,1",
        language="text"
    )

    st.stop()


try:

    full = baca_file(
        sumber,
        nama_file
    )

    df, libur_depan = pisah_historis_dan_depan(
        full
    )

except Exception as e:

    st.error(
        f"Gagal membaca dataset: {e}"
    )

    st.stop()


st.sidebar.success(
    f"Data dimuat: {nama_file}"
)

st.sidebar.info(
    f"Data historis: {len(df)} bulan"
)


# ============================================================
# 5. SIDEBAR: PENGATURAN SARIMAX
# ============================================================

st.sidebar.divider()

st.sidebar.title("⚙️ Pengaturan SARIMAX")

use_log = st.sidebar.checkbox(

    "Transformasi log natural (ln)",

    value=True

)

seasonal_period = st.sidebar.selectbox(

    "Periode musiman (s)",

    [12, 6, 4],

    index=0

)

# Awal data uji
tanggal_default = pd.Timestamp("2025-01-01")

test_start = st.sidebar.date_input(

    "Awal data uji",

    value=tanggal_default.date()

)

test_ts = pd.Timestamp(test_start)

n_val = st.sidebar.slider(

    "Jumlah bulan validasi",

    min_value=6,

    max_value=18,

    value=12

)

st.sidebar.markdown("**Pencarian parameter**")

auto_dD = st.sidebar.checkbox(

    "Cari d dan D otomatis",

    value=True

)

d_nonseas = st.sidebar.selectbox(

    "Nilai d",

    [0, 1, 2],

    index=1

)

d_seas = st.sidebar.selectbox(

    "Nilai D",

    [0, 1],

    index=0

)

maks_pq = st.sidebar.slider(

    "Maksimum p dan q",

    1,

    3,

    2

)

maks_PQ = st.sidebar.slider(

    "Maksimum P dan Q",

    0,

    2,

    1

)

kriteria = st.sidebar.selectbox(

    "Kriteria pemilihan model",

    ["MAPE validasi", "AIC"]

)

lag_lb = st.sidebar.number_input(

    "Lag Ljung-Box",

    min_value=6,

    max_value=24,

    value=12

)

alpha_lb = st.sidebar.number_input(

    "Batas p-value Ljung-Box",

    min_value=0.01,

    max_value=0.20,

    value=0.05,

    step=0.01

)


# ============================================================
# 6. PEMBAGIAN DATA
# ============================================================

if use_log and (df["Y"] <= 0).any():

    st.error(
        "Transformasi log tidak dapat dilakukan karena terdapat "
        "jumlah wisatawan nol atau negatif."
    )

    st.stop()

train = df.loc[
    df.index < test_ts
].copy()

test = df.loc[
    df.index >= test_ts
].copy()

if len(train) <= n_val:

    st.error(
        "Data latih terlalu sedikit untuk pembagian validasi. "
        "Ubah awal data uji atau kurangi jumlah bulan validasi."
    )

    st.stop()

fit_df = train.iloc[:-n_val].copy()

val_df = train.iloc[-n_val:].copy()

if len(fit_df) < 3 * seasonal_period:

    st.error(
        "Data untuk estimasi awal terlalu sedikit. "
        "Tambahkan data historis atau kurangi periode validasi."
    )

    st.stop()

# X hanya satu variabel: jumlah hari libur
X_fit = fit_df[["X"]]

X_val = val_df[["X"]]

X_train = train[["X"]]

X_test = test[["X"]]

y = transformasi(
    df["Y"],
    use_log
)

y_fit = transformasi(
    fit_df["Y"],
    use_log
)

y_val = transformasi(
    val_df["Y"],
    use_log
)

y_train = transformasi(
    train["Y"],
    use_log
)


# ============================================================
# 7. RESET HASIL KETIKA PENGATURAN BERUBAH
# ============================================================

tanda = (

    nama_file,

    len(df),

    str(df.index.min()),

    str(df.index.max()),

    float(df["Y"].sum()),

    float(df["X"].sum()),

    str(test_ts),

    n_val,

    seasonal_period,

    use_log,

    auto_dD,

    d_nonseas,

    d_seas,

    maks_pq,

    maks_PQ,

    kriteria,

    alpha_lb,

    lag_lb

)

if st.session_state.get("tanda") != tanda:

    for key in [

        "tabel",

        "terbaik",

        "res",

        "order_b",

        "seasonal_b",

        "lolos"

    ]:

        st.session_state.pop(
            key,
            None
        )

    st.session_state["tanda"] = tanda


# ============================================================
# 8. INFORMASI DATA
# ============================================================

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Jumlah observasi",
    f"{len(df)} bulan"
)

c2.metric(
    "Rata-rata wisatawan",
    f"{df['Y'].mean():,.0f}"
)

c3.metric(
    "Minimum wisatawan",
    f"{df['Y'].min():,.0f}"
)

c4.metric(
    "Maksimum wisatawan",
    f"{df['Y'].max():,.0f}"
)

st.caption(

    f"Periode data: {df.index.min():%B %Y} – "
    f"{df.index.max():%B %Y} | "
    f"Data estimasi awal: {len(fit_df)} bulan | "
    f"Validasi: {len(val_df)} bulan | "
    f"Data latih akhir: {len(train)} bulan | "
    f"Data uji: {len(test)} bulan"

)

st.info(
    "**Struktur model:** Y = jumlah wisatawan domestik Bali; "
    "X = jumlah hari libur. Tidak ada variabel eksogen tambahan."
)


# ============================================================
# 9. TAB DASHBOARD
# ============================================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([

    "📊 Data & Outlier",

    "🔍 Stasioneritas & ACF/PACF",

    "🧮 Pemilihan Model",

    "✅ Evaluasi Data Uji",

    "🔮 Prediksi Tahun 2026"

])


# ============================================================
# TAB 1: DATA DAN OUTLIER
# ============================================================

with tab1:

    st.subheader(
        "Visualisasi Data Penelitian"
    )

    st.plotly_chart(

        grafik_time_series(df),

        use_container_width=True

    )

    st.subheader(
        "Hubungan Variabel Y dan X"
    )

    st.plotly_chart(

        grafik_dua_variabel(df),

        use_container_width=True

    )

    st.subheader(
        "Deteksi Outlier menggunakan IQR"
    )

    q1 = df["Y"].quantile(0.25)

    q3 = df["Y"].quantile(0.75)

    iqr = q3 - q1

    batas_bawah = q1 - 1.5 * iqr

    batas_atas = q3 + 1.5 * iqr

    outlier = df.loc[
        (df["Y"] < batas_bawah)
        | (df["Y"] > batas_atas)
    ]

    a, b = st.columns(2)

    with a:

        st.metric(
            "Jumlah outlier",
            len(outlier)
        )

        st.write(
            f"Batas bawah: {batas_bawah:,.2f}"
        )

        st.write(
            f"Batas atas: {batas_atas:,.2f}"
        )

        st.dataframe(
            outlier,
            use_container_width=True
        )

    with b:

        st.plotly_chart(

            grafik_boxplot(
                df["Y"],
                "Jumlah Wisatawan"
            ),

            use_container_width=True

        )

    st.subheader(
        "Tabel Data Historis"
    )

    st.dataframe(
        df,
        use_container_width=True
    )

    with st.expander(
        "Statistik deskriptif"
    ):

        st.dataframe(
            df.describe().T,
            use_container_width=True
        )


# ============================================================
# TAB 2: STASIONERITAS DAN ACF PACF
# ============================================================

with tab2:

    st.subheader(
        "Uji Augmented Dickey-Fuller (ADF)"
    )

    def adf_hasil(seri, nama):

        try:

            hasil = adfuller(
                seri.dropna(),
                autolag="AIC"
            )

            return {

                "Seri": nama,

                "Statistik ADF": round(
                    hasil[0],
                    4
                ),

                "p-value": round(
                    hasil[1],
                    4
                ),

                "Keputusan": (
                    "Stasioner"
                    if hasil[1] < 0.05
                    else "Tidak stasioner"
                )

            }

        except Exception:

            return {

                "Seri": nama,

                "Statistik ADF": np.nan,

                "p-value": np.nan,

                "Keputusan": "Data tidak cukup"

            }

    seri_analisis = [

        ("Level", y),

        ("Differencing 1", y.diff()),

        (
            "Differencing musiman",
            y.diff(seasonal_period)
        ),

        (
            "Differencing 1 + musiman",
            y.diff().diff(seasonal_period)
        )

    ]

    hasil_adf = pd.DataFrame([

        adf_hasil(seri, nama)

        for nama, seri in seri_analisis

    ])

    st.dataframe(
        hasil_adf,
        use_container_width=True
    )

    st.caption(
        "Kriteria umum: p-value < 0,05 menunjukkan penolakan "
        "hipotesis nol adanya unit root."
    )

    st.divider()

    st.subheader(
        "Analisis ACF dan PACF"
    )

    pilihan = st.selectbox(

        "Pilih seri",

        [
            "Level",
            "Differencing 1",
            "Differencing musiman",
            "Differencing 1 + musiman"
        ]

    )

    peta = dict(seri_analisis)

    z = peta[pilihan].dropna()

    if len(z) < 15:

        st.warning(
            "Data tidak cukup untuk menghitung ACF/PACF."
        )

    else:

        maks_lag = min(
            30,
            len(z) // 2 - 1
        )

        nlag = st.slider(

            "Jumlah lag",

            min_value=6,

            max_value=max(6, maks_lag),

            value=min(24, max(6, maks_lag))

        )

        st.plotly_chart(

            grafik_acf_pacf(
                z,
                nlag
            ),

            use_container_width=True

        )


# ============================================================
# TAB 3: PEMILIHAN MODEL SARIMAX
# ============================================================

with tab3:

    st.subheader(
        "Grid Search Model SARIMAX"
    )

    st.markdown("""
    Model menggunakan satu variabel eksogen:

    \[
    Y_t = \\text{Jumlah Wisatawan}
    \]

    \[
    X_t = \\text{Jumlah Hari Libur}
    \]

    Bentuk umum model:

    \[
    SARIMAX(p,d,q)(P,D,Q)_{12}
    \]

    Pemilihan model dilakukan menggunakan data latih dan validasi.
    Data uji tidak digunakan untuk menentukan model terbaik.
    """)

    if auto_dD:

        daftar_d = [0, 1]

        daftar_D = [0, 1]

    else:

        daftar_d = [int(d_nonseas)]

        daftar_D = [int(d_seas)]

    jumlah_kandidat = (

        len(daftar_d)

        * len(daftar_D)

        * (maks_pq + 1) ** 2

        * (maks_PQ + 1) ** 2

    )

    st.info(
        f"Jumlah kandidat model: {jumlah_kandidat}"
    )

    if st.button(
        "🚀 Jalankan Grid Search SARIMAX",
        type="primary"
    ):

        with st.spinner(
            "Sedang mengestimasi seluruh kandidat model..."
        ):

            tabel = grid_search(

                y_fit,

                X_fit,

                y_val,

                X_val,

                daftar_d,

                daftar_D,

                int(seasonal_period),

                int(maks_pq),

                int(maks_PQ),

                int(lag_lb),

                bool(use_log)

            )

        if tabel.empty:

            st.error(
                "Tidak ditemukan model yang berhasil diestimasi. "
                "Periksa data dan pengaturan parameter."
            )

        else:

            kolom_urut = (

                "MAPE_validasi"

                if kriteria == "MAPE validasi"

                else "AIC"

            )

            tabel = tabel.sort_values(
                kolom_urut
            ).reset_index(drop=True)

            layak = tabel.loc[
                tabel["Ljung_Box_p"] > alpha_lb
            ]

            if len(layak):

                terbaik = layak.iloc[0]

                lolos = True

            else:

                terbaik = tabel.iloc[0]

                lolos = False

            # Estimasi ulang pada seluruh data latih
            res = fit_model(

                y_train,

                X_train,

                terbaik["order"],

                terbaik["seasonal_order"]

            )

            st.session_state["tabel"] = tabel

            st.session_state["terbaik"] = terbaik.to_dict()

            st.session_state["order_b"] = terbaik["order"]

            st.session_state["seasonal_b"] = (
                terbaik["seasonal_order"]
            )

            st.session_state["lolos"] = lolos

            st.session_state["res"] = res

    if "tabel" in st.session_state:

        tabel = st.session_state["tabel"]

        terbaik = st.session_state["terbaik"]

        res = st.session_state["res"]

        st.divider()

        st.subheader(
            "Hasil Perbandingan Kandidat Model"
        )

        st.dataframe(

            tabel.head(20).style.format({

                "AIC": "{:.4f}",

                "MAPE_validasi": "{:.2f}%",

                "Ljung_Box_p": "{:.4f}"

            }),

            use_container_width=True

        )

        if st.session_state["lolos"]:

            st.success(
                "Model terbaik memenuhi kriteria Ljung-Box."
            )

        else:

            st.warning(
                "Tidak ada kandidat yang memenuhi batas Ljung-Box. "
                "Model dengan kriteria pemilihan terbaik tetap ditampilkan, "
                "tetapi diagnostik residual perlu diperbaiki."
            )

        st.subheader(
            "Model Terpilih"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "MAPE Validasi",
            f"{terbaik['MAPE_validasi']:.2f}%"
        )

        c2.metric(
            "AIC",
            f"{terbaik['AIC']:.4f}"
        )

        c3.metric(
            "Ljung-Box p-value",
            f"{terbaik['Ljung_Box_p']:.4f}"
        )

        st.write(
            f"**Order nonmusiman:** {terbaik['order']}"
        )

        st.write(
            f"**Seasonal order:** {terbaik['seasonal_order']}"
        )

        st.divider()

        st.subheader(
            "Estimasi Parameter Model"
        )

        parameter = pd.DataFrame({

            "Estimasi": res.params,

            "P-value": res.pvalues

        })

        parameter["Keputusan"] = np.where(

            parameter["P-value"] < 0.05,

            "Signifikan",

            "Tidak signifikan"

        )

        st.dataframe(
            parameter.round(4),
            use_container_width=True
        )

        st.divider()

        st.subheader(
            "Diagnostik Residual"
        )

        st.plotly_chart(

            grafik_residual(res),

            use_container_width=True

        )

        with st.expander(
            "Ringkasan lengkap model SARIMAX"
        ):

            st.text(
                res.summary().as_text()
            )

    else:

        st.info(
            "Klik tombol Jalankan Grid Search SARIMAX untuk "
            "memulai pemilihan model."
        )


# ============================================================
# TAB 4: EVALUASI DATA UJI
# ============================================================

with tab4:

    st.subheader(
        "Evaluasi Model pada Data Uji"
    )

    if "res" not in st.session_state:

        st.info(
            "Jalankan Grid Search terlebih dahulu."
        )

    elif len(test) == 0:

        st.warning(
            "Data uji kosong. Periksa tanggal awal data uji."
        )

    else:

        res = st.session_state["res"]

        forecast = res.get_forecast(

            steps=len(test),

            exog=X_test

        )

        pred = inverse_transformasi(

            forecast.predicted_mean,

            use_log

        )

        ci = inverse_transformasi(

            forecast.conf_int(),

            use_log

        )

        nilai_mape = hitung_mape(
            test["Y"],
            pred
        )

        nilai_rmse = hitung_rmse(
            test["Y"],
            pred
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "MAPE Data Uji",
            f"{nilai_mape:.2f}%"
        )

        c2.metric(
            "RMSE",
            f"{nilai_rmse:,.0f}"
        )

        c3.metric(
            "Jumlah Data Uji",
            f"{len(test)} bulan"
        )

        st.plotly_chart(

            grafik_prediksi(

                df["Y"],

                pred,

                ci,

                "Aktual vs Prediksi pada Data Uji"

            ),

            use_container_width=True

        )

        tabel_uji = pd.DataFrame({

            "Aktual": test["Y"],

            "Prediksi": pred,

            "Galat": test["Y"] - pred,

            "APE (%)": (

                np.abs(
                    (test["Y"] - pred) / test["Y"]
                ) * 100

            )

        })

        st.subheader(
            "Tabel Evaluasi Data Uji"
        )

        st.dataframe(

            tabel_uji.round(2),

            use_container_width=True

        )

        st.download_button(

            "⬇️ Unduh Hasil Evaluasi CSV",

            tabel_uji.to_csv().encode("utf-8"),

            "evaluasi_sarimax.csv",

            "text/csv"

        )


# ============================================================
# TAB 5: PREDIKSI JANUARI-DESEMBER 2026
# ============================================================

with tab5:

    st.subheader(
        "🔮 Peramalan Jumlah Wisatawan Tahun 2026"
    )

    st.markdown("""
    Model SARIMAX yang terpilih akan diestimasi ulang menggunakan
    seluruh data historis sampai Desember 2025.

    Selanjutnya, model meramalkan jumlah wisatawan untuk
    Januari sampai Desember 2026 menggunakan jumlah hari libur
    sebagai variabel eksogen.
    """)

    if "order_b" not in st.session_state:

        st.warning(
            "Jalankan Grid Search SARIMAX pada tab Pemilihan Model terlebih dahulu."
        )

    elif df.index.max() < pd.Timestamp("2025-12-01"):

        st.error(
            "Data historis belum sampai Desember 2025. "
            "Tambahkan data wisatawan sampai Desember 2025 "
            "untuk menghasilkan prediksi tahun 2026."
        )

    elif df.loc["2025-12-01", "Y"] is np.nan:

        st.error(
            "Data wisatawan Desember 2025 tidak tersedia."
        )

    else:

        # Periode prediksi tetap 12 bulan
        idx_f = pd.date_range(

            start="2026-01-01",

            periods=12,

            freq="MS"

        )

        st.info(
            "Periode prediksi: Januari 2026 – Desember 2026."
        )

        # Ambil nilai libur dari file jika tersedia
        nilai_awal = (
            libur_depan.reindex(idx_f)
            .fillna(0)
            .values
        )

        st.subheader(
            "Input Variabel X: Jumlah Hari Libur Tahun 2026"
        )

        st.caption(
            "Masukkan jumlah hari libur pada masing-masing bulan "
            "Januari sampai Desember 2026. Nilai ini menjadi variabel "
            "eksogen dalam model SARIMAX."
        )

        data_input = pd.DataFrame({

            "Bulan": [

                t.strftime("%B %Y")

                for t in idx_f

            ],

            "Jumlah Hari Libur (X)": nilai_awal.astype(float)

        })

        edit = st.data_editor(

            data_input,

            hide_index=True,

            disabled=["Bulan"],

            use_container_width=True,

            key="input_libur_2026"

        )

        nilai_libur = pd.to_numeric(

            edit["Jumlah Hari Libur (X)"],

            errors="coerce"

        )

        if (

            nilai_libur.isna().any()

            or (nilai_libur < 0).any()

        ):

            st.error(
                "Jumlah hari libur harus berupa angka nonnegatif."
            )

            st.stop()

        if not np.all(
            np.isclose(
                nilai_libur,
                np.round(nilai_libur)
            )
        ):

            st.error(
                "Jumlah hari libur harus berupa bilangan bulat."
            )

            st.stop()

        if (nilai_libur > 31).any():

            st.error(
                "Jumlah hari libur tidak boleh lebih dari 31 hari per bulan."
            )

            st.stop()

        # Pastikan data historis tepat sampai Desember 2025
        data_model = df.loc[
            :"2025-12-01"
        ].copy()

        if (
            len(data_model) == 0

            or data_model.index.max()
            != pd.Timestamp("2025-12-01")
        ):

            st.error(
                "Data historis harus tersedia secara lengkap "
                "sampai Desember 2025."
            )

            st.stop()

        # Siapkan X historis
        X_hist = data_model[["X"]]

        # Siapkan X masa depan
        X_future = pd.DataFrame({

            "X": nilai_libur.values.astype(float)

        }, index=idx_f)

        # Estimasi ulang dengan seluruh data sampai Desember 2025
        with st.spinner(
            "Mengestimasi ulang model SARIMAX dan membuat prediksi 2026..."
        ):

            res_full = fit_model(

                transformasi(
                    data_model["Y"],
                    use_log
                ),

                X_hist,

                st.session_state["order_b"],

                st.session_state["seasonal_b"]

            )

            fc_2026 = res_full.get_forecast(

                steps=12,

                exog=X_future

            )

            pred_2026 = inverse_transformasi(

                fc_2026.predicted_mean,

                use_log

            )

            ci_2026 = inverse_transformasi(

                fc_2026.conf_int(),

                use_log

            )

        # Hasil akhir
        hasil_2026 = pd.DataFrame({

            "Jumlah Hari Libur (X)": X_future["X"],

            "Prediksi Wisatawan (Y)": pred_2026.round(0),

            "Batas Bawah 95%": ci_2026.iloc[:, 0].round(0),

            "Batas Atas 95%": ci_2026.iloc[:, 1].round(0)

        }, index=idx_f)

        hasil_2026.index.name = "Bulan"

        # Ringkasan prediksi
        st.divider()

        st.subheader(
            "Ringkasan Prediksi Tahun 2026"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(

            "Total Prediksi Wisatawan",

            f"{hasil_2026['Prediksi Wisatawan (Y)'].sum():,.0f}"

        )

        bulan_tertinggi = hasil_2026[
            "Prediksi Wisatawan (Y)"
        ].idxmax()

        c2.metric(

            "Prediksi Tertinggi",

            f"{hasil_2026.loc[bulan_tertinggi, 'Prediksi Wisatawan (Y)']:,.0f}",

            bulan_tertinggi.strftime("%B %Y")

        )

        bulan_terendah = hasil_2026[
            "Prediksi Wisatawan (Y)"
        ].idxmin()

        c3.metric(

            "Prediksi Terendah",

            f"{hasil_2026.loc[bulan_terendah, 'Prediksi Wisatawan (Y)']:,.0f}",

            bulan_terendah.strftime("%B %Y")

        )

        st.divider()

        # Grafik prediksi interaktif
        st.subheader(
            "Grafik Peramalan SARIMAX Tahun 2026"
        )

        fig_2026 = grafik_prediksi(

            data_model["Y"],

            hasil_2026["Prediksi Wisatawan (Y)"],

            hasil_2026[
                ["Batas Bawah 95%", "Batas Atas 95%"]
            ],

            "Peramalan Wisatawan Domestik Bali Tahun 2026"

        )

        st.plotly_chart(

            fig_2026,

            use_container_width=True

        )

        st.caption(
            "Area berarsir menunjukkan interval prediksi 95%. "
            "Nilai prediksi ditampilkan pada skala jumlah wisatawan."
        )

        # Grafik X dan prediksi Y
        st.subheader(
            "Hubungan Hari Libur dan Hasil Prediksi"
        )

        fig_xy = make_subplots(

            rows=2,

            cols=1,

            shared_xaxes=True,

            subplot_titles=(

                "Prediksi Jumlah Wisatawan (Y)",

                "Jumlah Hari Libur (X)"

            )

        )

        fig_xy.add_trace(

            go.Scatter(

                x=idx_f,

                y=hasil_2026["Prediksi Wisatawan (Y)"],

                mode="lines+markers",

                name="Prediksi wisatawan"

            ),

            row=1,

            col=1

        )

        fig_xy.add_trace(

            go.Bar(

                x=idx_f,

                y=hasil_2026["Jumlah Hari Libur (X)"],

                name="Hari libur"

            ),

            row=2,

            col=1

        )

        fig_xy.update_layout(

            height=650,

            template="plotly_white",

            hovermode="x unified"

        )

        st.plotly_chart(

            fig_xy,

            use_container_width=True

        )

        # Tabel hasil
        st.subheader(
            "Tabel Hasil Peramalan Tahun 2026"
        )

        st.dataframe(

            hasil_2026.style.format({

                "Jumlah Hari Libur (X)": "{:.0f}",

                "Prediksi Wisatawan (Y)": "{:,.0f}",

                "Batas Bawah 95%": "{:,.0f}",

                "Batas Atas 95%": "{:,.0f}"

            }),

            use_container_width=True

        )

        # Download hasil
        st.download_button(

            label="⬇️ Unduh Hasil Prediksi 2026 (CSV)",

            data=hasil_2026.to_csv().encode("utf-8"),

            file_name="prediksi_wisatawan_bali_2026.csv",

            mime="text/csv"

        )

        # Parameter akhir
        with st.expander(
            "Parameter Model SARIMAX Akhir"
        ):

            st.write(
                f"Order: {st.session_state['order_b']}"
            )

            st.write(
                f"Seasonal order: {st.session_state['seasonal_b']}"
            )

            st.dataframe(
                pd.DataFrame({

                    "Estimasi": res_full.params,

                    "P-value": res_full.pvalues

                }).round(4),

                use_container_width=True

            )

            st.text(
                res_full.summary().as_text()
            )

        st.success(
            "Prediksi SARIMAX Januari–Desember 2026 berhasil dihitung."
        )


# ============================================================
# SELESAI
# ============================================================

st.divider()

st.caption(
    "Dashboard Peramalan Wisatawan Domestik Bali | "
    "Metode SARIMAX | Y = Jumlah Wisatawan | X = Jumlah Hari Libur"
)
