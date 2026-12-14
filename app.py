import numpy as np, pandas as pd, streamlit as st
import plotly.graph_objects as go
from scipy.optimize import minimize

st.set_page_config(page_title="Holt-Winters Forecast Studio", page_icon="🚆", layout="wide")
st.markdown("""<style>
.stApp{background:#f5f7fb;color:#10284f}
.stApp h3{color:#10284f}
[data-testid="stSidebar"]{background:#0f172a}
[data-testid="stSidebar"] h3,[data-testid="stSidebar"] label p{color:#fff}
.hero{background:linear-gradient(120deg,#0b1f4d,#0754c9);padding:32px;border-radius:20px;color:#fff;margin-bottom:20px}
.hero h1{color:#fff;margin:4px 0;padding:0}
.card{background:#fff;border:1px solid #e3e8f2;border-radius:14px;padding:16px;margin-bottom:12px;box-shadow:0 4px 12px #0001}
.card small{color:#64748b}
.card div{font-size:1.5rem;font-weight:700;color:#10284f}
</style>""", unsafe_allow_html=True)

M = 12
BULAN = ["januari","februari","maret","april","mei","juni","juli","agustus","september","oktober","november","desember"]

def holt_winters(y, n, a, b, g):
    N = len(y)
    L, T, S, F = (np.full(N, np.nan) for _ in range(4))
    L0 = y[:M].mean()
    S[:M] = y[:M] - L0
    L[M-1], T[M-1] = L0, (y[M:2*M].mean() - L0) / M
    for t in range(M, N):
        F[t] = L[t-1] + T[t-1] + S[t-M]
        if t < n:
            L[t] = a*(y[t]-S[t-M]) + (1-a)*(L[t-1]+T[t-1])
            T[t] = b*(L[t]-L[t-1]) + (1-b)*T[t-1]
            S[t] = g*(y[t]-L[t]) + (1-g)*S[t-M]
        else:
            L[t], T[t], S[t] = L[t-1]+T[t-1], T[t-1], S[t-M]
    return L, T, S, F

@st.cache_data
def optimasi(y, n):
    sse = lambda p: np.sum((y[M:n] - holt_winters(y[:n], n, *p)[3][M:])**2)
    hasil = [minimize(sse, x0, bounds=[(0,1)]*3, method="L-BFGS-B")
             for x0 in ([.2,.1,.1], [.5,.1,.5], [.7,0,.9], [.9,.2,.2])]
    return tuple(float(v) for v in min(hasil, key=lambda r: r.fun).x)

def evaluasi(a, f):
    e = a - f
    sst = np.sum((a-a.mean())**2)
    return {"MAE": np.abs(e).mean(), "RMSE": np.sqrt((e**2).mean()),
            "MAPE (%)": np.mean(np.abs(e[a != 0]/a[a != 0]))*100,
            "R2": 1-np.sum(e**2)/sst if sst > 0 else np.nan}

def kartu(isi):
    for kol, (judul, nilai) in zip(st.columns(len(isi)), isi):
        kol.markdown(f'<div class="card"><small>{judul}</small><div>{nilai}</div></div>', unsafe_allow_html=True)

def baca_file(file):
    if file.name.lower().endswith(".csv"):
        raw = pd.read_csv(file, sep=None, engine="python")
    else:
        xl = pd.ExcelFile(file)
        raw = xl.parse("Data" if "Data" in xl.sheet_names else 0)
    kol = {str(k).strip().lower(): k for k in raw.columns}
    if "periode" in kol:
        tgl = pd.to_datetime(raw[kol["periode"]], errors="coerce")
    else:
        th = pd.to_numeric(raw[kol["tahun"]], errors="coerce").ffill()
        bl = raw[kol["bulan"]].astype(str).str.strip().str.lower().map({b:i+1 for i,b in enumerate(BULAN)})
        tgl = pd.to_datetime(pd.DataFrame({"year": th, "month": bl, "day": 1}), errors="coerce")
    nilai = next((v for k,v in kol.items() if "jumlah" in k), raw.columns[-1])
    return pd.DataFrame({"Periode": tgl, "Aktual": pd.to_numeric(raw[nilai], errors="coerce")}).dropna()

st.markdown('<div class="hero"><small>TIME SERIES ANALYTICS · PENUMPANG KERETA API</small>'
            '<h1>Holt-Winters Forecast Studio</h1>Eksplorasi parameter model, evaluasi prediksi, '
            'dan proyeksi jumlah penumpang dalam satu dashboard.</div>', unsafe_allow_html=True)

with st.sidebar:
    st.subheader("📁 Data Penumpang")
    sumber = st.radio("Pilih sumber data", ["Unggah CSV/Excel", "Input manual"])
    df, kunci = None, sumber
    try:
        if sumber == "Unggah CSV/Excel":
            file = st.file_uploader("File data", type=["csv","xlsx"])
            if file:
                df, kunci = baca_file(file), file.name
        else:
            awal = st.date_input("Bulan pertama", pd.Timestamp("2021-01-01"))
            teks = st.text_area("Angka per bulan (pisahkan spasi atau baris baru)")
            if teks.strip():
                angka = [float(x) for x in teks.split()]
                df = pd.DataFrame({"Periode": pd.date_range(awal.replace(day=1), periods=len(angka), freq="MS"),
                                   "Aktual": angka})
                kunci = teks
    except Exception as err:
        st.error(f"Data tidak bisa dibaca: {err}")

if df is None:
    st.info("Masukkan data lewat menu di sebelah kiri.")
    st.stop()

with st.expander("Lihat / edit data"):
    df = st.data_editor(df.reset_index(drop=True), num_rows="dynamic", width="stretch", key=kunci)
df = df.dropna().sort_values("Periode").reset_index(drop=True)
urut = df.Periode.dt.year*12 + df.Periode.dt.month
if len(df) < 26 or not (urut.diff().dropna() == 1).all():
    st.error("Data minimal 26 bulan, berurutan, tanpa bulan kosong atau ganda.")
    st.stop()
y = df.Aktual.to_numpy(float)
N = len(y)

with st.sidebar:
    st.subheader("⚙️ Pengaturan Model")
    skenario = st.selectbox("Pembagian data latih : data uji", ["80:20","70:30","90:10","Atur sendiri"])
    if skenario == "Atur sendiri":
        n = st.slider("Jumlah data latih", 24, N-1, max(24, round(N*.8)))
    else:
        n = min(max(round(N*int(skenario[:2])/100), 24), N-1)
    if st.checkbox("Optimasi parameter otomatis"):
        a, b, g = optimasi(y, n)
        st.success(f"alpha={a:.3f}, beta={b:.3f}, gamma={g:.3f}")
    else:
        a = st.number_input("Parameter alpha (level)", 0.0, 1.0, 0.679, 0.001, format="%.3f")
        b = st.number_input("Parameter beta (trend)", 0.0, 1.0, 0.0, 0.001, format="%.3f")
        g = st.number_input("Parameter gamma (musiman)", 0.0, 1.0, 1.0, 0.001, format="%.3f")
    h = st.number_input("Jumlah bulan untuk diramalkan", 1, 24, 12)

L, T, S, F = holt_winters(y, n, a, b, g)
Ff = holt_winters(np.r_[y, np.zeros(h)], N, a, b, g)[3]
masa = pd.date_range(df.Periode.iloc[-1] + pd.offsets.MonthBegin(1), periods=h, freq="MS")
latih, uji = evaluasi(y[M:n], F[M:n]), evaluasi(y[n:], F[n:])

st.subheader("Ringkasan model")
kartu([("Model", "Holt-Winters"), ("Skenario", skenario), ("Data latih", f"{n} data"), ("Data uji", f"{N-n} data")])
st.subheader("Hasil evaluasi (data uji)")
kartu([(k, f"{v:.3f}") for k, v in uji.items()])

t1, t2, t3, t4 = st.tabs(["📈 Grafik", "🔍 Detail Pengujian", "🔮 Forecast", "🧩 Konfigurasi Model"])
with t1:
    fig = go.Figure()
    fig.add_scatter(x=df.Periode, y=y, name="Aktual")
    fig.add_scatter(x=df.Periode[:n], y=F[:n], name="Prediksi latih")
    fig.add_scatter(x=df.Periode[n:], y=F[n:], name="Prediksi uji")
    fig.add_scatter(x=masa, y=Ff[N:], name="Forecast", line=dict(dash="dash"))
    fig.update_layout(template="plotly_white", hovermode="x unified")
    st.plotly_chart(fig, width="stretch", theme=None)
with t2:
    detail = pd.DataFrame({"Periode": df.Periode.dt.strftime("%b %Y"), "Aktual": y, "Level": L,
        "Trend": T, "Seasonal": S, "Prediksi": F,
        "Jenis": ["Inisialisasi" if i < M else "Latih" if i < n else "Uji" for i in range(N)],
        "Error": y-F})
    st.dataframe(detail, width="stretch", hide_index=True)
    st.download_button("Unduh detail", detail.to_csv(index=False), "detail.csv")
with t3:
    fc = pd.DataFrame({"Periode": masa.strftime("%b %Y"), "Forecast": Ff[N:].round(2)})
    st.dataframe(fc, width="stretch", hide_index=True)
    st.download_button("Unduh forecast", fc.to_csv(index=False), "forecast.csv")
with t4:
    st.dataframe(pd.DataFrame({"Alpha":[a], "Beta":[b], "Gamma":[g], "Musiman":[M]}), hide_index=True)
    st.write("Evaluasi data latih:", pd.DataFrame([latih]))
