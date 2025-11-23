from flask import Flask, render_template, request, redirect
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

app = Flask(__name__)

CSV_PATH = "satgas_covid_19-dp_cvd_agregat_kasus_terkonfirmasi_covid19_kabkota_jabar_data.csv"

sns.set(style="whitegrid")

# Load dataset
df = pd.read_csv(CSV_PATH)
df["tanggal"] = pd.to_datetime(df["tanggal"])

df_clean = df[df["kode_kab_kota"] != 32].copy()
df_clean = df_clean[df_clean["konfirmasi_total_daily_growth"].notna()]
df_clean["day_index"] = (df_clean["tanggal"] - df_clean["tanggal"].min()).dt.days

min_date = df_clean["tanggal"].min()

city_df = df_clean[["nama_kab_kota", "kode_kab_kota"]].drop_duplicates().sort_values("nama_kab_kota")
cities = city_df["nama_kab_kota"].tolist()
city_to_code = dict(zip(city_df["nama_kab_kota"], city_df["kode_kab_kota"]))

def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")

# Train model fresh
def train_model():
    X = df_clean[["day_index", "kode_kab_kota"]]
    y = df_clean["konfirmasi_total_daily_growth"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    reg = RandomForestRegressor(n_estimators=200, random_state=42)
    reg.fit(X_train, y_train)

    # simpan evaluasi global
    y_pred = reg.predict(X_test)

    return reg, y_test, y_pred

model_reg, y_test_global, y_pred_global = train_model()

# --------------------- Grafik 1: Tren Harian ---------------------
def plot_trend(city):
    data = df_clean[df_clean["nama_kab_kota"] == city].sort_values("tanggal")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(data["tanggal"], data["konfirmasi_total_daily_growth"],
            marker="o", color="#2563eb", linewidth=2)

    ax.set_title(f"Tren Kasus Positif Harian — {city}", fontsize=14, fontweight="bold")
    ax.grid(alpha=0.3)
    fig.autofmt_xdate(rotation=30)

    return fig_to_base64(fig)

# --------------------- Grafik 2: Aktual vs Prediksi ---------------------
def plot_actual_vs_predicted():
    fig, ax = plt.subplots(figsize=(6, 6))

    ax.scatter(y_test_global, y_pred_global, alpha=0.6, color="#2563eb")
    ax.plot([y_test_global.min(), y_test_global.max()],
            [y_test_global.min(), y_test_global.max()],
            color="red", linestyle="--")

    ax.set_title("Grafik Aktual vs Prediksi (Evaluasi Model)", fontsize=14)
    ax.set_xlabel("Aktual")
    ax.set_ylabel("Prediksi")
    ax.grid(alpha=0.3)

    return fig_to_base64(fig)

# ----------------------- Flask Route -----------------------
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_template("index.html", kota_options=cities, show_result=False)

    city = request.form.get("kota")
    t_str = request.form.get("tanggal")

    if not city or not t_str:
        return render_template("index.html", kota_options=cities,
                               error="Lengkapi semua bagian.", show_result=False)

    date = pd.to_datetime(t_str)
    day_idx = (date - min_date).days

    code = city_to_code[city]
    pred = int(model_reg.predict([[day_idx, code]])[0])
    if pred < 0:
        pred = 0

    graph1 = plot_trend(city)                     # grafik pertama
    graph2 = plot_actual_vs_predicted()           # grafik kedua

    return render_template("index.html",
                           kota_options=cities,
                           show_result=True,
                           selected_city=city,
                           selected_date=date.strftime("%d %B %Y"),
                           prediction=pred,
                           graph1=graph1,
                           graph2=graph2)

@app.route("/reset")
def reset():
    return redirect("/")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=True)
