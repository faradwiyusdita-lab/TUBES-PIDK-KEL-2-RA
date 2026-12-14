"""Membuat web statis (docs/index.html): sebaran padi Lampung 2023-2025 + regresi linier berganda."""
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.api as sm

TAHUN = [2023, 2024, 2025]

# 1. Baca data (dua baris header: nama variabel, lalu tahun)
raw = pd.read_csv("data/padi_lampung.csv", skiprows=2, header=None)
data = []
for i, th in enumerate(TAHUN):
    data.append(pd.DataFrame({
        "wilayah": raw[0].str.strip(), "tahun": th,
        "luas": raw[1 + i], "produksi": raw[4 + i], "hujan": raw[7 + i]}))
df = pd.concat(data, ignore_index=True)

# 2. Samakan nama wilayah CSV dengan peta
geo = json.load(open("data/lampung.geojson"))
kunci = lambda s: s.upper().replace("KOTA ", "").replace(" ", "")
kode = {kunci(f["properties"]["nama"]): f["properties"]["kode"] for f in geo["features"]}
df["kode"] = df["wilayah"].map(lambda s: kode.get(kunci(s)))
assert df["kode"].notna().all(), "Ada wilayah yang tidak cocok dengan peta"

# 3. Regresi linier berganda: Y = b0 + b1*X1 + b2*X2
X = sm.add_constant(df[["luas", "hujan"]])
model = sm.OLS(df["produksi"], X).fit()
df["prediksi"] = model.predict(X).round(0)
df["residual"] = df["produksi"] - df["prediksi"]
b = model.params

# Titik label nama: pusat poligon terluas tiap wilayah
def pusat(geom):
    poligon = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
    terbaik = (0, 0, 0)
    for p in poligon:
        xy = p[0]
        a = cx = cy = 0
        for (x1, y1, *_), (x2, y2, *_) in zip(xy, xy[1:] + xy[:1]):
            k = x1 * y2 - x2 * y1
            a += k; cx += (x1 + x2) * k; cy += (y1 + y2) * k
        if abs(a) > terbaik[0]:
            terbaik = (abs(a), cx / (3 * a), cy / (3 * a))
    return terbaik[1], terbaik[2]

nama = dict(zip(df["kode"], df["wilayah"]))
titik = [(nama[f["properties"]["kode"]], *pusat(f["geometry"])) for f in geo["features"]]

# 4. Peta sebaran dengan penggeser tahun
def peta(kolom, judul, warna):
    fig = px.choropleth_map(
        df, geojson=geo, locations="kode", featureidkey="properties.kode",
        color=kolom, animation_frame="tahun", hover_name="wilayah",
        hover_data={"kode": False, "luas": ":,", "produksi": ":,", "hujan": True},
        range_color=(df[kolom].min(), df[kolom].max()), color_continuous_scale=warna,
        map_style="carto-positron", center={"lat": -4.9, "lon": 105.0}, zoom=7, title=judul)
    fig.add_trace(go.Scattermap(
        lon=[t[1] for t in titik], lat=[t[2] for t in titik], text=[t[0] for t in titik],
        mode="text", textfont=dict(size=11, color="black"), hoverinfo="skip", showlegend=False))
    fig.update_layout(height=600, margin=dict(l=0, r=0, t=50, b=0))
    return fig

sebar = px.scatter(df, x="produksi", y="prediksi", color=df["tahun"].astype(str),
                   hover_name="wilayah", title="Produksi aktual vs prediksi (ton)",
                   labels={"color": "Tahun"})
batas = [0, df["produksi"].max()]
sebar.add_shape(type="line", x0=batas[0], y0=batas[0], x1=batas[1], y1=batas[1], line_dash="dash")

figs = [peta("produksi", "Sebaran Produksi Padi (ton)", "YlGn"),
        peta("luas", "Sebaran Luas Panen (ha)", "YlOrBr"),
        peta("hujan", "Sebaran Curah Hujan (mm)", "Blues"),
        sebar]
grafik = "".join(
    f"<section>{f.to_html(full_html=False, include_plotlyjs='cdn' if i == 0 else False, auto_play=False)}</section>"
    for i, f in enumerate(figs))

koef = pd.DataFrame({"Koefisien": model.params, "t hitung": model.tvalues, "p-value": model.pvalues})
koef.index = ["Konstanta", "Luas panen (X1)", "Curah hujan (X2)"]
tabel = df.drop(columns="kode").to_html(index=False, border=0)

html = f"""<!doctype html><html lang="id"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Padi Lampung 2023-2025</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1000px;margin:auto;padding:16px;color:#1f2a1f}}
section{{margin:28px 0}} .gulir{{overflow-x:auto}} table{{border-collapse:collapse;width:100%}}
th,td{{border:1px solid #ccc;padding:6px 10px;text-align:right}}</style></head><body>
<h1>Sebaran Padi Provinsi Lampung 2023–2025</h1>
<p>Analisis regresi linier berganda pada 15 kabupaten/kota (n = {len(df)}).</p>
{grafik}
<h2>Model regresi</h2>
<p><b>Y = {b['const']:,.2f} + ({b['luas']:,.4f}) X1 + ({b['hujan']:,.4f}) X2</b><br>
Y = produksi (ton), X1 = luas panen (ha), X2 = curah hujan (mm)</p>
<p>R² = {model.rsquared:.4f} | Adjusted R² = {model.rsquared_adj:.4f} |
F = {model.fvalue:,.2f} (p = {model.f_pvalue:.3g})</p>
<div class="gulir">{koef.to_html(border=0, float_format=lambda v: f"{v:,.4g}")}</div>
<h2>Data dan hasil prediksi</h2><div class="gulir">{tabel}</div>
</body></html>"""
open("docs/index.html", "w", encoding="utf-8").write(html)
print(model.summary())
