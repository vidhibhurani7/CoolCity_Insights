"""CoolCity Insights — Urban Heat & Green Cover Analytics

Run with: streamlit run app.py

The built-in dataset is explicitly illustrative. Upload a validated satellite
CSV to replace it with observed data. Expected columns:
 date, area, lst_c, ndvi
Optional columns: latitude, longitude, green_cover_pct
"""
from __future__ import annotations

from io import StringIO
from datetime import date
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="CoolCity Insights | Ahmedabad", page_icon="🌿", layout="wide")

AREAS = ["Central Ahmedabad", "West Ahmedabad", "East Ahmedabad", "North Ahmedabad", "South Ahmedabad", "Sabarmati Riverfront", "Bopal", "Gota"]


def demo_data() -> pd.DataFrame:
    """Create clearly labelled demonstration data; never presented as observations."""
    rng = np.random.default_rng(17)
    months = pd.date_range("2021-01-01", "2025-12-01", freq="MS")
    base = {
        "Central Ahmedabad": (37.0, 0.18), "West Ahmedabad": (35.8, 0.27),
        "East Ahmedabad": (37.6, 0.16), "North Ahmedabad": (36.5, 0.22),
        "South Ahmedabad": (36.2, 0.25), "Sabarmati Riverfront": (34.9, 0.34),
        "Bopal": (35.1, 0.31), "Gota": (35.4, 0.29),
    }
    rows = []
    for d in months:
        seasonal = 5.0 * np.cos(2 * np.pi * (d.month - 5) / 12)
        for area, (temp, ndvi) in base.items():
            year_effect = (d.year - 2021) * 0.12
            rows.append({"date": d, "area": area,
                         "lst_c": round(temp + seasonal + year_effect + rng.normal(0, 1.1), 2),
                         "ndvi": round(float(np.clip(ndvi + rng.normal(0, 0.035) + 0.025 * np.sin(2*np.pi*(d.month-1)/12), 0.03, 0.85)), 3)})
    return pd.DataFrame(rows)


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    required = {"date", "area", "lst_c", "ndvi"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(sorted(missing)))
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["area"] = df["area"].astype(str).str.strip()
    df["lst_c"] = pd.to_numeric(df["lst_c"], errors="coerce")
    df["ndvi"] = pd.to_numeric(df["ndvi"], errors="coerce")
    df = df.dropna(subset=["date", "area", "lst_c", "ndvi"])
    df = df[(df["ndvi"] >= -1) & (df["ndvi"] <= 1)]
    if "green_cover_pct" in df.columns:
        df["green_cover_pct"] = pd.to_numeric(df["green_cover_pct"], errors="coerce")
    else:
        # NDVI is a vegetation index, not a direct percentage of green cover.
        # Do not convert it into a fabricated percentage.
        df["green_cover_pct"] = np.nan
    return df.sort_values("date")


def metric_card(col, label, value, help_text=None):
    col.metric(label, value, help=help_text)

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
.hero {padding: 1.4rem 1.6rem; border-radius: 18px; background: linear-gradient(115deg,#103b35,#1c6b56); color: white; margin-bottom: 1rem;}
.hero h1 {color:white; margin:0; font-size:2.2rem;}
.hero p {color:#d9eee6; margin:.35rem 0 0 0;}
.note {padding:.8rem 1rem; border-radius:10px; background:rgba(230,170,40,.12); border-left:4px solid #d99b22;}
</style>
<div class="hero"><h1>🌿 CoolCity Insights</h1><p>Urban heat and vegetation analytics · Ahmedabad, Gujarat</p></div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("Data & filters")
    uploaded = st.file_uploader("Upload satellite CSV", type=["csv"], help="Required: date, area, lst_c, ndvi. Optional: latitude, longitude, green_cover_pct.")
    st.caption("Use observed satellite data for final reporting. The built-in data is demonstration-only.")

if uploaded is not None:
    try:
        raw = pd.read_csv(uploaded)
        df = prepare_data(raw)
        data_label = "Uploaded dataset"
        if df.empty:
            st.error("No valid rows found. Check your CSV values and column names.")
            st.stop()
    except Exception as exc:
        st.error(f"Could not read this dataset: {exc}")
        st.stop()
else:
    df = prepare_data(demo_data())
    data_label = "Illustrative demo data — not real Ahmedabad measurements"

st.markdown(f'<div class="note"><b>Data status:</b> {data_label}. ' 
            'Land Surface Temperature (LST) is the temperature of the land surface, not the air temperature. NDVI is a vegetation index, not a direct tree-cover percentage.</div>', unsafe_allow_html=True)

with st.sidebar:
    min_date, max_date = df["date"].min().date(), df["date"].max().date()
    date_range = st.date_input("Date range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
    area_options = sorted(df["area"].dropna().unique().tolist())
    selected_areas = st.multiselect("Areas", area_options, default=area_options)

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date, end_date = min_date, max_date
filtered = df[(df.date.dt.date >= start_date) & (df.date.dt.date <= end_date) & (df.area.isin(selected_areas))]
if filtered.empty:
    st.warning("No records match these filters. Please change the date range or areas.")
    st.stop()

avg_lst = filtered["lst_c"].mean()
avg_ndvi = filtered["ndvi"].mean()
area_means = filtered.groupby("area", as_index=False).agg(mean_lst_c=("lst_c", "mean"), mean_ndvi=("ndvi", "mean"), observations=("date", "count"))
hottest = area_means.loc[area_means.mean_lst_c.idxmax()]
coolest = area_means.loc[area_means.mean_lst_c.idxmin()]

st.subheader("City snapshot")
k1, k2, k3, k4 = st.columns(4)
metric_card(k1, "Average surface temperature", f"{avg_lst:.1f} °C", "Average of the selected LST observations")
metric_card(k2, "Average NDVI", f"{avg_ndvi:.3f}", "Higher NDVI generally indicates more green vegetation")
metric_card(k3, "Areas selected", f"{filtered.area.nunique():,}")
metric_card(k4, "Records analysed", f"{len(filtered):,}")

st.divider()
tab1, tab2, tab3, tab4 = st.tabs(["🌡️ Heat analysis", "🌱 Vegetation", "🔎 Heat vs greenery", "💡 Insights & data"])

with tab1:
    st.subheader("Surface temperature by area")
    fig = px.bar(area_means.sort_values("mean_lst_c", ascending=False), x="area", y="mean_lst_c", color="mean_lst_c", color_continuous_scale="OrRd", labels={"area":"Area", "mean_lst_c":"Mean land surface temperature (°C)"}, title="Average land surface temperature")
    fig.update_layout(xaxis_tickangle=-25, coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)
    monthly = filtered.assign(month=filtered.date.dt.to_period("M").dt.to_timestamp()).groupby("month", as_index=False)["lst_c"].mean()
    fig2 = px.line(monthly, x="month", y="lst_c", markers=True, labels={"month":"Month", "lst_c":"Surface temperature (°C)"}, title="Surface temperature trend over time")
    st.plotly_chart(fig2, use_container_width=True)
    c1, c2 = st.columns(2)
    c1.info(f"Highest average in the selected data: **{hottest.area}** ({hottest.mean_lst_c:.1f} °C).")
    c2.info(f"Lowest average in the selected data: **{coolest.area}** ({coolest.mean_lst_c:.1f} °C).")

with tab2:
    st.subheader("Vegetation index by area")
    veg = px.bar(area_means.sort_values("mean_ndvi", ascending=False), x="area", y="mean_ndvi", color="mean_ndvi", color_continuous_scale="YlGn", labels={"area":"Area", "mean_ndvi":"Mean NDVI"}, title="Average NDVI by area")
    veg.update_layout(xaxis_tickangle=-25, coloraxis_showscale=False)
    st.plotly_chart(veg, use_container_width=True)
    ndvi_trend = filtered.assign(month=filtered.date.dt.to_period("M").dt.to_timestamp()).groupby("month", as_index=False)["ndvi"].mean()
    st.plotly_chart(px.line(ndvi_trend, x="month", y="ndvi", markers=True, labels={"month":"Month", "ndvi":"NDVI"}, title="Vegetation index trend over time"), use_container_width=True)
    st.caption("NDVI ranges from -1 to +1. Positive values commonly indicate vegetation; interpretation depends on land cover and season. It is not a direct percentage of tree canopy.")
    if filtered["green_cover_pct"].notna().any():
        st.subheader("Reported green-cover percentage")
        st.metric("Mean reported green cover", f"{filtered.green_cover_pct.mean():.1f}%")
    else:
        st.info("No green_cover_pct column was supplied. We show NDVI instead of inventing a green-cover percentage.")

with tab3:
    st.subheader("Do greener observations tend to be cooler?")
    scatter = px.scatter(filtered, x="ndvi", y="lst_c", color="area", hover_data=["date"], labels={"ndvi":"NDVI", "lst_c":"Land surface temperature (°C)"}, title="NDVI compared with land surface temperature")
    st.plotly_chart(scatter, use_container_width=True)
    if len(filtered) >= 3 and filtered["ndvi"].nunique() > 1:
        corr = filtered["ndvi"].corr(filtered["lst_c"])
        st.metric("Correlation between NDVI and surface temperature", f"{corr:.2f}", help="Correlation describes association, not proof that vegetation causes temperature changes.")
        if corr < -0.3:
            st.write("In this filtered dataset, higher NDVI is associated with lower surface temperature.")
        elif corr > 0.3:
            st.write("In this filtered dataset, higher NDVI is associated with higher surface temperature. Check season, location and land-cover differences before interpreting.")
        else:
            st.write("The filtered dataset shows a weak or limited linear relationship between NDVI and surface temperature.")
    else:
        st.info("At least three records and variation in NDVI are needed to calculate a meaningful correlation.")
    st.caption("Correlation is not causation. Weather, season, building materials, time of satellite pass and other factors also affect surface temperature.")

with tab4:
    st.subheader("Automatically generated observations")
    st.write(f"- **Warmest area in the selected records:** {hottest.area}, with an average surface temperature of {hottest.mean_lst_c:.1f} °C.")
    st.write(f"- **Coolest area in the selected records:** {coolest.area}, with an average surface temperature of {coolest.mean_lst_c:.1f} °C.")
    greenest = area_means.loc[area_means.mean_ndvi.idxmax()]
    least_green = area_means.loc[area_means.mean_ndvi.idxmin()]
    st.write(f"- **Highest mean NDVI:** {greenest.area} ({greenest.mean_ndvi:.3f}).")
    st.write(f"- **Lowest mean NDVI:** {least_green.area} ({least_green.mean_ndvi:.3f}).")
    st.warning("These are descriptive findings from the selected data only. Do not treat them as proof of causes or as a planning recommendation without checking data quality and local context.")
    st.subheader("Filtered data preview")
    st.dataframe(filtered, use_container_width=True, hide_index=True)
    st.download_button("Download filtered data as CSV", filtered.to_csv(index=False).encode("utf-8"), file_name="coolcity_filtered_data.csv", mime="text/csv")
    st.subheader("CSV format guide")
    st.code("date,area,lst_c,ndvi\n2024-01-01,Central Ahmedabad,32.4,0.31\n2024-01-01,West Ahmedabad,31.8,0.42", language="csv")
    st.caption("The example rows above only demonstrate the file format; they are not verified measurements.")

with st.expander("About this project and its measures"):
    st.markdown("""
    - **Land Surface Temperature (LST):** temperature of the surface detected by a satellite, not air temperature.
    - **NDVI:** Normalized Difference Vegetation Index, a satellite-derived indicator of vegetation greenness.
    - **Green cover percentage:** only displayed if a source dataset provides this field; it is not estimated from NDVI here.
    - **Spatial limitation:** results are only as geographically detailed as the source data and area definitions allow.
    - **Data quality:** cloud contamination, observation dates, sensor resolution and seasonal effects should be considered before drawing conclusions.
    """)

st.caption("CoolCity Insights · Educational data analytics project · Built with Python, Streamlit, Pandas and Plotly")
