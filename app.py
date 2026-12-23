import datetime as dt
import pandas as pd
import plotly.express as px
import streamlit as st
from features import TWD_TO_NGN, load_data, ngn_per_sqft
from predict import meta, predict

st.set_page_config(page_title="Property Valuation", layout="wide")
st.title("Property valuation estimator")
st.caption("Trained on 2012–2013 sales in New Taipei, Taiwan. A demonstration, not a Nigerian market valuation.")
R = meta["ranges"]

with st.sidebar:
    date = st.date_input("Valuation date", dt.date.today(), min_value=dt.date(2012, 1, 1))
    age = st.slider("House age (years)", 0.0, R["house_age"][1], R["house_age"][2])
    dist = st.slider("Distance to transit/market hub (m)", 20, int(R["market_distance_m"][1]), int(R["market_distance_m"][2]))
    stores = st.slider("Convenience stores nearby", 0, int(R["stores"][1]), int(R["stores"][2]))
    lat = st.slider("Latitude", *R["latitude"][:2], R["latitude"][2], format="%.4f")
    lon = st.slider("Longitude", *R["longitude"][:2], R["longitude"][2], format="%.4f")
    area = st.number_input("Floor area (sq ft)", 100, 20000, 1000)
    rate = st.number_input("Naira per Taiwan dollar", 1.0, 500.0, TWD_TO_NGN)

values = dict(transaction_date=date.year + (date.timetuple().tm_yday - 1) / 365, house_age=age,
              market_distance_m=dist, stores=stores, latitude=lat, longitude=lon)
out = predict(values, area, rate)
low, high = out["likely_range_million_ngn"]
a, b, c = st.columns(3)
a.metric("Estimated price", f"₦{out['price_million_ngn']:,.1f}m")
b.metric("Likely range (about 80%)", f"₦{low:,.0f}m – ₦{high:,.0f}m")
c.metric("Per sq ft", f"₦{out['price_ngn_per_sqft']:,.0f}")
for w in out["warnings"]:
    st.warning(w)

df = load_data()
df["ngn_m"] = ngn_per_sqft(df["price_unit"], rate) * area / 1e6
left, right = st.columns(2)
fig = px.scatter(df, x="market_distance_m", y="ngn_m", color="stores",
                 labels={"ngn_m": "Price (₦ million)", "market_distance_m": "Distance (m)"})
fig.add_scatter(x=[dist], y=[out["price_million_ngn"]], mode="markers", name="Your property",
                marker=dict(size=18, symbol="star", color="red"))
fig.update_layout(legend=dict(orientation="h"))
left.plotly_chart(fig)
imp = pd.Series(meta["importance"]).sort_values()
right.plotly_chart(px.bar(x=imp.values, y=imp.index, orientation="h", title="Feature importance",
                          labels={"x": "Rise in RMSE when shuffled", "y": ""}))
