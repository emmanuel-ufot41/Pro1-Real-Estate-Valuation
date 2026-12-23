import joblib, pandas as pd
from features import RAW, SQFT_PER_PING, ngn_per_sqft

bundle = joblib.load("models/model.joblib")
meta = bundle["meta"]

def predict(values: dict, area_sqft: float, rate: float) -> dict:
    row, warnings = dict(values), []
    for c in RAW:
        lo, hi, median = meta["ranges"][c]
        if row.get(c) is None:
            row[c] = median
            warnings.append(f"{c} not given; used the median")
        elif not lo <= row[c] <= hi:
            warnings.append(f"{c}={row[c]} is outside training range {lo:.2f} to {hi:.2f}; clipped")
            row[c] = min(max(row[c], lo), hi)
    unit = float(bundle["pipeline"].predict(pd.DataFrame([row])[RAW])[0])
    millions = lambda u: round(ngn_per_sqft(max(u, 0), rate) * area_sqft / 1e6, 2)
    low, high = meta["band"]
    return {"price_million_ngn": millions(unit),
            "likely_range_million_ngn": [millions(unit + low), millions(unit + high)],
            "price_ngn_per_sqft": round(ngn_per_sqft(unit, rate)),
            "price_unit_10k_twd_per_ping": round(unit, 2), "warnings": warnings}
