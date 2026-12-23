from fastapi import FastAPI
from pydantic import BaseModel, Field
from features import TWD_TO_NGN
from predict import meta, predict

app = FastAPI(title="Real Estate Valuation API")

class Property(BaseModel):
    transaction_date: float = Field(..., ge=1900, le=2100, description="Decimal year, e.g. 2013.25")
    house_age: float = Field(..., ge=0, le=200)
    market_distance_m: float = Field(..., ge=0)
    stores: int = Field(..., ge=0, le=100)
    latitude: float | None = Field(None, ge=-90, le=90)
    longitude: float | None = Field(None, ge=-180, le=180)
    area_sqft: float = Field(1000, gt=0)
    twd_to_ngn: float = Field(TWD_TO_NGN, gt=0)

@app.get("/health")
def health():
    return {"status": "ok", "model": meta["metrics"]["model"]}

@app.post("/predict")
def predict_price(p: Property):
    d = p.model_dump()
    area, rate = d.pop("area_sqft"), d.pop("twd_to_ngn")
    return predict(d, area, rate)
