from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title="House Price Prediction API",
              description="Machine Learning API for predictiong house prices using a Random Forest model",
                version="1.0.0"
)

model = joblib.load("models/house_price_model.pkl")

class HouseFeatures(BaseModel):
    OverallQual: int
    GrLivArea: int
    GarageCars: int
    GarageArea: int
    TotalBsmtSF: int
    FullBath: int
    YearBuilt: int

@app.get("/", tags=["General"])
def home():
    return {"message": "Welcome to the House Price Prediction API is running!"}

@app.post("/predict", tags=["Prediction"])
def predict(features: HouseFeatures):
    data = pd.DataFrame([features.dict()])

    prediction = model.predict(data)[0]

    return {
        "predicted_price": round(float(prediction),2)
    }