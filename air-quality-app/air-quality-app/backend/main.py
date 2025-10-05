from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd
import os

# ------------------------------
# إنشاء التطبيق
# ------------------------------
app = FastAPI(title="Air Quality API", version="1.1.0")

# ------------------------------
# تفعيل CORS علشان الفرونت يقدر يتواصل مع الباك
# ------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # أثناء التطوير نسيبها مفتوحة
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------------------
# تحميل النموذج
# ------------------------------
model = joblib.load("model.pkl")

# ------------------------------
# تعريف شكل البيانات اللي جاية من المستخدم
# ------------------------------
class AirData(BaseModel):
    CO: float
    NO2: float
    Temperature: float
    Humidity: float

# ------------------------------
# Endpoint بسيط لاختبار السيرفر
# ------------------------------
@app.get("/")
def read_root():
    return {"message": "Air Quality API is running 🚀"}


# ------------------------------
# Endpoint للتنبؤ وتسجيل البيانات
# ------------------------------
@app.post("/predict")
def predict_air_quality(data: AirData):
    input_data = np.array([[data.CO, data.NO2, data.Temperature, data.Humidity]])
    prediction = model.predict(input_data)
    result = round(float(prediction[0]), 2)

    # حفظ البيانات في CSV
    df = pd.DataFrame([{
        "CO": data.CO,
        "NO2": data.NO2,
        "Temperature": data.Temperature,
        "Humidity": data.Humidity,
        "Predicted_AQI": result
    }])

    file_path = "predictions.csv"
    if os.path.exists(file_path):
        df.to_csv(file_path, mode='a', header=False, index=False)
    else:
        df.to_csv(file_path, index=False)

    return {"AirQualityIndex": result, "message": "Prediction saved successfully ✅"}


# ------------------------------
# Endpoint لعرض كل التنبؤات اللي اتحفظت
# ------------------------------
@app.get("/history")
def get_history():
    file_path = "predictions.csv"
    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
        return df.to_dict(orient="records")
    else:
        return {"message": "No predictions found yet!"}


# ------------------------------
# Endpoint: Dashboard Summary
# ------------------------------
@app.get("/dashboard")
def dashboard_summary():
    file_path = "predictions.csv"
    if not os.path.exists(file_path):
        return {"message": "No data available yet!"}

    df = pd.read_csv(file_path)

    summary = {
        "total_records": len(df),
        "avg_aqi": round(df["Predicted_AQI"].mean(), 2),
        "max_aqi": round(df["Predicted_AQI"].max(), 2),
        "min_aqi": round(df["Predicted_AQI"].min(), 2),
    }

    return summary


# ------------------------------
# Endpoint: Graph Data
# ------------------------------
@app.get("/chart-data")
def get_chart_data():
    file_path = "predictions.csv"
    if not os.path.exists(file_path):
        return {"labels": [], "values": []}

    df = pd.read_csv(file_path)
    labels = [f"Record {i+1}" for i in range(len(df))]
    values = df["Predicted_AQI"].tolist()

    return {"labels": labels, "values": values}
