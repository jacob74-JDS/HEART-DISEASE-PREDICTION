import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os

# Initialize FastAPI app
app = FastAPI(title="Heart Disease Prediction API")

# Load logic
MODEL_PATH = "model.joblib"
model = None

@app.on_event("startup")
def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        try:
            model = joblib.load(MODEL_PATH)
            print(f"Model loaded successfully from {MODEL_PATH}")
        except Exception as e:
            print(f"Error loading model: {e}")
    else:
        print(f"Model file not found at {MODEL_PATH}")

# Input Data Model
class PatientData(BaseModel):
    age: int
    sex: int
    cp: int
    trestbps: int
    chol: int
    fbs: int
    restecg: int
    thalach: int
    exang: int
    oldpeak: float
    slope: int
    ca: int
    thal: int

@app.get("/")
def home():
    return {"message": "Heart Disease Prediction API is running"}

@app.post("/predict")
def predict(data: PatientData):
    global model
    if not model:
        raise HTTPException(status_code=500, detail="Model not loaded")

    try:
        # Convert input to NumPy array in the correct order
        features = np.array([
            data.age,
            data.sex,
            data.cp,
            data.trestbps,
            data.chol,
            data.fbs,
            data.restecg,
            data.thalach,
            data.exang,
            data.oldpeak,
            data.slope,
            data.ca,
            data.thal
        ]).reshape(1, -1)

        # Predict
        prediction = int(model.predict(features)[0])
        probability = float(model.predict_proba(features)[0][1])  # Class 1 probability

        # Determine Risk Level
        if probability >= 0.7:
            risk = "High"
        elif probability >= 0.3:
            risk = "Medium"
        else:
            risk = "Low"

        return {
            "prediction": prediction,
            "probability": round(probability * 100, 2), # Percentage
            "risk": risk
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
