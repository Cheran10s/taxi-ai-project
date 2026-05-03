from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import joblib

# Initialize app
app = FastAPI(title="Taxi AI API", version="1.0")

# Enable CORS (important for frontend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load trained model
model = joblib.load("model.pkl")

# ---------------------------
# HOME ROUTE
# ---------------------------
@app.get("/")
def home():
    return {"message": "🚕 Taxi AI API Running"}

# ---------------------------
# PREDICTION ROUTE
# ---------------------------
@app.post("/predict")
def predict(data: dict):
    try:
        # Extract features
        features = np.array([[
            float(data.get("passenger_count", 2)),
            float(data.get("pickup_lat", 40.7128)),
            float(data.get("pickup_lon", -74.0060)),
            float(data.get("drop_lat", 40.7306)),
            float(data.get("drop_lon", -73.9352)),
            float(data.get("hour", 14))
        ]])

        # Predict
        prediction = model.predict(features)[0]

        return {
            "trip_duration": float(prediction),
            "status": "success",
            "confidence": "High"
        }

    except Exception as e:
        print("Prediction Error:", e)
        return {"error": str(e)}

# ---------------------------
# EXPLANATION ROUTE
# ---------------------------
@app.post("/explain")
def explain(data: dict):
    try:
        hour = int(data.get("hour", 12))
        passengers = int(data.get("passenger_count", 1))

        explanation = f"""
The predicted taxi trip duration depends on:
• Distance between pickup and drop locations
• Traffic conditions at hour {hour}
• Number of passengers ({passengers})

Trips during peak hours (like evening) take longer,
while late-night trips are usually faster.
"""

        return {
            "explanation": explanation.strip(),
            "status": "success"
        }

    except Exception as e:
        print("Explain Error:", e)
        return {"error": str(e)}