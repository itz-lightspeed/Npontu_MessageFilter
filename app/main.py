import joblib

from fastapi import FastAPI
from pydantic import BaseModel


# Load trained model pipeline
model = joblib.load("model/model.pkl")

app = FastAPI(title="SMS Spam Detection API")


class SMSRequest(BaseModel):
    message: str


@app.get("/")
def home():
    return {"message": "SMS Spam Detection API is running"}


@app.post("/predict")
def predict_sms(request: SMSRequest):
    prediction = model.predict([request.message])[0]
    probability = model.predict_proba([request.message])[0]

    label = "spam" if prediction == 1 else "ham"

    return {
        "message": request.message,
        "prediction": label,
        "spam_probability": round(float(probability[1]), 4),
        "ham_probability": round(float(probability[0]), 4)
    }