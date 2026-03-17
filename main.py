from fastapi import FastAPI
from pydantic import BaseModel
import joblib

# Initialize FastAPI app
app = FastAPI(
    title="Fake News Detection API",
    description="API to detect fake news using ML model",
    version="1.0"
)

# Load trained model
model = joblib.load("fake_news_detector.pkl")

# Request schema
class NewsRequest(BaseModel):
    text: str


# Root endpoint
@app.get("/")
def home():
    return {"message": "Fake News Detection API Running"}


# Prediction endpoint
@app.post("/predict")
def predict_news(request: NewsRequest):

    text = request.text

    prediction = model.predict([text])[0]
    probability = model.predict_proba([text])[0]

    confidence = max(probability)

    result = "REAL NEWS" if prediction == 1 else "FAKE NEWS"

    return {
        "prediction": result,
        "confidence": float(confidence),
        "fake_probability": float(probability[0]),
        "real_probability": float(probability[1])
    }