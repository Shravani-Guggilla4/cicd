from fastapi import FastAPI
from pydantic import BaseModel
from typing import List  
import joblib
import os

app = FastAPI()

# Load the model
model_path = os.path.join(os.path.dirname(__file__), "model.pkl")
model = joblib.load(model_path)

# Define input schema
class InputData(BaseModel):
    features: List[float]  

# Define prediction endpoint
@app.post("/predict")
def predict(data: InputData):
    prediction = model.predict([data.features])
    return {"Prediction": int(prediction[0])}