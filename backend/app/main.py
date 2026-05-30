from fastapi import FastAPI 
from app.schemas import CommentRequest
from app.model_loader import model

app = FastAPI()

@app.get('/')
def home():
    return {"message": "Hello from your MLOps API"}

@app.post('/predict')
def predict_sentiment(request : CommentRequest):
    predict = model.predict([request.text])[0]

    sentiment_map ={
        -1: "Negative",
        0 : "Neutral",
        1 : "Positive"
    }

    return {
        "text":request.text,
        "sentiment": sentiment_map[predict]
    }
    