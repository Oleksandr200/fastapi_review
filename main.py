from model import SentimentAnalyzer
from fastapi import Depends, FastAPI
from contextlib import asynccontextmanager
from dependencies import verify_api_key


def load_model():
    global sentiment_model
    sentiment_model = SentimentAnalyzer()


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield


app = FastAPI(title="Sentiment Analysis API", lifespan=lifespan)


# Define a GET endpoint at route "/health"
@app.get("/health", dependencies=[Depends(verify_api_key)])
def health_check():
    # Check whether sentiment_model is loaded or not.
    if sentiment_model is not None:
        return {
            # Mark status as healthy and loaded boolean to True
            "status": "healthy",
            "model_loaded": True,
        }
    # Mark status as unhealthy and loaded boolean to False
    return {"status": "unhealthy", "model_loaded": False}


@app.post("/predict", dependencies=[Depends(verify_api_key)])
def predict_sentiment(review: str = "I love this product, it's fantastic!"):
    # Use the loaded sentiment_model to predict sentiment
    result = sentiment_model(review)
    return {
        "review": review,
        "label": result["label"],
        "confidence": result["confidence"],
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
