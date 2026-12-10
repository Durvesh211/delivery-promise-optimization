from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request
from app.services.model_service import DeliveryModelService
from app.schemas import (
    PredictionRequest,
    PredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse
)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models once when the API starts."""
    app.state.model_service = DeliveryModelService()
    yield


app = FastAPI(
    title="Intelligent Delivery Promise API",
    description="ML-powered delivery duration estimation and promise prediction.",
    version="1.0.0",
    lifespan=lifespan)


@app.get("/")
def home():
    return {
        "message": "Intelligent Delivery Promise API is running"
    }


@app.get("/health")
def health(request: Request):
    if not hasattr(request.app.state, "model_service"):
        raise HTTPException(
            status_code=503,
            detail="Models are not loaded"
        )

    return {
        "status": "healthy",
        "models_loaded": True
    }


@app.post("/predict",response_model=PredictionResponse)
def predict_delivery(payload: PredictionRequest,request: Request):
    try:
        model_service = request.app.state.model_service

        return model_service.predict(
            payload.model_dump()
        )

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        ) from error

@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(
    payload: BatchPredictionRequest,
    request: Request):
    try:
        model_service = request.app.state.model_service

        results = model_service.predict_batch(
            [order.model_dump() for order in payload.orders]
        )

        return {
            "count": len(results),
            "predictions": results
        }

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        ) from error