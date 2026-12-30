
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.config import FEATURE_COLUMNS
from src.predict import FraudPredictor


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

predictor = None


class TransactionRequest(BaseModel):
    """Validate incoming transaction features."""

    model_config = ConfigDict(extra="forbid")

    Time: float = Field(ge=0)
    Amount: float = Field(ge=0)

    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float


class PredictionResponse(BaseModel):
    model_name: str
    model_version: str
    fraud_probability: float
    decision_threshold: float
    prediction: int
    prediction_label: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load and verify the model once when the API starts."""

    global predictor

    logger.info("Loading fraud detection model...")
    predictor = FraudPredictor()
    logger.info("Fraud detection model loaded successfully.")

    yield

    logger.info("Shutting down fraud detection API.")
    predictor = None


app = FastAPI(
    title="Real-Time Credit Card Fraud Detection API",
    description=(
        "Machine learning API for detecting potentially fraudulent "
        "credit card transactions using XGBoost."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
def root():
    return {
        "message": "Credit Card Fraud Detection API",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health():
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Prediction model is not available.",
        )

    return {
        "status": "healthy",
        "model_loaded": True,
    }


@app.get("/model-info")
def model_info():
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Prediction model is not available.",
        )

    return {
        "model_name": predictor.metadata["model_name"],
        "model_version": predictor.metadata["model_version"],
        "decision_threshold": predictor.threshold,
        "feature_count": len(FEATURE_COLUMNS),
        "features": FEATURE_COLUMNS,
    }


@app.post(
    "/predict",
    response_model=PredictionResponse,
)
def predict(transaction: TransactionRequest):
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Prediction model is not available.",
        )

    try:
        transaction_data = transaction.model_dump()

        result = predictor.predict_transaction(transaction_data)

        logger.info(
            "Prediction completed: %s",
            result["prediction_label"],
        )

        return result

    except (ValueError, TypeError) as error:
        logger.warning("Invalid prediction input: %s", error)

        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    except Exception as error:
        logger.exception("Prediction failed.")

        raise HTTPException(
            status_code=500,
            detail="Internal prediction error.",
        ) from error
