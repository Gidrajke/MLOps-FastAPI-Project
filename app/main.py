from fastapi import FastAPI, HTTPException
from pydantic import BaseModel as PydanticModel
from typing import List, Optional, Dict, Any
import pandas as pd

from app.logger import logger
from app.model_manager import ModelManager

app = FastAPI(
    title="ML Model Management API",
    description="API для обучения, хранения и предсказания ML-моделей",
    version="0.1.0",
)

# создаём глобальный менеджер
manager = ModelManager()

# -----------------------------
# Pydantic модели для запросов
# -----------------------------

class TrainRequest(PydanticModel):
    model_type: str
    model_name: str
    data: List[Dict[str, Any]]  # список объектов с фичами
    target: List[Any]           # список таргетов
    params: Optional[Dict[str, Any]] = {}  # гиперпараметры модели

class PredictRequest(PydanticModel):
    model_name: str
    data: List[Dict[str, Any]]

class RetrainRequest(PydanticModel):
    model_name: str
    data: List[Dict[str, Any]]
    target: List[Any]
    params: Optional[Dict[str, Any]] = {}

class DeleteRequest(PydanticModel):
    model_name: str

# -----------------------------
# Эндпоинты
# -----------------------------

@app.get("/status")
def status():
    logger.info("GET /status called")
    return {"status": "ok", "version": "0.1.0"}

@app.get("/models")
def list_models():
    """Возвращает список доступных типов моделей"""
    logger.info("GET /models called")
    return {"available_models": manager.get_available_models()}

@app.post("/train")
def train_model(request: TrainRequest):
    logger.info(f"POST /train called for {request.model_name} ({request.model_type})")
    try:
        X = pd.DataFrame(request.data)
        y = pd.Series(request.target)
        result = manager.train_model(request.model_type, request.model_name, X, y, **request.params)
        return {"status": "success", "result": result}
    except Exception as e:
        logger.error(f"Ошибка при обучении: {e}")
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/predict")
def predict_model(request: PredictRequest):
    logger.info(f"POST /predict called for {request.model_name}")
    try:
        X = pd.DataFrame(request.data)
        preds = manager.predict(request.model_name, X)
        return {"status": "success", "predictions": preds}
    except Exception as e:
        logger.error(f"Ошибка при предсказании: {e}")
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/retrain")
def retrain_model(request: RetrainRequest):
    logger.info(f"POST /retrain called for {request.model_name}")
    try:
        X = pd.DataFrame(request.data)
        y = pd.Series(request.target)
        result = manager.retrain_model(request.model_name, X, y, **request.params)
        return {"status": "success", "result": result}
    except Exception as e:
        logger.error(f"Ошибка при переобучении: {e}")
        raise HTTPException(status_code=400, detail=str(e))

@app.delete("/delete")
def delete_model(request: DeleteRequest):
    logger.info(f"DELETE /delete called for {request.model_name}")
    try:
        result = manager.delete_model(request.model_name)
        return {"status": "success", "result": result}
    except Exception as e:
        logger.error(f"Ошибка при удалении модели: {e}")
        raise HTTPException(status_code=400, detail=str(e))
