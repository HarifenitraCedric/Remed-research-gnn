"""Point d'entrée historique conservé pour compatibilité.

La version de référence de l'API est ``app_api_v2.py``. Les deux commandes
suivantes utilisent désormais exactement la même application :

    python -m uvicorn app_api:app --reload --port 8888
    python -m uvicorn app_api_v2:app --reload --port 8888

Conserver ce petit relais évite que l'ancienne architecture et les anciens
artefacts (features constantes de 15 dimensions) soient utilisés par erreur.
"""

from app_api_v2 import (  # noqa: F401
    BatchPredictionRequest,
    BatchPredictionResponse,
    PredictionRequest,
    PredictionResponse,
    app,
    predict_batch,
    service,
)

__all__ = [
    "app",
    "service",
    "PredictionRequest",
    "PredictionResponse",
    "BatchPredictionRequest",
    "BatchPredictionResponse",
    "predict_batch",
]
