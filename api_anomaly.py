

import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional


# =========================
# 1. CONFIG & MODEL CLASS
# =========================

MODEL_PATH = Path("data/autoencoder_user_features.pt")
DEVICE = "cpu"  # para simplificar

class Autoencoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 16, bottleneck_dim: int = 4):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, bottleneck_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        out = self.decoder(z)
        return out


class SimpleScaler:
    """
    Versión simple del StandardScaler usando mean y scale guardados.
    """
    def __init__(self, mean: np.ndarray, scale: np.ndarray):
        self.mean_ = mean
        self.scale_ = scale

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.scale_


# =========================
# 2. CARGA DEL MODELO
# =========================

MODEL_PATH = Path("data/autoencoder_user_features.pt")

artifact = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
input_dim = artifact["input_dim"]
num_cols = artifact["num_cols"]
scaler_mean = artifact["scaler_mean"]
scaler_scale = artifact["scaler_scale"]
threshold = artifact["threshold"]

model = Autoencoder(input_dim=input_dim).to(DEVICE)
model.load_state_dict(artifact["state_dict"])
model.eval()

scaler = SimpleScaler(mean=scaler_mean, scale=scaler_scale)


def compute_reconstruction_error(x_np: np.ndarray) -> float:
    """
    x_np: array shape (input_dim,)
    Devuelve el error de reconstrucción MSE del autoencoder.
    """
    assert x_np.shape[0] == input_dim, f"Expected {input_dim} features, got {x_np.shape[0]}"
    x_scaled = scaler.transform(x_np.reshape(1, -1)).astype(np.float32)

    with torch.no_grad():
        x_tensor = torch.tensor(x_scaled, dtype=torch.float32).to(DEVICE)
        recon = model(x_tensor)
        error = ((x_tensor - recon) ** 2).mean().item()

    return error


# =========================
# 3. SCHEMAS DE ENTRADA
# =========================

class UserFeatures(BaseModel):
    user_id: Optional[str] = None

    n_sessions: float
    avg_session_length: float
    total_views: float
    total_completions: float
    total_clicks: float
    total_installs: float
    avg_completion_rate: float
    total_rewards: float
    avg_rewards_per_second: float
    avg_rewards_per_view: float


class UserFeaturesBatch(BaseModel):
    items: List[UserFeatures]


# =========================
# 4. FASTAPI APP
# =========================

app = FastAPI(
    title="Rewarded App Fraud Anomaly Detection API",
    description="Autoencoder-based anomaly scoring for rewarded app users.",
    version="0.1.0",
)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": DEVICE,
        "input_dim": input_dim,
        "num_features": len(num_cols),
        "threshold": threshold,
    }


@app.get("/model_info")
def model_info():
    return {
        "input_dim": input_dim,
        "feature_order": num_cols,
        "threshold": threshold,
    }


def user_to_vector(user: UserFeatures) -> np.ndarray:
    """
    Convierte un UserFeatures en un vector numpy siguiendo el orden num_cols.
    num_cols viene del entrenamiento y define el orden exacto esperado.
    """
    # Mapeamos el nombre de cada feature al valor del UserFeatures
    values_map = {
        "n_sessions": user.n_sessions,
        "avg_session_length": user.avg_session_length,
        "total_views": user.total_views,
        "total_completions": user.total_completions,
        "total_clicks": user.total_clicks,
        "total_installs": user.total_installs,
        "avg_completion_rate": user.avg_completion_rate,
        "total_rewards": user.total_rewards,
        "avg_rewards_per_second": user.avg_rewards_per_second,
        "avg_rewards_per_view": user.avg_rewards_per_view,
    }

    # Construimos el vector en el orden correcto
    vec = np.array([values_map[col] for col in num_cols], dtype=np.float32)
    return vec


@app.post("/score_user")
def score_user(user: UserFeatures):
    x = user_to_vector(user)
    error = compute_reconstruction_error(x)
    is_anomalous = error > threshold

    # opcional: "probabilidad" aproximada usando una sigmoide
    # centrada en el umbral
    logit = (error - threshold) / (threshold * 0.3 + 1e-8)
    anomaly_prob = float(1 / (1 + np.exp(-logit)))

    return {
        "user_id": user.user_id,
        "anomaly_score": error,
        "threshold": threshold,
        "is_anomalous": is_anomalous,
        "anomaly_probability": anomaly_prob,
    }


@app.post("/score_many")
def score_many(batch: UserFeaturesBatch):
    results = []
    for user in batch.items:
        x = user_to_vector(user)
        error = compute_reconstruction_error(x)
        is_anomalous = error > threshold
        logit = (error - threshold) / (threshold * 0.3 + 1e-8)
        anomaly_prob = float(1 / (1 + np.exp(-logit)))

        results.append(
            {
                "user_id": user.user_id,
                "anomaly_score": error,
                "threshold": threshold,
                "is_anomalous": is_anomalous,
                "anomaly_probability": anomaly_prob,
            }
        )

    return {"results": results}

