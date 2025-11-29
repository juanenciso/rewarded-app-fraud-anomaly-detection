import numpy as np
import pandas as pd
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score


DATA_PATH = Path("data/user_features.csv")
MODEL_PATH = Path("data/autoencoder_user_features.pt")
RANDOM_SEED = 42

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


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


def load_data():
    df = pd.read_csv(DATA_PATH)

    # Seleccionamos solo numéricas para el modelo
    num_cols = [
        "n_sessions",
        "avg_session_length",
        "total_views",
        "total_completions",
        "total_clicks",
        "total_installs",
        "avg_completion_rate",
        "total_rewards",
        "avg_rewards_per_second",
        "avg_rewards_per_view",
    ]

    X = df[num_cols].values.astype(np.float32)
    y = df["is_fraud"].values.astype(int)

    return df, X, y, num_cols


def train_autoencoder(X_train: np.ndarray, n_epochs: int = 50, lr: float = 1e-3):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    input_dim = X_train.shape[1]
    model = Autoencoder(input_dim=input_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    X_tensor = torch.tensor(X_train, dtype=torch.float32).to(device)

    for epoch in range(1, n_epochs + 1):
        model.train()
        optimizer.zero_grad()
        recon = model(X_tensor)
        loss = loss_fn(recon, X_tensor)
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch}/{n_epochs} - train MSE: {loss.item():.6f}")

    return model


def compute_reconstruction_errors(model: Autoencoder, X: np.ndarray) -> np.ndarray:
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        X_tensor = torch.tensor(X, dtype=torch.float32).to(device)
        recon = model(X_tensor)
        errors = ((X_tensor - recon) ** 2).mean(dim=1).cpu().numpy()
    return errors


def main():
    print("Loading data...")
    df, X, y, num_cols = load_data()

    # Separar normales y fraudulentos
    mask_normal = y == 0
    X_normal = X[mask_normal]

    # Estandarizar en base a usuarios normales
    scaler = StandardScaler()
    X_normal_scaled = scaler.fit_transform(X_normal)
    X_all_scaled = scaler.transform(X)

    print(f"Training autoencoder on {X_normal_scaled.shape[0]} normal users...")
    model = train_autoencoder(X_normal_scaled, n_epochs=60, lr=1e-3)

    print("Computing reconstruction errors...")
    errors = compute_reconstruction_errors(model, X_all_scaled)

    # Threshold: percentil 95 de los normales
    threshold = np.percentile(errors[mask_normal], 95)
    preds_anomaly = (errors > threshold).astype(int)

    # Evaluación simple
    auc = roc_auc_score(y, errors)
    print(f"ROC-AUC (using reconstruction error as score): {auc:.4f}")
    print(f"Threshold (95th percentile of normal users): {threshold:.6f}")
    print(f"Anomaly rate predicted: {preds_anomaly.mean():.4f}")

    # Guardar modelo y scaler
    MODEL_PATH.parent.mkdir(exist_ok=True, parents=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_dim": X.shape[1],
            "num_cols": num_cols,
            "scaler_mean": scaler.mean_,
            "scaler_scale": scaler.scale_,
            "threshold": float(threshold),
        },
        MODEL_PATH,
    )
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()

