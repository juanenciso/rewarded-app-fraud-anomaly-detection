import numpy as np
import pandas as pd
from pathlib import Path


RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

OUTPUT_DIR = Path("data")
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)


def simulate_users(n_users: int = 5000, fraud_ratio: float = 0.08) -> pd.DataFrame:
    """
    Simula un conjunto de usuarios con una etiqueta binaria is_fraud.
    fraud_ratio = porcentaje aproximado de usuarios fraudulentos.
    """
    user_ids = [f"U{i:06d}" for i in range(n_users)]
    is_fraud = np.random.rand(n_users) < fraud_ratio

    countries = ["US", "DE", "IN", "BR", "ES", "FR", "IT"]
    devices = ["android", "ios"]
    install_channels = ["facebook_ads", "google_ads", "organic", "tiktok_ads"]

    df_users = pd.DataFrame({
        "user_id": user_ids,
        "is_fraud": is_fraud.astype(int),
        "country": np.random.choice(countries, size=n_users),
        "device_type": np.random.choice(devices, size=n_users),
        "install_channel": np.random.choice(install_channels, size=n_users),
        "days_since_install": np.random.randint(0, 60, size=n_users),
    })

    return df_users


def simulate_sessions(df_users: pd.DataFrame, max_sessions_per_user: int = 20) -> pd.DataFrame:
    """
    Simula sesiones de interacción con rewarded ads por usuario.
    Cada sesión tendrá métricas agregadas (views, completions, installs, rewards, etc.).
    """
    rows = []
    session_id_counter = 0

    for _, row in df_users.iterrows():
        user_id = row["user_id"]
        is_fraud = row["is_fraud"]

        # número de sesiones por usuario
        n_sessions = np.random.randint(1, max_sessions_per_user + 1)

        for _ in range(n_sessions):
            session_id_counter += 1
            session_id = f"S{session_id_counter:07d}"

            # tiempo de sesión (en segundos)
            if is_fraud:
                session_length = np.random.exponential(scale=60)  # sesiones cortas
            else:
                session_length = np.random.exponential(scale=180)

            # número de vídeos vistos
            if is_fraud:
                n_views = np.random.randint(5, 50)  # muchas "views"
            else:
                n_views = np.random.randint(1, 20)

            # porcentaje de vídeos completados
            if is_fraud:
                completion_rate = np.clip(np.random.normal(loc=0.95, scale=0.05), 0, 1)
            else:
                completion_rate = np.clip(np.random.normal(loc=0.65, scale=0.15), 0, 1)

            n_completions = int(n_views * completion_rate)

            # número de clics o installs hacia anunciantes
            if is_fraud:
                # muchos completados, pero pocos clics/installs -> comportamiento sospechoso
                n_clicks = np.random.binomial(n_views, p=0.02)
                n_installs = np.random.binomial(n_clicks, p=0.1)
            else:
                n_clicks = np.random.binomial(n_views, p=0.05)
                n_installs = np.random.binomial(n_clicks, p=0.3)

            # rewards reclamadas
            if is_fraud:
                rewards_claimed = n_completions * np.random.uniform(0.9, 1.1)
            else:
                rewards_claimed = n_completions * np.random.uniform(0.4, 0.9)

            # ratio de rewards por segundo y por view
            rewards_per_second = rewards_claimed / (session_length + 1e-6)
            rewards_per_view = rewards_claimed / (n_views + 1e-6)

            rows.append({
                "user_id": user_id,
                "session_id": session_id,
                "is_fraud": is_fraud,
                "session_length_sec": session_length,
                "n_views": n_views,
                "n_completions": n_completions,
                "n_clicks": n_clicks,
                "n_installs": n_installs,
                "completion_rate": completion_rate,
                "rewards_claimed": rewards_claimed,
                "rewards_per_second": rewards_per_second,
                "rewards_per_view": rewards_per_view,
            })

    df_sessions = pd.DataFrame(rows)
    return df_sessions


def aggregate_user_features(df_sessions: pd.DataFrame) -> pd.DataFrame:
    """
    Agrega por usuario para obtener un vector de features por usuario.
    Ideal para entrenar un modelo de anomalías.
    """
    agg = df_sessions.groupby("user_id").agg(
        is_fraud=("is_fraud", "max"),
        n_sessions=("session_id", "nunique"),
        avg_session_length=("session_length_sec", "mean"),
        total_views=("n_views", "sum"),
        total_completions=("n_completions", "sum"),
        total_clicks=("n_clicks", "sum"),
        total_installs=("n_installs", "sum"),
        avg_completion_rate=("completion_rate", "mean"),
        total_rewards=("rewards_claimed", "sum"),
        avg_rewards_per_second=("rewards_per_second", "mean"),
        avg_rewards_per_view=("rewards_per_view", "mean"),
    ).reset_index()

    return agg


def main():
    print("Simulating users...")
    df_users = simulate_users(n_users=5000, fraud_ratio=0.08)
    df_users.to_csv(OUTPUT_DIR / "users.csv", index=False)
    print(f"users.csv saved with {len(df_users)} users")

    print("Simulating sessions...")
    df_sessions = simulate_sessions(df_users, max_sessions_per_user=20)
    df_sessions.to_csv(OUTPUT_DIR / "sessions.csv", index=False)
    print(f"sessions.csv saved with {len(df_sessions)} sessions")

    print("Aggregating user-level features...")
    df_user_agg = aggregate_user_features(df_sessions)
    df_user_agg.to_csv(OUTPUT_DIR / "user_features.csv", index=False)
    print(f"user_features.csv saved with {len(df_user_agg)} rows")

    print("✅ Done. Synthetic dataset for anomaly detection is ready.")


if __name__ == "__main__":
    main()
