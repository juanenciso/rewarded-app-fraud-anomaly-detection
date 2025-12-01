# 🕵️‍♂️ Fraud Anomaly Detection API for Rewarded Apps

This project implements an **end-to-end anomaly detection system** for rewarded mobile apps, focused on detecting:

- Fake or scripted installs  
- Bot-driven engagement  
- Reward abuse and suspicious usage patterns  

It uses **synthetic but realistic user behavior data**, trains an **autoencoder-based anomaly detector** in PyTorch, and exposes a **FastAPI/uvicorn HTTP API** to score users in real time.

---

## 🧱 Project Overview

Main components:

1. **Data simulation**  
   - Generates users and sessions with features such as:
     - `n_sessions`, `avg_session_length`  
     - `total_views`, `total_completions`, `total_clicks`, `total_installs`  
     - `total_rewards`, `avg_rewards_per_second`, `avg_rewards_per_view`  
   - Injects a configurable fraction of **fraudulent / anomalous users** (e.g. extremely high rewards per view, very short sessions with high payouts, etc.).

2. **Model training (Autoencoder)**  
   - Trains a **dense autoencoder** only on **normal users**.
   - Uses **reconstruction error** as anomaly score:
     - low error → normal behavior  
     - high error → suspicious behavior  
   - Computes:
     - ROC-AUC on test data  
     - A threshold (e.g. 95th percentile of normal reconstruction error)  
     - An estimated anomaly rate  

3. **Inference API (FastAPI + Uvicorn)**  
   - Loads the trained autoencoder and feature scaler.
   - Exposes endpoints to:
     - Check health/status of the model  
     - Score a single user payload and return:
       - `anomaly_score`
       - `threshold`
       - `is_anomalous`
       - `anomaly_probability`

---

## 🗂 Project Structure

```bash
rewarded-app-fraud-anomaly-detection/
├── data/
│   ├── users.csv                 # Simulated user profiles
│   ├── sessions.csv              # Simulated session-level events
│   ├── user_features.csv         # Aggregated user-level features
│   └── autoencoder_user_features.pt  # Trained model + scaler (local artifact)
├── src/
│   ├── generate_events.py        # Synthetic data generator
│   └── train_autoencoder.py      # Model training script
├── api_anomaly.py                # FastAPI app for anomaly scoring
├── requirements.txt              # Python dependencies
└── README.md
```
---

## ⚙️ Setup & Installation

1. Create virtual environment

```
cd ~/Desktop/rewarded-app-fraud-anomaly-detection
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

2. Generate synthetic data
```
python src/generate_events.py
```
3. Train the autoencoder
```
python src/train_autoencoder.py
```
## 🚀 Running the Anomaly Detection API

With the virtual environment activated: uvicorn api_anomaly:app --reload --port 8010

Health check
```
In another terminal:curl http://127.0.0.1:8010/health

Example response:

{
  "status": "ok",
  "device": "cpu",
  "input_dim": 10,
  "num_features": 10,
  "threshold": 2.0780539512634277
}
```

Scoring a single user
```
curl -X POST "http://127.0.0.1:8010/score_user" \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "test_user",
    "n_sessions": 8,
    "avg_session_length": 200,
    "total_views": 60,
    "total_completions": 40,
    "total_clicks": 8,
    "total_installs": 3,
    "avg_completion_rate": 0.7,
    "total_rewards": 120.0,
    "avg_rewards_per_second": 0.5,
    "avg_rewards_per_view": 1.5
  }'
```
Example response:
```
{
  "user_id": "test_user",
  "anomaly_score": 30.35,
  "threshold": 2.08,
  "is_anomalous": true,
  "anomaly_probability": 1.0
}
```
## 🧠 How the Model Works

The autoencoder is trained to reconstruct normal user feature vectors.

During inference:

The input features are standardized using the stored mean/std.

The autoencoder reconstructs the input.

The reconstruction error (MSE) becomes the anomaly_score.

If anomaly_score > threshold, the user is flagged as anomalous.

This setup mimics a production-ready fraud detection system where you can plug in real user features from a feature store or streaming pipeline.

🌱 Possible Extensions

Some ideas for next steps:

Add a batch scoring endpoint for many users at once.

Integrate with a real message queue / stream (Kafka, Kinesis, etc.).

Add monitoring with Prometheus/Grafana (anomaly rate over time).

Log anomalies to a database (PostgreSQL, BigQuery, etc.) for further analysis.

Experiment with:

Isolation Forest

Sequence models (LSTM / Transformer) on session sequences

## 🧑‍💻 Tech Stack

Python 3.9

PyTorch – Autoencoder model

scikit-learn – Metrics, preprocessing

FastAPI – HTTP API

Uvicorn – ASGI server


## 🙋‍♂️ Author

Juan Sebastián Enciso García
Data Scientist | Machine Learning | Reinforcement Learning

