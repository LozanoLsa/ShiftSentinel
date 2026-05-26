"""
Ensemble Anomaly Detector — ShiftSentinel Layer 2
===================================================
Three complementary detectors voting together:

  1. Isolation Forest  — density-based, no assumptions on distribution
  2. LSTM Autoencoder  — temporal sequence patterns (captures degradation trends)
  3. Z-Score baseline  — per-parameter statistical threshold (fast, interpretable)

Ensemble rule: anomaly if ≥ threshold fraction of models agree (default 0.5)
This means 2-of-3 vote by default → robust to individual model noise.

Output per cycle:
  - is_anomaly: bool
  - anomaly_score: float [0, 1]
  - contributing_features: dict {feature: contribution_%}
  - detector_votes: dict {model: bool}

Why this ensemble:
  - IF captures global density structure (good for clusters of anomalies)
  - LSTM-AE captures *temporal* anomalies (slow drift, oscillation)
  - Z-Score is fast and provides per-parameter attribution for reporting
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from typing import Optional
import joblib

from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger(__name__)

FEATURES = [
    "vibration_mm_s",
    "spindle_temp_c",
    "dim_deviation_um",
    "cutting_force_n",
    "servo_current_a",
    "energy_kwh",
]

_MODELS_DIR = Path(__file__).resolve().parents[2] / "models" / "saved"


# ─── LSTM Autoencoder ────────────────────────────────────────

class _LSTMAutoencoder(nn.Module):
    """
    Sequence-to-sequence LSTM autoencoder.
    Encoder compresses N cycles → latent vector.
    Decoder reconstructs the sequence.
    High reconstruction MSE → sequence is anomalous.
    """

    def __init__(self, n_features: int, hidden_units: int):
        super().__init__()
        self.n_features = n_features
        self.hidden_units = hidden_units

        self.encoder = nn.LSTM(n_features, hidden_units, batch_first=True)
        self.decoder = nn.LSTM(hidden_units, hidden_units, batch_first=True)
        self.output = nn.Linear(hidden_units, n_features)

    def forward(self, x: torch.Tensor):
        # x: (batch, seq_len, n_features)
        _, (h, c) = self.encoder(x)

        # Repeat latent state across sequence length for decoding
        batch_size, seq_len = x.shape[0], x.shape[1]
        h_repeat = h.permute(1, 0, 2).repeat(1, seq_len, 1)

        decoded, _ = self.decoder(h_repeat)
        return self.output(decoded)


# ─── Ensemble Anomaly Detector ───────────────────────────────

class AnomalyDetector:
    """
    Trains and runs the 3-model ensemble for anomaly detection.
    Must be fit on NORMAL cycles for the best baseline.
    """

    def __init__(self, config: Optional[dict] = None):
        cfg = config or load_config()
        ad_cfg = cfg["anomaly_detection"]

        self.ensemble_threshold = ad_cfg["ensemble_threshold"]
        self.zscore_threshold = ad_cfg["zscore"]["threshold"]

        if_cfg = ad_cfg["isolation_forest"]
        self.if_model = IsolationForest(
            contamination=if_cfg["contamination"],
            n_estimators=if_cfg["n_estimators"],
            random_state=if_cfg["random_state"],
        )

        lstm_cfg = ad_cfg["lstm_autoencoder"]
        self.seq_len = lstm_cfg["sequence_length"]
        self.lstm_hidden = lstm_cfg["hidden_units"]
        self.lstm_epochs = lstm_cfg["epochs"]
        self.lstm_error_percentile = lstm_cfg["reconstruction_threshold_percentile"]

        self.scaler = StandardScaler()
        self.lstm_model: Optional[_LSTMAutoencoder] = None
        self.lstm_threshold: float = 0.0

        # Z-Score baselines (mean + std per feature on normal data)
        self.zscore_means: Optional[np.ndarray] = None
        self.zscore_stds: Optional[np.ndarray] = None

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Training ──────────────────────────────────────────────

    def fit(self, df: pd.DataFrame) -> "AnomalyDetector":
        normal = df[df["is_anomaly"] == 0][FEATURES].dropna()
        logger.info(f"Training ensemble on {len(normal)} normal cycles")

        X = self.scaler.fit_transform(normal.values).astype(np.float32)

        self._fit_isolation_forest(X)
        self._fit_zscore(X)
        self._fit_lstm(X)

        logger.info("Ensemble anomaly detector trained")
        return self

    def _fit_isolation_forest(self, X: np.ndarray) -> None:
        self.if_model.fit(X)
        logger.info("Isolation Forest trained")

    def _fit_zscore(self, X: np.ndarray) -> None:
        self.zscore_means = X.mean(axis=0)
        self.zscore_stds = X.std(axis=0) + 1e-8
        logger.info("Z-Score baselines computed")

    def _fit_lstm(self, X: np.ndarray) -> None:
        if len(X) < self.seq_len * 2:
            logger.warning("Not enough data to train LSTM Autoencoder, skipping")
            return

        # Build overlapping sequences
        sequences = self._build_sequences(X)
        dataset = torch.utils.data.TensorDataset(
            torch.tensor(sequences, device=self.device)
        )
        loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)

        self.lstm_model = _LSTMAutoencoder(len(FEATURES), self.lstm_hidden).to(self.device)
        optimizer = torch.optim.Adam(self.lstm_model.parameters(), lr=1e-3)
        criterion = nn.MSELoss()

        self.lstm_model.train()
        for epoch in range(self.lstm_epochs):
            total = 0.0
            for (batch,) in loader:
                optimizer.zero_grad()
                recon = self.lstm_model(batch)
                loss = criterion(recon, batch)
                loss.backward()
                optimizer.step()
                total += loss.item()
            if (epoch + 1) % 10 == 0:
                logger.info(f"LSTM-AE epoch {epoch+1}/{self.lstm_epochs} — loss: {total/len(sequences):.5f}")

        # Compute reconstruction error threshold on training data
        self.lstm_model.eval()
        with torch.no_grad():
            all_seqs = torch.tensor(sequences, device=self.device)
            recon = self.lstm_model(all_seqs)
            errors = torch.mean((all_seqs - recon) ** 2, dim=(1, 2)).cpu().numpy()
        self.lstm_threshold = float(np.percentile(errors, self.lstm_error_percentile))
        logger.info(f"LSTM-AE threshold (p{self.lstm_error_percentile}): {self.lstm_threshold:.5f}")

    def _build_sequences(self, X: np.ndarray) -> np.ndarray:
        """Sliding window sequences from array X."""
        seqs = []
        for i in range(0, len(X) - self.seq_len, self.seq_len // 2):
            seqs.append(X[i: i + self.seq_len])
        return np.array(seqs, dtype=np.float32)

    # ── Prediction ────────────────────────────────────────────

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add anomaly columns to a copy of df."""
        X = self.scaler.transform(df[FEATURES].ffill().values).astype(np.float32)

        if_flags = self._predict_if(X)
        zs_flags, zscores = self._predict_zscore(X)
        lstm_flags = self._predict_lstm(X)

        # Ensemble vote: fraction of models flagging this as anomaly
        votes = np.stack([if_flags, zs_flags, lstm_flags], axis=1).astype(float)
        vote_fraction = votes.mean(axis=1)
        is_anomaly = vote_fraction >= self.ensemble_threshold

        result = df.copy()
        result["anomaly_if"] = if_flags
        result["anomaly_zscore"] = zs_flags
        result["anomaly_lstm"] = lstm_flags
        result["anomaly_vote_fraction"] = vote_fraction
        result["anomaly_detected"] = is_anomaly.astype(int)

        # Feature contributions (Z-Score based — most interpretable)
        contributions = self._feature_contributions(zscores)
        for i, feat in enumerate(FEATURES):
            result[f"contrib_{feat}"] = contributions[:, i]

        return result

    def predict_single(self, features: dict) -> dict:
        """Predict anomaly for a single cycle dict."""
        row = pd.DataFrame([features])
        # LSTM needs context so we fall back to IF+ZScore for single cycle
        X = self.scaler.transform(row[FEATURES].values).astype(np.float32)
        if_flag = bool(self._predict_if(X)[0])
        zs_flag, zscores = self._predict_zscore(X)
        zs_flag = bool(zs_flag[0])

        vote_frac = (int(if_flag) + int(zs_flag)) / 2
        is_anomaly = vote_frac >= self.ensemble_threshold

        contributions = self._feature_contributions(zscores)[0]
        contrib_dict = {f: round(float(c) * 100, 1) for f, c in zip(FEATURES, contributions)}

        return {
            "is_anomaly": bool(is_anomaly),
            "anomaly_score": round(float(vote_frac), 3),
            "detector_votes": {"isolation_forest": if_flag, "zscore": zs_flag},
            "contributing_features": contrib_dict,
        }

    def _predict_if(self, X: np.ndarray) -> np.ndarray:
        preds = self.if_model.predict(X)  # -1 = anomaly, 1 = normal
        return (preds == -1).astype(int)

    def _predict_zscore(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        zscores = np.abs((X - self.zscore_means) / self.zscore_stds)
        flags = (zscores.max(axis=1) > self.zscore_threshold).astype(int)
        return flags, zscores

    def _predict_lstm(self, X: np.ndarray) -> np.ndarray:
        if self.lstm_model is None or len(X) < self.seq_len:
            return np.zeros(len(X), dtype=int)

        self.lstm_model.eval()
        flags = np.zeros(len(X), dtype=int)

        with torch.no_grad():
            for i in range(0, len(X) - self.seq_len + 1, 1):
                seq = torch.tensor(X[i: i + self.seq_len][None], device=self.device)
                recon = self.lstm_model(seq)
                err = float(torch.mean((seq - recon) ** 2).item())
                if err > self.lstm_threshold:
                    flags[i: i + self.seq_len] = 1

        return flags

    def _feature_contributions(self, zscores: np.ndarray) -> np.ndarray:
        """Normalize Z-scores to contribution fractions per sample."""
        total = zscores.sum(axis=1, keepdims=True) + 1e-8
        return zscores / total

    # ── Persistence ───────────────────────────────────────────

    def save(self, path: Optional[Path] = None) -> Path:
        path = path or _MODELS_DIR / "anomaly"
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        joblib.dump(self.if_model, path / "isolation_forest.pkl")
        joblib.dump(self.scaler, path / "scaler.pkl")
        joblib.dump(
            {"zscore_means": self.zscore_means, "zscore_stds": self.zscore_stds,
             "lstm_threshold": self.lstm_threshold, "seq_len": self.seq_len,
             "ensemble_threshold": self.ensemble_threshold},
            path / "meta.pkl",
        )
        if self.lstm_model:
            torch.save(self.lstm_model.state_dict(), path / "lstm_ae.pt")
        logger.info(f"AnomalyDetector saved to {path}")
        return path

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "AnomalyDetector":
        path = path or _MODELS_DIR / "anomaly"
        path = Path(path)

        detector = cls()
        meta = joblib.load(path / "meta.pkl")
        detector.if_model = joblib.load(path / "isolation_forest.pkl")
        detector.scaler = joblib.load(path / "scaler.pkl")
        detector.zscore_means = meta["zscore_means"]
        detector.zscore_stds = meta["zscore_stds"]
        detector.lstm_threshold = meta["lstm_threshold"]
        detector.seq_len = meta["seq_len"]
        detector.ensemble_threshold = meta["ensemble_threshold"]

        lstm_path = path / "lstm_ae.pt"
        if lstm_path.exists():
            detector.lstm_model = _LSTMAutoencoder(len(FEATURES), detector.lstm_hidden)
            detector.lstm_model.load_state_dict(
                torch.load(lstm_path, map_location="cpu")
            )
            detector.lstm_model.eval()

        logger.info(f"AnomalyDetector loaded from {path}")
        return detector


# ─── Quick smoke test ────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

    df = pd.read_csv("data/historical/cnc_historical.csv")

    detector = AnomalyDetector()
    detector.fit(df)
    result = detector.predict(df)

    print("=== Ensemble Detection vs Ground Truth ===")
    from sklearn.metrics import classification_report
    print(classification_report(result["is_anomaly"], result["anomaly_detected"], target_names=["Normal","Anomaly"]))

    print("=== Feature Contributions (anomalous cycles) ===")
    anom = result[result["anomaly_detected"] == 1]
    contrib_cols = [f"contrib_{f}" for f in FEATURES]
    print(anom[contrib_cols].mean().round(3).sort_values(ascending=False))

    detector.save()
    print("\nModel saved.")
