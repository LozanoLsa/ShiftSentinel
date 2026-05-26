"""
VAE Health Index — ShiftSentinel Layer 1
=========================================
Variational Autoencoder trained on NORMAL cycles.
High reconstruction error = machine is behaving unusually = low health.

Architecture:
  Input (6 features) → Encoder → μ, logσ² (latent z=3)
                     → Decoder → Reconstruction
  Health Score = 100 × (1 − normalized_reconstruction_error)
  Labels: Healthy ≥ 70 | Monitor 40–69 | Critical < 40

Why VAE over PCA:
  - Captures non-linear degradation patterns (PCA is linear)
  - Latent space provides uncertainty quantification (μ ± σ)
  - Reconstruction error is a natural anomaly signal
  - Portfolio differentiator vs standard PCA approach
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path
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


# ─── VAE Architecture ────────────────────────────────────────

class _Encoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list[int], latent_dim: int):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(in_dim, h), nn.ReLU()]
            in_dim = h
        self.net = nn.Sequential(*layers)
        self.fc_mu = nn.Linear(in_dim, latent_dim)
        self.fc_logvar = nn.Linear(in_dim, latent_dim)

    def forward(self, x: torch.Tensor):
        h = self.net(x)
        return self.fc_mu(h), self.fc_logvar(h)


class _Decoder(nn.Module):
    def __init__(self, latent_dim: int, hidden_dims: list[int], output_dim: int):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = latent_dim
        for h in reversed(hidden_dims):
            layers += [nn.Linear(in_dim, h), nn.ReLU()]
            in_dim = h
        layers.append(nn.Linear(in_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class VAE(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list[int], latent_dim: int):
        super().__init__()
        self.encoder = _Encoder(input_dim, hidden_dims, latent_dim)
        self.decoder = _Decoder(latent_dim, hidden_dims, input_dim)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.training:
            std = torch.exp(0.5 * logvar)
            return mu + std * torch.randn_like(std)
        return mu   # deterministic at inference

    def forward(self, x: torch.Tensor):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar

    def reconstruction_error(self, x: torch.Tensor) -> torch.Tensor:
        """MSE reconstruction error per sample (used as raw health signal)."""
        self.eval()
        with torch.no_grad():
            recon, _, _ = self.forward(x)
            return torch.mean((x - recon) ** 2, dim=1)


def _vae_loss(
    recon: torch.Tensor, x: torch.Tensor,
    mu: torch.Tensor, logvar: torch.Tensor,
) -> torch.Tensor:
    """ELBO loss = reconstruction loss + KL divergence."""
    recon_loss = nn.functional.mse_loss(recon, x, reduction="sum")
    kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + kld


# ─── HealthIndexModel: training + scoring ────────────────────

class HealthIndexModel:
    """
    Wraps VAE training, normalization, and health score computation.

    Training is done on NORMAL cycles only (is_anomaly == 0).
    The VAE learns the distribution of healthy operation.
    Anomalies are detected by high reconstruction error.
    """

    def __init__(self, config: Optional[dict] = None):
        cfg = config or load_config()
        hi_cfg = cfg["health_index"]
        vae_cfg = hi_cfg["vae"]

        self.thresholds = hi_cfg["thresholds"]
        self.latent_dim = vae_cfg["latent_dim"]
        self.hidden_dims = vae_cfg["hidden_dims"]
        self.epochs = vae_cfg["epochs"]
        self.batch_size = vae_cfg["batch_size"]
        self.lr = vae_cfg["learning_rate"]
        self.error_percentile = vae_cfg["reconstruction_error_percentile"]

        self.scaler = StandardScaler()
        self.vae: Optional[VAE] = None
        self.error_max: float = 1.0    # 95th percentile of training errors
        self.error_min: float = 0.0    # minimum training error

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Training ──────────────────────────────────────────────

    def fit(self, df: pd.DataFrame) -> "HealthIndexModel":
        """Train VAE on normal cycles only."""
        normal = df[df["is_anomaly"] == 0][FEATURES].dropna()
        logger.info(f"Training VAE on {len(normal)} normal cycles")

        X = self.scaler.fit_transform(normal.values).astype(np.float32)
        X_tensor = torch.tensor(X, device=self.device)

        self.vae = VAE(len(FEATURES), self.hidden_dims, self.latent_dim).to(self.device)
        optimizer = torch.optim.Adam(self.vae.parameters(), lr=self.lr)

        self.vae.train()
        dataset = torch.utils.data.TensorDataset(X_tensor)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=self.batch_size, shuffle=True
        )

        for epoch in range(self.epochs):
            total_loss = 0.0
            for (batch,) in loader:
                optimizer.zero_grad()
                recon, mu, logvar = self.vae(batch)
                loss = _vae_loss(recon, batch, mu, logvar)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            if (epoch + 1) % 20 == 0:
                logger.info(f"VAE epoch {epoch+1}/{self.epochs} — loss: {total_loss/len(X):.4f}")

        # Compute error normalization bounds from training data
        errors = self.vae.reconstruction_error(X_tensor).cpu().numpy()
        self.error_min = float(errors.min())
        self.error_max = float(np.percentile(errors, self.error_percentile))
        logger.info(
            f"VAE trained | error range [{self.error_min:.4f}, {self.error_max:.4f}] "
            f"(p{self.error_percentile})"
        )
        return self

    # ── Scoring ───────────────────────────────────────────────

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add health_score and health_label columns to df."""
        if self.vae is None:
            raise RuntimeError("Model not trained. Call fit() first.")

        X = self.scaler.transform(df[FEATURES].ffill().values)
        X_tensor = torch.tensor(X.astype(np.float32), device=self.device)

        errors = self.vae.reconstruction_error(X_tensor).cpu().numpy()
        scores = self._error_to_score(errors)

        result = df.copy()
        result["reconstruction_error"] = errors
        result["health_score"] = scores
        result["health_label"] = result["health_score"].apply(self._label)
        return result

    def score_single(self, features: dict) -> dict:
        """Score a single cycle dict. Returns health_score + label."""
        row = pd.DataFrame([features])
        out = self.score(row)
        return {
            "health_score": float(out["health_score"].iloc[0]),
            "health_label": out["health_label"].iloc[0],
            "reconstruction_error": float(out["reconstruction_error"].iloc[0]),
        }

    def _error_to_score(self, errors: np.ndarray) -> np.ndarray:
        """Normalize reconstruction error to [0, 100] health score (inverted)."""
        normalized = (errors - self.error_min) / (self.error_max - self.error_min + 1e-8)
        normalized = np.clip(normalized, 0, 1)
        return np.round(100 * (1 - normalized), 1)

    def _label(self, score: float) -> str:
        if score >= self.thresholds["healthy"]:
            return "Healthy"
        elif score >= self.thresholds["monitor"]:
            return "Monitor"
        return "Critical"

    # ── Persistence ───────────────────────────────────────────

    def save(self, path: Optional[Path] = None) -> Path:
        path = path or _MODELS_DIR / "health_index"
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        torch.save(self.vae.state_dict(), path / "vae_weights.pt")
        joblib.dump(self.scaler, path / "scaler.pkl")
        joblib.dump(
            {"error_min": self.error_min, "error_max": self.error_max,
             "thresholds": self.thresholds, "latent_dim": self.latent_dim,
             "hidden_dims": self.hidden_dims},
            path / "meta.pkl",
        )
        logger.info(f"HealthIndexModel saved to {path}")
        return path

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "HealthIndexModel":
        path = path or _MODELS_DIR / "health_index"
        path = Path(path)

        meta = joblib.load(path / "meta.pkl")
        model = cls()
        model.latent_dim = meta["latent_dim"]
        model.hidden_dims = meta["hidden_dims"]
        model.error_min = meta["error_min"]
        model.error_max = meta["error_max"]
        model.thresholds = meta["thresholds"]
        model.scaler = joblib.load(path / "scaler.pkl")

        vae = VAE(len(FEATURES), meta["hidden_dims"], meta["latent_dim"])
        vae.load_state_dict(torch.load(path / "vae_weights.pt", map_location="cpu"))
        vae.eval()
        model.vae = vae
        logger.info(f"HealthIndexModel loaded from {path}")
        return model


# ─── Quick smoke test ────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

    df = pd.read_csv("data/historical/cnc_historical.csv")
    print(f"Dataset: {len(df)} cycles, {df.is_anomaly.mean()*100:.1f}% anomalies")

    model = HealthIndexModel()
    model.fit(df)

    scored = model.score(df)
    print("\n=== Health Score Distribution ===")
    print(scored.groupby(["machine_id", "health_label"])["health_score"].agg(["count", "mean"]).round(2))
    print("\n=== Anomaly vs Normal Health Score ===")
    print(scored.groupby("is_anomaly")["health_score"].describe().round(2))

    model.save()
    print("\nModel saved.")
