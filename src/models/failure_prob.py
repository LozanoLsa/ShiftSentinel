"""
Failure Probability Model — ShiftSentinel Layer 3
===================================================
XGBoost classifier (calibrated) + SHAP values.

Output per cycle:
  - overall_failure_prob: float [0, 1]
  - per_feature_prob: dict {feature: prob}  ← via SHAP attribution
  - risk_level: str (Low / Medium / High / Critical)
  - shap_values: array for explainability

Why XGBoost over KNN:
  - Handles class imbalance natively (scale_pos_weight)
  - Non-linear feature interactions (vibration × degradation)
  - SHAP provides per-feature probability attribution for bot messages
  - Platt scaling gives well-calibrated probabilities (not just scores)

Per-feature probability:
  Calibrated overall probability is decomposed using SHAP additive attribution:
  P_feature_i = base_prob + SHAP_i (normalized to [0,1])
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional

import joblib
import shap
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report
from xgboost import XGBClassifier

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
    "degradation_level",   # captures gradual wear that sensor spikes alone miss
]

_MODELS_DIR = Path(__file__).resolve().parents[2] / "models" / "saved"

# Risk level thresholds
_RISK_LABELS = [(0.80, "Critical"), (0.60, "High"), (0.35, "Medium"), (0.0, "Low")]


def _prob_to_risk(prob: float) -> str:
    for threshold, label in _RISK_LABELS:
        if prob >= threshold:
            return label
    return "Low"


class FailureProbabilityModel:
    """
    Trains XGBoost on is_anomaly labels, calibrates probabilities,
    and uses SHAP to decompose the overall probability into per-feature contributions.
    """

    def __init__(self, config: Optional[dict] = None):
        cfg = config or load_config()
        fp_cfg = cfg["failure_probability"]
        xgb_cfg = fp_cfg["xgboost"]

        self.calibration_method = fp_cfg["calibration"]
        self.shap_bg_samples = fp_cfg["shap_background_samples"]

        self.base_model = XGBClassifier(
            n_estimators=xgb_cfg["n_estimators"],
            max_depth=xgb_cfg["max_depth"],
            learning_rate=xgb_cfg["learning_rate"],
            subsample=xgb_cfg["subsample"],
            random_state=xgb_cfg["random_state"],
            eval_metric="logloss",
            verbosity=0,
        )
        self.calibrated_model: Optional[CalibratedClassifierCV] = None
        self.explainer: Optional[shap.TreeExplainer] = None
        self.shap_background: Optional[np.ndarray] = None
        self.base_probability: float = 0.08   # prior failure rate

    # ── Training ──────────────────────────────────────────────

    def fit(self, df: pd.DataFrame) -> "FailureProbabilityModel":
        # Composite failure label:
        #   1 if cycle is an explicit anomaly burst  (extreme multipliers fired)
        #   1 if machine degradation is high (≥0.12) — represents pre-failure zone
        #   0 otherwise (healthy or mild wear)
        # This teaches XGBoost that gradual wear, not just spike events, raises failure risk.
        DEG_THRESHOLD = 0.12
        y_composite = (
            (df["is_anomaly"] == 1) |
            (df.get("degradation_level", 0.0) >= DEG_THRESHOLD)
        ).astype(int).values

        X = df.reindex(columns=FEATURES, fill_value=0.0).values
        y = y_composite
        logger.info(
            f"Training failure probability model | n={len(X)} | "
            f"failure_label_rate={y.mean():.3f} "
            f"(anomaly_only={df['is_anomaly'].mean():.3f})"
        )

        # Handle class imbalance with scale_pos_weight
        n_neg, n_pos = (y == 0).sum(), (y == 1).sum()
        self.base_model.set_params(scale_pos_weight=n_neg / (n_pos + 1e-8))
        self.base_probability = float(df["is_anomaly"].mean())

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # Calibrated classifier wraps XGBoost
        self.calibrated_model = CalibratedClassifierCV(
            self.base_model, method=self.calibration_method, cv=5
        )
        self.calibrated_model.fit(X_train, y_train)

        # Evaluation
        probs = self.calibrated_model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, probs)
        preds = (probs >= 0.5).astype(int)
        logger.info(f"Failure model AUC: {auc:.4f}")
        logger.info("\n" + classification_report(y_test, preds, target_names=["Normal", "Failure"]))

        # Build SHAP explainer on the inner XGBoost model
        # (CalibratedClassifier wraps multiple models; use first estimator)
        inner_xgb = self.calibrated_model.calibrated_classifiers_[0].estimator
        bg_idx = np.random.choice(len(X_train), min(self.shap_bg_samples, len(X_train)), replace=False)
        self.shap_background = X_train[bg_idx]
        self.explainer = shap.TreeExplainer(inner_xgb, data=self.shap_background)
        logger.info("SHAP explainer initialized")

        return self

    # ── Prediction ────────────────────────────────────────────

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add failure probability columns to df."""
        feat_df = df.reindex(columns=FEATURES, fill_value=0.0).ffill()
        X = feat_df.values
        probs = self.calibrated_model.predict_proba(X)[:, 1]

        result = df.copy()
        result["failure_prob"] = probs.round(4)
        result["risk_level"] = [_prob_to_risk(p) for p in probs]

        # SHAP per-feature probabilities (decomposed)
        per_feat = self._shap_per_feature_probs(X, probs)
        for i, feat in enumerate(FEATURES):
            result[f"prob_{feat}"] = per_feat[:, i].round(4)

        return result

    def predict_single(self, features: dict) -> dict:
        """Full probability report for one cycle."""
        X = np.array([[features[f] for f in FEATURES]], dtype=np.float32)
        overall_prob = float(self.calibrated_model.predict_proba(X)[0, 1])
        per_feat = self._shap_per_feature_probs(X, np.array([overall_prob]))

        return {
            "overall_failure_prob": round(overall_prob, 4),
            "risk_level": _prob_to_risk(overall_prob),
            "per_feature": {
                f: round(float(per_feat[0, i]), 4)
                for i, f in enumerate(FEATURES)
            },
        }

    def _shap_per_feature_probs(
        self, X: np.ndarray, overall_probs: np.ndarray
    ) -> np.ndarray:
        """
        Decompose overall failure probability into per-feature contributions
        using SHAP magnitude attribution.

        Approach: each feature gets a fraction of the overall probability
        proportional to its |SHAP value| relative to the sum of |SHAP values|.
        This preserves interpretability: probabilities sum to overall_prob × n_features
        but each individual value answers "how much does this feature drive failure risk?".

        Result shape: (n_samples, n_features)
        """
        try:
            shap_values = self.explainer.shap_values(X)
            if isinstance(shap_values, list):
                shap_values = shap_values[1]   # class 1 (anomaly/failure)
        except Exception:
            # Fallback: uniform attribution across features
            return np.tile(overall_probs[:, None], (1, len(FEATURES))).astype(np.float32)

        magnitudes = np.abs(shap_values)                              # (n, f)
        total = magnitudes.sum(axis=1, keepdims=True) + 1e-8
        fractions = magnitudes / total                                 # normalized weights

        # Scale by overall probability: high-prob + high-SHAP = high per-feature risk
        per_feat = fractions * overall_probs[:, None]
        # Amplify so individual values are meaningful (max contribution gets full prob)
        max_frac = fractions.max(axis=1, keepdims=True) + 1e-8
        per_feat = np.clip(per_feat / max_frac, 0.0, 1.0)
        return per_feat.astype(np.float32)

    # ── ASCII Visualization ───────────────────────────────────

    @staticmethod
    def format_prob_bars(per_feature_probs: dict) -> str:
        """
        Format per-feature probabilities as ASCII bar chart for Telegram bot.

        Vibración   ████████░░  87%  🔴 HIGH
        Temp husillo████░░░░░░  43%  🟡 MEDIUM
        """
        labels = {
            "vibration_mm_s": "Vibration   ",
            "spindle_temp_c": "Spndl Temp  ",
            "dim_deviation_um": "Dim Dev     ",
            "cutting_force_n": "Cut Force   ",
            "servo_current_a": "Servo Curr  ",
            "energy_kwh": "Energy      ",
        }
        # Emoji icons for Telegram (UTF-8 safe); ASCII fallback for terminal
        icons_emoji = {"Critical": "\U0001f534", "High": "\U0001f534", "Medium": "\U0001f7e1", "Low": "\U0001f7e2"}
        icons_ascii = {"Critical": "[!!]", "High": "[!!]", "Medium": "[ !]", "Low": "[ok]"}

        lines = []
        for feat, label in labels.items():
            prob = per_feature_probs.get(feat, 0.0)
            filled = round(prob * 10)
            bar_emoji = "█" * filled + "░" * (10 - filled)
            bar_ascii = "#" * filled + "-" * (10 - filled)
            risk = _prob_to_risk(prob)
            # Return emoji version; caller can ASCII-encode if needed
            icon = icons_emoji[risk]
            lines.append(f"{label}{bar_emoji}  {round(prob*100):3d}%  {icon} {risk.upper()}")
        return "\n".join(lines)

    # ── Persistence ───────────────────────────────────────────

    def save(self, path: Optional[Path] = None) -> Path:
        path = path or _MODELS_DIR / "failure_prob"
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        joblib.dump(self.calibrated_model, path / "calibrated_xgb.pkl")
        joblib.dump(self.explainer, path / "shap_explainer.pkl")
        joblib.dump(
            {"base_probability": self.base_probability,
             "shap_background": self.shap_background},
            path / "meta.pkl",
        )
        logger.info(f"FailureProbabilityModel saved to {path}")
        return path

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "FailureProbabilityModel":
        path = path or _MODELS_DIR / "failure_prob"
        path = Path(path)

        model = cls()
        model.calibrated_model = joblib.load(path / "calibrated_xgb.pkl")
        model.explainer = joblib.load(path / "shap_explainer.pkl")
        meta = joblib.load(path / "meta.pkl")
        model.base_probability = meta["base_probability"]
        model.shap_background = meta["shap_background"]
        logger.info(f"FailureProbabilityModel loaded from {path}")
        return model


# ─── Quick smoke test ────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

    df = pd.read_csv("data/historical/cnc_historical.csv")
    model = FailureProbabilityModel()
    model.fit(df)

    result = model.predict(df)
    print("\n=== Risk Distribution ===")
    print(result.groupby(["machine_id", "risk_level"])["failure_prob"].agg(["count", "mean"]).round(3))

    print("\n=== Sample ASCII bars for an anomalous cycle ===")
    sample = result[result["is_anomaly"] == 1].iloc[0]
    per_feat = {f: float(sample[f"prob_{f}"]) for f in FEATURES}
    bars = FailureProbabilityModel.format_prob_bars(per_feat)
    print(bars.encode("ascii", errors="replace").decode("ascii"))

    model.save()
    print("\nModel saved.")
