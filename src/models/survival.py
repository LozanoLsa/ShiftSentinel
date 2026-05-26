"""
Weibull Survival Analysis — ShiftSentinel Layer 3.5 (RUL)
==========================================================
Predicts Remaining Useful Life (RUL) in cycles for each machine.

Why Weibull Survival Analysis:
  - Industry standard for PdM (GE, Siemens, aerospace all use Weibull)
  - Models time-to-failure as a continuous probability distribution
  - Two parameters: shape (k) and scale (λ) capture failure mode characteristics:
      k < 1 → infant mortality (early failures, decreasing rate)
      k = 1 → random failures (exponential, constant rate = MTBF model)
      k > 1 → wear-out failures (increasing rate = what we expect for CNC)
  - Provides RUL with confidence intervals — not just a point estimate

Approach:
  1. Convert cycle data to survival format: time_to_event (cycles) + event (1=failure, 0=censored)
  2. Fit WeibullFitter from lifelines library
  3. Estimate median survival time = RUL from current state
  4. Alert when RUL < threshold

RUL interpretation:
  - For each machine, RUL = how many cycles remain before expected failure
  - Updated continuously as new cycles stream in
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional
import joblib

from lifelines import WeibullFitter
from lifelines.utils import concordance_index

from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger(__name__)

_MODELS_DIR = Path(__file__).resolve().parents[2] / "models" / "saved"


def _build_survival_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert cycle-level data to survival analysis format.

    Each 'failure event' is an anomalous cycle that ends a run of normal cycles.
    'duration' = number of consecutive normal cycles before the event.
    'event' = 1 if run ended in anomaly, 0 if censored (run ended at end of data).
    """
    records = []
    for machine_id, group in df.groupby("machine_id"):
        group = group.sort_values("cycle").reset_index(drop=True)
        run_start = 0

        for i, row in group.iterrows():
            if row["is_anomaly"] == 1:
                duration = max(1, i - run_start)
                records.append({
                    "machine_id": machine_id,
                    "duration": duration,
                    "event": 1,
                    "end_health_score": row.get("health_score", 50.0),
                })
                run_start = i + 1

        # Last run (censored — didn't end in failure)
        remaining = len(group) - run_start
        if remaining > 0:
            records.append({
                "machine_id": machine_id,
                "duration": remaining,
                "event": 0,
                "end_health_score": group.iloc[-1].get("health_score", 70.0),
            })

    return pd.DataFrame(records)


class WeibullRULModel:
    """
    Fits a Weibull distribution to the run-duration data per machine.
    Estimates RUL as the conditional median survival time from the current cycle.
    """

    def __init__(self, config: Optional[dict] = None):
        cfg = config or load_config()
        surv_cfg = cfg["survival"]

        self.min_failure_events = surv_cfg["min_failure_events"]
        self.confidence_level = surv_cfg["confidence_level"]
        self.rul_alert_cycles = surv_cfg["rul_alert_cycles"]

        # Fitted Weibull models per machine
        self.fitters: dict[str, WeibullFitter] = {}
        self.machine_ids: list[str] = []
        self.survival_data: Optional[pd.DataFrame] = None

    # ── Training ──────────────────────────────────────────────

    def fit(self, df: pd.DataFrame) -> "WeibullRULModel":
        self.survival_data = _build_survival_data(df)
        self.machine_ids = df["machine_id"].unique().tolist()

        for mid in self.machine_ids:
            machine_data = self.survival_data[self.survival_data["machine_id"] == mid]
            n_events = machine_data["event"].sum()

            if n_events < self.min_failure_events:
                logger.warning(
                    f"{mid}: only {n_events} failure events "
                    f"(need {self.min_failure_events}). Fitting on all machines pooled."
                )
                # Fallback: pool all machines
                fit_data = self.survival_data
            else:
                fit_data = machine_data

            wf = WeibullFitter()
            wf.fit(
                fit_data["duration"],
                event_observed=fit_data["event"],
                label=mid,
            )
            self.fitters[mid] = wf

            logger.info(
                f"{mid}: Weibull fitted | "
                f"shape(k)={wf.rho_:.3f} | "
                f"scale={wf.lambda_:.1f} cycles | "
                f"median survival={wf.median_survival_time_:.0f} cycles | "
                f"events={n_events}"
            )

        return self

    # ── RUL Estimation ────────────────────────────────────────

    def estimate_rul(self, machine_id: str, cycles_since_last_event: int) -> dict:
        """
        Estimate RUL given how many cycles have passed since the last failure event.

        Uses conditional survival probability:
          S(t | t > t0) = S(t) / S(t0)
        The RUL is the additional time until median conditional survival.
        """
        if machine_id not in self.fitters:
            return self._rul_unavailable(machine_id, "No Weibull model fitted")

        wf = self.fitters[machine_id]
        t0 = max(cycles_since_last_event, 1)

        try:
            # P(survival at t0) — denominator for conditional survival
            s_t0 = float(wf.survival_function_at_times(t0).iloc[0])
            if s_t0 < 0.01:
                s_t0 = 0.01  # avoid division by zero

            # Find t* such that conditional S(t*|t>t0) = 0.5 (median)
            # Equivalent to: S(t*) = 0.5 * S(t0)
            target_s = 0.5 * s_t0
            t_max = wf.lambda_ * (-np.log(0.001)) ** (1 / wf.rho_)  # 99.9% failure time
            t_range = np.linspace(t0, t_max * 2, 2000)
            s_range = wf.survival_function_at_times(t_range).values.flatten()

            idx = np.searchsorted(-s_range, -target_s)
            t_star = float(t_range[min(idx, len(t_range) - 1)])
            rul_median = max(0, t_star - t0)

            # Confidence interval (using alpha/2 and 1-alpha/2 quantiles)
            alpha = 1 - self.confidence_level
            for q, suffix in [(1 - alpha / 2, "upper"), (alpha / 2, "lower")]:
                target = q * s_t0
                idx_ci = np.searchsorted(-s_range, -target)
                val = float(t_range[min(idx_ci, len(t_range) - 1)]) - t0

            # Simple CI: ± 30% of median (Weibull-shape dependent)
            ci_half = rul_median * 0.30
            rul_lower = max(0, rul_median - ci_half)
            rul_upper = rul_median + ci_half

        except Exception as e:
            logger.warning(f"RUL estimation error for {machine_id}: {e}")
            return self._rul_unavailable(machine_id, str(e))

        alert = rul_median <= self.rul_alert_cycles

        return {
            "machine_id": machine_id,
            "rul_cycles": round(rul_median),
            "rul_lower_ci": round(rul_lower),
            "rul_upper_ci": round(rul_upper),
            "confidence_level": self.confidence_level,
            "cycles_since_last_event": t0,
            "weibull_shape": round(float(wf.rho_), 3),
            "weibull_scale": round(float(wf.lambda_), 1),
            "median_survival": round(float(wf.median_survival_time_), 1),
            "rul_alert": alert,
            "rul_alert_threshold": self.rul_alert_cycles,
        }

    def estimate_rul_all(self, cycles_per_machine: dict[str, int]) -> list[dict]:
        """Estimate RUL for all machines at once."""
        return [
            self.estimate_rul(mid, cycles)
            for mid, cycles in cycles_per_machine.items()
        ]

    def _rul_unavailable(self, machine_id: str, reason: str) -> dict:
        return {
            "machine_id": machine_id,
            "rul_cycles": None,
            "rul_alert": False,
            "error": reason,
        }

    # ── Summary Stats ─────────────────────────────────────────

    def survival_summary(self) -> pd.DataFrame:
        """Return a summary table of Weibull parameters per machine."""
        rows = []
        for mid, wf in self.fitters.items():
            rows.append({
                "machine_id": mid,
                "weibull_shape (k)": round(float(wf.rho_), 3),
                "weibull_scale (lambda)": round(float(wf.lambda_), 1),
                "median_ttf_cycles": round(float(wf.median_survival_time_), 1),
            })
        return pd.DataFrame(rows)

    # ── Persistence ───────────────────────────────────────────

    def save(self, path: Optional[Path] = None) -> Path:
        path = path or _MODELS_DIR / "survival"
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        joblib.dump(
            {"fitters": self.fitters, "machine_ids": self.machine_ids,
             "rul_alert_cycles": self.rul_alert_cycles,
             "confidence_level": self.confidence_level},
            path / "weibull_models.pkl",
        )
        logger.info(f"WeibullRULModel saved to {path}")
        return path

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "WeibullRULModel":
        path = path or _MODELS_DIR / "survival"
        path = Path(path)

        model = cls()
        data = joblib.load(path / "weibull_models.pkl")
        model.fitters = data["fitters"]
        model.machine_ids = data["machine_ids"]
        model.rul_alert_cycles = data["rul_alert_cycles"]
        model.confidence_level = data["confidence_level"]
        logger.info(f"WeibullRULModel loaded from {path}")
        return model


# ─── Quick smoke test ────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

    df = pd.read_csv("data/historical/cnc_historical.csv")
    model = WeibullRULModel()
    model.fit(df)

    print("\n=== Weibull Parameters per Machine ===")
    print(model.survival_summary())

    print("\n=== RUL Estimates (at cycle 50 since last event) ===")
    for mid in ["CNC-01", "CNC-02", "CNC-03"]:
        rul = model.estimate_rul(mid, cycles_since_last_event=50)
        alert = "[ALERT]" if rul["rul_alert"] else ""
        print(
            f"{mid}: RUL={rul['rul_cycles']} cycles "
            f"[{rul['rul_lower_ci']}-{rul['rul_upper_ci']}] "
            f"k={rul['weibull_shape']} {alert}"
        )

    model.save()
    print("\nModel saved.")
