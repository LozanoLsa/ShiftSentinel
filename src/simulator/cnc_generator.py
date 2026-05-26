"""
CNC Data Simulator — ShiftSentinel
===================================
Generates realistic CNC machining cycle data for 3 machines with:
  - 6 features: 3 from real dataset + 3 physically-correlated synthetics
  - Progressive degradation (drift) per machine at different rates
  - Controlled anomaly injection based on MTBF
  - Gaussian noise calibrated per parameter
  - Demo mode (x10 speed) for live bot demonstrations

Physical feature correlations (domain knowledge):
  cutting_force ∝ vibration  (chatter → force spikes)
  servo_current ∝ cutting_force  (motor load)
  energy_kwh ∝ servo_current  (power = current × voltage × time)
"""

from __future__ import annotations

import time
import random
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from pathlib import Path
from typing import Generator, Optional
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


@dataclass
class MachineProfile:
    """Baseline statistics derived from the real CNC_data.csv dataset."""
    machine_id: str
    degradation_rate: float          # drift added per 100 cycles

    # Baselines from real dataset (computed in EDA)
    vibration_base: float = 2.78
    spindle_temp_base: float = 46.10
    dim_deviation_base: float = 8.42

    # Synthetic baselines (domain knowledge)
    cutting_force_base: float = 850.0
    servo_current_base: float = 4.2
    energy_base: float = 0.85

    # Degradation state (mutated during simulation)
    cycles_run: int = 0
    current_degradation: float = 0.0
    in_anomaly_burst: bool = False
    anomaly_cycles_remaining: int = 0
    time_since_last_anomaly: int = 0

    # Anomaly profile from DBSCAN project #16:
    # vibration +59%, spindle_temp +19%, dim_deviation +44%
    anomaly_multipliers: dict = field(default_factory=lambda: {
        "vibration_mm_s": 1.59,
        "spindle_temp_c": 1.19,
        "dim_deviation_um": 1.44,
        "cutting_force_n": 1.45,
        "servo_current_a": 1.30,
        "energy_kwh": 1.25,
    })


class CNCDataGenerator:
    """
    Streaming generator for CNC cycle data.

    Usage:
        gen = CNCDataGenerator()
        for cycle in gen.stream(machine_id="CNC-01"):
            print(cycle)   # dict with all 6 features + metadata

    Or generate a full historical batch:
        df = gen.generate_historical(n_cycles=5000)
    """

    def __init__(self, config: Optional[dict] = None):
        self.cfg = config or load_config()
        sim_cfg = self.cfg["simulator"]

        self.machine_ids: list[str] = sim_cfg["machine_ids"]
        self.cycles_per_hour: int = sim_cfg["cycles_per_hour"]
        self.demo_speedup: int = sim_cfg["demo_speedup"]
        self.mtbf_cycles: int = sim_cfg["mtbf_cycles"]
        self.anomaly_prob: float = sim_cfg["anomaly_probability"]
        self.anomaly_severity: float = sim_cfg["anomaly_severity"]
        self.noise_levels: dict = sim_cfg["noise_levels"]
        self.synth_cfg: dict = sim_cfg["sensor_features"]
        self.deg_rates: dict = sim_cfg["degradation_rates"]

        rng_seed = sim_cfg.get("random_seed", 42)
        self.rng = np.random.default_rng(rng_seed)

        self.machines: dict[str, MachineProfile] = {
            mid: MachineProfile(
                machine_id=mid,
                # Config values are "per 100 cycles" — divide for per-cycle rate
                degradation_rate=self.deg_rates.get(mid, 0.003) / 100.0,
            )
            for mid in self.machine_ids
        }

    # ─── Core cycle generation ────────────────────────────────

    def _generate_cycle(self, machine: MachineProfile) -> dict:
        """Generate one machining cycle for a machine."""
        machine.cycles_run += 1
        machine.time_since_last_anomaly += 1

        # Advance degradation
        machine.current_degradation += machine.degradation_rate

        # Decide if this cycle is anomalous
        is_anomaly = self._should_inject_anomaly(machine)

        # Base values with degradation drift
        deg = machine.current_degradation
        vib = machine.vibration_base * (1 + deg)
        temp = machine.spindle_temp_base * (1 + deg * 0.4)
        dev = machine.dim_deviation_base * (1 + deg * 0.6)

        # Apply anomaly multipliers (weighted by severity)
        if is_anomaly:
            mult = machine.anomaly_multipliers
            severity = self.anomaly_severity * self.rng.uniform(0.8, 1.2)
            vib *= 1 + (mult["vibration_mm_s"] - 1) * severity
            temp *= 1 + (mult["spindle_temp_c"] - 1) * severity
            dev *= 1 + (mult["dim_deviation_um"] - 1) * severity
            machine.time_since_last_anomaly = 0

        # Add Gaussian noise
        vib += self.rng.normal(0, vib * self.noise_levels["vibration_mm_s"])
        temp += self.rng.normal(0, temp * self.noise_levels["spindle_temp_c"])
        dev += self.rng.normal(0, dev * self.noise_levels["dim_deviation_um"])

        # Synthesize remaining 3 features from physics
        sc = self.synth_cfg
        force = (
            sc["cutting_force_n"]["base"]
            + sc["cutting_force_n"]["vibration_coeff"] * vib
            + self.rng.normal(0, sc["cutting_force_n"]["base"] * self.noise_levels["cutting_force_n"])
        )
        if is_anomaly:
            force *= 1 + (machine.anomaly_multipliers["cutting_force_n"] - 1) * self.anomaly_severity

        current = (
            sc["servo_current_a"]["base"]
            + sc["servo_current_a"]["force_coeff"] * force
            + self.rng.normal(0, sc["servo_current_a"]["base"] * self.noise_levels["servo_current_a"])
        )
        energy = (
            sc["energy_kwh"]["base"]
            + sc["energy_kwh"]["current_coeff"] * current
            + self.rng.normal(0, sc["energy_kwh"]["base"] * self.noise_levels["energy_kwh"])
        )

        # Clip to physically plausible ranges
        vib = float(np.clip(vib, 0.5, 15.0))
        temp = float(np.clip(temp, 30.0, 120.0))
        dev = float(np.clip(dev, 2.0, 50.0))
        force = float(np.clip(force, 400.0, 2500.0))
        current = float(np.clip(current, 1.5, 12.0))
        energy = float(np.clip(energy, 0.3, 3.5))

        return {
            "machine_id": machine.machine_id,
            "cycle": machine.cycles_run,
            "vibration_mm_s": round(vib, 3),
            "spindle_temp_c": round(temp, 2),
            "dim_deviation_um": round(dev, 2),
            "cutting_force_n": round(force, 1),
            "servo_current_a": round(current, 3),
            "energy_kwh": round(energy, 4),
            "degradation_level": round(machine.current_degradation, 4),
            "is_anomaly": int(is_anomaly),
        }

    def _should_inject_anomaly(self, machine: MachineProfile) -> bool:
        """
        Per-cycle anomaly probability scales with degradation.
        Base rate matches the 8% observed in the real DBSCAN dataset.
        Minimum gap between anomalies prevents unrealistic bursts.
        """
        if machine.time_since_last_anomaly < 5:
            return False

        # Probability increases as machine degrades (more wear = more anomalies)
        prob = self.anomaly_prob * (1 + machine.current_degradation * 3.0)
        prob = min(prob, 0.30)   # hard cap at 30%

        return bool(self.rng.random() < prob)

    # ─── Streaming mode ──────────────────────────────────────

    def stream(
        self,
        machine_id: str,
        demo_mode: bool = False,
        max_cycles: Optional[int] = None,
    ) -> Generator[dict, None, None]:
        """
        Yield one cycle at a time, sleeping to simulate real time.
        demo_mode=True speeds up by demo_speedup factor.
        """
        if machine_id not in self.machines:
            raise ValueError(f"Unknown machine: {machine_id}. Valid: {self.machine_ids}")

        machine = self.machines[machine_id]
        sleep_base = 3600.0 / self.cycles_per_hour  # seconds per cycle
        if demo_mode:
            sleep_base /= self.demo_speedup

        logger.info(f"Starting stream for {machine_id} (demo={demo_mode})")
        cycle_count = 0

        while True:
            cycle = self._generate_cycle(machine)
            yield cycle
            cycle_count += 1

            if max_cycles and cycle_count >= max_cycles:
                break

            time.sleep(sleep_base)

    # ─── Batch / historical mode ─────────────────────────────

    def generate_historical(
        self,
        n_cycles: int = 2000,
        include_all_machines: bool = True,
        save_path: Optional[Path] = None,
    ) -> pd.DataFrame:
        """
        Generate a full historical dataset without sleep delays.
        Useful for model training and notebook EDA.
        """
        records = []

        if include_all_machines:
            per_machine = n_cycles // len(self.machine_ids)
            for mid in self.machine_ids:
                machine = self.machines[mid]
                for _ in range(per_machine):
                    records.append(self._generate_cycle(machine))
        else:
            machine = self.machines[self.machine_ids[0]]
            for _ in range(n_cycles):
                records.append(self._generate_cycle(machine))

        df = pd.DataFrame(records)

        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(save_path, index=False)
            logger.info(f"Saved {len(df)} cycles to {save_path}")

        anomaly_pct = df["is_anomaly"].mean() * 100
        logger.info(
            f"Generated {len(df)} cycles | "
            f"Anomaly rate: {anomaly_pct:.1f}% | "
            f"Machines: {df['machine_id'].unique().tolist()}"
        )
        return df

    def reset_machine(self, machine_id: str) -> None:
        """Reset a machine's degradation state (simulate maintenance)."""
        m = self.machines[machine_id]
        m.cycles_run = 0
        m.current_degradation = 0.0
        m.time_since_last_anomaly = 0
        logger.info(f"{machine_id} state reset (maintenance performed)")

    def get_machine_state(self, machine_id: str) -> dict:
        """Return current degradation state summary."""
        m = self.machines[machine_id]
        return {
            "machine_id": machine_id,
            "cycles_run": m.cycles_run,
            "degradation_level": round(m.current_degradation, 4),
            "time_since_last_anomaly": m.time_since_last_anomaly,
        }


# ─── CLI Quick Test ──────────────────────────────────────────

if __name__ == "__main__":
    print("ShiftSentinel — CNC Data Generator\n")
    gen = CNCDataGenerator()

    # Generate historical data for all 3 machines
    root = Path(__file__).resolve().parents[2]
    out_path = root / "data" / "simulated" / "cnc_historical.csv"
    df = gen.generate_historical(n_cycles=6000, save_path=out_path)

    print(df.groupby("machine_id").agg(
        cycles=("cycle", "count"),
        anomaly_rate=("is_anomaly", "mean"),
        avg_vib=("vibration_mm_s", "mean"),
        avg_temp=("spindle_temp_c", "mean"),
        max_degradation=("degradation_level", "max"),
    ).round(3))
    print(f"\nSaved to: {out_path}")
