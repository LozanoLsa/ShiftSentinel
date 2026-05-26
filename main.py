"""
ShiftSentinel — Main Entrypoint
================================
Usage:
  python main.py               # Run bot with live streaming
  python main.py --demo        # Run at x10 speed (demo mode)
  python main.py --train       # Re-train all models from scratch
  python main.py --generate    # Generate fresh historical data only
  python main.py --test        # Smoke test all models without bot
"""

import argparse
import asyncio
import sys
from pathlib import Path

# Ensure src is importable from project root
sys.path.insert(0, str(Path(__file__).parent))


def run_bot(demo: bool = False) -> None:
    """Start the Telegram bot with all ML models loaded."""
    from src.bot.scheduler import run_bot as _run_bot
    try:
        asyncio.run(_run_bot(demo_mode=demo))
    except KeyboardInterrupt:
        print("\nShiftSentinel stopped.")
    except Exception as e:
        print(f"\nError: {e}")
        raise


def train_all() -> None:
    """Re-train all models from scratch using the latest historical data."""
    import pandas as pd
    from src.simulator.cnc_generator import CNCDataGenerator
    from src.models.health_index import HealthIndexModel
    from src.models.anomaly import AnomalyDetector
    from src.models.failure_prob import FailureProbabilityModel
    from src.models.survival import WeibullRULModel
    from src.models.prescriptive import PrescriptiveEngine

    print("[1/6] Loading historical fleet dataset...")
    gen = CNCDataGenerator()
    df = gen.generate_historical(
        n_cycles=6000,
        save_path=Path("data/historical/cnc_historical.csv"),
    )

    print(f"[2/6] Training VAE Health Index ({len(df)} cycles)...")
    health = HealthIndexModel()
    health.fit(df)
    health.save()

    print("[3/6] Training Ensemble Anomaly Detector...")
    anomaly = AnomalyDetector()
    anomaly.fit(df)
    anomaly.save()

    print("[4/6] Training XGBoost Failure Probability (SHAP)...")
    failure = FailureProbabilityModel()
    failure.fit(df)
    failure.save()

    print("[5/6] Training Weibull Survival Analysis (RUL)...")
    survival = WeibullRULModel()
    survival.fit(df)
    survival.save()

    print("[6/6] Training DQN Prescriptive Engine...")
    prescriptive = PrescriptiveEngine()
    prescriptive.train()
    prescriptive.save()

    print("\n✓ All models trained and saved to models/saved/")


def generate_data(n_cycles: int = 6000) -> None:
    """Prepare historical dataset for model training."""
    from src.simulator.cnc_generator import CNCDataGenerator
    gen = CNCDataGenerator()
    df = gen.generate_historical(
        n_cycles=n_cycles,
        save_path=Path("data/historical/cnc_historical.csv"),
    )
    print(f"Dataset ready: {len(df)} cycles | Anomaly rate: {df['is_anomaly'].mean()*100:.1f}%")
    print(f"Saved to: data/historical/cnc_historical.csv")


def smoke_test() -> None:
    """Test all models without starting the bot."""
    import pandas as pd
    from src.simulator.cnc_generator import CNCDataGenerator
    from src.models.health_index import HealthIndexModel
    from src.models.anomaly import AnomalyDetector
    from src.models.failure_prob import FailureProbabilityModel
    from src.models.survival import WeibullRULModel
    from src.models.prescriptive import PrescriptiveEngine

    print("=" * 60)
    print("ShiftSentinel — System Smoke Test")
    print("=" * 60)

    # 1. Simulator
    print("\n[Simulator] Generating 300 cycles...")
    gen = CNCDataGenerator()
    df = gen.generate_historical(n_cycles=300)
    print(f"  OK — {len(df)} cycles | anomaly rate: {df['is_anomaly'].mean()*100:.1f}%")

    # 2. Single cycle through full pipeline
    cycle = df.iloc[-1].to_dict()
    cycle["is_anomaly"] = 0  # force normal for scoring
    print(f"\n[Pipeline] Processing cycle: machine={cycle['machine_id']}, vibration={cycle['vibration_mm_s']:.2f}")

    health = HealthIndexModel.load()
    row = pd.DataFrame([cycle])
    scored = health.score(row)
    hs = float(scored["health_score"].iloc[0])
    label = scored["health_label"].iloc[0]
    print(f"  Layer 1 VAE Health: {hs:.1f} ({label})")

    sensor_feats = ["vibration_mm_s","spindle_temp_c","dim_deviation_um",
                    "cutting_force_n","servo_current_a","energy_kwh"]
    anomaly = AnomalyDetector.load()
    features = {f: cycle[f] for f in sensor_feats}
    anom_result = anomaly.predict_single(features)
    print(f"  Layer 2 Anomaly: {anom_result['is_anomaly']} (score={anom_result['anomaly_score']:.2f})")

    failure = FailureProbabilityModel.load()
    # Failure model uses sensor features + degradation_level
    failure_features = {f: cycle[f] for f in sensor_feats}
    failure_features["degradation_level"] = cycle.get("degradation_level", 0.0)
    prob_result = failure.predict_single(failure_features)
    print(f"  Layer 3 Failure prob: {prob_result['overall_failure_prob']*100:.0f}% ({prob_result['risk_level']})")

    survival = WeibullRULModel.load()
    rul = survival.estimate_rul(cycle["machine_id"], cycles_since_last_event=30)
    print(f"  Layer 3.5 RUL: {rul.get('rul_cycles', 'N/A')} cycles")

    engine = PrescriptiveEngine.load()
    prescription = engine.prescribe({
        "machine_id": cycle["machine_id"],
        "health_score": hs,
        "failure_prob": prob_result["overall_failure_prob"],
        "rul_cycles": rul.get("rul_cycles"),
        "per_feature_probs": prob_result["per_feature"],
        "degradation_level": cycle.get("degradation_level", 0),
    })
    print(f"  Layer 4 Prescription: {prescription['action']} | {prescription['urgency']}")
    print(f"  Cost if ignored 30d: ${prescription['cost_if_ignored_30d']:,.0f}")

    print("\nAll systems operational [OK]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ShiftSentinel — Prescriptive Maintenance Bot")
    parser.add_argument("--demo", action="store_true", help="Run bot in demo mode (x10 speed)")
    parser.add_argument("--train", action="store_true", help="Re-train all models from scratch")
    parser.add_argument("--generate", action="store_true", help="Generate historical data only")
    parser.add_argument("--test", action="store_true", help="Smoke test all models")
    parser.add_argument("--cycles", type=int, default=6000, help="Cycles for --generate")
    args = parser.parse_args()

    if args.train:
        train_all()
    elif args.generate:
        generate_data(args.cycles)
    elif args.test:
        smoke_test()
    else:
        run_bot(demo=args.demo)
