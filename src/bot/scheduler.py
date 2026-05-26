"""
ShiftSentinel Bot — Scheduler + Main Orchestrator
==================================================
python-telegram-bot v22 + PTB built-in JobQueue for scheduling.
Real-time CNC stream runs as a background asyncio task.

Setup:
  1. Copy .env.example → .env and fill TELEGRAM_TOKEN + TELEGRAM_CHAT_ID
  2. python main.py --demo   (x10 speed demo)
  3. python main.py          (real-time mode)
"""

from __future__ import annotations

import asyncio
from collections import deque, defaultdict
from datetime import datetime, time as dtime
from pathlib import Path
from typing import Optional
import time as _time

from telegram import Update, Bot
from telegram.ext import (
    Application, CommandHandler, MessageHandler,
    CallbackQueryHandler, ContextTypes, JobQueue,
    filters,
)
from telegram.constants import ParseMode

from src.simulator.cnc_generator import CNCDataGenerator
from src.models.health_index import HealthIndexModel
from src.models.anomaly import AnomalyDetector
from src.models.failure_prob import FailureProbabilityModel
from src.models.survival import WeibullRULModel
from src.models.prescriptive import PrescriptiveEngine
from src.bot.alerts import (
    format_morning_report,
    format_shift_change_report,
    format_anomaly_alert,
)
from src.bot.commands import (
    cmd_start, cmd_status, cmd_prob, cmd_parametros,
    cmd_tendencia, cmd_acciones, cmd_pareto, cmd_log_falla,
    cmd_reporte, cmd_ayuda,
    handle_text, handle_callback,
)
from src.utils.config import load_config, get_telegram_token, get_telegram_chat_id
from src.utils.logger import get_logger

logger = get_logger(__name__)

MODELS_DIR = Path(__file__).resolve().parents[2] / "models" / "saved"
SENSOR_FEATURES = [
    "vibration_mm_s", "spindle_temp_c", "dim_deviation_um",
    "cutting_force_n", "servo_current_a", "energy_kwh",
]
FAILURE_FEATURES = SENSOR_FEATURES + ["degradation_level"]

# EWMA smoothing factor for VAE health score (0.3 = responsive but not jumpy)
EWMA_ALPHA = 0.3

# Composite risk threshold: above this a real-time alert fires
# 0.65 = all 3 model layers must agree strongly (Recall=1.00, Precision~0.57)
COMPOSITE_ALERT_THRESHOLD = 0.65


# ─── ShiftSentinel Orchestrator ───────────────────────────────

class ShiftSentinelBot:
    """
    Holds all ML models + per-machine state cache.
    Shared with command handlers via context.bot_data["sentinel"].
    """

    def __init__(self, demo_mode: bool = False):
        self.cfg = load_config()
        self.demo_mode = demo_mode
        self.machine_ids: list[str] = self.cfg["simulator"]["machine_ids"]

        logger.info("Loading ML models...")
        self.health_model  = self._load_or_train(HealthIndexModel,  "health_index",  "vae_weights.pt")
        self.anomaly_model = self._load_or_train(AnomalyDetector,   "anomaly",       "isolation_forest.pkl")
        self.failure_model = self._load_or_train(FailureProbabilityModel, "failure_prob", "calibrated_xgb.pkl")
        self.survival_model = self._load_or_train(WeibullRULModel,  "survival",      "weibull_models.pkl")
        self.prescriptive  = self._load_or_train(PrescriptiveEngine,"prescriptive",  "dqn_policy.pt")
        logger.info("All models loaded.")

        # State cache — pre-populated with minimal keys so fleet view works immediately
        self._machine_state: dict[str, dict] = {
            mid: {
                "machine_id": mid,
                "health_score": 100.0,
                "health_label": "Starting...",
                "failure_prob": 0.0,
                "composite_risk": 0.0,
                "anomaly_score": 0.0,
                "anomaly_detected": False,
                "rul_cycles": None,
                "action": "IGNORE",
                "urgency": "Waiting for first cycle",
                "cost_if_ignored_30d": 0,
            }
            for mid in self.machine_ids
        }
        self._health_history: dict[str, deque] = {
            mid: deque(maxlen=1440) for mid in self.machine_ids
        }
        self._cr_history: dict[str, deque] = {
            mid: deque(maxlen=1440) for mid in self.machine_ids
        }
        self._cycles_since_last_event: dict[str, int] = defaultdict(int)
        self._last_anomaly_alert: dict[str, float] = defaultdict(float)
        # CR value captured when each alert fires — keeps Actions coherent during cooldown
        self._last_alert_cr: dict[str, float] = defaultdict(float)
        self._shift_anomalies: int = 0

        # EWMA state for health score smoothing (starts at 100 = brand new)
        self._health_smooth: dict[str, float] = {mid: 100.0 for mid in self.machine_ids}

        self.generator = CNCDataGenerator(self.cfg)

    def _load_or_train(self, cls, subfolder: str, sentinel_file: str):
        """Load model if saved, otherwise train and save."""
        path = MODELS_DIR / subfolder
        if (path / sentinel_file).exists():
            return cls.load(path)

        logger.info(f"Training {cls.__name__}...")
        import pandas as pd
        data_path = Path(__file__).resolve().parents[2] / "data" / "historical" / "cnc_historical.csv"
        if not data_path.exists():
            # Generate data first
            gen = CNCDataGenerator(self.cfg)
            df = gen.generate_historical(n_cycles=6000, save_path=data_path)
        else:
            df = pd.read_csv(data_path)

        if cls == PrescriptiveEngine:
            model = cls()
            model.train()
        else:
            model = cls()
            model.fit(df)
        model.save(path)
        return model

    # ── Pipeline ──────────────────────────────────────────────

    def process_cycle(self, cycle: dict) -> dict:
        import pandas as pd
        row = pd.DataFrame([cycle])
        mid = cycle["machine_id"]

        # ── L1: VAE Health Index ──────────────────────────────
        scored = self.health_model.score(row)
        raw_hs = float(scored["health_score"].iloc[0])

        # EWMA smoothing: damps VAE reconstruction variance cycle-to-cycle
        prev_smooth = self._health_smooth.get(mid, raw_hs)
        smooth_hs = EWMA_ALPHA * raw_hs + (1.0 - EWMA_ALPHA) * prev_smooth
        self._health_smooth[mid] = smooth_hs

        cycle["health_score"] = round(smooth_hs, 2)
        cycle["health_label"] = scored["health_label"].iloc[0]

        # ── L2: Ensemble Anomaly Detector ────────────────────
        anom = self.anomaly_model.predict_single(
            {f: cycle[f] for f in SENSOR_FEATURES}
        )
        cycle["anomaly_detected"] = anom["is_anomaly"]
        cycle["anomaly_score"]    = anom["anomaly_score"]
        cycle["contributing_features"] = anom["contributing_features"]

        if cycle["anomaly_detected"]:
            self._cycles_since_last_event[mid] = 0
            self._shift_anomalies += 1
        else:
            self._cycles_since_last_event[mid] += 1

        # ── L3: XGBoost Failure Probability ─────────────────
        # Pass all 7 features: 6 sensors + degradation_level
        prob = self.failure_model.predict_single(
            {f: cycle[f] for f in FAILURE_FEATURES}
        )
        cycle["failure_prob"]      = prob["overall_failure_prob"]
        cycle["risk_level"]        = prob["risk_level"]
        cycle["per_feature_probs"] = prob["per_feature"]
        for f in SENSOR_FEATURES:
            cycle[f"prob_{f}"] = prob["per_feature"].get(f, 0.0)

        # ── Composite Risk Signal ────────────────────────────
        # Unifies all three model signals into one consistent score.
        # This is what drives alerts AND what status displays — no contradiction.
        health_risk = max(0.0, 1.0 - cycle["health_score"] / 100.0)
        cycle["composite_risk"] = round(
            0.4 * cycle["failure_prob"]
            + 0.4 * cycle["anomaly_score"]
            + 0.2 * health_risk,
            4,
        )

        # ── L3.5: Weibull RUL ────────────────────────────────
        rul = self.survival_model.estimate_rul(mid, self._cycles_since_last_event[mid])
        cycle["rul_cycles"] = rul.get("rul_cycles")
        cycle["rul_alert"]  = rul.get("rul_alert", False)

        # ── L4: DQN Prescription ─────────────────────────────
        prescription = self.prescriptive.prescribe({
            "machine_id": mid,
            "health_score": cycle["health_score"],
            "failure_prob": cycle["failure_prob"],
            "rul_cycles": cycle["rul_cycles"],
            "per_feature_probs": {
                f: cycle["per_feature_probs"].get(f, 0) for f in SENSOR_FEATURES[:4]
            },
            "degradation_level": cycle.get("degradation_level", 0),
        })
        cycle["action"]              = prescription["action"]
        cycle["urgency"]             = prescription["urgency"]
        cycle["cost_if_ignored_30d"] = prescription["cost_if_ignored_30d"]

        # Update cache
        self._machine_state[mid] = cycle.copy()
        self._health_history[mid].append(cycle["health_score"])
        # Store (timestamp, cr_value) so the trend chart can show time range
        self._cr_history[mid].append((datetime.now(), cycle["composite_risk"]))
        return cycle

    # ── State access (used by command handlers) ───────────────

    def get_machine_state(self, machine_id: str) -> Optional[dict]:
        return self._machine_state.get(machine_id)

    def get_fleet_state(self) -> list[dict]:
        result = []
        for mid in self.machine_ids:
            state = self._machine_state.get(mid) or {}
            # Ensure machine_id is always present
            if "machine_id" not in state:
                state = {"machine_id": mid, "health_score": 100.0,
                         "health_label": "Starting...", "composite_risk": 0.0}
            result.append(state)
        return result

    def get_health_history(self, machine_id: str, n: int = 24) -> list[float]:
        return list(self._health_history.get(machine_id, deque()))[-n:]

    def get_cr_history(self, machine_id: str, n: int = 30) -> list[tuple]:
        """
        Return last n (timestamp, composite_risk) pairs for CR trend display.
        Each entry: (datetime, float 0.0-1.0)
        """
        return list(self._cr_history.get(machine_id, deque()))[-n:]

    def _cr_rule_action(self, machine_id: str) -> dict:
        """
        CR-threshold maintenance rule — matches COMPOSITE_ALERT_THRESHOLD.
        CR ≥ 0.65 → INSPECT (or REPLACE if RUL < 100)
        CR ≥ 0.35 → MONITOR
        CR < 0.35 → OK

        Within the alert cooldown window (15 min) we use the PEAK of the
        current CR and the CR captured when the last alert fired.  This
        prevents Actions from showing "OK" right after a spike: the snapshot
        may have dropped back to normal by the time the user taps Actions,
        but the recommendation should stay INSPECT until the cooldown expires.
        """
        state = self._machine_state.get(machine_id, {})
        cr    = state.get("composite_risk", 0.0)

        # Use peak(current, last-alert) while still inside the cooldown window
        cooldown         = self.cfg["telegram"]["anomaly_alert_cooldown"]
        time_since_alert = _time.time() - self._last_anomaly_alert[machine_id]
        if time_since_alert < cooldown:
            effective_cr = max(cr, self._last_alert_cr[machine_id])
        else:
            effective_cr = cr

        rul   = state.get("rul_cycles")
        cost  = state.get("cost_if_ignored_30d", 0)
        fp    = state.get("failure_prob", 0.0)
        anom  = state.get("anomaly_score", 0.0)
        hs    = state.get("health_score", 100.0)
        health_risk = max(0.0, 1.0 - hs / 100.0)

        if effective_cr >= 0.65:
            if rul is not None and rul < 100:
                action, urgency = "REPLACE", f"Before next shift — Life left: {rul} cycles"
            else:
                action, urgency = "INSPECT", "Within 24 hours"
        elif effective_cr >= 0.35:
            action, urgency = "MONITOR", "Monitor closely — next shift"
        else:
            action, urgency = "OK", "Operating normally"
            cost = 0

        return {
            "machine_id":          machine_id,
            "action":              action,
            "urgency":             urgency,
            "composite_risk":      effective_cr,
            "failure_prob":        fp,
            "anomaly_score":       anom,
            "health_risk":         health_risk,
            "cost_if_ignored_30d": cost,
            "rul_cycles":          rul,
        }

    def get_cr_prescriptions(self) -> list[dict]:
        """CR-based maintenance plan for all machines, sorted by CR descending."""
        return sorted(
            [self._cr_rule_action(mid) for mid in self.machine_ids],
            key=lambda x: x["composite_risk"],
            reverse=True,
        )

    def get_prescriptions(self) -> list[dict]:
        fleet_states = []
        for mid in self.machine_ids:
            s = self._machine_state.get(mid)
            if s:
                fleet_states.append({
                    "machine_id": mid,
                    "health_score": s.get("health_score", 70),
                    "failure_prob": s.get("failure_prob", 0.05),
                    "rul_cycles": s.get("rul_cycles"),
                    "per_feature_probs": s.get("per_feature_probs", {}),
                    "degradation_level": s.get("degradation_level", 0),
                })
        return self.prescriptive.prescribe_fleet(fleet_states)

    def should_alert_anomaly(self, machine_id: str) -> bool:
        cooldown = self.cfg["telegram"]["anomaly_alert_cooldown"]
        if _time.time() - self._last_anomaly_alert[machine_id] > cooldown:
            self._last_anomaly_alert[machine_id] = _time.time()
            return True
        return False

    def record_alert_cr(self, machine_id: str, cr: float) -> None:
        """
        Store the CR value when an alert fires.
        _cr_rule_action() uses this to keep Actions consistent during the
        cooldown window — a spike that triggered an alert won't disappear
        from the action plan just because the next cycle is normal.
        """
        self._last_alert_cr[machine_id] = cr

    def reset_shift_counters(self) -> None:
        self._shift_anomalies = 0


# ─── Scheduled Job Callbacks (PTB JobQueue) ──────────────────

async def job_morning_report(context: ContextTypes.DEFAULT_TYPE) -> None:
    sentinel: ShiftSentinelBot = context.bot_data["sentinel"]
    chat_id = get_telegram_chat_id()
    fleet = sentinel.get_fleet_state()
    prescriptions = sentinel.get_cr_prescriptions()
    pending  = sum(1 for p in prescriptions if p["action"] not in ("OK", "IGNORE"))
    exposure = sum(m.get("cost_if_ignored_30d", 0) for m in fleet)
    text = format_morning_report(fleet, pending, exposure)
    await context.bot.send_message(chat_id=chat_id, text=text, parse_mode=ParseMode.MARKDOWN_V2)
    logger.info("Morning report sent")


async def job_shift_change(context: ContextTypes.DEFAULT_TYPE) -> None:
    sentinel: ShiftSentinelBot = context.bot_data["sentinel"]
    chat_id = get_telegram_chat_id()
    shift_name = context.job.data.get("shift_name", "Shift")
    fleet = sentinel.get_fleet_state()
    prescriptions = sentinel.get_cr_prescriptions()
    top = next((p for p in prescriptions if p["action"] not in ("OK", "IGNORE")), None)
    text = format_shift_change_report(shift_name, fleet, sentinel._shift_anomalies, top)
    await context.bot.send_message(chat_id=chat_id, text=text, parse_mode=ParseMode.MARKDOWN_V2)
    sentinel.reset_shift_counters()
    logger.info(f"Shift change report sent: {shift_name}")


# ─── Real-time Stream (async task) ───────────────────────────

async def stream_machine(
    machine_id: str,
    sentinel: ShiftSentinelBot,
    bot: Bot,
    chat_id: str,
    demo_mode: bool,
) -> None:
    """Streams cycles for one machine and fires Telegram alerts."""
    cfg = sentinel.cfg
    cycles_per_hour = cfg["simulator"]["cycles_per_hour"]
    speedup = cfg["simulator"]["demo_speedup"] if demo_mode else 1
    sleep_sec = 3600.0 / cycles_per_hour / speedup

    machine = sentinel.generator.machines[machine_id]
    logger.info(f"Stream started: {machine_id} (demo={demo_mode}, interval={sleep_sec:.2f}s)")

    while True:
        try:
            cycle = sentinel.generator._generate_cycle(machine)
            enriched = sentinel.process_cycle(cycle)
        except Exception as exc:
            logger.error(f"process_cycle error [{machine_id}]: {exc}", exc_info=True)
            await asyncio.sleep(sleep_sec)
            continue

        mid = enriched["machine_id"]

        # Anomaly / risk alert — CR threshold; action from CR rules (not DQN)
        if enriched["composite_risk"] > COMPOSITE_ALERT_THRESHOLD and sentinel.should_alert_anomaly(mid):
            # Record spike CR first so _cr_rule_action reads it in the same call
            sentinel.record_alert_cr(mid, enriched["composite_risk"])
            cr_action = sentinel._cr_rule_action(mid)
            text = format_anomaly_alert(
                machine_id=mid,
                cycle=enriched["cycle"],
                health_score=enriched["health_score"],
                composite_risk=enriched["composite_risk"],
                feature_probs=enriched["per_feature_probs"],
                action=cr_action["urgency"],
                cost_30d=enriched.get("cost_if_ignored_30d", 0),
            )
            try:
                await bot.send_message(chat_id=chat_id, text=text, parse_mode=ParseMode.MARKDOWN_V2)
            except Exception as e:
                logger.warning(f"Alert send error: {e}")

        await asyncio.sleep(sleep_sec)


# ─── Build & Run Application ─────────────────────────────────

async def run_bot(demo_mode: bool = False) -> None:
    token   = get_telegram_token()
    chat_id = get_telegram_chat_id()
    cfg     = load_config()

    sentinel = ShiftSentinelBot(demo_mode=demo_mode)

    app = (
        Application.builder()
        .token(token)
        .build()
    )
    app.bot_data["sentinel"] = sentinel

    # Global error handler — logs all unhandled exceptions in handlers
    async def _error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
        logger.error("Unhandled exception in handler", exc_info=context.error)

    app.add_error_handler(_error_handler)

    # Register command handlers (typed commands still work)
    for cmd, handler in [
        ("start",      cmd_start),
        ("status",     cmd_status),
        ("prob",       cmd_prob),
        ("parametros", cmd_parametros),
        ("tendencia",  cmd_tendencia),
        ("acciones",   cmd_acciones),
        ("pareto",     cmd_pareto),
        ("log_falla",  cmd_log_falla),
        ("reporte",    cmd_reporte),
        ("ayuda",      cmd_ayuda),
    ]:
        app.add_handler(CommandHandler(cmd, handler))

    # Button handlers (keyboard buttons + inline button presses)
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    app.add_handler(CallbackQueryHandler(handle_callback))

    # Schedule reports using PTB JobQueue
    jq: JobQueue = app.job_queue
    morning = cfg["telegram"]["morning_report_time"].split(":")
    jq.run_daily(
        job_morning_report,
        time=dtime(int(morning[0]), int(morning[1])),
        name="morning_report",
    )
    for shift_time_str, shift_name in zip(
        cfg["telegram"]["shift_change_times"], ["Afternoon", "Night"]
    ):
        h, m = shift_time_str.split(":")
        jq.run_daily(
            job_shift_change,
            time=dtime(int(h), int(m)),
            name=f"shift_{shift_name.lower()}",
            data={"shift_name": shift_name},
        )

    async with app:
        await app.initialize()
        await app.start()
        await app.updater.start_polling(drop_pending_updates=True)

        # Start CNC stream tasks for each machine
        stream_tasks = [
            asyncio.create_task(
                stream_machine(mid, sentinel, app.bot, chat_id, demo_mode)
            )
            for mid in sentinel.machine_ids
        ]

        # Send startup notification
        try:
            mode_label = "DEMO ×10" if demo_mode else "LIVE"
            await app.bot.send_message(
                chat_id=chat_id,
                text=(
                    f"\U0001f7e2 *ShiftSentinel Online* \\— Mode: `{mode_label}`\n\n"
                    f"Monitoring *3 machines*\n"
                    f"Send /start to see available commands\\."
                ),
                parse_mode=ParseMode.MARKDOWN_V2,
            )
        except Exception as e:
            logger.warning(f"Startup message error: {e}")

        logger.info(f"ShiftSentinel running | demo={demo_mode} | machines={sentinel.machine_ids}")

        try:
            # Keep running until Ctrl+C
            await asyncio.gather(*stream_tasks)
        except asyncio.CancelledError:
            pass
        finally:
            for t in stream_tasks:
                t.cancel()
            await app.updater.stop()
            await app.stop()
            await app.shutdown()


# ─── send_morning_report helper (used by /reporte command) ───

async def send_morning_report(
    context: ContextTypes.DEFAULT_TYPE,
    sentinel: ShiftSentinelBot,
) -> None:
    chat_id = get_telegram_chat_id()
    fleet = sentinel.get_fleet_state()
    prescriptions = sentinel.get_cr_prescriptions()
    pending  = sum(1 for p in prescriptions if p["action"] not in ("OK", "IGNORE"))
    exposure = sum(m.get("cost_if_ignored_30d", 0) for m in fleet)
    text = format_morning_report(fleet, pending, exposure)
    await context.bot.send_message(chat_id=chat_id, text=text, parse_mode=ParseMode.MARKDOWN_V2)
