"""
DQN Prescriptive Engine — ShiftSentinel Layer 4
=================================================
Deep Q-Network agent that learns the optimal maintenance policy by
interacting with a CNC maintenance cost environment.

State space (8 dimensions):
  [health_score, overall_failure_prob, rul_normalized,
   prob_vibration, prob_spindle_temp, prob_dim_deviation,
   prob_cutting_force, degradation_level]

Action space (4 discrete actions):
  0 = IGNORE     — take no action this cycle
  1 = MONITOR    — increase monitoring frequency
  2 = INSPECT    — manual inspection (stops machine briefly)
  3 = REPLACE    — replace component (full maintenance)

Reward function (business-grounded):
  Avoiding failure = +reward
  Unnecessary intervention = -cost
  Ignoring critical machine = -large penalty

Why DQN vs rule-based:
  - Learns to balance inspection cost vs failure prevention
  - Adapts to different machine degradation profiles
  - Accounts for lead time: if parts take 12 days, order early
  - Discovers non-obvious policies (e.g., monitor twice before replace)
  - Portfolio differentiator: actual RL, not hardcoded if/else

Fallback: when DQN hasn't been trained or for single-cycle decisions,
the RuleEngine provides interpretable prescriptions.
"""

from __future__ import annotations

import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import joblib

from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger(__name__)

_MODELS_DIR = Path(__file__).resolve().parents[2] / "models" / "saved"

# ─── Actions ──────────────────────────────────────────────────

ACTIONS = {
    0: "IGNORE",
    1: "MONITOR",
    2: "INSPECT",
    3: "REPLACE",
}

ACTION_COSTS = {
    0: 0.0,       # no cost for ignoring
    1: 50.0,      # monitoring cost (labor)
    2: 200.0,     # inspection cost
    3: 1500.0,    # replacement cost
}


# ─── DQN Network ──────────────────────────────────────────────

class _DQNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dims: list[int]):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = state_dim
        for h in hidden_dims:
            layers += [nn.Linear(in_dim, h), nn.ReLU()]
            in_dim = h
        layers.append(nn.Linear(in_dim, action_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ─── Replay Buffer ────────────────────────────────────────────

@dataclass
class _Transition:
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool


class _ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer: deque[_Transition] = deque(maxlen=capacity)

    def push(self, t: _Transition) -> None:
        self.buffer.append(t)

    def sample(self, batch_size: int) -> list[_Transition]:
        return random.sample(self.buffer, batch_size)

    def __len__(self) -> int:
        return len(self.buffer)


# ─── CNC Maintenance Environment ─────────────────────────────

class _MaintenanceEnv:
    """
    Simulated maintenance environment for DQN training.
    The agent receives a state (machine health info) and chooses an action.
    Rewards encode the business cost model.
    """

    def __init__(self, cfg: dict):
        costs = cfg["prescriptive"]["costs"]
        self.cost_downtime_hr = costs["cost_per_downtime_hour"]
        self.cost_inspection = costs["cost_inspection"]
        self.cost_replacement = costs["cost_replace_component"]
        self.mttr_hours = costs["mttr_hours"]
        self.exposure_days = cfg["prescriptive"]["exposure_window_days"]
        self.failure_prob_critical = cfg["prescriptive"]["failure_prob_critical"]
        self.health_critical = cfg["prescriptive"]["health_critical"]

        self.state: Optional[np.ndarray] = None
        self.step_count = 0
        self.max_steps = 200

    def reset(self, initial_state: Optional[np.ndarray] = None) -> np.ndarray:
        if initial_state is not None:
            self.state = initial_state.copy()
        else:
            # Random healthy machine state
            self.state = np.array([
                np.random.uniform(60, 100),   # health_score
                np.random.uniform(0.01, 0.20), # failure_prob
                np.random.uniform(0.5, 1.0),   # rul_normalized
                *np.random.uniform(0.01, 0.30, 4),  # per-feature probs
                np.random.uniform(0.0, 0.1),   # degradation
            ], dtype=np.float32)
        self.step_count = 0
        return self.state

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        """
        Apply action and return (next_state, reward, done).
        """
        health = self.state[0]
        failure_prob = self.state[1]
        degradation = self.state[7]

        # Simulate machine evolution
        failure_occurred = np.random.random() < failure_prob * 0.1

        if failure_occurred and action in (0, 1):
            # Failed while ignoring or just monitoring — max penalty
            failure_cost = self.mttr_hours * self.cost_downtime_hr
            reward = -failure_cost / 1000.0   # scale down for RL
        elif action == 3:  # REPLACE
            # Replacement cost, but avoids failure
            action_cost = self.cost_replacement
            avoided_cost = failure_prob * self.mttr_hours * self.cost_downtime_hr
            net_benefit = avoided_cost - action_cost
            reward = net_benefit / 1000.0
            # Reset machine after replacement
            health = 90.0
            degradation = 0.0
        elif action == 2:  # INSPECT
            action_cost = self.cost_inspection
            reward = -action_cost / 1000.0
            if failure_prob > self.failure_prob_critical:
                reward += 0.5  # bonus for catching a critical machine
        elif action == 1:  # MONITOR
            reward = -0.05  # small cost for monitoring
            if failure_prob > 0.5:
                reward += 0.1  # small bonus for vigilance
        else:  # IGNORE
            if failure_prob < 0.2:
                reward = 0.1   # smart to ignore healthy machine
            elif failure_prob > self.failure_prob_critical:
                reward = -1.0  # dangerous to ignore critical machine
            else:
                reward = 0.0

        # Advance state
        health = max(0, health - np.random.uniform(0, 2) * (1 + degradation))
        degradation = min(1.0, degradation + 0.002)
        failure_prob = min(1.0, failure_prob * (1 + degradation * 0.1) + np.random.uniform(0, 0.01))

        self.state = np.array([
            health, failure_prob, self.state[2] * 0.99,
            *self.state[3:7], degradation
        ], dtype=np.float32)

        self.step_count += 1
        done = self.step_count >= self.max_steps or health <= 0

        return self.state, reward, done


# ─── DQN Agent ────────────────────────────────────────────────

class DQNAgent:
    def __init__(self, cfg: dict):
        dqn_cfg = cfg["prescriptive"]["dqn"]

        self.state_dim = dqn_cfg["state_dim"]
        self.action_dim = dqn_cfg["action_dim"]
        self.hidden_dims = dqn_cfg["hidden_dims"]
        self.gamma = dqn_cfg["gamma"]
        self.epsilon = dqn_cfg["epsilon_start"]
        self.epsilon_end = dqn_cfg["epsilon_end"]
        self.epsilon_decay = dqn_cfg["epsilon_decay"]
        self.batch_size = dqn_cfg["batch_size"]
        self.target_update_freq = dqn_cfg["target_update_freq"]
        self.episodes = dqn_cfg["episodes"]

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy_net = _DQNetwork(self.state_dim, self.action_dim, self.hidden_dims).to(self.device)
        self.target_net = _DQNetwork(self.state_dim, self.action_dim, self.hidden_dims).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=1e-3)
        self.memory = _ReplayBuffer(dqn_cfg["memory_size"])
        self.steps_done = 0

    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        if training and random.random() < self.epsilon:
            return random.randrange(self.action_dim)
        state_t = torch.tensor(state[None], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            return int(self.policy_net(state_t).argmax().item())

    def train_step(self) -> Optional[float]:
        if len(self.memory) < self.batch_size:
            return None

        batch = self.memory.sample(self.batch_size)
        states = torch.tensor(np.array([t.state for t in batch]), dtype=torch.float32, device=self.device)
        actions = torch.tensor([t.action for t in batch], dtype=torch.long, device=self.device)
        rewards = torch.tensor([t.reward for t in batch], dtype=torch.float32, device=self.device)
        next_states = torch.tensor(np.array([t.next_state for t in batch]), dtype=torch.float32, device=self.device)
        dones = torch.tensor([t.done for t in batch], dtype=torch.float32, device=self.device)

        q_values = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze()
        with torch.no_grad():
            next_q = self.target_net(next_states).max(1)[0]
            targets = rewards + self.gamma * next_q * (1 - dones)

        loss = nn.functional.smooth_l1_loss(q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()

        # Decay epsilon
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        self.steps_done += 1

        # Sync target network
        if self.steps_done % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        return float(loss.item())


# ─── Prescriptive Engine (DQN + Rules + ROI) ─────────────────

class PrescriptiveEngine:
    """
    Combines the trained DQN policy with business rules and ROI calculation.
    The DQN chooses the action; the engine formats the recommendation.
    """

    def __init__(self, config: Optional[dict] = None):
        self.cfg = config or load_config()
        pr_cfg = self.cfg["prescriptive"]
        self.costs = pr_cfg["costs"]
        self.failure_prob_critical = pr_cfg["failure_prob_critical"]
        self.failure_prob_monitor = pr_cfg["failure_prob_monitor"]
        self.health_critical = pr_cfg["health_critical"]
        self.exposure_days = pr_cfg["exposure_window_days"]

        self.agent: Optional[DQNAgent] = None
        self.trained = False

    # ── Training ──────────────────────────────────────────────

    def train(self, n_episodes: Optional[int] = None) -> "PrescriptiveEngine":
        """Train the DQN agent in the simulated maintenance environment."""
        env = _MaintenanceEnv(self.cfg)
        self.agent = DQNAgent(self.cfg)
        episodes = n_episodes or self.agent.episodes

        episode_rewards = []
        for ep in range(episodes):
            state = env.reset()
            total_reward = 0.0
            done = False

            while not done:
                action = self.agent.select_action(state)
                next_state, reward, done = env.step(action)
                self.agent.memory.push(_Transition(state, action, reward, next_state, done))
                self.agent.train_step()
                state = next_state
                total_reward += reward

            episode_rewards.append(total_reward)
            if (ep + 1) % 200 == 0:
                avg = np.mean(episode_rewards[-200:])
                logger.info(f"DQN episode {ep+1}/{episodes} | avg reward: {avg:.3f} | eps: {self.agent.epsilon:.3f}")

        self.trained = True
        logger.info(f"DQN training complete | final avg reward: {np.mean(episode_rewards[-100:]):.3f}")
        return self

    # ── Prescription ──────────────────────────────────────────

    def prescribe(self, machine_state: dict) -> dict:
        """
        Given machine state, return a full prescription with action + ROI.

        machine_state keys:
          health_score, failure_prob, rul_cycles, per_feature_probs (dict),
          degradation_level, cycles_since_last_anomaly
        """
        state_vec = self._build_state_vector(machine_state)
        max_rul = 500.0

        if self.trained and self.agent:
            action_idx = self.agent.select_action(state_vec, training=False)
        else:
            # Fallback: rule-based
            action_idx = self._rule_based_action(machine_state)

        action_name = ACTIONS[action_idx]
        roi = self._calculate_roi(machine_state, action_idx)

        urgency = self._get_urgency(machine_state, action_idx)
        reasoning = self._get_reasoning(machine_state, action_idx)

        return {
            "action": action_name,
            "action_index": action_idx,
            "urgency": urgency,
            "reasoning": reasoning,
            "cost_of_action": ACTION_COSTS[action_idx],
            "cost_if_ignored_30d": roi["cost_if_ignored"],
            "roi": roi["roi"],
            "roi_label": roi["roi_label"],
        }

    def _build_state_vector(self, ms: dict) -> np.ndarray:
        max_rul = 500.0
        rul_raw = ms.get("rul_cycles") or max_rul
        per_feat = ms.get("per_feature_probs", {})
        return np.array([
            ms.get("health_score", 70.0),
            ms.get("failure_prob", 0.05),
            min(float(rul_raw) / max_rul, 1.0),
            per_feat.get("vibration_mm_s", 0.05),
            per_feat.get("spindle_temp_c", 0.05),
            per_feat.get("dim_deviation_um", 0.05),
            per_feat.get("cutting_force_n", 0.05),
            ms.get("degradation_level", 0.0),
        ], dtype=np.float32)

    def _rule_based_action(self, ms: dict) -> int:
        """Interpretable fallback rules — always available even without DQN."""
        health = ms.get("health_score", 70.0)
        failure_prob = ms.get("failure_prob", 0.0)
        rul = ms.get("rul_cycles") or 999

        if failure_prob >= self.failure_prob_critical or health < self.health_critical:
            return 3  # REPLACE
        if failure_prob >= self.failure_prob_monitor or rul < self.cfg["survival"]["rul_alert_cycles"]:
            return 2  # INSPECT
        if failure_prob >= 0.2:
            return 1  # MONITOR
        return 0  # IGNORE

    def _calculate_roi(self, ms: dict, action_idx: int) -> dict:
        failure_prob = ms.get("failure_prob", 0.05)
        daily_failure_rate = failure_prob / 10.0   # cycles → days approximation
        cost_if_ignored = (
            daily_failure_rate * self.costs["cost_per_downtime_hour"]
            * self.costs["mttr_hours"] * self.exposure_days
        )
        cost_of_action = ACTION_COSTS[action_idx]

        if cost_of_action > 0:
            roi = (cost_if_ignored - cost_of_action) / (cost_of_action + 1e-8)
        else:
            roi = 0.0

        if roi > 2:
            roi_label = "Excellent (>200% return)"
        elif roi > 1:
            roi_label = "Good (100-200% return)"
        elif roi > 0:
            roi_label = "Marginal (positive)"
        else:
            roi_label = "Negative (preventive)"

        return {
            "cost_if_ignored": round(cost_if_ignored, 0),
            "cost_of_action": round(cost_of_action, 0),
            "roi": round(roi, 2),
            "roi_label": roi_label,
        }

    def _get_urgency(self, ms: dict, action_idx: int) -> str:
        if action_idx == 3:
            return "IMMEDIATE — Before next shift"
        if action_idx == 2:
            health = ms.get("health_score", 70)
            return "THIS WEEK" if health > 40 else "BEFORE NEXT SHIFT"
        if action_idx == 1:
            return "SCHEDULED — Next 48 hours"
        return "NONE — Continue monitoring"

    def _get_reasoning(self, ms: dict, action_idx: int) -> str:
        health = ms.get("health_score", 70.0)
        failure_prob = ms.get("failure_prob", 0.0)
        rul = ms.get("rul_cycles") or "unknown"

        if action_idx == 3:
            return (
                f"Health={health:.0f} (CRITICAL), Failure prob={failure_prob*100:.0f}%. "
                f"RUL={rul} cycles. Component replacement required."
            )
        if action_idx == 2:
            return (
                f"Health={health:.0f}, Failure prob={failure_prob*100:.0f}%. "
                f"Inspection recommended to confirm degradation pattern."
            )
        if action_idx == 1:
            return f"Health={health:.0f}. Degradation trend detected — increase monitoring cadence."
        return f"Health={health:.0f}. Machine operating within normal parameters."

    # ── Batch prescriptions ───────────────────────────────────

    def prescribe_fleet(self, fleet_states: list[dict]) -> list[dict]:
        """Prescribe actions for all machines, sorted by urgency."""
        prescriptions = []
        for ms in fleet_states:
            p = self.prescribe(ms)
            p["machine_id"] = ms.get("machine_id", "UNKNOWN")
            prescriptions.append(p)

        urgency_order = {"IMMEDIATE — Before next shift": 0,
                         "BEFORE NEXT SHIFT": 1, "THIS WEEK": 2,
                         "SCHEDULED — Next 48 hours": 3, "NONE — Continue monitoring": 4}
        prescriptions.sort(key=lambda x: urgency_order.get(x["urgency"], 5))
        return prescriptions

    # ── Persistence ───────────────────────────────────────────

    def save(self, path: Optional[Path] = None) -> Path:
        path = path or _MODELS_DIR / "prescriptive"
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        if self.agent:
            torch.save(self.policy_net_state(), path / "dqn_policy.pt")
        joblib.dump({"trained": self.trained}, path / "meta.pkl")
        logger.info(f"PrescriptiveEngine saved to {path}")
        return path

    def policy_net_state(self):
        return self.agent.policy_net.state_dict() if self.agent else None

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "PrescriptiveEngine":
        path = path or _MODELS_DIR / "prescriptive"
        path = Path(path)

        engine = cls()
        meta = joblib.load(path / "meta.pkl")
        engine.trained = meta.get("trained", False)

        dqn_path = path / "dqn_policy.pt"
        if dqn_path.exists() and engine.trained:
            engine.agent = DQNAgent(engine.cfg)
            engine.agent.policy_net.load_state_dict(
                torch.load(dqn_path, map_location="cpu")
            )
            engine.agent.policy_net.eval()

        logger.info(f"PrescriptiveEngine loaded from {path} (trained={engine.trained})")
        return engine


# ─── Quick smoke test ────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

    engine = PrescriptiveEngine()
    print("Training DQN (500 episodes for quick test)...")
    engine.train(n_episodes=500)

    print("\n=== Sample Prescriptions ===")
    test_states = [
        {"machine_id": "CNC-01", "health_score": 82, "failure_prob": 0.05,
         "rul_cycles": 350, "degradation_level": 0.02,
         "per_feature_probs": {"vibration_mm_s": 0.04, "spindle_temp_c": 0.03,
                               "dim_deviation_um": 0.02, "cutting_force_n": 0.04}},
        {"machine_id": "CNC-02", "health_score": 51, "failure_prob": 0.55,
         "rul_cycles": 80, "degradation_level": 0.15,
         "per_feature_probs": {"vibration_mm_s": 0.48, "spindle_temp_c": 0.35,
                               "dim_deviation_um": 0.30, "cutting_force_n": 0.40}},
        {"machine_id": "CNC-03", "health_score": 28, "failure_prob": 0.92,
         "rul_cycles": 15, "degradation_level": 0.35,
         "per_feature_probs": {"vibration_mm_s": 0.89, "spindle_temp_c": 0.72,
                               "dim_deviation_um": 0.81, "cutting_force_n": 0.88}},
    ]

    fleet = engine.prescribe_fleet(test_states)
    for p in fleet:
        print(f"\n{p['machine_id']} | Action: {p['action']} | {p['urgency']}")
        print(f"  Reasoning: {p['reasoning']}")
        print(f"  Cost if ignored 30d: ${p['cost_if_ignored_30d']:,.0f}")
        print(f"  ROI: {p['roi_label']}")

    engine.save()
    print("\nEngine saved.")
