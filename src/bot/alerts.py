"""
Alert Message Formatters — ShiftSentinel Bot
=============================================
Plain English labels throughout — no ML jargon for operators.

Terminology (internal code → display label):
  CR / Composite Risk  →  Risk Score
  Failure Probability  →  Failure
  Anomaly Score        →  Anomaly
  Health Risk (1-H/100)→  Wear
  RUL                  →  Life left
  Health Score         →  removed (redundant with Wear)
"""

from __future__ import annotations
from datetime import datetime
from typing import Optional


def _escape(text: str) -> str:
    """Escape special chars for Telegram MarkdownV2."""
    special = r"\_*[]()~`>#+-=|{}.!"
    return "".join(f"\\{c}" if c in special else c for c in str(text))


def health_icon(score: float) -> str:
    if score >= 70:
        return "\U0001f7e2"   # 🟢
    elif score >= 40:
        return "\U0001f7e1"   # 🟡
    return "\U0001f534"       # 🔴


def composite_risk_icon(risk: float) -> str:
    if risk >= 0.65:
        return "\U0001f534"   # 🔴
    elif risk >= 0.35:
        return "\U0001f7e1"   # 🟡
    return "\U0001f7e2"       # 🟢


def alert_icon(score: float) -> str:
    if score < 40:
        return " \U0001f6a8"
    elif score < 70:
        return " ⚠️"
    return ""


# ─── Sensor display names ─────────────────────────────────────

SENSOR_NAMES = {
    "vibration_mm_s":   "Vibration",
    "spindle_temp_c":   "Spindle Temp",
    "dim_deviation_um": "Dim Deviation",
    "cutting_force_n":  "Cut Force",
    "servo_current_a":  "Servo Current",
    "energy_kwh":       "Energy",
}


# ─── Fleet / Machine Status ───────────────────────────────────

def format_fleet_table(fleet_data: list[dict]) -> str:
    """
    Fleet overview — Risk Score as primary signal.
    Components: Failure / Anomaly / Wear.
    """
    lines = ["\U0001f3ed *Fleet Status*", ""]
    for m in fleet_data:
        mid  = _escape(m["machine_id"])
        cr   = m.get("composite_risk", m.get("failure_prob", 0.0))
        fp   = m.get("failure_prob", 0.0)
        anom = m.get("anomaly_score", 0.0)
        hs   = m.get("health_score", 100.0)
        wear = max(0.0, 1.0 - hs / 100.0)
        rul  = m.get("rul_cycles", "N/A")

        risk_icon = composite_risk_icon(cr)
        cr_pct   = round(cr * 100)
        fp_pct   = round(fp * 100)
        anom_pct = round(anom * 100)
        wear_pct = round(wear * 100)

        lines.append(f"{risk_icon} *{mid}* \\| Risk: *{_escape(str(cr_pct))}%*")
        lines.append(
            f"  Fail: {_escape(str(fp_pct))}% · Anom: {_escape(str(anom_pct))}% · Wear: {_escape(str(wear_pct))}%"
        )
        lines.append(f"  Life left: {_escape(str(rul))} cycles")
        lines.append("")
    return "\n".join(lines).rstrip()


def format_machine_status(machine_data: dict) -> str:
    """Detailed single-machine view — Risk first, then components."""
    mid   = machine_data["machine_id"]
    score = machine_data.get("health_score", 0.0)
    rul   = machine_data.get("rul_cycles", "N/A")
    cr    = machine_data.get("composite_risk", machine_data.get("failure_prob", 0.0))
    fp    = machine_data.get("failure_prob", 0.0)
    anom  = machine_data.get("anomaly_score", 0.0)
    wear  = max(0.0, 1.0 - score / 100.0)

    risk_icon_str = composite_risk_icon(cr)
    lines = [
        f"{risk_icon_str} *Machine: {_escape(mid)}*",
        "",
        f"Risk Score: *{_escape(f'{cr*100:.0f}')}%*",
        f"  Failure prob:  *{_escape(f'{fp*100:.0f}')}%*",
        f"  Anomaly signal: *{_escape(f'{anom*100:.0f}')}%*",
        f"  Machine wear:   *{_escape(f'{wear*100:.0f}')}%*",
        "",
        f"Life left: *{_escape(str(rul))} cycles*",
        "",
        "*Sensor readings:*",
    ]

    readings = {
        "Vibration":      (machine_data.get("vibration_mm_s"),  "mm/s"),
        "Spindle Temp":   (machine_data.get("spindle_temp_c"),   "C"),
        "Dim Deviation":  (machine_data.get("dim_deviation_um"), "um"),
        "Cut Force":      (machine_data.get("cutting_force_n"),  "N"),
        "Servo Current":  (machine_data.get("servo_current_a"),  "A"),
        "Energy":         (machine_data.get("energy_kwh"),       "kWh"),
    }
    for name, (val, unit) in readings.items():
        if val is not None:
            lines.append(f"  {_escape(name)}: {_escape(f'{val:.2f}')} {_escape(unit)}")

    return "\n".join(lines)


# ─── Real-time Alert ──────────────────────────────────────────

def format_anomaly_alert(
    machine_id: str,
    cycle: int,
    health_score: float,
    feature_probs: dict,
    action: str,
    cost_30d: float,
    composite_risk: float = 0.0,
    baselines: Optional[dict] = None,
) -> str:
    """
    Real-time risk alert.
    Risk = 0.4×Failure + 0.4×Anomaly + 0.2×Wear
    """
    now = datetime.now().strftime("%I:%M %p")
    risk_icon = composite_risk_icon(composite_risk)
    risk_pct  = round(composite_risk * 100)
    lines = [
        f"{risk_icon} *RISK ALERT \\— " + _escape(machine_id) + "*",
        f"Cycle \\#{_escape(f'{cycle:,}')} \\| {_escape(now)}",
        f"Risk: *{_escape(str(risk_pct))}%*",
        "",
    ]

    # Top 4 sensors by failure probability
    sorted_feats = sorted(feature_probs.items(), key=lambda x: x[1], reverse=True)
    for feat, prob in sorted_feats[:4]:
        pct  = round(prob * 100)
        icon = health_icon(100 - pct)
        name = _escape(SENSOR_NAMES.get(feat, feat))
        lines.append(f"{icon} {name}: *{_escape(str(pct))}%* failure risk")

    lines += [
        "",
        f"\U0001f527 *Action:* {_escape(action)}",
        f"\U0001f4b8 Downtime cost if ignored \\(30d\\): *\\${_escape(f'{cost_30d:,.0f}')}*",
    ]
    return "\n".join(lines)


# ─── Scheduled Reports ────────────────────────────────────────

def format_morning_report(fleet_data: list[dict], pending_actions: int, exposure_cost: float) -> str:
    """06:00 morning shift report — risk overview."""
    now = datetime.now().strftime("%d %b %Y")
    lines = [
        "\U0001f3ed *Morning Report \\— 06:00*",
        f"_{_escape(now)}_",
        "",
    ]
    for m in fleet_data:
        mid    = _escape(m["machine_id"])
        cr     = m.get("composite_risk", m.get("failure_prob", 0.0))
        cr_pct = round(cr * 100)
        risk_icon = composite_risk_icon(cr)
        lines.append(f"{risk_icon} *{mid}* — Risk: {_escape(str(cr_pct))}%")

    lines += [
        "",
        f"Pending actions: *{_escape(str(pending_actions))}*",
        f"Downtime cost if ignored \\(30d\\): *\\${_escape(f'{exposure_cost:,.0f}')}*",
    ]
    return "\n".join(lines)


def format_shift_change_report(
    shift_name: str,
    fleet_data: list[dict],
    anomalies_in_shift: int,
    top_action: Optional[dict] = None,
) -> str:
    """14:00 / 22:00 shift change report."""
    now = datetime.now().strftime("%d %b %Y %H:%M")
    lines = [
        f"\U0001f504 *Shift Change \\— {_escape(shift_name)}*",
        f"_{_escape(now)}_",
        "",
    ]
    for m in fleet_data:
        mid    = _escape(m["machine_id"])
        cr     = m.get("composite_risk", m.get("failure_prob", 0.0))
        rul    = m.get("rul_cycles", "N/A")
        cr_pct = round(cr * 100)
        risk_icon = composite_risk_icon(cr)
        lines.append(
            f"{risk_icon} *{mid}* Risk: {_escape(str(cr_pct))}%  Life left: {_escape(str(rul))} cycles"
        )
    lines += ["", f"Anomalies this shift: *{_escape(str(anomalies_in_shift))}*"]
    if top_action:
        lines += [
            "",
            f"\U0001f6a7 *Priority:* {_escape(top_action.get('action', ''))} "
            f"→ {_escape(top_action.get('machine_id', ''))}",
            f"_{_escape(top_action.get('urgency', ''))}_",
        ]
    return "\n".join(lines)


# ─── CR-Based Action Plan ─────────────────────────────────────

def format_cr_acciones(prescriptions: list[dict]) -> str:
    """
    CR-threshold maintenance action plan.
    Risk ≥ 65% → INSPECT / REPLACE
    Risk 35-64% → MONITOR
    Risk < 35% → OK
    """
    action_icons = {
        "REPLACE": "\U0001f534",
        "INSPECT": "\U0001f7e1",
        "MONITOR": "\U0001f7e2",
        "OK":      "✅",
    }

    active = [p for p in prescriptions if p["action"] not in ("OK", "IGNORE")]

    if not active:
        return (
            "✅ *All machines normal*\n\n"
            "Risk below 35% across the fleet\\.\n"
            "No maintenance actions required\\."
        )

    lines = ["\U0001f527 *Action Plan \\— Risk Based*", ""]
    for p in active:
        mid    = _escape(p["machine_id"])
        action = p["action"]
        cr_pct = round(p["composite_risk"] * 100)
        rul    = p.get("rul_cycles", "N/A")
        urgency = _escape(p["urgency"])
        cost   = p.get("cost_if_ignored_30d", 0)
        icon   = action_icons.get(action, "⚪")

        lines.append(f"{icon} *{mid}* → {_escape(action)}")
        lines.append(f"  Risk: *{_escape(str(cr_pct))}%* \\| Life left: {_escape(str(rul))} cycles")
        lines.append(f"  _{urgency}_")
        if cost > 0:
            lines.append(f"  Downtime cost if ignored \\(30d\\): \\${_escape(f'{cost:,.0f}')}")
        lines.append("")

    return "\n".join(lines).rstrip()


def format_prescriptions(prescriptions: list[dict]) -> str:
    """Legacy DQN formatter — kept for backward compatibility."""
    if not prescriptions:
        return "✅ *No pending actions* \\— all machines nominal"
    lines = ["\U0001f527 *Active Prescriptions*", ""]
    action_icons = {
        "REPLACE": "\U0001f534", "INSPECT": "\U0001f7e1",
        "MONITOR": "\U0001f7e2", "IGNORE":  "✅",
    }
    for p in prescriptions:
        if p["action"] == "IGNORE":
            continue
        mid     = _escape(p["machine_id"])
        action  = _escape(p["action"])
        urgency = _escape(p["urgency"])
        cost    = _escape(f'${p["cost_if_ignored_30d"]:,.0f}')
        icon    = action_icons.get(p["action"], "⚪")
        lines.append(f"{icon} *{mid}* → {action}")
        lines.append(f"  _{urgency}_")
        lines.append(f"  30-day risk: {cost}")
        lines.append("")
    return "\n".join(lines)
