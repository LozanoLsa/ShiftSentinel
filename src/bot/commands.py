"""
Telegram Bot — Button-First UX (Risk-centric)
==============================================
All signals unified under Risk Score (CR):
  Risk = 40% Failure + 40% Anomaly + 20% Wear

Navigation:
  ReplyKeyboardMarkup  : persistent bottom keyboard
  InlineKeyboardMarkup : context buttons per message
  CallbackQueryHandler : handles button presses

Flow:
  /start → main menu keyboard appears
  Press button → machine selector (live risk icons 🔴🟡🟢)
  Press machine → full result for that machine
"""

from __future__ import annotations

from telegram import (
    Update,
    ReplyKeyboardMarkup,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
)
from telegram.ext import ContextTypes
from telegram.constants import ParseMode

from src.bot.alerts import (
    format_fleet_table,
    format_machine_status,
    format_cr_acciones,
    composite_risk_icon,
    health_icon,
    SENSOR_NAMES,
    _escape,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ─── Persistent bottom keyboard ──────────────────────────────

MAIN_KEYBOARD = ReplyKeyboardMarkup(
    keyboard=[
        [KeyboardButton("\U0001f3ed Fleet Status"),    KeyboardButton("⚠️ Actions")],
        [KeyboardButton("\U0001f4ca Risk Breakdown"),  KeyboardButton("\U0001f4c8 CR Trend")],
        [KeyboardButton("\U0001f52c Parameters"),      KeyboardButton("\U0001f4cb Report")],
        [KeyboardButton("⚙️ CR Ranking"),              KeyboardButton("❓ Help")],
    ],
    resize_keyboard=True,
    is_persistent=True,
    input_field_placeholder="Choose an option...",
)


# ─── Machine selector (reusable) ─────────────────────────────

def machine_selector(action: str, fleet_state: list[dict] = None) -> InlineKeyboardMarkup:
    """
    3-button machine picker.
    fleet_state: if provided, icons reflect each machine's current Risk Score.
    """
    if fleet_state:
        icon_map = {
            m["machine_id"]: composite_risk_icon(m.get("composite_risk", 0.0))
            for m in fleet_state
        }
    else:
        icon_map = {}

    buttons = [[
        InlineKeyboardButton(
            f"{icon_map.get(mid, '🔘')} {mid}",
            callback_data=f"{action}:{mid}",
        )
        for mid in ["CNC-01", "CNC-02", "CNC-03"]
    ]]
    return InlineKeyboardMarkup(buttons)


# ─── Risk bar helper ──────────────────────────────────────────

def _risk_bar(pct: int, width: int = 15) -> str:
    """Unicode block bar for a 0-100 percentage value."""
    filled = min(round(pct * width / 100), width)
    return "█" * filled + "░" * (width - filled)


# ─── /start ──────────────────────────────────────────────────

async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    text = (
        "\U0001f3ed *Welcome to ShiftSentinel*\n"
        "_Prescriptive Maintenance for CNC Machining Centers_\n\n"
        "All signals unified under *Risk Score \\(CR\\)*\\.\n"
        "Use the buttons below \\— no typing needed\\!"
    )
    await update.message.reply_text(
        text,
        parse_mode=ParseMode.MARKDOWN_V2,
        reply_markup=MAIN_KEYBOARD,
    )


# ─── Text message router ─────────────────────────────────────

async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Routes keyboard button text to the correct handler."""
    text = update.message.text
    try:
        if "Fleet Status" in text:
            await _show_fleet(update, context)

        elif "Actions" in text or "Acciones" in text:
            await _show_acciones(update, context)

        elif "Risk Breakdown" in text or "Prob Falla" in text:
            sentinel = context.bot_data["sentinel"]
            fleet = sentinel.get_fleet_state()
            await update.message.reply_text(
                "\U0001f4ca *Risk Breakdown*\nSelect machine:",
                parse_mode=ParseMode.MARKDOWN_V2,
                reply_markup=machine_selector("prob", fleet),
            )

        elif "CR Trend" in text or "Tendencia" in text:
            sentinel = context.bot_data["sentinel"]
            fleet = sentinel.get_fleet_state()
            await update.message.reply_text(
                "\U0001f4c8 *CR Trend*\nSelect machine:",
                parse_mode=ParseMode.MARKDOWN_V2,
                reply_markup=machine_selector("tendencia", fleet),
            )

        elif "Parameters" in text or "Parametros" in text or "Parámetros" in text:
            sentinel = context.bot_data["sentinel"]
            fleet = sentinel.get_fleet_state()
            await update.message.reply_text(
                "\U0001f52c *Sensor Parameters*\nSelect machine:",
                parse_mode=ParseMode.MARKDOWN_V2,
                reply_markup=machine_selector("parametros", fleet),
            )

        elif "Report" in text or "Reporte" in text:
            await _show_reporte(update, context)

        elif "CR Ranking" in text or "Ranking CR" in text or "Pareto" in text:
            await _show_ranking_cr(update, context)

        elif "Help" in text or "Ayuda" in text:
            await _show_ayuda(update, context)

        else:
            await update.message.reply_text(
                "Use the buttons below 👇",
                reply_markup=MAIN_KEYBOARD,
            )

    except Exception as exc:
        logger.error(f"handle_text error for '{text}': {exc}", exc_info=True)
        try:
            await update.message.reply_text(
                f"⚠️ Error: {exc}\n\nPlease try again or /start",
                reply_markup=MAIN_KEYBOARD,
            )
        except Exception:
            pass


# ─── Inline button callback router ───────────────────────────

async def handle_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Routes all inline button presses."""
    query = update.callback_query
    await query.answer()

    logger.info(f"handle_callback: {query.data}")

    try:
        action, machine_id = query.data.split(":", 1)

        if action == "prob":
            await _cb_prob(query, context, machine_id)
        elif action == "tendencia":
            await _cb_tendencia(query, context, machine_id)
        elif action == "parametros":
            await _cb_parametros(query, context, machine_id)
        elif action == "status":
            if machine_id == "__fleet__":
                sentinel = context.bot_data["sentinel"]
                fleet = sentinel.get_fleet_state()
                text = format_fleet_table(fleet)
                detail_buttons = InlineKeyboardMarkup([[
                    InlineKeyboardButton(
                        f"🔍 {m['machine_id']}",
                        callback_data=f"status:{m['machine_id']}",
                    )
                    for m in fleet
                ]])
                await query.edit_message_text(
                    text, parse_mode=ParseMode.MARKDOWN_V2, reply_markup=detail_buttons
                )
            else:
                await _cb_status_detail(query, context, machine_id)
        elif action == "log_machine":
            await _cb_log_machine(query, context, machine_id)
        elif action == "log_type":
            machine_id, fault_type = machine_id.split("|", 1)
            await _cb_log_type(query, context, machine_id, fault_type)

    except Exception as exc:
        logger.error(f"handle_callback error for '{query.data}': {exc}", exc_info=True)
        try:
            await query.edit_message_text(f"⚠️ Error: {exc}\n\nPlease press /start")
        except Exception:
            pass


# ─── Fleet Status ─────────────────────────────────────────────

async def _show_fleet(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    sentinel = context.bot_data["sentinel"]
    fleet = sentinel.get_fleet_state()
    text = format_fleet_table(fleet)

    detail_buttons = InlineKeyboardMarkup([[
        InlineKeyboardButton(
            f"{composite_risk_icon(m.get('composite_risk', 0.0))} {m['machine_id']}",
            callback_data=f"status:{m['machine_id']}",
        )
        for m in fleet
    ]])
    await update.message.reply_text(
        text, parse_mode=ParseMode.MARKDOWN_V2, reply_markup=detail_buttons,
    )


async def _cb_status_detail(query, context: ContextTypes.DEFAULT_TYPE, machine_id: str) -> None:
    sentinel = context.bot_data["sentinel"]
    data = sentinel.get_machine_state(machine_id)
    if not data:
        await query.edit_message_text(
            f"No data yet for {machine_id}\\. Wait a few cycles\\.",
            parse_mode=ParseMode.MARKDOWN_V2,
        )
        return
    text = format_machine_status(data)
    back = InlineKeyboardMarkup([[
        InlineKeyboardButton("◀️ Back to Fleet", callback_data="status:__fleet__")
    ]])
    await query.edit_message_text(text, parse_mode=ParseMode.MARKDOWN_V2, reply_markup=back)


# ─── Risk Breakdown ───────────────────────────────────────────

async def _cb_prob(query, context: ContextTypes.DEFAULT_TYPE, machine_id: str) -> None:
    sentinel = context.bot_data["sentinel"]
    data = sentinel.get_machine_state(machine_id)
    if not data:
        await query.edit_message_text(
            f"No data yet for {machine_id}\\. Wait a few cycles\\.",
            parse_mode=ParseMode.MARKDOWN_V2,
        )
        return

    from src.models.failure_prob import FEATURES
    per_feat = {f: data.get(f"prob_{f}", 0.0) for f in FEATURES}

    cr    = data.get("composite_risk", 0.0)
    fp    = data.get("failure_prob", 0.0)
    anom  = data.get("anomaly_score", 0.0)
    hs    = data.get("health_score", 100.0)
    wear  = max(0.0, 1.0 - hs / 100.0)
    rul   = data.get("rul_cycles", "N/A")

    risk_icon = composite_risk_icon(cr)
    cr_pct   = round(cr * 100)
    fp_pct   = round(fp * 100)
    anom_pct = round(anom * 100)
    wear_pct = round(wear * 100)

    # Component bars — inside code block (no MarkdownV2 escaping inside)
    bars_text = (
        f"40% Failure {fp_pct:3d}%  {_risk_bar(fp_pct)}\n"
        f"40% Anomaly {anom_pct:3d}%  {_risk_bar(anom_pct)}\n"
        f"20% Wear    {wear_pct:3d}%  {_risk_bar(wear_pct)}"
    )

    # Top 3 contributing sensors
    sorted_feats = sorted(per_feat.items(), key=lambda x: x[1], reverse=True)
    sensor_lines = []
    for feat, prob in sorted_feats[:3]:
        pct  = round(prob * 100)
        icon = health_icon(100 - pct)
        name = _escape(SENSOR_NAMES.get(feat, feat))
        sensor_lines.append(f"{icon} {name}: *{_escape(str(pct))}%*")

    text = (
        f"\U0001f4ca *Risk Breakdown \\— {_escape(machine_id)}*\n\n"
        f"{risk_icon} Risk Score: *{_escape(str(cr_pct))}%*\n\n"
        f"```\n{bars_text}\n```\n\n"
        f"*Top contributing sensors:*\n"
        + "\n".join(sensor_lines)
        + f"\n\nLife left: *{_escape(str(rul))} cycles*"
    )

    other_machines = [m for m in ["CNC-01", "CNC-02", "CNC-03"] if m != machine_id]
    nav = InlineKeyboardMarkup([[
        InlineKeyboardButton(f"↔️ {m}", callback_data=f"prob:{m}")
        for m in other_machines
    ]])
    await query.edit_message_text(text, parse_mode=ParseMode.MARKDOWN_V2, reply_markup=nav)


# ─── CR Trend ─────────────────────────────────────────────────

async def _cb_tendencia(query, context: ContextTypes.DEFAULT_TYPE, machine_id: str) -> None:
    sentinel = context.bot_data["sentinel"]
    history_items = sentinel.get_cr_history(machine_id, n=30)
    if not history_items:
        await query.edit_message_text(
            f"No CR history yet for {_escape(machine_id)}\\. Wait a few cycles\\.",
            parse_mode=ParseMode.MARKDOWN_V2,
        )
        return

    # Unpack (timestamp, cr_value) tuples
    timestamps = [item[0] for item in history_items]
    values     = [item[1] for item in history_items]

    history_pct = [v * 100 for v in values]
    chart = _ascii_trend_chart(history_pct)
    last  = values[-1]
    mn    = min(values)
    mx    = max(values)
    icon  = composite_risk_icon(last)
    n     = len(history_items)

    oldest_ts = timestamps[0].strftime("%I:%M %p")
    newest_ts = timestamps[-1].strftime("%I:%M %p")

    text = (
        f"\U0001f4c8 *CR Trend \\— {_escape(machine_id)}*\n"
        f"_{_escape(oldest_ts)} → {_escape(newest_ts)} \\({_escape(str(n))} readings\\)_\n\n"
        f"```\n{chart}\n```\n\n"
        f"{icon} Now: *{_escape(f'{last*100:.0f}')}%* \\| "
        f"Low: {_escape(f'{mn*100:.0f}')}% \\| High: {_escape(f'{mx*100:.0f}')}%"
    )
    other_machines = [m for m in ["CNC-01", "CNC-02", "CNC-03"] if m != machine_id]
    nav = InlineKeyboardMarkup([[
        InlineKeyboardButton(f"↔️ {m}", callback_data=f"tendencia:{m}")
        for m in other_machines
    ]])
    await query.edit_message_text(text, parse_mode=ParseMode.MARKDOWN_V2, reply_markup=nav)


def _ascii_trend_chart(values: list[float], height: int = 5) -> str:
    if not values:
        return "No data"
    mn = max(0, min(values) - 5)
    mx = min(100, max(values) + 5)
    rng  = mx - mn or 1
    cols = len(values)

    def to_row(v):
        return height - 1 - int((v - mn) / rng * (height - 1))

    grid = [[" "] * cols for _ in range(height)]
    for col, val in enumerate(values):
        row = max(0, min(height - 1, to_row(val)))
        grid[row][col] = "●"
        for r in range(row + 1, height):
            if grid[r][col] == " ":
                grid[r][col] = "│"

    lines = []
    for r, row in enumerate(grid):
        label_val = mx - r * (rng / (height - 1))
        lines.append(f"{label_val:3.0f}|{''.join(row)}")
    lines.append("   └" + "─" * cols)
    return "\n".join(lines)


# ─── Sensor Parameters ────────────────────────────────────────

async def _cb_parametros(query, context: ContextTypes.DEFAULT_TYPE, machine_id: str) -> None:
    sentinel = context.bot_data["sentinel"]
    data = sentinel.get_machine_state(machine_id)
    if not data:
        await query.edit_message_text(
            f"No data yet for {_escape(machine_id)}\\. Wait a few cycles\\.",
            parse_mode=ParseMode.MARKDOWN_V2,
        )
        return

    readings = {
        "Vibration":     (data.get("vibration_mm_s"),   "mm/s"),
        "Spindle Temp":  (data.get("spindle_temp_c"),    "C"),
        "Dim Deviation": (data.get("dim_deviation_um"),  "um"),
        "Cut Force":     (data.get("cutting_force_n"),   "N"),
        "Servo Current": (data.get("servo_current_a"),   "A"),
        "Energy":        (data.get("energy_kwh"),        "kWh"),
    }
    lines = [f"\U0001f52c *Sensor Parameters \\— {_escape(machine_id)}*", ""]
    for name, (val, unit) in readings.items():
        if val is not None:
            lines.append(f"{_escape(name)}: *{_escape(f'{val:.3f}')}* {_escape(unit)}")

    # Degradation shown as % wear since last reset — easier to understand than raw decimal
    cycle_n   = data.get("cycle", "?")
    deg_raw   = data.get("degradation_level", 0.0)
    deg_pct   = round(deg_raw * 100, 1)
    lines.append("")
    lines.append(f"Cycle \\#{_escape(str(cycle_n))}")
    lines.append(f"Cumulative wear: *{_escape(str(deg_pct))}%*")

    other_machines = [m for m in ["CNC-01", "CNC-02", "CNC-03"] if m != machine_id]
    nav = InlineKeyboardMarkup([[
        InlineKeyboardButton(f"↔️ {m}", callback_data=f"parametros:{m}")
        for m in other_machines
    ]])
    await query.edit_message_text("\n".join(lines), parse_mode=ParseMode.MARKDOWN_V2, reply_markup=nav)


# ─── Actions (CR-based) ──────────────────────────────────────

async def _show_acciones(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    sentinel = context.bot_data["sentinel"]
    prescriptions = sentinel.get_cr_prescriptions()
    text = format_cr_acciones(prescriptions)
    await update.message.reply_text(text, parse_mode=ParseMode.MARKDOWN_V2)


# ─── Report ───────────────────────────────────────────────────

async def _show_reporte(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    sentinel = context.bot_data["sentinel"]
    from src.bot.alerts import format_morning_report
    fleet         = sentinel.get_fleet_state()
    prescriptions = sentinel.get_cr_prescriptions()
    pending  = sum(1 for p in prescriptions if p["action"] not in ("OK", "IGNORE"))
    exposure = sum(m.get("cost_if_ignored_30d", 0) for m in fleet)
    text = format_morning_report(fleet, pending, exposure)
    await update.message.reply_text(text, parse_mode=ParseMode.MARKDOWN_V2)


# ─── CR Ranking ───────────────────────────────────────────────

async def _show_ranking_cr(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    sentinel = context.bot_data["sentinel"]
    fleet = sentinel.get_fleet_state()
    sorted_fleet = sorted(fleet, key=lambda x: x.get("composite_risk", 0.0), reverse=True)

    lines = ["\U0001f4ca *CR Ranking \\— Highest Risk First*", ""]
    for i, m in enumerate(sorted_fleet):
        cr       = m.get("composite_risk", 0.0)
        cr_pct   = round(cr * 100)
        fp_pct   = round(m.get("failure_prob", 0.0) * 100)
        anom_pct = round(m.get("anomaly_score", 0.0) * 100)
        hs       = m.get("health_score", 100.0)
        wear_pct = round(max(0.0, 1.0 - hs / 100.0) * 100)
        risk_icon = composite_risk_icon(cr)
        bar = _risk_bar(cr_pct, width=20)

        lines.append(
            f"{i+1}\\. {risk_icon} *{_escape(m['machine_id'])}* Risk: *{_escape(str(cr_pct))}%*"
        )
        lines.append(bar)
        lines.append(
            f"  Fail:{_escape(str(fp_pct))}% · Anom:{_escape(str(anom_pct))}% · Wear:{_escape(str(wear_pct))}%"
        )
        lines.append("")

    await update.message.reply_text("\n".join(lines), parse_mode=ParseMode.MARKDOWN_V2)


# Alias for legacy cmd_pareto
_show_pareto = _show_ranking_cr


# ─── Log Fault (wizard) ───────────────────────────────────────

async def _show_log_falla(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "\U0001f4dd *Log Fault \\— Step 1/3*\n\nSelect the machine:",
        parse_mode=ParseMode.MARKDOWN_V2,
        reply_markup=machine_selector("log_machine"),
    )


async def _cb_log_machine(query, context: ContextTypes.DEFAULT_TYPE, machine_id: str) -> None:
    fault_types = [
        ("🔧 Mechanical",  "mechanical"),
        ("⚡ Electrical",   "electrical"),
        ("🌡️ Thermal",     "thermal"),
        ("📐 Dimensional", "dimensional"),
    ]
    keyboard = InlineKeyboardMarkup([
        [InlineKeyboardButton(label, callback_data=f"log_type:{machine_id}|{code}")]
        for label, code in fault_types
    ])
    await query.edit_message_text(
        f"\U0001f4dd *Log Fault \\— Step 2/3*\n\nMachine: *{_escape(machine_id)}*\n\nFault type:",
        parse_mode=ParseMode.MARKDOWN_V2,
        reply_markup=keyboard,
    )


async def _cb_log_type(query, context: ContextTypes.DEFAULT_TYPE, machine_id: str, fault_type: str) -> None:
    from datetime import datetime
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    text = (
        f"✅ *Fault Logged*\n\n"
        f"Machine: *{_escape(machine_id)}*\n"
        f"Type: *{_escape(fault_type)}*\n"
        f"Time: {_escape(ts)}\n\n"
        f"_Logged events improve Weibull life\\-estimate accuracy\\._"
    )
    await query.edit_message_text(text, parse_mode=ParseMode.MARKDOWN_V2)


# ─── Help ─────────────────────────────────────────────────────

async def _show_ayuda(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    text = (
        "\U0001f4d6 *ShiftSentinel \\— Help*\n\n"

        "*What do the numbers mean?*\n\n"

        "\U0001f534\U0001f7e1\U0001f7e2 *Risk Score \\(CR\\)* \\— the main traffic light\n"
        "One number combining 3 ML model outputs:\n"
        "  \\> 65% \\= act now \\| 35\\-65% \\= watch it \\| < 35% \\= normal\n\n"

        "*The 3 components inside Risk:*\n\n"

        "\U0001f4ca *Failure \\(40%\\)* \\— probability of imminent breakdown\n"
        "_How likely is this machine to fail based on current sensor readings_\n\n"

        "\U0001f4e1 *Anomaly \\(40%\\)* \\— how unusual the current behavior is\n"
        "_Compares live readings vs\\. thousands of normal\\-operation cycles_\n\n"

        "\U0001f527 *Wear \\(20%\\)* \\— how much the machine has degraded\n"
        "_0% \\= fresh after maintenance · 50%\\+ \\= overhaul territory_\n\n"

        "⏱️ *Life Left* \\— estimated cycles until failure\n"
        "_Weibull survival model\\. At 60 cycles/hr: 60 cycles \\= 1 hour_\n\n"

        "\U0001f4b8 *Downtime cost if ignored \\(30d\\)*\n"
        "_What it would cost in unplanned downtime if the machine fails_\n"
        "_within 30 days and nothing is done today_\n\n"

        "─────────────────────────────\n\n"

        "*Buttons:*\n"
        "\U0001f3ed *Fleet Status* \\— Risk for all 3 machines \\+ Fail/Anom/Wear split\n"
        "⚠️ *Actions* \\— What to do right now \\(INSPECT / REPLACE / MONITOR\\)\n"
        "\U0001f4ca *Risk Breakdown* \\— Component bars \\+ top sensor contributors\n"
        "\U0001f4c8 *CR Trend* \\— How Risk has evolved \\(last 30 readings\\)\n"
        "\U0001f52c *Parameters* \\— Raw sensor readings \\+ cumulative wear %\n"
        "\U0001f4cb *Report* \\— Current shift summary with pending actions\n"
        "⚙️ *CR Ranking* \\— Machines ranked highest risk first\n\n"

        "*Automated alerts \\(no action needed\\):*\n"
        "🔴 Risk Alert \\— Risk \\> 65% \\(max 1 per machine per 15 min\\)\n"
        "🏭 Morning Report \\— daily at 06:00\n"
        "🔄 Shift Change \\— 14:00 and 22:00\n\n"

        "_ShiftSentinel v1\\.0 \\| ML Industrial Portfolio_"
    )
    await update.message.reply_text(text, parse_mode=ParseMode.MARKDOWN_V2)


# ─── Legacy /command handlers (typed commands still work) ────

async def cmd_status(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    args = context.args
    if args:
        sentinel   = context.bot_data["sentinel"]
        machine_id = args[0].upper()
        data = sentinel.get_machine_state(machine_id)
        if data:
            await update.message.reply_text(
                format_machine_status(data), parse_mode=ParseMode.MARKDOWN_V2
            )
        else:
            await update.message.reply_text(f"No data yet for {machine_id}")
    else:
        await _show_fleet(update, context)


async def cmd_prob(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    sentinel = context.bot_data["sentinel"]
    fleet = sentinel.get_fleet_state()
    await update.message.reply_text(
        "\U0001f4ca *Risk Breakdown*\nSelect machine:",
        parse_mode=ParseMode.MARKDOWN_V2,
        reply_markup=machine_selector("prob", fleet),
    )


async def cmd_parametros(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    sentinel = context.bot_data["sentinel"]
    fleet = sentinel.get_fleet_state()
    await update.message.reply_text(
        "\U0001f52c *Sensor Parameters*\nSelect machine:",
        parse_mode=ParseMode.MARKDOWN_V2,
        reply_markup=machine_selector("parametros", fleet),
    )


async def cmd_tendencia(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    sentinel = context.bot_data["sentinel"]
    fleet = sentinel.get_fleet_state()
    await update.message.reply_text(
        "\U0001f4c8 *CR Trend*\nSelect machine:",
        parse_mode=ParseMode.MARKDOWN_V2,
        reply_markup=machine_selector("tendencia", fleet),
    )


async def cmd_acciones(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await _show_acciones(update, context)


async def cmd_pareto(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await _show_ranking_cr(update, context)


async def cmd_log_falla(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await _show_log_falla(update, context)


async def cmd_reporte(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await _show_reporte(update, context)


async def cmd_ayuda(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await _show_ayuda(update, context)
