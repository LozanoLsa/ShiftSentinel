"""
Loads config.yaml and exposes typed access helpers.
Also loads .env for secrets (Telegram token, chat ID).
"""
import os
import yaml
from pathlib import Path
from dotenv import load_dotenv

_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(_ROOT / ".env")


def load_config() -> dict:
    with open(_ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def get_telegram_token() -> str:
    cfg = load_config()
    env_var = cfg["telegram"]["token_env_var"]
    token = os.getenv(env_var, "")
    if not token:
        raise EnvironmentError(
            f"Telegram token not found. Set {env_var} in .env file."
        )
    return token


def get_telegram_chat_id() -> str:
    cfg = load_config()
    env_var = cfg["telegram"]["chat_id_env_var"]
    chat_id = os.getenv(env_var, "")
    if not chat_id:
        raise EnvironmentError(
            f"Telegram chat ID not found. Set {env_var} in .env file."
        )
    return chat_id
