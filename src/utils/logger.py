import logging
import logging.handlers
from pathlib import Path
from src.utils.config import load_config


def get_logger(name: str) -> logging.Logger:
    cfg = load_config()["logging"]
    log_path = Path(cfg["file"])
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, cfg["level"]))
    fmt = logging.Formatter(
        "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    fh = logging.handlers.RotatingFileHandler(
        log_path, maxBytes=cfg["max_bytes"], backupCount=cfg["backup_count"]
    )
    fh.setFormatter(fmt)

    ch = logging.StreamHandler()
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger
