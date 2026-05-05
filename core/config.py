"""
SmartWatch Configuration Management
Loads config.yaml and merges with environment variables
"""

import os
import yaml
from pathlib import Path
from typing import Any, Dict, Optional
from dotenv import load_dotenv
from loguru import logger

load_dotenv()

_config: Optional[Dict[str, Any]] = None


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    global _config
    if _config is not None:
        return _config

    path = Path(config_path)
    if not path.exists():
        # Try relative to this file's location
        path = Path(__file__).parent / config_path
    if not path.exists():
        path = Path(__file__).parent.parent / config_path

    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r") as f:
        _config = yaml.safe_load(f)

    # Override with environment variables
    _apply_env_overrides(_config)
    logger.info(f"Configuration loaded from {path}")
    return _config


def _apply_env_overrides(config: Dict[str, Any]) -> None:
    """Apply environment variable overrides to config."""
    # Notifications
    if os.getenv("TELEGRAM_BOT_TOKEN"):
        config.setdefault("notifications", {}).setdefault("telegram", {})
        config["notifications"]["telegram"]["bot_token"] = os.getenv("TELEGRAM_BOT_TOKEN")
        config["notifications"]["telegram"]["chat_id"] = os.getenv("TELEGRAM_CHAT_ID", "")

    if os.getenv("SMTP_SENDER"):
        config.setdefault("notifications", {}).setdefault("email", {})
        config["notifications"]["email"]["sender"] = os.getenv("SMTP_SENDER")
        config["notifications"]["email"]["password"] = os.getenv("SMTP_PASSWORD", "")
        config["notifications"]["email"]["recipient"] = os.getenv("SMTP_RECIPIENT", "")

    if os.getenv("OPENAI_API_KEY"):
        config.setdefault("reports", {})["openai_api_key"] = os.getenv("OPENAI_API_KEY")

    if os.getenv("CLOUD_ACCESS_KEY"):
        config.setdefault("cloud_storage", {})
        config["cloud_storage"]["access_key"] = os.getenv("CLOUD_ACCESS_KEY")
        config["cloud_storage"]["secret_key"] = os.getenv("CLOUD_SECRET_KEY", "")

    if os.getenv("DB_PATH"):
        import db.schema as schema
        schema.DB_PATH = os.getenv("DB_PATH")

    if os.getenv("FRONTEND_URL"):
        config.setdefault("api", {}).setdefault("cors_origins", [])
        url = os.getenv("FRONTEND_URL")
        if url not in config["api"]["cors_origins"]:
            config["api"]["cors_origins"].append(url)


def get_config() -> Dict[str, Any]:
    global _config
    if _config is None:
        return load_config()
    return _config


def get_encryption_key() -> bytes:
    """Get or generate the AES encryption key."""
    from cryptography.fernet import Fernet
    key_b64 = os.getenv("SMARTWATCH_AES_KEY")
    if not key_b64:
        # Generate a new key and warn
        key = Fernet.generate_key()
        logger.warning(
            "SMARTWATCH_AES_KEY not set! Generated a temporary key. "
            "Set this in your .env file to persist enrolled identities."
        )
        os.environ["SMARTWATCH_AES_KEY"] = key.decode()
        return key
    return key_b64.encode()
