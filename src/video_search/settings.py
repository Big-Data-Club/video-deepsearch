"""Merged application settings, independent of the launch directory."""
from pathlib import Path
import os
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]

def load_settings():
    path = Path(os.environ.get("VIDEO_SEARCH_CONFIG", PROJECT_ROOT / "configs/default.yaml"))
    with path.open(encoding="utf-8") as handle:
        value = yaml.safe_load(handle) or {}
    return value.get("production", {})

def choice(section, key, default, allowed):
    value = load_settings().get(section, {}).get(key, default)
    if value not in allowed:
        raise ValueError(f"Invalid {section}.{key}: {value}; choose {sorted(allowed)}")
    return value
