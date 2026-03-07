from __future__ import annotations

import os
from pathlib import Path


def load_dotenv(dotenv_path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not dotenv_path.exists():
        return values
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            values[key] = value
    return values


def get_env_value(name: str, dotenv_path: Path | None = None) -> str:
    direct = os.getenv(name, "").strip()
    if direct:
        return direct

    if dotenv_path is not None:
        dotenv_value = load_dotenv(dotenv_path).get(name, "").strip()
        if dotenv_value:
            return dotenv_value

    try:
        import winreg

        for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
            try:
                with winreg.OpenKey(hive, r"Environment") as key:
                    value, _ = winreg.QueryValueEx(key, name)
                    if isinstance(value, str) and value.strip():
                        return value.strip()
            except OSError:
                continue
    except ImportError:
        pass

    return ""
