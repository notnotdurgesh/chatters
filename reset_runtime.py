from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ai_chatter.config import DATA_DIR


RUNTIME_FILES = [
    "app_profiles.json",
    "chat_log.jsonl",
    "engine_log.jsonl",
    "latest_camera.jpg",
    "latest_reply.json",
    "latest_reply.txt",
    "latest_screen.png",
    "memory.json",
    "runtime_state.json",
    "transcript_log.jsonl",
    "error_log.txt",
    "full_log.log",
    "full_log.txt",
]

RUNTIME_DIRS = [
    "captures",
]

OPTIONAL_RESET_FILES = {
    "permissions": ["permissions.json"],
}

PRESERVED = [
    "config.json",
    "chatters.json",
    "generated_chatters.json",
    "models/",
]


def _remove_file(path: Path, removed: list[str]) -> None:
    if not path.exists():
        return
    path.unlink()
    removed.append(str(path))


def _remove_dir(path: Path, removed: list[str]) -> None:
    if not path.exists():
        return
    shutil.rmtree(path)
    removed.append(str(path))


def reset_runtime(data_dir: Path, reset_permissions: bool = False, dry_run: bool = False) -> tuple[list[str], list[str]]:
    removed: list[str] = []
    planned: list[str] = []

    for relative in RUNTIME_FILES:
        path = data_dir / relative
        if path.exists():
            planned.append(str(path))
            if not dry_run:
                _remove_file(path, removed)

    for relative in RUNTIME_DIRS:
        path = data_dir / relative
        if path.exists():
            planned.append(str(path))
            if not dry_run:
                _remove_dir(path, removed)

    if reset_permissions:
        for relative in OPTIONAL_RESET_FILES["permissions"]:
            path = data_dir / relative
            if path.exists():
                planned.append(str(path))
                if not dry_run:
                    _remove_file(path, removed)

    return planned, removed


def main() -> int:
    parser = argparse.ArgumentParser(description="Reset runtime memory, logs, captures, and generated artifacts without touching code or model files.")
    parser.add_argument("--reset-permissions", action="store_true", help="Also remove permissions.json so the app asks for permissions again.")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be removed without deleting anything.")
    args = parser.parse_args()

    data_dir = Path(DATA_DIR)
    planned, removed = reset_runtime(data_dir, reset_permissions=args.reset_permissions, dry_run=args.dry_run)

    mode = "DRY-RUN" if args.dry_run else "RESET"
    print(f"[{mode}] data_dir={data_dir}")
    print("[PRESERVE] " + ", ".join(PRESERVED))
    if args.reset_permissions:
        print("[OPTION] permissions.json will be reset")

    if not planned:
        print("[RESULT] nothing to remove")
        return 0

    for item in planned:
        print(f"[TARGET] {item}")

    if args.dry_run:
        print(f"[RESULT] would remove {len(planned)} paths")
        return 0

    print(f"[RESULT] removed {len(removed)} paths")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
