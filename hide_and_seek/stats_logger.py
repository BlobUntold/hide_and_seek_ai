import json
import os
from datetime import datetime, timezone


def append_stat(path: str, record: dict) -> None:
    """Append one JSON record as a JSONL line."""
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)

    payload = {
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        **record,
    }

    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(payload, separators=(",", ":")) + "\n")
