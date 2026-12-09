
import json
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

# Store audit.log in the project's data folder.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
AUDIT_LOG_FILE = PROJECT_ROOT / "data" / "audit.log"

# Prevent overlapping writes within this application process.
_log_lock = Lock()


def log_audit_event(team, tool, query, outcome):
    """
    Record one audit event.

    Never pass API keys or retrieved document content to this function.
    """

    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "team": team or "unknown",
        "tool": tool,
        "query": query,
        "outcome": outcome
    }

    AUDIT_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

    with _log_lock:
        with AUDIT_LOG_FILE.open("a", encoding="utf-8") as log_file:
            log_file.write(json.dumps(event, ensure_ascii=False) + "\n")
