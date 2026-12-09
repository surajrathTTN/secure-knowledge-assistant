
import json

from backend.services.audit_logger import (
    AUDIT_LOG_FILE,
    log_audit_event
)


def test_audit_logger():
    log_audit_event(
        team="finance",
        tool="POST /ask",
        query="How many years should financial records be retained?",
        outcome="refused"
    )

    assert AUDIT_LOG_FILE.exists()

    with AUDIT_LOG_FILE.open("r", encoding="utf-8") as file:
        lines = file.readlines()

    event = json.loads(lines[-1])

    assert event["team"] == "finance"
    assert event["tool"] == "POST /ask"
    assert event["outcome"] == "refused"
    assert "timestamp" in event
    assert "query" in event

    # Confirm that no API key or retrieved document content is stored.
    assert "api_key" not in event
    assert "content" not in event

    print("\nPASS: Audit logger test successful!")
    print("Audit event:", event)


if __name__ == "__main__":
    test_audit_logger()
