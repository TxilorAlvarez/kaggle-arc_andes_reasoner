import json
import os
from typing import Dict, Any

TRACE_PATH = "src/artifacts/task_traces.jsonl"


def main() -> None:
    if not os.path.exists(TRACE_PATH):
        print("No trace file found at", TRACE_PATH)
        return

    called = 0
    generated = 0
    selected_reasoning = 0
    fallback_identity = 0

    with open(TRACE_PATH, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except Exception:
                continue

            notes = record.get("notes", {}) or {}
            if notes.get("reasoning_engine_used"):
                called += 1
                generated += int(notes.get("reasoning_engine_hypothesis_count", 0))
                if notes.get("reasoning_engine_selected"):
                    selected_reasoning += 1

            if record.get("notes", {}).get("best_type") == "fallback_identity":
                fallback_identity += 1

    print("reasoning_called:", called)
    print("hypotheses_generated:", generated)
    print("reasoning_selected:", selected_reasoning)
    print("fallback_identity_records:", fallback_identity)


if __name__ == "__main__":
    main()
