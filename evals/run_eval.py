import argparse
import json
from pathlib import Path

from app.agent.nodes import classify_node
from app.agent.state import SupportState
from app.agent.triggers import should_escalate_action


def run_routing_eval(golden_path: Path) -> int:
    rows = [
        json.loads(line)
        for line in golden_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    passed = 0
    for row in rows:
        state: SupportState = {
            "customer_id": "eval_cust",
            "conversation_id": "00000000-0000-0000-0000-000000000001",
            "message": row["message"],
            "history": [],
            "step_count": 0,
        }
        out = classify_node(state, config={})
        pred_intent = out.get("intent")
        pred_escalate = bool(out.get("needs_human")) or (
            pred_intent == "action_request"
            and should_escalate_action(out.get("action_type"))
        )

        ok = (pred_intent == row["expected_intent"]) and (
            pred_escalate == row["expected_escalate"]
        )
        if ok:
            passed += 1
        else:
            print(
                f"[FAIL] {row['id']}: '{row['message']}' -> "
                f"got (intent={pred_intent}, escalate={pred_escalate}), "
                f"expected (intent={row['expected_intent']}, escalate={row['expected_escalate']})"
            )

    accuracy = (passed / len(rows) * 100.0) if rows else 0.0
    print(f"\nRouting Accuracy: {accuracy:.1f}% ({passed}/{len(rows)}) [Target >= 90.0%]")
    return 0 if accuracy >= 90.0 else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Milestone 4 routing accuracy.")
    parser.add_argument(
        "--golden-set",
        type=Path,
        default=Path("evals/routing_golden_set.jsonl"),
    )
    args = parser.parse_args()
    raise SystemExit(run_routing_eval(args.golden_set))