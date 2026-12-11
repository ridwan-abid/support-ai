import json
from pathlib import Path

WORKFLOW_DIR = Path("n8n/workflows")


def sanitize_workflow(path: Path) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))

    for key in ("id", "versionId", "pinData", "tags"):
        data.pop(key, None)
    data["active"] = False

    if isinstance(data.get("meta"), dict):
        data["meta"].pop("instanceId", None)

    for node in data.get("nodes", []):
        creds = node.get("credentials")
        if isinstance(creds, dict):
            for cred_val in creds.values():
                if isinstance(cred_val, dict) and "id" in cred_val:
                    cred_val["id"] = "REPLACE_WITH_CREDENTIAL_ID"

    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Sanitized: {path}")


if __name__ == "__main__":
    for wf_file in sorted(WORKFLOW_DIR.glob("*.json")):
        sanitize_workflow(wf_file)