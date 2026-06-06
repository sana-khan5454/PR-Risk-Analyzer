from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_CSV_PATH = PROJECT_ROOT / "data" / "raw_commits.csv"
OUTPUT_PATH = PROJECT_ROOT / "incidents" / "risky_prs.json"
RISK_KEYWORDS = [
    "revert",
    "hotfix",
    "breaking",
    "regression",
    "rollback",
    "emergency",
    "outage",
    "critical",
    "fix prod",
    "broke",
]
SAMPLE_SIZE = 50
RANDOM_STATE = 42
CANONICAL_INCIDENTS = [
    {
        "pr_title": "Revert payment gateway integration",
        "description": (
            "Reverts #1892. Stripe webhook signature validation broke for all "
            "live transactions after deploy."
        ),
        "what_broke": (
            "All payment webhooks failed validation, transactions not recorded "
            "for 2 hours"
        ),
        "resolution": (
            "Rolled back. Added webhook signature test in staging before any "
            "payment code changes."
        ),
    },
    {
        "pr_title": "Hotfix: Remove deprecated API v1 endpoints",
        "description": (
            "Removes 6 legacy payment API v1 endpoints that were marked "
            "deprecated during the Stripe migration. Some internal billing "
            "services still using them."
        ),
        "what_broke": "Internal billing service started returning 404 immediately after deploy",
        "resolution": (
            "Re-added endpoints as stubs returning 410 Gone. Coordinated removal "
            "with all dependent teams first."
        ),
    },
]


def clean_message(message: object) -> str:
    text = "" if pd.isna(message) else str(message)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def first_line(message: str) -> str:
    for line in message.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped[:180]
    return "Risky production change"


def infer_domain(message: str) -> str:
    lower = message.lower()
    domain_keywords = [
        ("payment", ["payment", "stripe", "checkout", "billing", "invoice"]),
        ("authentication", ["auth", "login", "jwt", "token", "session"]),
        ("database", ["database", "db", "migration", "schema", "query", "pool"]),
        ("deployment", ["deploy", "rollback", "release", "prod", "production"]),
        ("API", ["api", "endpoint", "contract", "request", "response"]),
        ("frontend", ["ui", "frontend", "css", "component", "page"]),
        ("infrastructure", ["cache", "queue", "worker", "memory", "timeout"]),
    ]

    for domain, keywords in domain_keywords:
        if any(keyword in lower for keyword in keywords):
            return domain
    return "application"


def generate_what_broke(message: str) -> str:
    lower = message.lower()
    domain = infer_domain(message)

    if "rollback" in lower or "revert" in lower:
        return f"A previous {domain} change caused production instability and had to be rolled back."
    if "outage" in lower:
        return f"The {domain} change contributed to a user-visible outage after deployment."
    if "regression" in lower or "broke" in lower or "breaking" in lower:
        return f"The {domain} change introduced a regression that broke an existing production workflow."
    if "hotfix" in lower or "emergency" in lower or "critical" in lower:
        return f"A critical {domain} path failed in production and required an urgent fix."
    if "fix prod" in lower:
        return f"The {domain} behavior failed only in production and was not caught before release."

    return f"The {domain} change carried release risk and caused unexpected production behavior."


def generate_resolution(message: str) -> str:
    domain = infer_domain(message)
    lower = message.lower()

    if "test" in lower:
        return f"Patched the {domain} issue, expanded regression coverage, and verified the fix in staging."
    if "rollback" in lower or "revert" in lower:
        return f"Rolled back the risky {domain} change, identified the missing validation, and re-released behind a safer rollout path."
    if domain == "database":
        return "Reverted the database change, replayed migrations in staging, and added query and migration checks before release."
    if domain == "payment":
        return "Restored the previous payment path, added sandbox transaction coverage, and required payment QA sign-off."
    if domain == "authentication":
        return "Restored session compatibility, added active-login regression tests, and validated token behavior before redeploying."

    return f"Released a targeted fix, added monitoring for the {domain} path, and documented the release checklist gap."


def find_message_column(dataframe: pd.DataFrame) -> str:
    normalized = {column.lower().strip(): column for column in dataframe.columns}
    if "message" in normalized:
        return normalized["message"]

    candidates = [column for key, column in normalized.items() if "message" in key or "commit" in key]
    if candidates:
        return candidates[0]

    raise ValueError(
        "Could not find a commit message column. Expected a column named `message`."
    )


def main() -> None:
    if not RAW_CSV_PATH.exists():
        raise FileNotFoundError(
            f"Missing {RAW_CSV_PATH}. Download the Kaggle dataset and save it as data/raw_commits.csv."
        )

    print("Loading raw_commits.csv...")
    dataframe = pd.read_csv(RAW_CSV_PATH)
    print(f"Total rows loaded: {len(dataframe)}")
    message_column = find_message_column(dataframe)

    print("Filtering for risky keywords...")
    keyword_pattern = "|".join(re.escape(keyword) for keyword in RISK_KEYWORDS)
    messages = dataframe[message_column].fillna("").astype(str)
    filtered = dataframe[messages.str.contains(keyword_pattern, case=False, regex=True)].copy()
    print(f"Risky commits found: {len(filtered)}")

    if filtered.empty:
        raise ValueError("No risky commit messages matched the configured keywords.")

    sample_count = max(0, min(SAMPLE_SIZE - len(CANONICAL_INCIDENTS), len(filtered)))
    print("Sampling 50 representative entries...")
    sampled = filtered.sample(n=sample_count, random_state=RANDOM_STATE)

    print("Converting to risky_prs.json format...")
    incidents = []
    for incident in CANONICAL_INCIDENTS:
        incidents.append(
            {
                "id": len(incidents) + 1,
                "pr_title": incident["pr_title"],
                "description": incident["description"],
                "what_broke": incident["what_broke"],
                "resolution": incident["resolution"],
            }
        )

    for _, row in sampled.iterrows():
        description = clean_message(row[message_column])
        incidents.append(
            {
                "id": len(incidents) + 1,
                "pr_title": first_line(description),
                "description": description,
                "what_broke": generate_what_broke(description),
                "resolution": generate_resolution(description),
            }
        )

    incidents = incidents[:SAMPLE_SIZE]

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(incidents, file, indent=2, ensure_ascii=False)

    print(f"Saved {len(incidents)} entries to incidents/risky_prs.json")
    print("Done.")


if __name__ == "__main__":
    main()
