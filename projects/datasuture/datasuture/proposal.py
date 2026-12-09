from dataclasses import dataclass
import json

STATUSES = {"repair", "no_change", "needs_clarification"}


@dataclass(frozen=True)
class Proposal:
    status: str
    sql: str | None = None
    question: str | None = None


def parse_proposal(value: object) -> Proposal:
    if isinstance(value, str):
        if len(value) > 18_000:
            raise ValueError("response too large")

        def unique_object(items):
            if len({key for key, _ in items}) != len(items):
                raise ValueError("duplicate JSON keys")
            return dict(items)

        try:
            value = json.loads(value, object_pairs_hook=unique_object)
        except (json.JSONDecodeError, RecursionError) as error:
            raise ValueError("response must be one JSON object") from error
    if not isinstance(value, dict) or not isinstance(value.get("status"), str):
        raise ValueError("unknown repair status")
    status = value["status"]
    sql, question = value.get("sql"), value.get("question")
    if status not in STATUSES:
        raise ValueError("unknown repair status")
    if status == "repair":
        if not isinstance(sql, str) or not sql.strip() or question is not None:
            raise ValueError("repair requires SQL and no question")
    elif sql is not None:
        raise ValueError("SQL is allowed only for repair")
    if status == "needs_clarification":
        if not isinstance(question, str) or not question.strip() or len(question) > 600:
            raise ValueError("clarification requires a bounded question")
    elif question is not None:
        raise ValueError("question is allowed only for clarification")
    return Proposal(status, sql, question)
