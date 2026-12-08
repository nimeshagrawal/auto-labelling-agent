"""Helpers for the shared agent contract: messages in, messages out."""


def last_human_text(messages: list) -> str:
    for m in reversed(messages):
        if getattr(m, "type", None) == "human":
            c = m.content
            return c if isinstance(c, str) else " ".join(b.get("text", "") for b in c if isinstance(b, dict))
    return ""


def review_request(name: str, description: str, args: dict) -> dict:
    """Interrupt payload in the shape Agent Chat UI renders as approve / edit / reject buttons."""
    return {
        "action_requests": [{"name": name, "args": args, "description": description}],
        "review_configs": [{"action_name": name, "allowed_decisions": ["approve", "edit", "reject"]}],
    }


def review_answer(answer: dict) -> tuple[str, dict, str]:
    """Turn the resume value {"decisions": [{"type": ...}]} into (decision_type, edited_args, reviewer_message).

    reviewer_message is the text a reviewer types with a reject, e.g. "no product reviews or ads".
    """
    d = answer["decisions"][0]
    return d["type"], (d.get("edited_action") or {}).get("args", {}), d.get("message") or ""
