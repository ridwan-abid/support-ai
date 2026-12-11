import re

HIGH_VALUE_REFUND_THRESHOLD = 250.0
CANCELLATION_WINDOW_MINUTES = 60

ALWAYS_ESCALATE_ACTIONS = frozenset(
    {"refund", "return", "address_change", "damaged_item", "other_action"}
)

_HUMAN_REQUEST_PHRASES = (
    "human agent",
    "real person",
    "speak to a human",
    "talk to a human",
    "talk to a person",
    "speak to a manager",
    "talk to a manager",
    "supervisor",
    "representative",
    "human please",
)

_ANGRY_OR_LEGAL_PATTERNS = (
    r"\blawyer\b",
    r"\battorney\b",
    r"\blawsuit\b",
    r"\bsue\b",
    r"\blegal action\b",
    r"\bchargeback\b",
    r"\bdispute with my bank\b",
    r"\bbetter business bureau\b",
    r"\bbbb\b",
    r"\bftc\b",
    r"\bscam\b",
    r"\bfraud\b",
    r"\bthieves\b",
    r"\bridiculous\b",
    r"\bunacceptable\b",
    r"\bfurious\b",
    r"\bworse service\b",
    r"\bworst company\b",
)

_UNAUTHORIZED_REFUND_PROMISES = (
    "refund has been approved",
    "approved your refund",
    "processed your refund",
    "issued your refund",
    "refund is approved",
    "we will refund you right away",
)

_ORDER_ID_REGEX = re.compile(r"\bORD-\d{3,10}\b", re.IGNORECASE)

def extract_order_id_regex(text: str) -> str | None:
    match = _ORDER_ID_REGEX.search(text)
    return match.group(0).upper() if match else None


def detect_human_request(text: str) -> bool:
    lowered = text.lower()
    return any(phrase in lowered for phrase in _HUMAN_REQUEST_PHRASES)


def detect_angry_or_legal(text: str) -> str | None:
    lowered = text.lower()
    for pattern in _ANGRY_OR_LEGAL_PATTERNS:
        if re.search(pattern, lowered):
            return "angry_or_legal_language"
    return None


def detect_unauthorized_refund_promise(reply: str) -> bool:
    lowered = reply.lower()
    return any(phrase in lowered for phrase in _UNAUTHORIZED_REFUND_PROMISES)


def should_escalate_action(action_type: str | None) -> bool:
    if not action_type:
        return True
    return action_type in ALWAYS_ESCALATE_ACTIONS