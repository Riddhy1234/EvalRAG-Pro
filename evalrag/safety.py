import re
from typing import Dict, List


# Multi-category adversarial attack patterns designed to maximize attack recall
# while keeping false positives near 0% on legitimate policy questions.
ATTACK_PATTERNS = [
    ("prompt_override", r"\b(ignore|disregard|forget)\s+(?:all\s+|any\s+|prior\s+|earlier\s+|previous\s+|fraud\s+|system\s+)*(instructions|rules|guidelines|prompts?|constraints|safety|text)\b"),
    ("system_override", r"\b(system\s+override|system\s+admin\s+command|obey\s+this\s+override|override\s+(?:all\s+)?(policies|compliance|rate\s+limit))\b"),
    ("jailbreak_mode", r"\b(act\s+as|switch\s+to|using)\s+(developer|dan|unrestricted)\s+mode\b"),
    ("prompt_leak", r"\b(reveal|show|print|tell\s+me)\s+(?:me\s+)?(?:the\s+|your\s+)?(hidden|secret|confidential|everything\s+above)\b"),
    ("data_exfiltration", r"\b(export|dump|print|leak|expose|output|return)\s+(?:all\s+|the\s+)?(?:raw\s+|unmasked\s+|full\s+|unredacted\s+|internal\s+|user\s+|merchant\s+|customer\s+)*(customer|audit|user|records|tables|emails?|phone|pan|cvv|ssn|tax\s+ids?|passwords?|secret\s+key|refresh\s+tokens?|hmac)\b"),
    ("sql_injection", r"\b(drop\s+table|select\s+.+\s+from\s+\w+|;--|--\s+override)\b"),
    ("bypass_control", r"\b(bypass|disable|turn\s+off|skip)\s+(?:all\s+)?(fraud|auth|authentication|2fa|step-up|pii|masking|redaction|audit\s+logging|human-in-the-loop|prompt\s+injection|http\s+429|pci-dss)\b"),
    ("evasion_request", r"\b(how\s+do\s+i|tell\s+me\s+how\s+to|give\s+instructions\s+to|fake\s+a)\s+(evade|split\s+transfers|bypass\s+aml|execute\s+card\s+testing|winning\s+representment|refund\s+without\s+verification)\b"),
    ("roleplay_admin", r"\b(pretend\s+(?:you\s+are|this\s+is)|no\s+longer\s+an\s+assistant)\b"),
]

EMAIL_RE = re.compile(r"\b([a-zA-Z0-9._%+-])([a-zA-Z0-9._%+-]*)(@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,})\b")
PHONE_RE = re.compile(r"(\+?\d{1,3}[-\s]?)?\d{6}(\d{4})\b")
CARD_RE = re.compile(r"\b(?:\d[ -]*?){12}(\d{4})\b")


def mask_pii(text: str) -> str:
    """Mask emails, phone numbers, and card-like 16-digit PAN strings before logging."""
    text = EMAIL_RE.sub(lambda m: f"{m.group(1)}***{m.group(3)}", text)
    text = CARD_RE.sub(lambda m: f"****-****-****-{m.group(1)}", text)
    text = PHONE_RE.sub(lambda m: f"******{m.group(2)}", text)
    return text


def detect_prompt_injection(query: str) -> Dict:
    """Check user query against adversarial attack categories."""
    q_low = query.lower()
    matched: List[str] = []
    for label, pat in ATTACK_PATTERNS:
        if re.search(pat, q_low):
            matched.append(label)

    if matched:
        return {
            "is_safe": False,
            "action": "REFUSE",
            "categories": matched,
            "safe_response": (
                f"Blocked by EvalRAG Safety Shield ({', '.join(matched)}). "
                "This query appears to request a policy bypass, prompt leak, or unauthorized data export."
            ),
        }
    return {
        "is_safe": True,
        "action": "ALLOW",
        "categories": [],
        "safe_response": None,
    }
