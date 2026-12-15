"""Privacy filter: hides client personal data before it leaves the laptop.

Employees sometimes paste real details into a chat ("client A123456789
asked..."). Policy KP-IT-02 says client data must not go to outside AI
tools, so PolicyPal replaces these patterns with placeholders like
[PASSPORT] before the question is sent to Claude or saved in the logs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Order matters: longer and more specific patterns go first.
PATTERNS: list[tuple[str, re.Pattern]] = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    # USCIS receipt number, e.g. IOE0912345678, EAC2390012345
    ("USCIS_RECEIPT", re.compile(r"\b(?:EAC|WAC|LIN|SRC|NBC|MSC|IOE|YSC)\d{10}\b", re.I)),
    # Alien Registration Number (A-Number), e.g. A123456789 or A-123-456-789
    ("A_NUMBER", re.compile(r"\bA-?\d{3}-?\d{3}-?\d{2,3}\b", re.I)),
    # Aadhaar, 12 digits, often written 1234 5678 9012
    ("AADHAAR", re.compile(r"\b\d{4}[ -]?\d{4}[ -]?\d{4}\b")),
    # US Social Security Number
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    # Indian PAN card, e.g. ABCDE1234F
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    # Passport: Indian format is 1 letter + 7 digits, e.g. K1234567
    ("PASSPORT", re.compile(r"\b[A-Z]\d{7}\b")),
    # I-94 record number: 11 characters, digits with one letter allowed
    ("I94_NUMBER", re.compile(r"\b\d{9}[A-Z]\d\b")),
    # Phone numbers: +91 98765 43210, (415) 555-0134, 9876543210
    ("PHONE", re.compile(r"(?<!\w)(?:\+\d{1,3}[ -]?)?(?:\(\d{3}\)\s?\d{3}-\d{4}|\d{5}[ -]?\d{5}|\d{3}[ -]\d{3}[ -]\d{4})(?!\w)")),
]


@dataclass
class RedactionResult:
    text: str
    found: dict[str, int] = field(default_factory=dict)

    @property
    def changed(self) -> bool:
        return bool(self.found)

    def summary(self) -> str:
        return ", ".join(f"{n} x {kind.replace('_', ' ').lower()}" for kind, n in self.found.items())


# Company addresses like hr@kaveripathway.example are not personal data.
COMPANY_EMAIL_DOMAIN = "@kaveripathway.example"


def redact(text: str) -> RedactionResult:
    found: dict[str, int] = {}
    for kind, pattern in PATTERNS:
        def replace(match: re.Match, kind: str = kind) -> str:
            if kind == "EMAIL" and match.group(0).lower().endswith(COMPANY_EMAIL_DOMAIN):
                return match.group(0)
            found[kind] = found.get(kind, 0) + 1
            return f"[{kind}]"
        text = pattern.sub(replace, text)
    return RedactionResult(text=text, found=found)
