"""All PolicyPal settings in one place.

You can change any value here, or override it in the .env file.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Project folder (the folder that contains app.py)
ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# ---------------------------------------------------------------- Company
COMPANY_NAME = "Kaveri Pathway Immigration Services"
BOT_NAME = "PolicyPal"
HR_CONTACT = "hr@kaveripathway.example (ext. 204)"

# ---------------------------------------------------------------- Folders
POLICY_DIR = Path(os.getenv("POLICYPAL_POLICY_DIR", ROOT / "data" / "policies"))
QDRANT_PATH = Path(os.getenv("POLICYPAL_QDRANT_PATH", ROOT / "data" / "qdrant"))
LOG_DIR = Path(os.getenv("POLICYPAL_LOG_DIR", ROOT / "logs"))
COLLECTION = "kaveri_policies"

# ---------------------------------------------------------------- Claude
CLAUDE_MODEL = os.getenv("POLICYPAL_MODEL", "claude-opus-5-5")
# Effort controls how hard Claude thinks. "low" is fast and cheap and is
# enough for short policy answers. Options: low, medium, high.
CLAUDE_EFFORT = os.getenv("POLICYPAL_EFFORT", "low")
MAX_ANSWER_TOKENS = 4000

# ---------------------------------------------------------------- Search
# Free models that run on your own laptop (downloaded once, about 200 MB).
DENSE_MODEL = "BAAI/bge-small-en-v1.5"          # meaning-based search
SPARSE_MODEL = "Qdrant/bm25"                     # keyword search
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"   # re-sorts the results

CANDIDATES = 15     # how many chunks hybrid search returns
TOP_K = 5           # how many chunks Claude finally reads
MAX_CHUNK_CHARS = 1400  # a section longer than this is split into parts

# ---------------------------------------------------------------- Access
# Which policies each role can search. "*" means every policy.
ROLE_ACCESS = {
    "Employee": ["KP-HR-01", "KP-IT-02", "KP-CLI-05"],
    "Case Team (Writer / Case Manager)": ["KP-HR-01", "KP-IT-02", "KP-OPS-03", "KP-DRF-04", "KP-CLI-05"],
    "HR / Admin": ["*"],
}
DEFAULT_ROLE = "Case Team (Writer / Case Manager)"

# ---------------------------------------------------------------- Limits
# Maximum questions per day for the whole app (0 = no limit). Protects
# your Claude bill when the app is online.
def daily_question_limit() -> int:
    """Read when needed, so a limit set in Streamlit Cloud secrets applies."""
    try:
        return max(0, int(os.getenv("POLICYPAL_DAILY_LIMIT", "0") or 0))
    except ValueError:
        return 0

# ---------------------------------------------------------------- Cost
# US dollars per 1 million tokens, used only for the Insights page estimate.
# Check https://www.anthropic.com/pricing for current prices.
PRICE_PER_MILLION = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}
