"""Build (or rebuild) PolicyPal's search index from the PDFs.

Run it with:   python ingest.py

Run it again whenever you add, remove or change a PDF in data/policies.
Close the chat app first (Ctrl + C in its window), because only one
program can use the index folder at a time. Or use the "Rebuild index"
button in the app, which works while the app is open.
"""

import sys

from policypal import config
from policypal.parsing import load_all
from policypal.search import FastEmbedder, PolicyIndex


def main() -> int:
    print(f"Reading PDFs from {config.POLICY_DIR} ...")
    try:
        chunks = load_all()
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1
    policies = sorted({c.policy_id for c in chunks})
    print(f"Found {len(policies)} policies and cut them into {len(chunks)} chunks.")

    print("Loading the search models (the first run downloads about 200 MB) ...")
    embedder = FastEmbedder()

    try:
        index = PolicyIndex(embedder)
    except RuntimeError as exc:
        print(f"ERROR: {exc}\nIs the chat app still running? Close it and try again.")
        return 1
    n = index.rebuild(chunks)
    index.close()
    print(f"Done. Indexed {n} chunks from: {', '.join(policies)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
