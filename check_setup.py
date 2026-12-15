"""Checks that everything PolicyPal needs is ready. Run with:

    python check_setup.py

It checks your Python version, the PDFs, the API key, downloads the free
search models, and sends one tiny test message to Claude (costs less
than 1 paisa)."""

import os
import sys

OK, FAIL = "  [OK]  ", "  [!!]  "


def main() -> int:
    problems = 0
    print("Checking PolicyPal setup...\n")

    if sys.version_info >= (3, 10):
        print(f"{OK}Python {sys.version.split()[0]}")
    else:
        print(f"{FAIL}Python {sys.version.split()[0]} is too old. Install Python 3.12 from python.org.")
        return 1

    try:
        from policypal import config
        from policypal.parsing import load_all
    except ImportError as exc:
        print(f"{FAIL}A package is missing ({exc.name}). Run: pip install -r requirements.txt")
        return 1
    print(f"{OK}Packages installed")

    try:
        chunks = load_all()
        print(f"{OK}{len({c.policy_id for c in chunks})} policy PDFs read ({len(chunks)} chunks)")
    except Exception as exc:
        print(f"{FAIL}Policy PDFs: {exc}")
        problems += 1

    key = os.getenv("ANTHROPIC_API_KEY", "")
    if key.startswith("sk-ant-"):
        print(f"{OK}API key found in .env")
    else:
        print(f"{FAIL}No API key. In Codespaces: add the ANTHROPIC_API_KEY secret (see README), then rebuild. "
              "On your own computer: copy .env.example to .env and paste your key after ANTHROPIC_API_KEY=")
        problems += 1

    print("  ...    Loading search models (first time downloads about 200 MB, please wait)")
    try:
        from policypal.search import FastEmbedder
        emb = FastEmbedder()
        scores = emb.rerank("laptop is broken", ["Raise a P1 ticket if your laptop is damaged.", "Holidays list"])
        assert scores[0] > scores[1]
        print(f"{OK}Search models work")
    except Exception as exc:
        print(f"{FAIL}Search models: {exc}")
        problems += 1

    if key.startswith("sk-ant-"):
        try:
            import anthropic
            client = anthropic.Anthropic()
            msg = client.messages.create(
                model=config.CLAUDE_MODEL, max_tokens=1000,
                output_config={"effort": "low"},
                messages=[{"role": "user", "content": "Reply with just the word OK."}],
            )
            text = "".join(b.text for b in msg.content if b.type == "text").strip()
            print(f"{OK}Claude ({config.CLAUDE_MODEL}) replied: {text[:20]}")
        except Exception as exc:
            from policypal.assistant import friendly_error
            print(f"{FAIL}Claude: {friendly_error(exc)}")
            problems += 1

    print()
    if problems:
        print(f"{problems} problem(s) found. Fix the [!!] lines above and run this again.")
        return 1
    print("All good! Start PolicyPal with:  python -m streamlit run app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
