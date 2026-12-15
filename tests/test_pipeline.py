"""Automatic checks for PolicyPal. Run with:  python -m pytest -q

These tests use a tiny fake embedding model and a fake Claude, so they
run offline in a few seconds and cost nothing."""

import hashlib
import math
import re
from types import SimpleNamespace

import pytest
from qdrant_client import QdrantClient, models

from policypal import assistant as assistant_mod
from policypal import config, logger
from policypal.assistant import PolicyAssistant, Turn, format_excerpts
from policypal.parsing import load_all
from policypal.privacy import redact
from policypal.search import PolicyIndex

WORD = re.compile(r"[a-z0-9]+")


def _words(text):
    return WORD.findall(text.lower())


def _bucket(word, size):
    return int(hashlib.md5(word.encode()).hexdigest(), 16) % size


class FakeEmbedder:
    """Bag-of-words vectors: good enough to test the plumbing."""
    dense_size = 256

    def _dense(self, text):
        v = [0.0] * self.dense_size
        for w in _words(text):
            v[_bucket(w, self.dense_size)] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def _sparse(self, text):
        counts = {}
        for w in _words(text):
            i = _bucket(w, 100_000)
            counts[i] = counts.get(i, 0) + 1.0
        return models.SparseVector(indices=list(counts), values=list(counts.values()))

    def dense_docs(self, texts):
        return [self._dense(t) for t in texts]

    def dense_query(self, text):
        return self._dense(text)

    def sparse_docs(self, texts):
        return [self._sparse(t) for t in texts]

    def sparse_query(self, text):
        return self._sparse(text)

    def rerank(self, query, texts):
        q = set(_words(query))
        return [len(q & set(_words(t))) / (len(q) or 1) for t in texts]


@pytest.fixture(scope="module")
def chunks():
    return load_all()


@pytest.fixture(scope="module")
def index(chunks):
    idx = PolicyIndex(FakeEmbedder(), client=QdrantClient(":memory:"))
    idx.rebuild(chunks)
    return idx


@pytest.fixture(autouse=True)
def temp_logs(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "LOG_DIR", tmp_path / "logs")


# ------------------------------------------------------------ parsing
def test_all_five_policies_parsed(chunks):
    assert {c.policy_id for c in chunks} == {"KP-HR-01", "KP-IT-02", "KP-OPS-03", "KP-DRF-04", "KP-CLI-05"}


def test_no_page_headers_left_in_text(chunks):
    for c in chunks:
        assert "(fictional)" not in c.text
        assert not re.search(r"^Page \d+$", c.text, re.M)


def test_every_chunk_starts_with_a_clause(chunks):
    for c in chunks:
        assert re.match(r"^\d+\.\d+ ", c.text), c.chunk_id
        assert c.clauses and c.clauses[0] == c.text.split(" ", 1)[0]


def test_chunk_ids_are_unique(chunks):
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))


def test_probation_clause_kept_whole(chunks):
    probation = next(c for c in chunks if c.policy_id == "KP-HR-01" and c.section == "3")
    assert "3.4 Leave in the first 30 days of joining is allowed only for medical emergencies" in probation.text


def test_long_section_split_between_clauses(tmp_path):
    from policypal.parsing import _split_long
    text = "\n".join(f"1.{i} " + "word " * 60 for i in range(1, 8))
    parts = _split_long(text, 700)
    assert len(parts) > 1
    assert all(p.startswith("1.") for p in parts)
    assert "\n".join(parts) == text


# ------------------------------------------------------------ search
def test_index_has_all_chunks(index, chunks):
    assert index.count() == len(chunks)


def test_hybrid_search_finds_probation(index):
    result = index.search("leave in first 30 days of joining probation")
    assert result.hits[0].chunk_id.startswith("KP-HR-01-s3")
    assert len(result.hits) == config.TOP_K


def test_exact_keyword_search(index):
    result = index.search("Dhanasar prongs")
    # Both the drafting policy and the strategy SOP mention Dhanasar prongs.
    top2 = [h.chunk_id for h in result.hits[:2]]
    assert any(c.startswith("KP-DRF-04-s3") for c in top2)


def test_role_filter_hides_drafting_policy(index):
    allowed = config.ROLE_ACCESS["Employee"]
    result = index.search("Dhanasar prongs national importance", allowed_policies=allowed)
    assert result.hits
    assert all(h.policy_id in allowed for h in result.hits)


def test_rebuild_replaces_old_index(chunks):
    idx = PolicyIndex(FakeEmbedder(), client=QdrantClient(":memory:"))
    idx.rebuild(chunks)
    idx.rebuild(chunks[:5])
    assert idx.count() == 5


# ------------------------------------------------------------ privacy
@pytest.mark.parametrize("text,kind", [
    ("client passport K1234567 expired", "PASSPORT"),
    ("A-number A123456789", "A_NUMBER"),
    ("receipt IOE0912345678", "USCIS_RECEIPT"),
    ("mail ravi.k@gmail.com now", "EMAIL"),
    ("call +91 98765 43210", "PHONE"),
    ("call (415) 555-0134", "PHONE"),
    ("aadhaar 1234 5678 9012", "AADHAAR"),
    ("PAN ABCDE1234F", "PAN"),
    ("ssn 123-45-6789", "SSN"),
])
def test_redacts_personal_data(text, kind):
    r = redact(text)
    assert f"[{kind}]" in r.text and r.found.get(kind) == 1


@pytest.mark.parametrize("text", [
    "Can I take leave for Sankranti?",
    "What is KP-HR-01 section 3.4?",
    "How long for an I-140 or I-129? Case KP-EB1A-2027-0142.",
    "Email hr@kaveripathway.example about 10 business days",
    "Call extension 111 between 11:00 AM and 10:00 PM",
])
def test_does_not_redact_normal_questions(text):
    r = redact(text)
    assert not r.changed and r.text == text


# ------------------------------------------------------------ assistant (fake Claude)
class FakeStream:
    def __init__(self, text, stop_reason="end_turn"):
        self._text, self._stop = text, stop_reason

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    @property
    def text_stream(self):
        for i in range(0, len(self._text), 7):
            yield self._text[i:i + 7]

    def get_final_message(self):
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=self._text)],
            stop_reason=self._stop, model=config.CLAUDE_MODEL,
            usage=SimpleNamespace(input_tokens=1200, output_tokens=150),
        )


class FakeClaude:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    def _stream(self, **kwargs):
        self.calls.append(kwargs)
        return FakeStream(*self.replies.pop(0))


def test_answer_sends_excerpts_and_streams(index):
    fake = FakeClaude([("Only for emergencies [KP-HR-01 §3.4].",)])
    bot = PolicyAssistant(index, client=fake)
    trace, stream = bot.answer("Can I take leave in my first 30 days of joining?", [])
    text = "".join(stream)
    assert text == "Only for emergencies [KP-HR-01 §3.4]."
    call = fake.calls[0]
    assert call["model"] == config.CLAUDE_MODEL
    assert call["system"] == assistant_mod.SYSTEM_PROMPT
    assert call["fallbacks"] == "default" and call["betas"] == [assistant_mod.FALLBACK_BETA]
    assert "thinking" not in call and "temperature" not in call
    user_msg = call["messages"][-1]["content"]
    assert "<policy_excerpts>" in user_msg and "3.4 Leave in the first 30 days" in user_msg
    assert trace.input_tokens == 1200 and trace.error is None
    events = logger.read_events()
    assert events[-1]["kind"] == "answer" and events[-1]["sources"]


def test_follow_up_is_rewritten(index):
    fake = FakeClaude([("How many sick leaves do employees get per year?",), ("12 days [KP-HR-01 §4.2].",)])
    bot = PolicyAssistant(index, client=fake)
    history = [Turn("user", "How many casual leaves do I get?"), Turn("assistant", "12 [KP-HR-01 §4.1].")]
    trace, stream = bot.answer("what about sick?", history)
    "".join(stream)
    assert trace.search_query == "How many sick leaves do employees get per year?"
    answer_call = fake.calls[1]
    roles = [m["role"] for m in answer_call["messages"]]
    assert roles == ["user", "assistant", "user"]


def test_history_never_starts_with_assistant(index):
    fake = FakeClaude([("rewritten question about leave",), ("ok",)])
    bot = PolicyAssistant(index, client=fake)
    history = [Turn("assistant", "hi")] + [Turn("user", "q"), Turn("assistant", "a")] * 4
    trace, stream = bot.answer("and holidays?", history)
    "".join(stream)
    assert fake.calls[1]["messages"][0]["role"] == "user"


def test_personal_data_never_reaches_claude(index):
    fake = FakeClaude([("ok",)])
    bot = PolicyAssistant(index, client=fake)
    trace, stream = bot.answer("Client K1234567 with receipt IOE0912345678 asked about travel", [])
    "".join(stream)
    sent = str(fake.calls)
    assert "K1234567" not in sent and "IOE0912345678" not in sent
    assert "K1234567" not in logger.log_path().read_text()
    assert trace.redaction.changed


def test_api_error_is_friendly(index):
    import anthropic
    import httpx

    class Broken:
        beta = SimpleNamespace(messages=SimpleNamespace(stream=None))

    def boom(**kwargs):
        req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
        raise anthropic.AuthenticationError("bad key", response=httpx.Response(401, request=req), body=None)

    broken = Broken()
    broken.beta.messages.stream = boom
    bot = PolicyAssistant(index, client=broken)
    trace, stream = bot.answer("How many casual leaves?", [])
    text = "".join(stream)
    assert "API key" in text and trace.error


def test_refusal_gets_polite_message(index):
    fake = FakeClaude([("", "refusal")])
    bot = PolicyAssistant(index, client=fake)
    trace, stream = bot.answer("How many casual leaves?", [])
    assert "contact HR" in "".join(stream)


def test_format_excerpts_empty():
    assert "no matching policy text" in format_excerpts([])
