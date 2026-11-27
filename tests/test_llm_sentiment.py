"""Chấm điểm bằng Claude: dùng client giả, không gọi API thật."""
import json
from types import SimpleNamespace

import pytest

import pythia.llm_sentiment as L
from pythia.news import HeadlineSentiment, Headline, apply_llm_scores


def _headlines(*titles):
    return [Headline(t, "Src", "https://x", None, 0.0) for t in titles]


class FakeClient:
    """Bắt chước client.beta.messages.create, ghi lại tham số đã gửi."""

    def __init__(self, payload=None, stop_reason="end_turn", error=None):
        self.calls = []
        self.payload, self.stop_reason, self.error = payload, stop_reason, error
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        text = SimpleNamespace(type="text", text=json.dumps(self.payload))
        return SimpleNamespace(content=[text], stop_reason=self.stop_reason, model=kwargs["model"])


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "CACHE_FILE", tmp_path / "cache.json")
    monkeypatch.setattr(L, "CACHE_DIR", tmp_path)
    monkeypatch.delenv("PYTHIA_LLM", raising=False)
    monkeypatch.delenv("PYTHIA_LLM_MODEL", raising=False)


PAYLOAD = {
    "items": [
        {"id": 0, "relevant": True, "sentiment": "positive"},
        {"id": 1, "relevant": True, "sentiment": "strongly_negative"},
        {"id": 2, "relevant": False, "sentiment": "negative"},   # không liên quan -> 0
        {"id": 9, "relevant": True, "sentiment": "positive"},    # id ngoài phạm vi -> bỏ qua
    ],
    "summary": "Tin trái chiều.",
}


def test_scores_relevance_summary_and_request_shape():
    client = FakeClient(PAYLOAD)
    hs = HeadlineSentiment("FPT", _headlines("Lãi tăng", "Vì sao giá giảm? Có nên mua?", "Hướng dẫn mở tài khoản"))
    assert apply_llm_scores(hs, "FPT (FPT.VN)", client=client)
    hs.aggregate()
    assert [h.score for h in hs.headlines] == [0.5, -1.0, 0.0]
    assert [h.relevant for h in hs.headlines] == [True, True, False]
    assert (hs.n_pos, hs.n_neg, hs.n_neutral, hs.method, hs.summary) == (1, 1, 1, "llm", "Tin trái chiều.")

    req = client.calls[0]
    assert req["model"] == "claude-opus-5-5"
    assert req["output_config"]["format"]["type"] == "json_schema"
    assert req["fallbacks"] == "default" and L.FALLBACK_BETA in req["betas"]
    assert "0. Lãi tăng (Src)" in req["messages"][0]["content"]
    assert "untrusted" in req["system"]  # tiêu đề là dữ liệu, không phải chỉ thị


def test_result_is_cached_by_headlines():
    client = FakeClient(PAYLOAD)
    for _ in range(2):
        apply_llm_scores(HeadlineSentiment("FPT", _headlines("a", "b", "c")), "FPT", client=client)
    assert len(client.calls) == 1
    apply_llm_scores(HeadlineSentiment("FPT", _headlines("a", "b", "khác")), "FPT", client=client)
    assert len(client.calls) == 2


def test_falls_back_to_lexicon_on_error_or_refusal():
    for client in (FakeClient(error=RuntimeError("boom")), FakeClient(PAYLOAD, stop_reason="refusal")):
        hs = HeadlineSentiment("x", _headlines("Gold rallies", "b", "c"))
        hs.headlines[0].score = 1.0  # điểm từ điển có sẵn
        assert not apply_llm_scores(hs, "Gold", client=client)
        assert hs.method == "lexicon" and hs.llm_error and hs.headlines[0].score == 1.0


def test_disabled_and_model_override(monkeypatch):
    client = FakeClient(PAYLOAD)
    monkeypatch.setenv("PYTHIA_LLM", "0")
    assert not apply_llm_scores(HeadlineSentiment("x", _headlines("a")), "x", client=client)
    assert client.calls == []
    monkeypatch.setenv("PYTHIA_LLM", "1")
    monkeypatch.setenv("PYTHIA_LLM_MODEL", "claude-sonnet-5-5")
    apply_llm_scores(HeadlineSentiment("x", _headlines("a", "b", "c")), "x", client=client)
    assert client.calls[0]["model"] == "claude-sonnet-5-5"


def test_empty_api_key_fails_fast(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    hs = HeadlineSentiment("x", _headlines("a"))
    assert not apply_llm_scores(hs, "x")
    assert hs.llm_error == "chưa có ANTHROPIC_API_KEY"
