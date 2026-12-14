"""Tests the hand-written agent loop and JSON repair against a fake OpenAI-compatible backend."""
import json
from datetime import datetime, timezone

from fbench.agents import OpenForecaster
from fbench.llm import LLMClient, extract_json
from fbench.retrieval import PointInTimeSearch
from fbench.schema import Evidence, Question

UTC = timezone.utc


class FakeLLM(LLMClient):
    """Returns scripted replies; the first forecast reply is broken JSON to exercise the retry path."""

    def __init__(self, replies):
        super().__init__(model="fake")
        self.replies = list(replies)
        self.calls = 0

    def chat(self, messages, usage=None, json_mode=False, sample_idx=0):
        self.calls += 1
        return self.replies.pop(0)


def test_no_evidence_control_arm_never_searches():
    from fbench.agents import NoEvidenceForecaster
    q = Question(id="q", title="Will X happen?", cutoff=datetime(2026, 6, 1, tzinfo=UTC),
                 resolved_at=datetime(2026, 6, 8, tzinfo=UTC), outcome=1)
    llm = FakeLLM([json.dumps({"probability": p, "rationale": "prior only"}) for p in (0.2, 0.9, 0.4)])
    searcher = PointInTimeSearch(q.cutoff, backend=lambda query, cutoff: 1 / 0)      # any search would blow up
    agent = NoEvidenceForecaster(llm, n_samples=3)
    res = agent.run(q, searcher)
    assert res.forecast.probability == 0.4 and searcher.seen == [] and llm.calls == 3
    assert agent.model_id == "fake@no-evidence@x3" and res.steps[0].startswith("forecast(no evidence)")


def test_extract_json_handles_fences_and_prose():
    assert extract_json('Sure!\n```json\n{"a": 1}\n```') == {"a": 1}


def test_loop_searches_and_repairs_bad_json():
    q = Question(id="q1", title="Fed cut in March?", cutoff=datetime(2026, 3, 1, tzinfo=UTC),
                 resolved_at=datetime(2026, 3, 20, tzinfo=UTC), outcome=1)
    docs = [Evidence(url="a", title="Fed signals cut", published_at=datetime(2026, 2, 20, tzinfo=UTC)),
            Evidence(url="b", title="Fed cuts rates", published_at=datetime(2026, 3, 19, tzinfo=UTC))]
    research = FakeLLM([json.dumps({"queries": ["Fed cut"], "done": False}),
                        json.dumps({"queries": [], "done": True}),
                        "Brief: signals point to a cut [0]."])
    forecaster = FakeLLM(["probability is about 0.7",                       # invalid -> retry
                          '{"probability": 0.7, "rationale": "signals [0]", "key_evidence": [0]}'])
    searcher = PointInTimeSearch(q.cutoff, offline_docs=docs)
    res = OpenForecaster(research, forecaster).run(q, searcher)
    assert res.forecast.probability == 0.7
    assert forecaster.calls == 2                       # one repair round
    assert [d.url for d in searcher.seen] == ["a"]     # leaky post-cutoff doc never reached the agent
    assert [st.split(":")[0].split("#")[0] for st in res.steps] == ["plan", "search", "plan", "brief", "forecast"]


def test_http_client_parses_usage_and_caches(monkeypatch, tmp_path):
    """Exercises the real HTTP path against a stubbed OpenAI-compatible response."""
    import fbench.llm as llm_mod
    from fbench.llm import Usage
    from fbench.llm_cache import LLMCache

    calls = []

    class Resp:
        status_code = 200
        headers = {}

        def raise_for_status(self): pass
        def json(self):
            return {"choices": [{"message": {"content": "hi"}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}

    monkeypatch.setattr(llm_mod.requests, "post", lambda url, **kw: calls.append((url, kw["json"])) or Resp())
    c = LLMClient(model="qwen2.5:7b", base_url="http://x/v1", cache=LLMCache(tmp_path / "c.sqlite"), price_per_mtok=(1, 2))
    u = Usage()
    assert c.chat([{"role": "user", "content": "q"}], u) == "hi"
    assert c.chat([{"role": "user", "content": "q"}], u) == "hi"     # second call served from cache
    assert len(calls) == 1 and calls[0][0] == "http://x/v1/chat/completions"
    assert u.input_tokens == 10 and abs(u.cost_usd - 20e-6) < 1e-12


def test_anthropic_provider_payload(monkeypatch):
    import fbench.llm as llm_mod
    from fbench.llm import Usage
    sent = {}

    class Resp:
        status_code = 200
        headers = {}

        def raise_for_status(self): pass
        def json(self):
            return {"content": [{"type": "text", "text": '{"a": 1}'}], "usage": {"input_tokens": 7, "output_tokens": 3}}

    def fake_post(url, **kw):
        sent.update(url=url, **kw)
        return Resp()

    monkeypatch.setattr(llm_mod.requests, "post", fake_post)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    c = LLMClient(model="claude-haiku-5-5")
    assert c.provider == "anthropic"
    u = Usage()
    out = c.chat([{"role": "system", "content": "be calibrated"}, {"role": "user", "content": "hi"}], u, json_mode=True)
    assert out == '{"a": 1}' and u.input_tokens == 7
    assert sent["url"] == "https://api.anthropic.com/v1/messages"
    assert sent["headers"]["x-api-key"] == "test-key"
    assert sent["json"]["system"] == "be calibrated" and all(m["role"] != "system" for m in sent["json"]["messages"])
    # current Claude models reject non-default sampling parameters and think by default
    assert "temperature" not in sent["json"] and "seed" not in sent["json"]
    assert sent["json"]["output_config"] == {"effort": "low"} and sent["json"]["max_tokens"] >= 8000


def test_anthropic_refusal_and_truncation_are_errors(monkeypatch):
    import pytest

    import fbench.llm as llm_mod

    def resp(payload):
        class Resp:
            status_code = 200
            headers = {}

            def raise_for_status(self): pass
            def json(self): return payload
        return Resp()

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    c = LLMClient(model="claude-haiku-5-5")
    monkeypatch.setattr(llm_mod.requests, "post", lambda url, **kw: resp({"content": [], "stop_reason": "refusal", "stop_details": {"category": "cyber"}}))
    with pytest.raises(RuntimeError, match="declined"):
        c.chat([{"role": "user", "content": "hi"}])
    monkeypatch.setattr(llm_mod.requests, "post", lambda url, **kw: resp({"content": [{"type": "text", "text": "half"}], "stop_reason": "max_tokens"}))
    with pytest.raises(RuntimeError, match="max_tokens"):
        c.chat([{"role": "user", "content": "hi"}])


def test_provider_detection():
    from fbench.llm import detect_provider
    assert detect_provider("claude-sonnet-5-5") == "anthropic"
    assert detect_provider("gpt-x") == "openai"
    assert detect_provider("qwen2.5:7b") == "local"


def test_retries_on_rate_limit_then_succeeds(monkeypatch):
    import fbench.llm as llm_mod
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)
    codes = [429, 503, 200]

    class Resp:
        def __init__(self, code):
            self.status_code, self.headers = code, {"retry-after": "0"}
        def raise_for_status(self): pass
        def json(self):
            return {"choices": [{"message": {"content": "ok"}}], "usage": {}}

    monkeypatch.setattr(llm_mod.requests, "post", lambda url, **kw: Resp(codes.pop(0)))
    assert LLMClient(model="qwen2.5:7b", base_url="http://x/v1").chat([{"role": "user", "content": "q"}]) == "ok"
    assert codes == []


def test_non_retryable_error_fails_fast(monkeypatch):
    import pytest
    import requests

    import fbench.llm as llm_mod
    calls = []

    class Resp:
        status_code, headers = 401, {}
        def raise_for_status(self):
            raise requests.HTTPError("401")

    monkeypatch.setattr(llm_mod.requests, "post", lambda url, **kw: calls.append(1) or Resp())
    with pytest.raises(requests.HTTPError):
        LLMClient(model="qwen2.5:7b", base_url="http://x/v1").chat([{"role": "user", "content": "q"}])
    assert len(calls) == 1


def test_ensemble_takes_median():
    q = Question(id="q2", title="X?", cutoff=datetime(2026, 3, 1, tzinfo=UTC),
                 resolved_at=datetime(2026, 3, 20, tzinfo=UTC), outcome=1)
    research = FakeLLM([json.dumps({"queries": [], "done": True}), "brief"])
    forecaster = FakeLLM([json.dumps({"probability": p, "rationale": str(p)}) for p in (0.9, 0.3, 0.6)])
    res = OpenForecaster(research, forecaster, n_samples=3).run(q, PointInTimeSearch(q.cutoff, offline_docs=[]))
    assert res.forecast.probability == 0.6 and res.forecast.rationale == "0.6"
