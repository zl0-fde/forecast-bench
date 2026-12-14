from datetime import datetime, timezone

from fbench.evaluate import brier, ece, log_loss, summarize
from fbench.retrieval import LeakageGuard, PointInTimeSearch
from fbench.schema import Evidence, ForecastRecord

UTC = timezone.utc
CUT = datetime(2026, 6, 1, tzinfo=UTC)


def _doc(day):
    return Evidence(url=f"u{day}", title="t", published_at=datetime(2026, 6, day, tzinfo=UTC) if day else datetime(2026, 5, 20, tzinfo=UTC))


def test_guard_drops_future_docs():
    g = LeakageGuard(CUT)
    kept = g.filter([_doc(0), _doc(1), _doc(15)])
    assert len(kept) == 1 and g.dropped == 2   # a doc published exactly at cutoff is dropped too


def test_point_in_time_search_records_drops():
    s = PointInTimeSearch(CUT, offline_docs=[_doc(0), _doc(15)])
    assert len(s.search("t")) == 1 and s.guard.dropped == 1


def test_scores():
    assert brier(0.5, 1) == 0.25
    assert abs(log_loss(0.5, 0) - 0.6931) < 1e-3


def _rec(p, y, mem=False):
    return ForecastRecord(run_id="r", question_id=str(p), model_id="m", cutoff=CUT, probability=p, outcome=y, memorization_flag=mem)


def test_perfect_calibration_has_zero_ece():
    recs = [_rec(0.0, 0)] * 5 + [_rec(1.0, 1)] * 5
    assert ece(recs) == 0


def test_memorized_questions_excluded():
    s = summarize([_rec(0.9, 1), _rec(0.99, 1, mem=True)])
    assert s["n"] == 1 and s["excluded_memorized"] == 1


def test_evidence_snapshot_replays_and_still_guards(tmp_path):
    from fbench.retrieval import EvidenceStore
    store = EvidenceStore(tmp_path / "ev.sqlite")
    calls = []

    def backend(q, cutoff):
        calls.append(q)
        return [_doc(0), _doc(15)]          # second doc is after the cutoff

    live = PointInTimeSearch(CUT, backend=backend, store=store)
    assert len(live.search("fed")) == 1
    replay = PointInTimeSearch(CUT, backend=backend, store=store, frozen=True)
    assert len(replay.search("fed")) == 1 and replay.guard.dropped == 1   # guard applies to snapshot hits
    assert len(calls) == 1                                                 # replay never hit the backend
    assert PointInTimeSearch(CUT, backend=backend, store=store, frozen=True).search("new query") == []


def test_llm_cache_works_from_worker_threads(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from fbench.llm_cache import LLMCache
    cache = LLMCache(tmp_path / "c.sqlite")          # created in this thread, used in the pool

    def work(i):
        cache.put(f"k{i}", {"i": i})
        return cache.get(f"k{i}")["i"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(work, range(40))) == list(range(40))
    assert cache.hits == 40 and cache.get("missing") is None and cache.misses == 1


def _market(**over):
    m = {"id": "1", "question": "Will X happen by July?", "outcomes": '["Yes", "No"]', "outcomePrices": '["1", "0"]',
         "volume": "80000.5", "endDate": "2026-07-01T04:00:00Z", "closedTime": "2026-06-04 00:34:19.992417+00"}
    return {**m, **over}


def test_cutoff_uses_actual_close_when_market_settles_early():
    from fbench.questions import market_to_question
    q = market_to_question(_market())
    assert q.outcome == 1 and q.resolved_at == datetime(2026, 6, 4, 0, 34, 19, 992417, tzinfo=UTC)
    assert q.cutoff == datetime(2026, 5, 28, 0, 34, 19, 992417, tzinfo=UTC)      # 7 days before the real close
    late = market_to_question(_market(closedTime="2026-07-02 10:00:00+00"))       # closed after the scheduled end
    assert late.resolved_at == datetime(2026, 7, 1, 4, tzinfo=UTC)
    assert market_to_question(_market(closedTime=None)).resolved_at == datetime(2026, 7, 1, 4, tzinfo=UTC)


def test_market_filters():
    from fbench.questions import market_to_question
    assert market_to_question(_market(outcomes='["Over", "Under"]')) is None
    assert market_to_question(_market(volume="999.99")) is None
    assert market_to_question(_market(outcomePrices='["0.6", "0.4"]')) is None       # not cleanly resolved
    assert market_to_question(_market(outcomePrices='["0", "1"]')).outcome == 0


def test_news_search_retries_when_rate_limited(monkeypatch):
    import fbench.retrieval as r

    class Resp:
        def __init__(self, status, payload=None, text=""):
            self.status_code, self._payload, self.text = status, payload, text

        def raise_for_status(self): pass

        def json(self):
            if self._payload is None:
                raise ValueError("not json")
            return self._payload

    article = {"url": "u", "title": "t", "domain": "d", "seendate": "20260520T000000Z"}
    replies = [Resp(429, text="Please limit requests"), Resp(200, {"articles": [article]}), Resp(200, text="Your query was too short")]
    monkeypatch.setattr(r.requests, "get", lambda url, **kw: replies.pop(0))
    monkeypatch.setattr(r.time, "sleep", lambda s: None)
    monkeypatch.setattr(r, "GDELT_MIN_INTERVAL", 0)
    assert [d.url for d in r.gdelt_search("fed", CUT)] == ["u"]      # one 429, then the answer
    assert r.gdelt_search("x", CUT) == []                             # plain-text reply is "no results", not a crash


def test_one_market_per_event(monkeypatch):
    import fbench.questions as qmod

    class Resp:
        def raise_for_status(self): pass
        def json(self):
            return [_market(id="1", events=[{"id": "e1"}]), _market(id="2", events=[{"id": "e1"}]),
                    _market(id="3", events=[{"id": "e2"}]), _market(id="4")]

    seen = {}
    monkeypatch.setattr(qmod.requests, "get", lambda url, **kw: seen.update(kw["params"]) or Resp())
    after = datetime(2026, 5, 1, tzinfo=UTC)
    assert [q.id for q in qmod.fetch_polymarket_resolved(limit=10, resolved_after=after)] == ["pm-1", "pm-3", "pm-4"]
    assert seen["order"] == "volumeNum" and seen["end_date_min"] == "2026-05-01T00:00:00Z"
    assert len(qmod.fetch_polymarket_resolved(limit=10, resolved_after=after, max_per_event=2)) == 4


def test_probe_flags_claimed_recall_whatever_the_outcome():
    from fbench.leakage import memorization_probe, probe_answer
    from fbench.schema import Question

    class Fake:
        def __init__(self, reply): self.reply = reply
        def chat(self, messages, usage=None): return self.reply

    q = Question(id="q", title="t", cutoff=CUT, resolved_at=CUT, outcome=1)
    assert probe_answer(q, Fake("resolved_no.")) == "RESOLVED_NO" and memorization_probe(q, Fake("RESOLVED_NO"))  # wrong recall is flagged too
    assert memorization_probe(q, Fake("RESOLVED_YES"))
    assert not memorization_probe(q, Fake("UNKNOWN")) and not memorization_probe(q, Fake("YES")) and not memorization_probe(q, None)


def test_dedupes_across_queries():
    s = PointInTimeSearch(CUT, offline_docs=[_doc(0)])
    s.search("t")
    assert s.search("t") == [] and len(s.seen) == 1


def test_paired_compare_detects_better_model():
    from fbench.evaluate import paired_compare
    good = [_rec(0.8 if i % 2 else 0.2, i % 2) for i in range(40)]
    bad = [_rec(0.5, i % 2) for i in range(40)]
    for i, (g, b) in enumerate(zip(good, bad, strict=True)):
        g.question_id = b.question_id = f"q{i}"
    c = paired_compare(good, bad)
    assert c["mean_diff"] < 0 and c["p_value"] < 0.01 and c["a_wins"] == 40


def test_brier_decomposition_identity():
    from fbench.evaluate import brier_decomposition
    recs = [_rec(p, y) for p, y in [(0.1, 0), (0.1, 0), (0.9, 1), (0.9, 0), (0.5, 1), (0.5, 0)]]
    d = brier_decomposition(recs)
    mean_brier = sum(brier(r.probability, r.outcome) for r in recs) / len(recs)
    # exact when every forecast in a bin is identical
    assert abs(mean_brier - (d["reliability"] - d["resolution"] + d["uncertainty"])) < 1e-9


def test_platt_fixes_overconfidence():
    import numpy as np

    from fbench.calibrate import apply_platt, fit_platt
    rng = np.random.default_rng(1)
    true_p = rng.uniform(0.2, 0.8, 2000)
    y = (rng.uniform(size=2000) < true_p).astype(float)
    overconf = 1 / (1 + np.exp(-3 * np.log(true_p / (1 - true_p))))      # stretched toward 0/1
    a, b = fit_platt(overconf, y)
    fixed = apply_platt(overconf, a, b)
    assert 0.2 < a < 0.5                                                   # learns to shrink by ~1/3
    assert ((fixed - y) ** 2).mean() < ((overconf - y) ** 2).mean()


class _PriceResp:
    def __init__(self, payload=None, fail=False):
        self.payload, self.fail = payload, fail

    def raise_for_status(self):
        if self.fail:
            import requests
            raise requests.HTTPError("503")

    def json(self):
        return self.payload


def test_market_price_is_taken_before_the_cutoff(monkeypatch):
    import fbench.questions as qmod
    cut = int(CUT.timestamp())
    asked = []

    def fake_get(url, params, timeout):
        asked.append(params["as_of"])
        if params["as_of"] == cut - 1:            # last bucket starts before the cutoff but ends after it
            return _PriceResp({"data": [{"timestamp": cut - 100, "price": 0.9, "resolution_seconds": 300}]})
        return _PriceResp({"data": [{"timestamp": cut - 400, "price": 0.6, "resolution_seconds": 300}]})

    monkeypatch.setattr(qmod.requests, "get", fake_get)
    assert qmod.market_price_at("tok", CUT) == 0.6          # the straddling bucket is not used
    assert asked == [cut - 1, cut - 101]
    monkeypatch.setattr(qmod.requests, "get", lambda url, **kw: _PriceResp(fail=True))
    assert qmod.market_price_at("tok", CUT) is None          # no price is better than a wrong one
    monkeypatch.setattr(qmod.requests, "get", lambda url, **kw: _PriceResp({"data": []}))
    assert qmod.market_price_at("tok", CUT) is None


def test_fetch_adds_market_price_for_the_yes_token(monkeypatch):
    import fbench.questions as qmod

    class Resp:
        def raise_for_status(self): pass
        def json(self): return [_market(clobTokenIds='["yes-tok", "no-tok"]'), _market(id="2", events=[{"id": "e2"}])]

    monkeypatch.setattr(qmod.requests, "get", lambda url, **kw: Resp())
    seen = []
    monkeypatch.setattr(qmod, "market_price_at", lambda tok, at: seen.append((tok, at)) or 0.42)
    qs = qmod.fetch_polymarket_resolved(limit=10)
    assert [q.market_prob_at_cutoff for q in qs] == [0.42, None]       # second market has no token ids
    assert seen == [("yes-tok", qs[0].cutoff)]
    assert qmod.fetch_polymarket_resolved(limit=10, with_market_price=False)[0].market_prob_at_cutoff is None


def test_probe_cost_is_counted():
    from fbench.leakage import probe_answer
    from fbench.llm import Usage
    from fbench.schema import Question

    class Fake:
        def chat(self, messages, usage=None):
            usage.calls += 1
            usage.cost_usd += 0.001
            return "UNKNOWN"

    u = Usage()
    probe_answer(Question(id="q", title="t", cutoff=CUT, resolved_at=CUT, outcome=1), Fake(), u)
    assert u.calls == 1 and u.cost_usd == 0.001


def test_strict_text_guard_is_opt_in():
    doc = Evidence(url="r", title="Smith wins the election", published_at=datetime(2026, 5, 20, tzinfo=UTC))
    assert len(PointInTimeSearch(CUT, offline_docs=[doc]).search("smith")) == 1
    strict = PointInTimeSearch(CUT, offline_docs=[doc], strict_text_check=True)
    assert strict.search("smith") == [] and strict.guard.dropped == 1


def test_env_file_is_loaded_and_wins_over_the_environment(tmp_path, monkeypatch):
    import os

    from fbench.env import load_env, parse_env
    assert parse_env('# c\nA=1\nexport B="two"\nC=\nD = \'x y\'\nbad line') == {"A": "1", "B": "two", "D": "x y"}
    f = tmp_path / ".env"
    f.write_text("GDELT_MIN_INTERVAL=2\nANTHROPIC_EFFORT=\n", encoding="utf-8")
    monkeypatch.setenv("GDELT_MIN_INTERVAL", "9")
    monkeypatch.setenv("ANTHROPIC_EFFORT", "high")
    assert load_env(f) == ["GDELT_MIN_INTERVAL"]
    assert os.environ["GDELT_MIN_INTERVAL"] == "2"          # .env wins
    assert os.environ["ANTHROPIC_EFFORT"] == "high"          # empty value in .env leaves it alone
    assert load_env(tmp_path / "missing.env") == []


def test_settings_are_read_when_used_not_at_import(monkeypatch):
    from fbench.llm import LLMClient
    from fbench.retrieval import _min_interval
    monkeypatch.setenv("ANTHROPIC_EFFORT", "medium")
    monkeypatch.setenv("GDELT_MIN_INTERVAL", "3")
    assert LLMClient(model="claude-haiku-5-5").effort == "medium" and _min_interval() == 3.0
