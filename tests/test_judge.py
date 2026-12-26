import numpy as np

from urdu_llm.eval.judge import DAILY_LIMIT, judge_messages, parse_scores, split_judge


def test_parse_scores_plain_and_fenced():
    text = '{"scores": [{"id": "A", "reason": "ok", "score": 8}, {"id": "B", "reason": "bad", "score": 2}]}'
    assert parse_scores(text, 2) == [8.0, 2.0]
    assert parse_scores("```json\n" + text + "\n```", 2) == [8.0, 2.0]
    assert parse_scores("Here you go:\n" + text + "\nDone.", 2) == [8.0, 2.0]


def test_parse_scores_reordered_ids():
    text = '{"scores": [{"id": "B", "score": 3}, {"id": "a", "score": 9}]}'
    assert parse_scores(text, 2) == [9.0, 3.0]


def test_parse_scores_rejects_unusable():
    assert parse_scores("", 2) is None
    assert parse_scores("no json here", 2) is None
    assert parse_scores('{"scores": [{"id": "A", "score": 8}]}', 2) is None           # B missing
    assert parse_scores('{"scores": [{"id": "A", "score": 11}, {"id": "B", "score": 2}]}', 2) is None
    assert parse_scores('{"scores": [{"id": "A", "score": "x"}, {"id": "B", "score": 2}]}', 2) is None


def test_judge_messages_labels_every_reply():
    msgs = judge_messages([{"role": "user", "content": "q"}], ["one", "", "three"])
    body = msgs[1]["content"]
    assert "### Reply A\none" in body and "### Reply B\n(empty reply)" in body and "### Reply C\nthree" in body
    assert "(A, B, C)" in body


def test_split_judge():
    assert split_judge("groq:openai/gpt-oss-120b") == ("groq", "openai/gpt-oss-120b")
    assert split_judge("z-ai/glm-5.3:free") == ("openrouter", "z-ai/glm-5.3:free")


def test_daily_limit_message():
    assert DAILY_LIMIT.search("Rate limit reached for model on requests per day (RPD): Limit 1000")
    assert not DAILY_LIMIT.search("Rate limit reached on tokens per minute (TPM): Limit 8000")


def test_orders_and_bootstrap():
    import sys
    sys.path.insert(0, "scripts/eval")
    from run_judge import bootstrap_ci, correlation, orders_for, ranks
    a, b = orders_for("p1", ["m1", "m2", "m3"], 417, 2)
    assert sorted(a) == ["m1", "m2", "m3"] and b == a[::-1]
    assert orders_for("p1", ["m1", "m2", "m3"], 417, 2) == [a, b]             # deterministic
    lo, hi = bootstrap_ci(np.array([1.0] * 20), 200)
    assert lo == hi == 1.0
    assert ranks([3, 1, 3, 2]).tolist() == [2.5, 0.0, 2.5, 1.0]
    assert correlation(np.array([1.0, 1.0]), np.array([1.0, 2.0])) is None
    assert correlation(ranks([1, 2, 3]), ranks([10, 20, 30])) == 1.0


def test_paid_models_refused():
    import pytest
    from urdu_llm.eval.judge import make_judges
    cfg = {"requests_per_minute": 10, "temperature": 0, "seed": 1, "max_tokens": 10, "workers": 1}
    with pytest.raises(SystemExit):
        make_judges(["prime-intellect/intellect-4"], cfg)        # no ":free" suffix


def test_charged_response_stops(monkeypatch):
    from urdu_llm.eval import judge as J

    class Resp:
        status_code, headers, text = 200, {}, ""
        def json(self):
            return {"choices": [{"message": {"content": "{}"}}], "usage": {"cost": 0.0001}}

    monkeypatch.setattr(J.requests, "post", lambda *a, **k: Resp())
    j = J.OpenRouterJudge("x:free", "k", J.RateLimiter(6000))
    assert j.complete([]).get("paid") is True
