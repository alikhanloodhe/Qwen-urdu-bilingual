"""LLM-as-a-Judge through free models on OpenRouter or Groq, shared by judge calibration and the model comparison.

One judge request scores every candidate reply to one prompt (labelled A, B, C, ... in a shuffled order)
on a 1-10 scale, as JSON. Seeing all replies side by side keeps the scale consistent across models and
needs one request per prompt instead of one per reply. Position bias is measured by scoring each prompt
twice, the second time with the order reversed.

A judge is named by its model id: "z-ai/glm-5.3:free" goes to OpenRouter, "groq:openai/gpt-oss-120b" to Groq.
API keys are read from the environment or from .env (OPENROUTER_API_KEY / OPEN_ROUTER_API_KEY, GROQ_API_KEY).
Every raw response is appended to a cache file, so an interrupted run continues where it stopped.
"""
import json
import os
import re
import threading
import time

import requests

PROVIDERS = {
    "openrouter": {"url": "https://openrouter.ai/api/v1/chat/completions",
                   "keys": ("OPENROUTER_API_KEY", "OPEN_ROUTER_API_KEY")},
    "groq": {"url": "https://api.groq.com/openai/v1/chat/completions", "keys": ("GROQ_API_KEY",)},
}
API_URL = PROVIDERS["openrouter"]["url"]
KEY_NAMES = PROVIDERS["openrouter"]["keys"]
LETTERS = "ABCDEFGHIJ"
DAILY_LIMIT = re.compile(r"per day|\bRPD\b|daily", re.I)

JUDGE_SYSTEM = """You are a strict, impartial evaluator of AI assistant replies in Urdu and English.
You will see one user prompt (possibly with earlier conversation turns) and several candidate replies, labelled A, B, C, ...
Score every reply from 1 to 10 for how well it serves the user, considering together:
- Correctness: facts, meaning and (for translations) faithfulness to the source. A confident factual error is a serious fault.
- Instruction following: it does what was asked (task, format, length).
- Language: it must be in the language the user expects - the prompt's own language, unless the prompt asks for another one
  (e.g. a translation into English must be in English). A reply in the wrong language scores at most 3.
- Fluency: natural, grammatical text. Garbled, broken or repetitive text scores at most 3.
- Helpfulness: a vague reply that avoids the task scores at most 3, even if fluent.
Judge each reply on its own merits; do not prefer longer replies, and ignore the order in which replies appear.
Answer with JSON only, in exactly this form:
{"scores": [{"id": "A", "reason": "<one short sentence>", "score": <1-10>}, ...]}
with one entry per reply, in the order given."""


def split_judge(judge: str) -> tuple[str, str]:
    """'groq:openai/gpt-oss-120b' -> ('groq', 'openai/gpt-oss-120b'); no prefix means OpenRouter."""
    provider, sep, model = judge.partition(":")
    if sep and provider in PROVIDERS:
        return provider, model
    return "openrouter", judge


def api_key(env_file: str = ".env", names: tuple[str, ...] = KEY_NAMES) -> str:
    for name in names:
        if os.environ.get(name):
            return os.environ[name].strip()
    if os.path.exists(env_file):
        for line in open(env_file):
            m = re.match(r"\s*(?:export\s+)?([A-Z_]+)\s*=\s*(.*)", line)
            if m and m.group(1) in names:
                return m.group(2).strip().strip("\"'")
    raise SystemExit(f"set {names[0]} in the environment or in {env_file}")


def render_conversation(messages: list[dict]) -> str:
    """The conversation up to the reply being judged, as plain text."""
    if len(messages) == 1:
        return messages[0]["content"]
    return "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in messages)


def judge_messages(messages: list[dict], replies: list[str]) -> list[dict]:
    parts = [f"## User prompt\n{render_conversation(messages)}", "## Candidate replies"]
    for letter, reply in zip(LETTERS, replies):
        parts.append(f"### Reply {letter}\n{reply if reply.strip() else '(empty reply)'}")
    parts.append(f"Score all {len(replies)} replies ({', '.join(LETTERS[:len(replies)])}) as JSON.")
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": "\n\n".join(parts)}]


def parse_scores(text: str, n: int) -> list[float] | None:
    """Scores for replies A.. in order, or None if the judge's answer is unusable."""
    if not text:
        return None
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    by_id = {}
    for entry in data.get("scores", []):
        try:
            by_id[str(entry["id"]).strip().upper()[:1]] = float(entry["score"])
        except (KeyError, TypeError, ValueError):
            continue
    scores = [by_id.get(LETTERS[i]) for i in range(n)]
    if any(s is None or not 1 <= s <= 10 for s in scores):
        return None
    return scores


class RateLimiter:
    """At most `per_minute` request starts per minute, shared across threads."""

    def __init__(self, per_minute: float):
        self.gap, self.next, self.lock = 60.0 / per_minute, 0.0, threading.Lock()

    def wait(self):
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next)
            self.next = t + self.gap
        time.sleep(max(0.0, t - now))


class OpenRouterJudge:
    """An OpenAI-compatible chat endpoint (OpenRouter by default; pass `url` for Groq)."""

    def __init__(self, model: str, key: str, limiter: RateLimiter, temperature: float = 0.0, seed: int = 417,
                 max_tokens: int = 8000, timeout: int = 300, retries: int = 20, url: str = API_URL,
                 allow_paid: bool = False):
        self.model, self.key, self.limiter, self.url = model, key, limiter, url
        self.allow_paid = allow_paid
        self.temperature, self.seed, self.max_tokens = temperature, seed, max_tokens
        self.timeout, self.retries = timeout, retries

    def complete(self, messages: list[dict]) -> dict:
        body = {"model": self.model, "messages": messages, "temperature": self.temperature, "seed": self.seed,
                "max_tokens": self.max_tokens}
        headers = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
                   "X-Title": "urdu-bilingual-eval"}
        err = None
        for attempt in range(self.retries):
            self.limiter.wait()
            t0, r = time.time(), None
            try:
                r = requests.post(self.url, headers=headers, json=body, timeout=self.timeout)
                if r.status_code == 200:
                    data = r.json()
                    if "choices" in data and data["choices"]:
                        msg = data["choices"][0]["message"]
                        out = {"content": msg.get("content") or "", "seconds": round(time.time() - t0, 1),
                               "provider": data.get("provider"), "usage": data.get("usage"),
                               "model_served": data.get("model")}
                        cost = (data.get("usage") or {}).get("cost") or 0
                        if cost > 0 and not self.allow_paid:      # OpenRouter reports what each call cost
                            return {**out, "error": f"request was charged ${cost}", "paid": True}
                        return out
                    err = f"no choices: {str(data)[:300]}"
                else:
                    err = f"HTTP {r.status_code}: {r.text[:300]}"
                    if r.status_code in (400, 401, 402, 403, 404, 413):    # will not get better by retrying
                        break
                    if r.status_code == 429 and DAILY_LIMIT.search(r.text):  # Groq: requests per day used up
                        return {"error": err, "daily_limit": True}
            except requests.RequestException as e:
                err = f"{type(e).__name__}: {e}"
            wait = min(90, 10 * 2 ** attempt)              # free models are often busy for minutes
            if r is not None:                               # Groq says how long to wait
                try:
                    wait = max(wait, min(600.0, float(r.headers.get("retry-after", 0))))
                except ValueError:
                    pass
            time.sleep(wait)
        return {"error": err}

    def score(self, messages: list[dict], replies: list[str]) -> dict:
        out = self.complete(judge_messages(messages, replies))
        out["scores"] = parse_scores(out.get("content", ""), len(replies)) if "error" not in out else None
        return out


def make_judges(judges: list[str], cfg: dict) -> dict:
    """Clients for the given judge ids; each provider gets its own rate limit and token budget.
    Free models only: an OpenRouter model without the ":free" suffix is refused unless the config sets
    allow_paid: true, and a response that reports any cost stops that judge (see complete())."""
    limits = cfg.get("providers", {})
    allow_paid = bool(cfg.get("allow_paid", False))
    limiters, clients = {}, {}
    for j in judges:
        provider, model = split_judge(j)
        if provider == "openrouter" and not model.endswith(":free") and not allow_paid:
            raise SystemExit(f"{j} is a paid OpenRouter model; only ':free' models are allowed "
                             "(set allow_paid: true in the config only with approval)")
        p = limits.get(provider, {})
        if provider not in limiters:
            limiters[provider] = RateLimiter(p.get("requests_per_minute", cfg["requests_per_minute"]))
        clients[j] = OpenRouterJudge(model, api_key(names=PROVIDERS[provider]["keys"]), limiters[provider],
                                     cfg["temperature"], cfg["seed"], p.get("max_tokens", cfg["max_tokens"]),
                                     retries=p.get("retries", cfg.get("retries", 20)),
                                     url=PROVIDERS[provider]["url"], allow_paid=allow_paid)
    return clients


class Cache:
    """Append-only JSONL of judge results keyed by a string; safe to share across threads."""

    def __init__(self, path: str):
        self.path, self.lock, self.data = path, threading.Lock(), {}
        if os.path.exists(path):
            for line in open(path, encoding="utf-8"):
                if line.strip():
                    r = json.loads(line)
                    self.data[r["key"]] = r
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def get(self, key):
        r = self.data.get(key)
        return r if r and r.get("scores") is not None else None     # failed calls are retried next time

    def put(self, key, record):
        record = {"key": key, **record}
        with self.lock:
            self.data[key] = record
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
