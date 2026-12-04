"""Local model inference layer for the dynamic simulation.

Everything in the simulation that talks to a language model goes through
this module, for three reasons:

1. One place to change models. The panel and the readers are config, not
   code: PANEL_MODELS and READER_MODEL below. Swapping a model is a config
   edit.
2. Every call is cached on disk. A call is keyed by the hash of
   (model, system, prompt, temperature, seed, max_tokens) and stored as a
   JSON file under data/cache_llm/. A rerun with the same inputs costs
   nothing and returns the identical text, which is what makes experiments
   reproducible and resumable on a machine that restarts. This mirrors the
   dataset store discipline of the static pipeline: pull once, reuse
   forever.
3. The runtime is local open models via Ollama (CPU only). Models are
   small (1-3B) by design constraint: no API budget, no cluster. Callers
   must therefore keep prompts short and expect slow answers.

Only the Python standard library is used, so the module works in the repo
venv with no new dependencies.
"""
import hashlib
import json
import os
import subprocess
import time
import urllib.request
import urllib.error

import config_digest as C

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "data", "cache_llm")

# The evaluator panel: three independent model families, kept small enough
# to run on CPU. Independence matters more than size (Nikita point 5):
# three labs' small models disagree in different places, and the
# disagreement is recorded, not averaged away.
PANEL_MODELS = ["llama3.2:3b", "phi3:mini", "gemma2:2b"]

# Reader agents run a different model from every panel member (Nikita
# point 9: readers and evaluators are separate, in weights as well as
# role, so a reader is never scored by itself).
READER_MODEL = "qwen2.5:3b"

SEED = 4640
NUM_CTX = 16384    # room for a full event feed plus the answer
JSON_ATTEMPTS = 3  # tries, on successive seeds, before a response counts as failed


def _cache_path(key):
    return os.path.join(CACHE_DIR, key[:2], key + ".json")


def _key(model, system, prompt, temperature, seed, max_tokens):
    h = hashlib.sha256()
    for part in (model, system or "", prompt, str(temperature), str(seed),
                 str(max_tokens)):
        h.update(part.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def ensure_server(log=print):
    """Start the Ollama server if it is not already answering."""
    try:
        with urllib.request.urlopen(OLLAMA_HOST + "/api/tags", timeout=3) as r:
            r.read()
        return True
    except Exception:
        pass
    ollama = os.environ.get("OLLAMA_BIN", "ollama")
    log("[llm] starting ollama server")
    subprocess.Popen([ollama, "serve"],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     start_new_session=True)
    for _ in range(60):
        try:
            with urllib.request.urlopen(OLLAMA_HOST + "/api/tags", timeout=3) as r:
                r.read()
            return True
        except Exception:
            time.sleep(1)
    raise RuntimeError("ollama server did not come up")


def chat(model, prompt, system=None, temperature=0.0, max_tokens=512,
         seed=SEED, use_cache=True, log=print):
    """One chat completion. Returns the response text.

    Deterministic by default (temperature 0, fixed seed): evaluator scores
    must be stable across reruns. Reader calls may pass a higher
    temperature explicitly.
    """
    key = _key(model, system, prompt, temperature, seed, max_tokens)
    path = _cache_path(key)
    if use_cache and os.path.exists(path):
        with open(path) as f:
            return json.load(f)["response"]
    ensure_server(log=log)
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        # Ollama silently drops the start of a prompt longer than its default
        # context; a full event feed runs past it.
        "options": {"temperature": temperature, "seed": seed,
                    "num_predict": max_tokens, "num_ctx": NUM_CTX},
    }
    if model in C.NO_THINK_MODELS:
        payload["think"] = False
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(OLLAMA_HOST + "/api/chat", data=body,
                                 headers={"Content-Type": "application/json"})
    # ponytail: a model runner occasionally dies mid-call (HTTP 500, EOF on
    # the completion endpoint) and takes a while to respawn; retry with
    # growing waits instead of losing the run.
    for attempt in range(8):
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                out = json.loads(r.read().decode("utf-8"))
            break
        except urllib.error.HTTPError:
            if attempt == 7:
                raise
            time.sleep(min(5 * 2 ** attempt, 60))
    text = out["message"]["content"]
    if use_cache:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump({"model": model, "key": key, "response": text,
                       "eval_count": out.get("eval_count"),
                       "total_duration": out.get("total_duration")}, f)
    return text


def embed(texts, model=None):
    """Embedding vectors (unit length, float32 rows) for texts, one Ollama
    call per batch of uncached texts. Each vector is cached on disk by the
    hash of (model, text), so an article is embedded once across every run."""
    import numpy as np
    model = model or C.EMBED_MODEL
    paths = []
    for t in texts:
        k = hashlib.sha256((model + "\x00" + t).encode("utf-8")).hexdigest()
        paths.append(os.path.join(CACHE_DIR, "emb", k[:2], k + ".npy"))
    todo = [i for i, p in enumerate(paths) if not os.path.exists(p)]
    if todo:
        ensure_server()
    for start in range(0, len(todo), 64):
        batch = todo[start:start + 64]
        body = json.dumps({"model": model, "input": [texts[i] for i in batch]}).encode("utf-8")
        req = urllib.request.Request(OLLAMA_HOST + "/api/embed", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            vecs = json.loads(r.read().decode("utf-8"))["embeddings"]
        for i, v in zip(batch, vecs):
            os.makedirs(os.path.dirname(paths[i]), exist_ok=True)
            np.save(paths[i], np.asarray(v, dtype=np.float16))
    X = np.array([np.load(p).astype(np.float32) for p in paths]).reshape(len(texts), -1)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def chat_json(model, prompt, system=None, temperature=0.0, max_tokens=512,
              seed=SEED, log=print):
    """Chat completion parsed as JSON. Returns None if no attempt parses.

    Small models wrap JSON in prose or code fences often enough that the
    parser has to be forgiving: strip fences, then take the outermost
    {...} span. A response that still fails is retried with the next
    seeds, so one bad sample does not count as a failed answer.
    """
    for attempt in range(JSON_ATTEMPTS):
        got = _parse_json(chat(model, prompt, system=system,
                               temperature=temperature, max_tokens=max_tokens,
                               seed=seed + attempt, log=log))
        if got is not None:
            return got
    return None


def _parse_json(text):
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`")
        if t.lower().startswith("json"):
            t = t[4:]
        t = t.strip()
    try:
        return json.loads(t)
    except Exception:
        pass
    start, end = t.find("{"), t.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(t[start:end + 1])
        except Exception:
            return None
    return None
