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
import tempfile
import threading
import time
import urllib.request
import urllib.error
from contextlib import contextmanager
from functools import lru_cache

import config_digest as C

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
WORKER_HOSTS = tuple(dict.fromkeys(x.strip().rstrip("/") for x in
                         os.environ.get("PARITYEQ_OLLAMA_HOSTS", "").split(",") if x.strip()))
LONG_HOSTS = tuple(x.strip().rstrip("/") for x in
                   os.environ.get("PARITYEQ_LONG_HOSTS", "").split(",") if x.strip())
SHORT_HOSTS = tuple(x.strip().rstrip("/") for x in
                    os.environ.get("PARITYEQ_SHORT_HOSTS", "").split(",") if x.strip())
_host_slots = json.loads(os.environ.get("PARITYEQ_HOST_SLOTS", "{}"))
_model_hosts = json.loads(os.environ.get("PARITYEQ_MODEL_HOSTS", "{}"))
if (set(LONG_HOSTS) | set(SHORT_HOSTS) | set(_host_slots)) - set(WORKER_HOSTS):
    raise ValueError("All routing entries must be in PARITYEQ_OLLAMA_HOSTS.")
if any(type(n) is not int or n < 1 for n in _host_slots.values()):
    raise ValueError("Worker slot counts must be positive integers.")
for _model, _hosts in _model_hosts.items():
    if not isinstance(_hosts, list) or not _hosts or set(_hosts) - set(WORKER_HOSTS):
        raise ValueError(f"Invalid worker list for {_model}.")
if WORKER_HOSTS:
    OLLAMA_HOST = WORKER_HOSTS[0]
_active = dict.fromkeys(WORKER_HOSTS, 0)
_route_lock = threading.Lock()
_inflight_lock = threading.Lock()
_inflight = {}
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


@lru_cache(maxsize=2)
def _tokenizer(directory, model):
    from tokenizers import Tokenizer
    filenames = {C.DEMOGRAPHIC_MODEL: "qwen-tokenizer.json", C.EVALUATION_MODEL: "phi-tokenizer.json"}
    return Tokenizer.from_file(os.path.join(directory, filenames[model]))


def context_size(model, prompt, system, max_tokens):
    directory = os.environ.get("PARITYEQ_TOKENIZER_DIR")
    if model not in {C.DEMOGRAPHIC_MODEL, C.EVALUATION_MODEL}:
        return NUM_CTX
    message = (system or "") + "\n" + prompt
    reserve = max_tokens + 256  # includes the chat template in addition to requested output
    required = len(message.encode("utf-8")) + reserve
    if required <= NUM_CTX:
        return NUM_CTX
    if directory:
        required = len(_tokenizer(directory, model).encode(message, add_special_tokens=False).ids) + reserve
    for size in (NUM_CTX, 32768, 65536, 98304, 131072):
        if required <= size:
            return size
    if not directory:
        raise ValueError("Set PARITYEQ_TOKENIZER_DIR to measure this feed accurately; see README.md.")
    raise ValueError(f"{model} needs {required} context tokens, beyond the shared supported range.")


def _cache_path(key):
    return os.path.join(CACHE_DIR, key[:2], key + ".json")


@contextmanager
def _same_request(key):
    # Only duplicate requests wait for each other. A multi-minute full reading
    # must never block an unrelated questionnaire that hashes to the same bucket.
    with _inflight_lock:
        gate, users = _inflight.get(key, (None, 0))
        if gate is None:
            gate = threading.Lock()
        _inflight[key] = (gate, users + 1)
    try:
        with gate:
            yield
    finally:
        with _inflight_lock:
            _, users = _inflight[key]
            if users == 1:
                del _inflight[key]
            else:
                _inflight[key] = (gate, users - 1)


@contextmanager
def worker_host(num_ctx=NUM_CTX, model=None):
    if not WORKER_HOSTS:
        yield OLLAMA_HOST
        return
    with _route_lock:
        eligible = (LONG_HOSTS if num_ctx > NUM_CTX else SHORT_HOSTS) or _active
        if model in _model_hosts:
            eligible = [h for h in eligible if h in _model_hosts[model]]
            if not eligible:
                raise ValueError(f"No eligible worker for {model} at context {num_ctx}.")
        host = min(eligible, key=lambda h: (_active[h] + 1) / _host_slots.get(h, 1))
        _active[host] += 1
    try:
        yield host
    finally:
        with _route_lock:
            _active[host] -= 1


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
    except (OSError, urllib.error.URLError) as exc:
        if WORKER_HOSTS:
            raise RuntimeError(f"Configured Ollama worker is unreachable at {OLLAMA_HOST}") from exc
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
         seed=SEED, use_cache=True, log=print, response_schema=None):
    """One chat completion. Returns the response text.

    Deterministic by default (temperature 0, fixed seed): evaluator scores
    must be stable across reruns. Reader calls may pass a higher
    temperature explicitly.
    """
    key = _key(model, system, prompt, temperature, seed, max_tokens)
    num_ctx = context_size(model, prompt, system, max_tokens)
    if num_ctx != NUM_CTX:
        key = hashlib.sha256((key + f"\x00ctx={num_ctx}").encode("utf-8")).hexdigest()
    if response_schema is not None:
        schema_key = json.dumps(response_schema, sort_keys=True, separators=(",", ":"))
        key = hashlib.sha256((key + "\x00" + schema_key).encode("utf-8")).hexdigest()
    # Two speculative digests can result in the same model prompt.
    with _same_request(key):
        return _complete(key, model, prompt, system, temperature, max_tokens, seed, use_cache, log,
                         response_schema, num_ctx)


def _complete(key, model, prompt, system, temperature, max_tokens, seed, use_cache, log,
              response_schema=None, num_ctx=NUM_CTX):
    path = _cache_path(key)
    if use_cache and os.path.exists(path):
        with open(path) as f:
            return json.load(f)["response"]
    if not WORKER_HOSTS:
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
                    "num_predict": max_tokens, "num_ctx": num_ctx},
    }
    if model in C.NO_THINK_MODELS:
        payload["think"] = False
    if response_schema is not None:
        payload["format"] = response_schema
    body = json.dumps(payload).encode("utf-8")
    # ponytail: a model runner occasionally dies mid-call (HTTP 500, EOF on
    # the completion endpoint) and takes a while to respawn; retry with
    # growing waits instead of losing the run.
    for attempt in range(8):
        try:
            with worker_host(num_ctx, model) as host:
                req = urllib.request.Request(host + "/api/chat", data=body,
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=1800) as r:
                    out = json.loads(r.read().decode("utf-8"))
            break
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == 7:
                raise
            time.sleep(min(5 * 2 ** attempt, 60))
    text = out["message"]["content"]
    if use_cache:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=os.path.dirname(path), delete=False) as f:
            tmp = f.name
            try:
                json.dump({"model": model, "key": key, "response": text,
                           "eval_count": out.get("eval_count"),
                           "num_ctx": num_ctx, "prompt_eval_count": out.get("prompt_eval_count"),
                           "total_duration": out.get("total_duration")}, f)
            except BaseException:
                f.close()
                os.unlink(tmp)
                raise
        try:
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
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
              seed=SEED, log=print, response_schema=None):
    """Chat completion parsed as JSON. Returns None if no attempt parses.

    Small models wrap JSON in prose or code fences often enough that the
    parser has to be forgiving: strip fences, then take the outermost
    {...} span. A response that still fails is retried with the next
    seeds, so one bad sample does not count as a failed answer.
    """
    for attempt in range(JSON_ATTEMPTS):
        got = _parse_json(chat(model, prompt, system=system,
                               temperature=temperature, max_tokens=max_tokens,
                               seed=seed + attempt, log=log, response_schema=response_schema))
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
