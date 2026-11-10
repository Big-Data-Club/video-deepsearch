"""Lazy, loopback-only Qwen W8A8 inference in the pinned WSL/vLLM runtime."""
from __future__ import annotations

from video_search.settings import PROJECT_ROOT

import atexit
import json
import math
import os
import subprocess
import threading
import time
from functools import cached_property
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

MODEL_ID = "dolfsai/Qwen3-Reranker-0.6B-seq-cls-vllm-W8A8"
MODEL_REVISION = "d529c1b819d8de99ee2a98d9a5373a338a3c8f74"
IMAGE = "sha256:d19e3c32398d7d1df11ad60ae04c678472f0a02f64dcc54766552915ec349447"
CONTAINER = "bdc-qwen-reranker"
SERVICE_MODEL = "bdc-qwen3-reranker-0.6b-w8a8"
LABEL = "bdc.qwen-reranker=w8a8-v4"
URL = "http://127.0.0.1:8766"
ROOT = PROJECT_ROOT
MODEL_PATH = ROOT / "models/reranker-benchmark/small"
SYSTEM = ('Judge whether the Document meets the requirements based on the Query '
          'and the Instruct provided. Note that the answer can only be "yes" or "no".')
INSTRUCTION = "Given a question about a video, retrieve relevant transcript or screen-text passages that answer it."


def encode_pair(tokenizer, query, document, max_length=2048):
    """Use the benchmark's Qwen prompt, retaining the answer suffix on truncation."""
    prefix = f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n"
    suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    before = tokenizer.encode(prefix, add_special_tokens=False)
    after = tokenizer.encode(suffix, add_special_tokens=False)
    body = tokenizer.encode(f"<Instruct>: {INSTRUCTION}\n<Query>: {query}\n<Document>: {document}",
                            add_special_tokens=False)
    available = max_length - len(before) - len(after)
    return before + body[:available] + after, len(body) > available


def _docker(*args, check=True):
    command = ["wsl", "-d", "Ubuntu", "--", "docker"] if os.name == "nt" else ["docker"]
    try:
        result = subprocess.run(command + list(args), capture_output=True, text=True,
                                encoding="utf-8", errors="replace", timeout=60,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError("Local W8A8 reranker needs the existing Ubuntu WSL Docker runtime.") from error
    if check and result.returncode:
        raise RuntimeError(f"Local reranker Docker operation failed: {result.stderr.strip()[-2000:]}")
    return result


def _linux_path(path):
    path = Path(path).resolve()
    return "/mnt/" + path.drive[0].lower() + path.as_posix()[2:] if os.name == "nt" else str(path)


class W8A8Reranker:
    max_seq_length = 2048

    def __init__(self):
        self._lock = threading.Lock()
        self._keeper = None
        self._retry_at = 0
        self._startup_error = ""
        atexit.register(self.close)
        # Never send local transcript text through an environment HTTP proxy.
        self._http = build_opener(ProxyHandler({}))

    def close(self):
        if self._keeper is not None and self._keeper.poll() is None:
            self._keeper.terminate()
            self._keeper.wait(timeout=5)

    def _keep_wsl_alive(self):
        # systemd/Docker daemons alone do not keep WSL running. A Windows-side
        # docker wait holds the session while this app uses the model service.
        if os.name == "nt" and (self._keeper is None or self._keeper.poll() is not None):
            self._keeper = subprocess.Popen(
                ["wsl", "-d", "Ubuntu", "--", "docker", "wait", CONTAINER],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW)

    @cached_property
    def tokenizer(self):
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True, trust_remote_code=False)

    def _request(self, path, payload=None, timeout=5):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = Request(URL + path, data=data, headers={"Content-Type": "application/json"})
        with self._http.open(request, timeout=timeout) as response:
            return json.load(response)

    def _ready(self):
        try:
            models = self._request("/v1/models")
        except (URLError, TimeoutError, ConnectionError):
            return False
        if SERVICE_MODEL not in {row["id"] for row in models.get("data", [])}:
            raise RuntimeError(f"Port 8766 is occupied by a different model service; expected {SERVICE_MODEL}.")
        return True

    def _ensure_service(self):
        if self._ready():
            self._keep_wsl_alive()
            return
        if not (MODEL_PATH / "model.safetensors").is_file():
            raise RuntimeError(f"Missing pinned W8A8 checkpoint: {MODEL_PATH}")
        state = _docker("inspect", CONTAINER, check=False)
        if state.returncode == 0:
            info = json.loads(state.stdout)[0]
            if (info["Config"].get("Labels", {}).get("bdc.qwen-reranker") != "w8a8-v4"
                    or info["Image"] != IMAGE):
                raise RuntimeError(f"Container {CONTAINER} belongs to a different configuration; inspect it before retrying.")
            if not info["State"]["Running"]:
                _docker("start", CONTAINER)
        else:
            _docker("image", "inspect", IMAGE)
            cache = ROOT / "data/reranker-runtime/cache"
            cache.mkdir(parents=True, exist_ok=True)
            overrides = json.dumps({"num_labels": 1, "classifier_from_token": None,
                                    "method": None, "is_original_qwen3_reranker": False})
            _docker("run", "-d", "--name", CONTAINER, "--label", LABEL, "--gpus", "all",
                    "--shm-size", "1g", "-p", "127.0.0.1:8766:8766",
                    "--mount", f"type=bind,src={_linux_path(MODEL_PATH)},dst=/model,readonly",
                    "--mount", f"type=bind,src={_linux_path(cache)},dst=/cache",
                    "--env", "HF_HUB_OFFLINE=1", "--env", "VLLM_DO_NOT_TRACK=1",
                    "--env", "OMP_NUM_THREADS=4", "--env", "XDG_CACHE_HOME=/cache",
                    "--log-opt", "max-size=5m", "--log-opt", "max-file=2",
                    "--entrypoint", "/app/venv/bin/python", IMAGE,
                    "-m", "vllm.entrypoints.openai.api_server", "--model", "/model",
                    "--served-model-name", SERVICE_MODEL, "--host", "0.0.0.0", "--port", "8766",
                    "--runner", "pooling", "--convert", "classify", "--dtype", "half",
                    "--quantization", "compressed-tensors", "--hf-overrides", overrides,
                    "--gpu-memory-utilization", "0.20", "--kv-cache-memory-bytes", "1610612736",
                    "--safetensors-load-strategy", "lazy", "--max-model-len", "2048",
                    "--max-num-seqs", "4", "--max-num-batched-tokens", "8192",
                    "--enforce-eager", "--no-enable-prefix-caching", "--disable-log-stats")
        self._keep_wsl_alive()
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if self._ready():
                return
            running = _docker("inspect", "--format", "{{.State.Running}}", CONTAINER)
            if running.stdout.strip() != "true":
                break
            time.sleep(2)
        logs = _docker("logs", "--tail", "25", CONTAINER, check=False)
        raise RuntimeError("Qwen W8A8 service did not become ready. Check free GPU memory and "
                           f"WSL localhost forwarding. Logs: {(logs.stdout + logs.stderr)[-4000:]}")

    def count_overlength(self, query, documents):
        return sum(encode_pair(self.tokenizer, query, doc, self.max_seq_length)[1] for doc in documents)

    def predict(self, pairs):
        if not pairs:
            return []
        # Keep app sessions from creating duplicate services or overlapping large batches.
        with self._lock:
            if time.monotonic() < self._retry_at:
                raise RuntimeError(f"Local reranker startup failed recently; retry in 30 seconds. {self._startup_error}")
            try:
                self._ensure_service()
            except RuntimeError as error:
                self._startup_error = str(error)
                self._retry_at = time.monotonic() + 30
                raise
            scores = []
            for start in range(0, len(pairs), 40):
                batch = pairs[start:start + 40]
                tokens = [encode_pair(self.tokenizer, query, doc, self.max_seq_length)[0]
                          for query, doc in batch]
                try:
                    response = self._request("/classify", {"model": SERVICE_MODEL, "input": tokens,
                                                          "add_special_tokens": False,
                                                          "use_activation": True}, timeout=120)
                except HTTPError as error:
                    detail = error.read(2000).decode("utf-8", errors="replace")
                    raise RuntimeError(f"Qwen W8A8 inference failed (HTTP {error.code}): {detail}") from error
                except (URLError, TimeoutError, ConnectionError) as error:
                    raise RuntimeError("Local Qwen W8A8 connection failed; retry after checking its Docker logs.") from error
                rows = sorted(response["data"], key=lambda row: row["index"])
                if ([row["index"] for row in rows] != list(range(len(batch)))
                        or any(len(row["probs"]) != 1 for row in rows)):
                    raise RuntimeError("Qwen W8A8 returned an unexpected classification shape.")
                values = [float(row["probs"][0]) for row in rows]
                if not all(math.isfinite(value) and 0 <= value <= 1 for value in values):
                    raise RuntimeError("Qwen W8A8 returned invalid relevance scores.")
                scores.extend(values)
            return scores


if __name__ == "__main__":
    scores = W8A8Reranker().predict([("What is the capital of France?", "The capital of France is Paris."),
                                   ("What is the capital of France?", "Bananas are yellow fruits.")])
    assert scores[0] > scores[1], scores
    print(json.dumps({"model": MODEL_ID, "revision": MODEL_REVISION, "scores": scores}))
