"""Minimal client for the System One decision API (Nace's Drex API and OpenRouter's decisions endpoint)."""
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

NACE_URL = "https://console.nace.ai/v1/systemone"
OPENROUTER_URL = "https://openrouter.ai/api/alpha/decisions"


def load_key(env_var, key_path=None):
    """Key from the environment, else that one variable from ./.env, else a key file. Never printed."""
    key = os.environ.get(env_var, "").strip()
    env = Path(__file__).with_name(".env")
    if not key and env.is_file():
        for line in env.read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip() == env_var:
                key = value.strip().strip('"').strip("'")
    if not key and key_path and os.path.exists(os.path.expanduser(key_path)):
        key = open(os.path.expanduser(key_path)).read().strip()
    if not key:
        raise SystemExit(f"set {env_var} in the environment or in .env")
    return key


class SystemOneClient:
    def __init__(self, url, key, model):
        self.url, self.key, self.model = url, key, model

    def ask(self, state, questions):
        """Named System One questions in one request. Returns (answers, raw response, seconds)."""
        data = json.dumps({"model": self.model, "state": state, "questions": questions}).encode()
        for attempt in range(5):
            req = urllib.request.Request(self.url, data=data, headers={
                "Authorization": "Bearer " + self.key, "Content-Type": "application/json"})
            t = time.time()
            try:
                out = json.loads(urllib.request.urlopen(req, timeout=120).read().decode())
                break
            except urllib.error.HTTPError as e:
                msg = e.read().decode()[:300]
                if e.code in (408, 429, 500, 502, 503, 504) and attempt < 4:
                    time.sleep(2 ** attempt * 2)
                    continue
                raise RuntimeError(f"{self.model} HTTP {e.code}: {msg}")
            except (urllib.error.URLError, TimeoutError):
                if attempt < 4:
                    time.sleep(2 ** attempt * 2)
                    continue
                raise
        return out["answers"], out, time.time() - t
