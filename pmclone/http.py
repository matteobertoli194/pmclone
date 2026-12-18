"""HTTP helpers: retrying JSON GET and a simple on-disk cache."""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable

import requests

ROOT = Path(__file__).resolve().parent.parent


def _cache_dir(name: str = "cache") -> Path:
    """PMCLONE_CACHE, else data/<name> in the repo, else a temp folder if the repo is read-only."""
    if os.environ.get("PMCLONE_CACHE"):
        return Path(os.environ["PMCLONE_CACHE"])
    d = ROOT / "data" / name
    try:
        d.mkdir(parents=True, exist_ok=True)
        (d / ".w").touch()
        return d
    except OSError:
        import tempfile
        return Path(tempfile.gettempdir()) / f"pmclone-{name}"


CACHE_DIR = _cache_dir()


def use_app_cache() -> Path:
    """Switch this process to the web app's own cache (data/app_cache), so pruning it never touches the
    CLI's research cache in data/cache. PMCLONE_CACHE, if set, still wins."""
    global CACHE_DIR
    CACHE_DIR = _cache_dir("app_cache")
    return CACHE_DIR

_local = threading.local()


class RateLimit:
    """At most `rps` requests per second across all threads (and all users of one app process)."""

    def __init__(self, rps: float | None = None):
        self.rps = rps
        self._next = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        if not self.rps:
            return
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next)
            self._next = slot + 1.0 / self.rps
        if slot > now:
            time.sleep(slot - now)


LIMIT = RateLimit(float(os.environ["PMCLONE_RPS"]) if os.environ.get("PMCLONE_RPS") else None)


def set_rate_limit(rps: float | None) -> None:
    LIMIT.rps = rps


def prune_cache(max_mb: float) -> int:
    """Delete the oldest cache files until the cache is under `max_mb`. Returns files removed.
    Refuses to prune the CLI's research cache (data/cache): only the app cache or an explicit folder."""
    if CACHE_DIR.resolve() == (ROOT / "data" / "cache").resolve():
        raise RuntimeError("refusing to prune data/cache (the research cache); call use_app_cache() first")
    if not CACHE_DIR.exists():
        return 0
    files = sorted((f for f in CACHE_DIR.rglob("*.json")), key=lambda f: f.stat().st_mtime)
    total = sum(f.stat().st_size for f in files)
    removed = 0
    for f in files:
        if total <= max_mb * 1e6:
            break
        total -= f.stat().st_size
        f.unlink(missing_ok=True)
        removed += 1
    return removed


def _session() -> requests.Session:
    s = getattr(_local, "session", None)
    if s is None:
        s = requests.Session()
        s.headers["User-Agent"] = "pmclone/0.3 (+https://github.com/matteobertoli194/pmclone)"
        _local.session = s
    return s


def get_json(url: str, params: dict | None = None, retries: int = 7) -> Any:
    last_err: Exception | None = None
    for attempt in range(retries):
        LIMIT.wait()
        try:
            r = _session().get(url, params=params, timeout=30)
        except requests.RequestException as e:  # network hiccup
            last_err = e
            time.sleep(min(2**attempt, 30))
            continue
        if r.status_code == 429 or r.status_code >= 500:
            wait = r.headers.get("Retry-After")
            time.sleep(min(float(wait) if wait else 2**attempt, 60))
            last_err = RuntimeError(f"HTTP {r.status_code}")
            continue
        if r.status_code >= 400:
            raise RuntimeError(f"HTTP {r.status_code} for {r.url}: {r.text[:300]}")
        return r.json()
    raise RuntimeError(f"GET failed after {retries} attempts: {url} {params} ({last_err})")


def _cache_path(key: str) -> Path:
    h = hashlib.sha1(key.encode()).hexdigest()
    return CACHE_DIR / h[:2] / f"{h}.json"


def cache_get(key: str) -> Any | None:
    p = _cache_path(key)
    return json.loads(p.read_text()) if p.exists() else None


def cached(key: str, fn: Callable[[], Any], store: Callable[[Any], bool] = lambda _: True) -> Any:
    """Return the cached value for `key`, or compute it with `fn`.

    The result is written to disk only if `store(result)` is true (e.g. only
    once a market is closed, so live data is never frozen in the cache).
    """
    p = _cache_path(key)
    if p.exists():
        return json.loads(p.read_text())
    val = fn()
    if store(val):
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".tmp{threading.get_ident()}")
        tmp.write_text(json.dumps(val))
        tmp.replace(p)
    return val
