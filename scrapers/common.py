"""Shared helpers for the scrapers: polite fetching with robots.txt checks, a delay, an honest user
agent and an on-disk cache (so re-running never re-downloads a page).

We do NOT spoof browsers, rotate IPs, or get around blocks. If a site says no (robots.txt, 403, 429),
we skip it and log it.
"""
from __future__ import annotations
import hashlib, json, os, threading, time, urllib.robotparser
from pathlib import Path
from urllib.parse import urlparse
import requests

HERE = Path(__file__).parent
CACHE = HERE / "cache"
LOG = HERE / "logs"
CACHE.mkdir(exist_ok=True); LOG.mkdir(exist_ok=True)

# Who is visiting, so sites can get in touch. Set SCRAPER_CONTACT=you@osu.edu to add your email.
CONTACT = os.environ.get("SCRAPER_CONTACT", "Ohio State women's soccer RPI student project; non-commercial, rate-limited")
USER_AGENT = f"OSU-WSOC-RPI-Research/1.0 ({CONTACT})"
DELAY_SECONDS = 3.0          # minimum wait between requests to the same site (raised to the site's Crawl-delay)
GLOBAL_GAP_SECONDS = 1.5     # minimum gap between any two requests (most schools share Sidearm's servers)
TIMEOUT = (10, 20)           # connect / per-read seconds
MAX_SECONDS_PER_PAGE = 45    # hard cap: a site that trickles data slower than this is skipped

# Daily runs (GitHub Actions) set these to scrape several schools at once. Each school's own site still waits
# DELAY_SECONDS (or its Crawl-delay) between requests; only the gap between *different* schools shrinks.
WORKERS = int(os.environ.get("SCRAPE_WORKERS", "1"))
GLOBAL_GAP_SECONDS = float(os.environ.get("SCRAPE_GLOBAL_GAP", GLOBAL_GAP_SECONDS))
MAX_SECONDS_PER_PAGE = float(os.environ.get("SCRAPE_MAX_SECONDS_PER_PAGE", MAX_SECONDS_PER_PAGE))

_local = threading.local()
_robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}
_next_ok: dict[str, float] = {}          # earliest time each host may be hit again
_next_any = [0.0]
_sched = threading.Lock()
_robots_locks: dict[str, threading.Lock] = {}
_log_lock = threading.Lock()


def _session():
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
        _local.s.headers["User-Agent"] = USER_AGENT
    return _local.s


def _host(url):
    return urlparse(url).scheme + "://" + urlparse(url).netloc


def _crawl_delay(url: str) -> float:
    rp = _robots.get(_host(url))
    d = rp.crawl_delay(USER_AGENT) if rp else None
    return max(DELAY_SECONDS, float(d or 0))


def _robots_ok(url: str) -> bool:
    host = _host(url)
    with _sched:
        lock = _robots_locks.setdefault(host, threading.Lock())
    with lock:
        if host not in _robots:
            rp = urllib.robotparser.RobotFileParser()
            try:
                r = _session().get(host + "/robots.txt", timeout=(10, 15))
                if r.status_code >= 400:
                    rp = None                       # no robots.txt -> allowed
                else:
                    rp.parse(r.text.splitlines())
            except requests.RequestException:
                rp = None
            _robots[host] = rp
    rp = _robots[host]
    return True if rp is None else rp.can_fetch(USER_AGENT, url)


def _wait_turn(url: str):
    """Reserve the next allowed time slot for this host (and overall), then sleep until it."""
    host = urlparse(url).netloc
    delay = _crawl_delay(url)
    with _sched:
        now = time.time()
        t = max(now, _next_ok.get(host, 0.0), _next_any[0])
        _next_ok[host] = t + delay
        _next_any[0] = t + GLOBAL_GAP_SECONDS
    if t > now:
        time.sleep(t - now)


def log(event: str, **kw):
    with _log_lock, open(LOG / "fetch_log.jsonl", "a") as f:
        f.write(json.dumps({"t": time.strftime("%Y-%m-%d %H:%M:%S"), "event": event, **kw}) + "\n")


def fetch(url: str, refresh: bool = False) -> str | None:
    """Return page HTML (from cache if we already have it), or None if not allowed / not found."""
    key = CACHE / (hashlib.sha1(url.encode()).hexdigest() + ".html")
    # SCRAPE_MAX_AGE_HOURS (optional) re-downloads cached pages older than that many hours
    max_age = os.environ.get("SCRAPE_MAX_AGE_HOURS")
    if key.exists() and max_age and (time.time() - key.stat().st_mtime) > float(max_age) * 3600:
        refresh = True
    if key.exists() and not refresh:
        return key.read_text(encoding="utf-8", errors="replace")
    if not _robots_ok(url):
        log("robots_disallow", url=url); return None
    _wait_turn(url)
    try:
        start = time.time()
        r = _session().get(url, timeout=TIMEOUT, stream=True)
        chunks = []
        for chunk in r.iter_content(65536):
            chunks.append(chunk)
            if time.time() - start > MAX_SECONDS_PER_PAGE:
                r.close()
                raise requests.Timeout(f"page took longer than {MAX_SECONDS_PER_PAGE}s")
        r._content = b"".join(chunks)
    except requests.RequestException as e:
        log("error", url=url, err=str(e)); return None
    finally:                                   # the site's wait counts from when its page finished
        host = urlparse(url).netloc
        with _sched:
            _next_ok[host] = max(_next_ok.get(host, 0.0), time.time() + _crawl_delay(url))
    if r.status_code in (403, 429):
        log("refused", url=url, status=r.status_code)   # respect it; do not retry with tricks
        return None
    if r.status_code != 200:
        log("http_status", url=url, status=r.status_code); return None
    key.write_text(r.text, encoding="utf-8")
    log("ok", url=url)
    return r.text


def run_parallel(fn, items):
    """fn(item) for every item, WORKERS at a time; results come back in the same order as items."""
    if WORKERS <= 1:
        return [fn(x) for x in items]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        return list(ex.map(fn, items))


def clean(s) -> str:
    return " ".join(str(s).split()) if s is not None else ""
