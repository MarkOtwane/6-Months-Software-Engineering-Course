#!/usr/bin/env python3
"""
Simulate a batch of WorldQuant BRAIN alpha expressions and keep only those
that pass every check (including self-correlation).

Setup:
    pip install requests
    export BRAIN_EMAIL="you@example.com"
    export BRAIN_PASSWORD="your-password"

Usage:
    python brain_batch.py                      # uses CANDIDATES below
    python brain_batch.py --file ideas.txt     # one expression per line
    python brain_batch.py --submit             # also submits passing alphas (use with care)
    python brain_batch.py --list-submitted     # write your ACTIVE alphas to submitted_alphas.txt

ideas.txt lines can carry their own settings (blank fields use the defaults):
    expression | NEUTRALIZATION | decay

Every result is appended to results.csv. Passing alphas are saved to passed_alphas.csv.
"""
import argparse
import csv
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import requests
from requests.auth import HTTPBasicAuth

BASE = "https://api.worldquantbrain.com"

# Same settings as your screenshot. Change per run if you want.
DEFAULT_SETTINGS = {
    "instrumentType": "EQUITY",
    "region": "USA",
    "universe": "TOP3000",
    "delay": 1,
    "decay": 8,
    "neutralization": "MARKET",  # MARKET, SECTOR, INDUSTRY, SUBINDUSTRY
    "truncation": 0.08,
    "pasteurization": "ON",
    "unitHandling": "VERIFY",
    "nanHandling": "ON",
    "language": "FASTEXPR",
    "visualization": False,
}

# Each item: expression, or (expression, {settings overrides})
CANDIDATES = [
    ("group_rank(anl4_adjusted_netincome_ft / cap, subindustry)", {"neutralization": "SUBINDUSTRY"}),
    "ts_rank(ts_delta(anl4_adjusted_netincome_ft, 20), 120)",
    "ts_zscore(anl4_adjusted_netincome_ft / cap, 250)",
    "trade_when(volume > adv20, ts_rank(ts_delta(anl4_adjusted_netincome_ft, 10), 60), -1)",
    "rank(anl4_adjusted_netincome_ft / cap) * rank(-ts_delta(close, 5))",
    "winsorize(ts_backfill(anl4_adjusted_netincome_ft, 60) / assets, std=4)",
]

MAX_CONCURRENT = 3          # simulations in flight at once
SIGN_FLIP_SHARPE = -0.8     # re-run as -1 * (expr) at or below this Sharpe
TUNE_NEUTRALIZATIONS = ["SUBINDUSTRY", "INDUSTRY", "SECTOR"]
TUNE_DECAYS = [4, 8, 12]
MAX_TUNING_RUNS = 6         # extra runs per near-miss expression

RESULTS_CSV = "results.csv"
RESULT_COLUMNS = ["run_at", "expression", "variant", "neutralization", "decay", "sharpe",
                  "fitness", "turnover", "failed_checks", "self_corr", "alpha_id"]

# Identifiers that appear in expressions but aren't data fields
NON_FIELDS = {"subindustry", "industry", "sector", "market", "country", "exchange",
              "nan", "inf", "true", "false"}

_lock = threading.Lock()


def log(*args):
    with _lock:
        print(*args, flush=True)


def login():
    email, password = os.getenv("BRAIN_EMAIL"), os.getenv("BRAIN_PASSWORD")
    if not email or not password:
        sys.exit("Set BRAIN_EMAIL and BRAIN_PASSWORD environment variables.")
    s = requests.Session()
    s.auth = HTTPBasicAuth(email, password)
    r = s.post(f"{BASE}/authentication")
    # Biometric (Persona) step, if your account requires it
    if r.status_code == 401 and "persona" in r.headers.get("WWW-Authenticate", ""):
        url = r.headers["Location"]
        if url.startswith("/"):
            url = BASE + url
        input(f"Complete biometric check at:\n{url}\nPress Enter when done...")
        r = s.post(url)
    if r.status_code not in (200, 201):
        sys.exit(f"Login failed: {r.status_code} {r.text[:200]}")
    print("Logged in.")
    return s


def call(s, method, url, **kwargs):
    """Send a request, backing off and retrying while the server answers 429."""
    backoff = 5
    for _ in range(10):
        r = s.request(method, url, **kwargs)
        if r.status_code != 429:
            return r
        time.sleep(float(r.headers.get("Retry-After") or backoff))
        backoff = min(backoff * 2, 120)
    return r


def wait(s, url, poll_default=5):
    """Poll a URL until the server stops sending Retry-After."""
    while True:
        r = call(s, "GET", url)
        retry = r.headers.get("Retry-After")
        if not retry:
            return r
        time.sleep(float(retry) or poll_default)


# ---------- field validation ----------

IDENTIFIER = re.compile(r"(?<![\w.])[A-Za-z_]\w*")
_field_cache = {}


def identifiers(expr):
    """Names in an expression that should be data fields (not operators or keyword args)."""
    names = set()
    for m in IDENTIFIER.finditer(expr):
        rest = expr[m.end():].lstrip()
        if rest.startswith("("):
            continue  # operator call
        if rest.startswith("=") and not rest.startswith("=="):
            continue  # keyword argument, e.g. std=4
        names.add(m.group())
    return names - NON_FIELDS


def field_exists(s, name):
    """Look the name up in /data-fields for our region/universe/delay, paging through matches."""
    if name in _field_cache:
        return _field_cache[name]
    scope = {k: DEFAULT_SETTINGS[k] for k in ("instrumentType", "region", "delay", "universe")}
    offset, found = 0, False
    while True:
        r = call(s, "GET", f"{BASE}/data-fields",
                 params={**scope, "search": name, "limit": 50, "offset": offset})
        if r.status_code != 200:
            log(f"  WARN: couldn't check field {name} ({r.status_code}); simulating anyway")
            return True
        data = r.json()
        page = data.get("results", [])
        if any(f.get("id") == name for f in page):
            found = True
            break
        offset += len(page)
        if not page or offset >= data.get("count", 0):
            break
    _field_cache[name] = found
    return found


# ---------- simulation ----------

def get_alpha(s, alpha_id, tries=12):
    """Fetch alpha; re-poll while any check (e.g. self-correlation) is PENDING."""
    for _ in range(tries):
        a = call(s, "GET", f"{BASE}/alphas/{alpha_id}").json()
        checks = a.get("is", {}).get("checks", [])
        if not any(c.get("result") == "PENDING" for c in checks):
            return a
        time.sleep(5)
    return a


def evaluate(alpha):
    is_ = alpha.get("is", {})
    checks = is_.get("checks", [])
    failed = [c["name"] for c in checks if c.get("result") == "FAIL"]
    pending = [c["name"] for c in checks if c.get("result") == "PENDING"]
    return {
        "sharpe": is_.get("sharpe"),
        "fitness": is_.get("fitness"),
        "turnover": is_.get("turnover"),
        "failed": failed,
        "pending": pending,
        "passed": bool(checks) and not failed and not pending,
    }


def top_self_corr(s, alpha_id):
    """Return 'alpha_id (corr)' for the submitted alpha this one overlaps with most."""
    r = wait(s, f"{BASE}/alphas/{alpha_id}/correlations/self")
    if r.status_code != 200:
        return f"lookup failed {r.status_code}"
    data = r.json()
    cols = [p["name"] for p in data.get("schema", {}).get("properties", [])]
    records = [dict(zip(cols, rec)) for rec in data.get("records", [])]
    records = [rec for rec in records if rec.get("correlation") is not None]
    if not records:
        return f"max {data.get('max')}"
    top = max(records, key=lambda rec: rec["correlation"])
    return f"{top.get('id')} ({top['correlation']:.3f})"


def record(row):
    """Append one result to results.csv and print it."""
    with _lock:
        new_file = not os.path.exists(RESULTS_CSV)
        with open(RESULTS_CSV, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=RESULT_COLUMNS, extrasaction="ignore")
            if new_file:
                w.writeheader()
            w.writerow(row)
        status = "PASS" if row.get("passed") else "FAIL"
        print(f"\n> [{row['variant']} {row['neutralization']}/{row['decay']}] {row['expression']}")
        if row.get("sharpe") is not None:
            print(f"  sharpe={row['sharpe']} fitness={row['fitness']} turnover={row['turnover']}")
        print(f"  {status}: {row.get('failed_checks') or ''}"
              + (f"  (alpha id {row['alpha_id']})" if row.get("alpha_id") else ""))
        if row.get("self_corr"):
            print(f"  self-correlation highest with {row['self_corr']}")


def simulate(s, expr, settings, variant):
    """Run one simulation and return its result row (also logged to results.csv)."""
    row = {"run_at": datetime.now().isoformat(timespec="seconds"), "expression": expr,
           "variant": variant, "neutralization": settings["neutralization"],
           "decay": settings["decay"], "passed": False}
    body = {"type": "REGULAR", "settings": settings, "regular": expr}
    r = call(s, "POST", f"{BASE}/simulations", json=body)
    if r.status_code not in (200, 201):
        row["failed_checks"] = f"submit error {r.status_code}: {r.text[:150]}"
    else:
        result = wait(s, r.headers["Location"]).json()
        if result.get("status") not in ("COMPLETE", "WARNING"):
            row["failed_checks"] = f"simulation {result.get('status')}: {result.get('message', '')}"
        else:
            alpha_id = result["alpha"]
            ev = evaluate(get_alpha(s, alpha_id))
            row.update(alpha_id=alpha_id, passed=ev["passed"],
                       failed_checks=";".join(ev["failed"] + ev["pending"]),
                       **{k: ev[k] for k in ("sharpe", "fitness", "turnover")})
            if "SELF_CORRELATION" in ev["failed"]:
                row["self_corr"] = top_self_corr(s, alpha_id)
    record(row)
    return row


def score(row):
    neg = float("-inf")
    return (row.get("passed", False),
            row["fitness"] if row.get("fitness") is not None else neg,
            row["sharpe"] if row.get("sharpe") is not None else neg)


def near_miss(row):
    sharpe, fitness = row.get("sharpe"), row.get("fitness")
    return ((sharpe is not None and 0.8 <= sharpe < 1.25)
            or (fitness is not None and 0.5 <= fitness < 1.0))


def process(s, expr, overrides):
    """Simulate one candidate, flip its sign if strongly negative, tune near misses; return best row."""
    settings = {**DEFAULT_SETTINGS, **overrides}
    runs = [simulate(s, expr, settings, "base")]

    sharpe = runs[0].get("sharpe")
    if sharpe is not None and sharpe <= SIGN_FLIP_SHARPE:
        runs.append(simulate(s, f"-1 * ({expr})", settings, "sign_flip"))

    best = max(runs, key=score)
    if not best["passed"] and near_miss(best):
        done = {(r["neutralization"], r["decay"]) for r in runs if r["expression"] == best["expression"]}
        grid = [(n, d) for n in TUNE_NEUTRALIZATIONS for d in TUNE_DECAYS if (n, d) not in done]
        for neutralization, decay in grid[:MAX_TUNING_RUNS]:
            tuned = {**settings, "neutralization": neutralization, "decay": decay}
            runs.append(simulate(s, best["expression"], tuned, "tune"))
        best = max(runs, key=score)
    return best


# ---------- submitted alphas ----------

def list_submitted(s, path="submitted_alphas.txt"):
    alphas, offset = [], 0
    while True:
        r = call(s, "GET", f"{BASE}/users/self/alphas",
                 params={"status": "ACTIVE", "limit": 100, "offset": offset})
        if r.status_code != 200:
            sys.exit(f"Couldn't list alphas: {r.status_code} {r.text[:200]}")
        data = r.json()
        page = data.get("results", [])
        alphas += page
        offset += len(page)
        if not page or offset >= data.get("count", 0):
            break

    with open(path, "w") as f:
        for a in alphas:
            regular = a.get("regular")
            code = regular.get("code") if isinstance(regular, dict) else regular
            settings = a.get("settings", {})
            f.write(f"id: {a.get('id')}  sharpe: {a.get('is', {}).get('sharpe')}  "
                    f"neutralization: {settings.get('neutralization')}  decay: {settings.get('decay')}\n")
            f.write(f"fields: {', '.join(sorted(identifiers(code))) if code else '(not a regular alpha)'}\n")
            f.write(f"expression: {code or a.get('type')}\n\n")
    print(f"{len(alphas)} active alpha(s) written to {path}")


# ---------- main ----------

# Single pipes only, so a '||' inside an expression is never mistaken for a separator
SETTINGS_SUFFIX = re.compile(r"^(.*?\S)\s*(?<!\|)\|(?!\|)\s*([A-Za-z]*)\s*(?:\|\s*(\d*)\s*)?$")


def parse_line(line):
    """'expr | NEUTRALIZATION | decay' -> (expr, overrides); blank fields are left out."""
    m = SETTINGS_SUFFIX.match(line)
    if not m:
        return line, {}
    expr, neutralization, decay = m.groups()
    overrides = {}
    if neutralization:
        overrides["neutralization"] = neutralization.upper()
    if decay:
        overrides["decay"] = int(decay)
    return expr, overrides


def load_candidates(path):
    if not path:
        return [item if isinstance(item, tuple) else (item, {}) for item in CANDIDATES]
    with open(path) as f:
        return [parse_line(ln.strip()) for ln in f if ln.strip() and not ln.startswith("#")]


def submit(s, alpha_id):
    r = call(s, "POST", f"{BASE}/alphas/{alpha_id}/submit")
    if r.status_code not in (200, 201):
        return f"submit failed {r.status_code}"
    final = wait(s, f"{BASE}/alphas/{alpha_id}/submit")
    return "submitted" if final.status_code == 200 else f"submit status {final.status_code}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", help="text file with one expression per line")
    ap.add_argument("--submit", action="store_true", help="submit alphas that pass all checks")
    ap.add_argument("--list-submitted", action="store_true",
                    help="write your ACTIVE alphas to submitted_alphas.txt and exit")
    args = ap.parse_args()

    s = login()
    if args.list_submitted:
        list_submitted(s)
        return

    candidates = []
    for expr, overrides in load_candidates(args.file):
        bad = sorted(name for name in identifiers(expr) if not field_exists(s, name))
        if bad:
            print(f"SKIP unknown field(s) {', '.join(bad)}: {expr}")
        else:
            candidates.append((expr, overrides))
    print(f"{len(candidates)} expression(s) to simulate, up to {MAX_CONCURRENT} at a time.")

    with ThreadPoolExecutor(MAX_CONCURRENT) as pool:
        bests = list(pool.map(lambda c: process(s, *c), candidates))

    print("\n===== Best result per expression =====")
    for row in sorted(bests, key=score, reverse=True):
        print(f"{'PASS' if row['passed'] else 'FAIL'}  sharpe={row.get('sharpe')} fitness={row.get('fitness')} "
              f"turnover={row.get('turnover')}  [{row['variant']} {row['neutralization']}/{row['decay']}]")
        print(f"      {row['expression']}")
        if not row["passed"]:
            print(f"      failed: {row.get('failed_checks')}"
                  + (f"; self-corr with {row['self_corr']}" if row.get("self_corr") else ""))

    passed_rows = []
    for row in bests:
        if not row["passed"]:
            continue
        out = {k: row.get(k) for k in ("alpha_id", "expression", "neutralization", "decay",
                                       "sharpe", "fitness", "turnover")}
        if args.submit:
            out["submit"] = submit(s, row["alpha_id"])
            print(f"{row['alpha_id']}: {out['submit']}")
        passed_rows.append(out)

    if passed_rows:
        with open("passed_alphas.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(passed_rows[0]))
            w.writeheader()
            w.writerows(passed_rows)
        print(f"\n{len(passed_rows)} alpha(s) passed. Saved to passed_alphas.csv")
    else:
        print("\nNo alphas passed this batch.")
    print(f"All results appended to {RESULTS_CSV}")


if __name__ == "__main__":
    main()
