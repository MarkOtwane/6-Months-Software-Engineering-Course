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

Passing alphas are saved to passed_alphas.csv.
"""
import argparse
import csv
import os
import sys
import time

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


def wait(s, url, poll_default=5):
    """Poll a URL until the server stops sending Retry-After."""
    while True:
        r = s.get(url)
        retry = r.headers.get("Retry-After")
        if not retry:
            return r
        time.sleep(float(retry) or poll_default)


def simulate(s, expr, overrides=None):
    settings = {**DEFAULT_SETTINGS, **(overrides or {})}
    body = {"type": "REGULAR", "settings": settings, "regular": expr}
    r = s.post(f"{BASE}/simulations", json=body)
    if r.status_code not in (200, 201):
        return None, f"submit error {r.status_code}: {r.text[:150]}"
    result = wait(s, r.headers["Location"]).json()
    if result.get("status") not in ("COMPLETE", "WARNING"):
        return None, f"simulation status {result.get('status')}: {result.get('message', '')}"
    return result["alpha"], None


def get_alpha(s, alpha_id, tries=12):
    """Fetch alpha; re-poll while any check (e.g. self-correlation) is PENDING."""
    for _ in range(tries):
        a = s.get(f"{BASE}/alphas/{alpha_id}").json()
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


def submit(s, alpha_id):
    r = s.post(f"{BASE}/alphas/{alpha_id}/submit")
    if r.status_code not in (200, 201):
        return f"submit failed {r.status_code}"
    final = wait(s, f"{BASE}/alphas/{alpha_id}/submit")
    return "submitted" if final.status_code == 200 else f"submit status {final.status_code}"


def load_candidates(path):
    if not path:
        return CANDIDATES
    with open(path) as f:
        return [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", help="text file with one expression per line")
    ap.add_argument("--submit", action="store_true", help="submit alphas that pass all checks")
    args = ap.parse_args()

    s = login()
    passed_rows = []

    for item in load_candidates(args.file):
        expr, overrides = (item if isinstance(item, tuple) else (item, None))
        print(f"\n> {expr}")
        alpha_id, err = simulate(s, expr, overrides)
        if err:
            print(f"  SKIP: {err}")
            continue

        ev = evaluate(get_alpha(s, alpha_id))
        print(f"  sharpe={ev['sharpe']} fitness={ev['fitness']} turnover={ev['turnover']}")
        if ev["passed"]:
            print(f"  PASS  (alpha id {alpha_id})")
            row = {"alpha_id": alpha_id, "expression": expr, **{k: ev[k] for k in ("sharpe", "fitness", "turnover")}}
            if args.submit:
                row["submit"] = submit(s, alpha_id)
                print(f"  {row['submit']}")
            passed_rows.append(row)
        else:
            print(f"  FAIL: {', '.join(ev['failed'] + ev['pending']) or 'no checks returned'}")

    if passed_rows:
        with open("passed_alphas.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=sorted({k for r in passed_rows for k in r}))
            w.writeheader()
            w.writerows(passed_rows)
        print(f"\n{len(passed_rows)} alpha(s) passed. Saved to passed_alphas.csv")
    else:
        print("\nNo alphas passed this batch.")


if __name__ == "__main__":
    main()