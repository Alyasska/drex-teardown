"""Quick check of decision models through OpenRouter (and Nace directly): same 14 questions, two option orders.

  python or_check.py

Measures per model: which checkpoint answered, accuracy on 12 clear items, confidence, how often the answer flips
when the options are listed in reverse order, latency, input tokens, cost. Keys come from client.load_key
(never printed). Results: or-check/results.json + a table on stdout.
"""
import json
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


from client import NACE_URL, OPENROUTER_URL, SystemOneClient, load_key  # noqa: E402

TICKET = {"billing": "Billing: charges, refunds, invoices", "technical": "Technical problem: bugs, crashes, errors",
          "account_access": "Account access: login, password, 2FA", "shipping": "Shipping and delivery",
          "fraud": "Fraud: purchases the customer did not make"}
TXN = {"travel": "Travel: flights, hotels, taxis", "software": "Software and cloud subscriptions",
       "office_supplies": "Office supplies", "payroll": "Payroll", "meals": "Meals and entertainment"}

ITEMS = [  # (text, options, correct answer or None for ambiguous)
    ("I was charged twice for my October subscription, please refund one of the charges.", TICKET, "billing"),
    ("The app crashes every time I open the camera screen on Android 15.", TICKET, "technical"),
    ("I can't log in, the password reset email never arrives.", TICKET, "account_access"),
    ("My order #4471 says delivered but nothing came to my door.", TICKET, "shipping"),
    ("There are three purchases on my card from a store in another country that I never made.", TICKET, "fraud"),
    ("Your export to CSV produces empty files since yesterday's update.", TICKET, "technical"),
    ("UNITED AIRLINES 0162345 SFO-JFK $412.30", TXN, "travel"),
    ("GITHUB INC ENTERPRISE SEATS $210.00", TXN, "software"),
    ("STAPLES #0412 PRINTER PAPER TONER $86.14", TXN, "office_supplies"),
    ("GUSTO PAYROLL RUN 11/15 $48,210.00", TXN, "payroll"),
    ("BLUE BOTTLE COFFEE TEAM LUNCH $63.20", TXN, "meals"),
    ("MARRIOTT HOTEL CHICAGO 2 NIGHTS $389.00", TXN, "travel"),
    ("I got charged for a plan I cancelled, and now I can't even log in to check.", TICKET, None),
    ("AMAZON MKTP US*2K4 $129.99", TXN, None),
]

OR_MODELS = ["nace-ai/drex-max", "nace-ai/drex-v2.0", "nace-ai/drex-max-finance", "typesafe/jev-1.14",
             "cloudflare/clef", "cloudflare/clef-flash", "liquid/d1.2-ultra", "perplexity/pplx-decider-v1.3",
             "inception/mercury-decide", "microsoft/microsoft-decision-1.1", "typesafe/jev-router"]


def clients():
    out = {m: SystemOneClient(OPENROUTER_URL, load_key("OPENROUTER_API_KEY"), m) for m in OR_MODELS}
    if os.environ.get("USE_NACE") != "1":
        return out  # Nace direct only when the user runs it: USE_NACE=1
    try:
        k = load_key("NACE_API_KEY", "~/.nace_key")
        out["nace direct: drex-latest"] = SystemOneClient(NACE_URL, k, "drex-latest")
        out["nace direct: drex-max-finance"] = SystemOneClient(NACE_URL, k, "drex-max-finance")
    except SystemExit:
        print("no NACE_API_KEY: skipping the direct Nace check")
    return out


def run(name, client):
    rows = []
    for i, (text, opts, gold) in enumerate(ITEMS):
        for order in ("as listed", "reversed"):
            o = opts if order == "as listed" else dict(reversed(list(opts.items())))
            q = {"category": {"type": "choice", "instructions": "Which category does this belong to?",
                              "criteria": o}}
            try:
                ans, raw, wall = client.ask({"text": text}, q)
            except Exception as e:  # unknown model, no credit, refusal
                return {"model": name, "error": str(e)[:160]}
            a = ans["category"]
            rows.append({"item": i, "order": order, "gold": gold, "choice": a.get("choice"),
                         "confidence": a.get("confidence"), "wall_s": round(wall, 3),
                         "model_ms": raw.get("evaluation_time_ms"), "resolved": raw.get("model"),
                         "tokens": raw.get("usage", {}).get("input_tokens"),
                         "cost": raw.get("usage", {}).get("cost")})
    return {"model": name, "rows": rows}


def summary(r):
    if "error" in r:
        return f"{r['model']:<28} unavailable: {r['error']}"
    rows = r["rows"]
    clear = [x for x in rows if x["gold"]]
    acc = sum(x["choice"] == x["gold"] for x in clear) / len(clear)
    by_item = {}
    for x in rows:
        by_item.setdefault(x["item"], []).append(x["choice"])
    flips = sum(len(set(v)) > 1 for v in by_item.values())
    conf = statistics.mean(x["confidence"] or 0 for x in clear)
    amb = statistics.mean(x["confidence"] or 0 for x in rows if not x["gold"])
    wall = statistics.median(x["wall_s"] for x in rows)
    tok = statistics.mean(x["tokens"] or 0 for x in rows)
    cost = sum(x["cost"] or 0 for x in rows)
    resolved = sorted({str(x["resolved"]) for x in rows})
    return (f"{r['model']:<28} {acc:>5.0%} {flips:>3}/14 {conf:>5.2f} {amb:>5.2f} {wall:>6.2f}s {tok:>6.0f} "
            f"${cost / len(rows) * 1e6:>7.2f}  {', '.join(resolved)}")


if __name__ == "__main__":
    cs = clients()
    t = time.time()
    with ThreadPoolExecutor(len(cs)) as ex:
        results = list(ex.map(lambda kv: run(*kv), cs.items()))
    out = Path(__file__).parent / "or-check"
    out.mkdir(exist_ok=True)
    (out / "results.json").write_text(json.dumps({"date": time.strftime("%Y-%m-%d %H:%M"), "results": results},
                                                 indent=1))
    print(f"{'model':<28} {'acc':>5} {'flips':>6} {'conf':>5} {'amb':>5} {'median':>7} {'tok':>6} "
          f"{'$/1M calls':>9}  resolved checkpoint")
    for r in results:
        print(summary(r))
    print(f"{time.time() - t:.0f} s total; acc = 12 clear items x 2 orders; flips = items whose answer changed "
          f"with reversed options; conf = mean confidence on clear items, amb = on the 2 ambiguous ones")
