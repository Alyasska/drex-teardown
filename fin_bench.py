"""Finance decisions mini-benchmark: Drex (and Drex for Finance) vs other decision models, through OpenRouter.

  python fin_bench.py              # all tasks, all models
  USE_NACE=1 python fin_bench.py   # also Drex Max v1.2 + drex-max-finance from the Nace API

Three tasks a finance-ops team actually has:
  credit  - 200 loan applications (UCI Statlog German Credit, real outcomes). The model gives P(default); we score
            ranking (AUC), calibration (Brier) and money: the dataset's own cost matrix (approving a bad loan
            costs 5, declining a good one costs 1), deciding with the threshold P(default) > 1/6.
            Sex / marital status and foreign-worker flag are left out of the prompt (protected attributes).
            Baseline: a 20-line logistic regression trained on the other 800 applications.
  routing - 160 real consumer complaints (CFPB, narratives as written), 20 per product: route to 1 of 8 queues.
  recon   - 100 incoming bank payments to match against 4 open invoices or send to manual review. Synthetic, with
            the traps reconciliation teams see: wire fees, early-payment discounts, typos in references, look-alike
            customers, payments with no invoice.
Keys come from client.load_key (never printed). Output: fin-bench/raw.json (every answer with its probabilities),
fin-bench/items.json (the exact items), fin-bench/results.json (scores). RESUMMARIZE=1 rescores raw.json without API calls.
"""
import json
import os
import random
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

from client import NACE_URL, OPENROUTER_URL, SystemOneClient, load_key  # noqa: E402

DATA = HERE / "fin-bench" / "data"
OUT = HERE / "fin-bench"
OR_MODELS = ["nace-ai/drex-max", "nace-ai/drex-max-finance", "typesafe/jev-1.14",
             "microsoft/microsoft-decision-1.1", "liquid/d1.2-ultra"]

# ---------------------------------------------------------------- credit (German Credit)
CODES = {
    "A11": "below 0 DM", "A12": "0 to 200 DM", "A13": "200 DM or more (or salary paid in for 1+ year)",
    "A14": "no checking account",
    "A30": "no credits taken, or all paid back duly", "A31": "all credits at this bank paid back duly",
    "A32": "existing credits paid back duly so far", "A33": "delays in paying off in the past",
    "A34": "critical account / other credits elsewhere",
    "A40": "new car", "A41": "used car", "A42": "furniture/equipment", "A43": "radio/television",
    "A44": "domestic appliances", "A45": "repairs", "A46": "education", "A47": "vacation", "A48": "retraining",
    "A49": "business", "A410": "other",
    "A61": "below 100 DM", "A62": "100 to 500 DM", "A63": "500 to 1000 DM", "A64": "1000 DM or more",
    "A65": "unknown / none",
    "A71": "unemployed", "A72": "less than 1 year", "A73": "1 to 4 years", "A74": "4 to 7 years",
    "A75": "7 years or more",
    "A101": "none", "A102": "co-applicant", "A103": "guarantor",
    "A121": "real estate", "A122": "building society savings / life insurance", "A123": "car or other",
    "A124": "unknown / no property",
    "A141": "at a bank", "A142": "at stores", "A143": "none",
    "A151": "rents", "A152": "owns", "A153": "lives for free",
    "A171": "unemployed / unskilled non-resident", "A172": "unskilled resident",
    "A173": "skilled employee / official", "A174": "management / self-employed / highly qualified",
    "A191": "no", "A192": "yes",
}
COLS = ["checking", "months", "history", "purpose", "amount", "savings", "employed", "rate", "_sex", "others",
        "residence", "property", "age", "plans", "housing", "credits", "job", "dependants", "phone", "_foreign"]


def credit_items():
    rows = [line.split() for line in (DATA / "german.data").read_text().splitlines() if line.strip()]
    recs = [dict(zip(COLS, r[:20]), bad=int(r[20] == "2")) for r in rows]
    idx = list(range(len(recs)))
    random.Random(42).shuffle(idx)
    test, train = [recs[i] for i in idx[:200]], [recs[i] for i in idx[200:]]
    return test, train


def credit_text(r):
    c = CODES
    return (f"Loan application (amounts in Deutsche Mark).\n"
            f"Requested: {r['amount']} DM for {r['months']} months, purpose: {c[r['purpose']]}.\n"
            f"Installment: {r['rate']}% of disposable income (scale 1-4).\n"
            f"Checking account balance: {c[r['checking']]}. Savings: {c[r['savings']]}.\n"
            f"Credit history: {c[r['history']]}. Existing credits at this bank: {r['credits']}. "
            f"Other installment plans: {c[r['plans']]}.\n"
            f"Employed at current job: {c[r['employed']]}. Job: {c[r['job']]}.\n"
            f"Age: {r['age']}. Housing: {c[r['housing']]}, at current address (scale 1-4): {r['residence']}. "
            f"Property: {c[r['property']]}.\n"
            f"Other debtors/guarantors: {c[r['others']]}. People financially dependent: {r['dependants']}. "
            f"Registered phone: {c[r['phone']]}.")


CREDIT_Q = {"risk": {"type": "choice",
                     "instructions": "You are a credit analyst. Will this applicant repay the loan as agreed?",
                     "criteria": {"good": "Repays as agreed (good credit risk)",
                                  "bad": "Defaults or pays late (bad credit risk)"}}}


def features(recs, cats=None):
    num = ["months", "amount", "rate", "residence", "age", "credits", "dependants"]
    catcols = [k for k in COLS if not k.startswith("_") and k not in num]
    if cats is None:
        cats = {k: sorted({r[k] for r in recs}) for k in catcols}
    X = []
    for r in recs:
        row = [float(r[k]) for k in num]
        row[1] = np.log(row[1])
        for k in catcols:
            row += [float(r[k] == v) for v in cats[k][1:]]
        X.append(row)
    return np.array(X), cats


def logreg_baseline(train, test):
    Xtr, cats = features(train)
    Xte, _ = features(test, cats)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    Xtr, Xte = np.c_[np.ones(len(Xtr)), Xtr], np.c_[np.ones(len(Xte)), Xte]
    y = np.array([r["bad"] for r in train], float)
    w = np.zeros(Xtr.shape[1])
    for _ in range(3000):  # plain gradient descent with L2
        p = 1 / (1 + np.exp(-Xtr @ w))
        w -= 0.1 * (Xtr.T @ (p - y) / len(y) + 0.01 * np.r_[0, w[1:]])
    return list(1 / (1 + np.exp(-Xte @ w)))


def auc(y, s):
    pos = [v for v, t in zip(s, y) if t]
    neg = [v for v, t in zip(s, y) if not t]
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def credit_scores(y, p_bad):
    cost = [5 * t if pb <= 1 / 6 else 1 * (1 - t) for t, pb in zip(y, p_bad)]  # approve if P(bad) <= 1/6
    acc = statistics.mean(float(int(pb > 0.5) == t) for t, pb in zip(y, p_bad))
    return {"auc": round(auc(y, p_bad), 3), "brier": round(statistics.mean((pb - t) ** 2 for t, pb in zip(y, p_bad)), 3),
            "acc@0.5": round(acc, 3), "cost_per_app": round(statistics.mean(cost), 3),
            "approved": round(statistics.mean(float(pb <= 1 / 6) for pb in p_bad), 3),
            "mean_p_bad": round(statistics.mean(p_bad), 3)}


# ---------------------------------------------------------------- routing (CFPB)
QUEUES = {"credit_reporting": "Credit reporting or other personal consumer reports",
          "debt_collection": "Debt collection", "mortgage": "Mortgage", "credit_card": "Credit card",
          "bank_account": "Checking or savings account", "student_loan": "Student loan",
          "vehicle_loan": "Vehicle loan or lease",
          "money_transfer": "Money transfer, virtual currency, or money service"}
QKEY = {v: k for k, v in QUEUES.items()}
ROUTING_Q = {"queue": {"type": "choice", "instructions": "Which team should handle this consumer complaint?",
                       "criteria": QUEUES}}


def routing_items():
    items = json.loads((DATA / "cfpb_sample.json").read_text())
    return [{"id": it["id"], "gold": QKEY[it["product"]], "text": it["text"][:1500]} for it in items]


# ---------------------------------------------------------------- recon (synthetic)
CUSTOMERS = [("Northwind Traders LLC", "NORTHWIND TRD"), ("Northstar Traders Inc", "NORTHSTAR TRD"),
             ("Blue Harbor Logistics Inc", "BLUE HARBOR LOG"), ("Blue Harbor Marine LLC", "BLUE HARBOR MAR"),
             ("Cedar & Pine Furniture Co", "CEDAR AND PINE"), ("Apex Dental Group PC", "APEX DENTAL GRP"),
             ("Apex Dental Lab Inc", "APEX DENTAL LAB"), ("Silverline Media LLC", "SILVERLINE MDA"),
             ("Granite Peak Construction", "GRANITE PEAK CONST"), ("Hudson Valley Farms", "HUDSON VLY FARMS"),
             ("Orion Software Labs", "ORION SW LABS"), ("Maple Street Bakery", "MAPLE ST BAKERY"),
             ("Redwood Health Partners", "REDWOOD HLTH PTNR"), ("Lakeside Auto Repair", "LAKESIDE AUTO"),
             ("Summit Legal Services", "SUMMIT LEGAL SVC"), ("Copperleaf Hotels", "COPPERLEAF HTL"),
             ("Atlas Freight Systems", "ATLAS FRT SYS"), ("Atlas Freight Brokers", "ATLAS FRT BRKR"),
             ("Nova Clean Energy", "NOVA CLEAN ENRG"), ("Keystone Insurance Agency", "KEYSTONE INS AGY")]
TWIN = {0: 1, 1: 0, 2: 3, 3: 2, 5: 6, 6: 5, 16: 17, 17: 16}
KINDS = ["ref"] * 20 + ["name_amount"] * 20 + ["wire_fee"] * 15 + ["discount"] * 15 + ["typo"] * 15 + ["none"] * 15
RECON_Q_TEXT = "Which open invoice does this incoming payment settle?"


def money(x):
    return f"${x:,.2f}"


def recon_items():
    rnd = random.Random(2026)
    items = []
    for n, kind in enumerate(KINDS):
        def inv(cust, amount=None, num=None):
            return {"num": num or rnd.randint(1000, 9899), "cust": cust,
                    "amount": amount or round(rnd.uniform(800, 48000), 2),
                    "due": f"2026-{rnd.choice(['10', '11'])}-{rnd.randint(1, 28):02d}"}
        ci = rnd.randrange(len(CUSTOMERS))
        target = inv(ci)
        others = [i for i in range(len(CUSTOMERS)) if i != ci]
        distract = []
        memo, amount, desc = "PAYMENT", target["amount"], CUSTOMERS[ci][1]
        if kind == "ref":
            memo = f"INV {target['num']}"
            distract = [inv(ci), inv(rnd.choice(others)), inv(rnd.choice(others))]
        elif kind == "name_amount":
            distract = [inv(rnd.choice(others), amount=target["amount"]), inv(ci), inv(rnd.choice(others))]
        elif kind == "wire_fee":
            fee = rnd.choice([15, 25, 30, 35])
            amount = round(target["amount"] - fee, 2)
            memo = "INCOMING WIRE"
            distract = [inv(rnd.choice(others), amount=amount), inv(ci), inv(rnd.choice(others))]
        elif kind == "discount":
            amount = round(target["amount"] * 0.98, 2)
            memo = rnd.choice(["PAYMENT", "LESS 2% DISC"])
            distract = [inv(ci), inv(rnd.choice(others)), inv(rnd.choice(others), amount=round(amount * 1.01, 2))]
        elif kind == "typo":
            s = str(target["num"])
            typo = s[:2] + s[3] + s[2] if s[2] != s[3] else s[:3] + str((int(s[3]) + 1) % 10)
            memo = f"INV {typo}"
            distract = [inv(rnd.choice(others), num=int(typo)), inv(ci), inv(rnd.choice(others))]
        elif kind == "none":
            stranger = rnd.choice(["PRAIRIE WIND CAFE", "MOUNTAIN VIEW DENTAL", "COASTAL PRINT SHOP",
                                   "RIVERBEND VET CLINIC", "OAKMONT FITNESS"])
            desc, memo = stranger, rnd.choice(["PAYMENT", "INV 8812", "ACCT 4471"])
            amount = round(rnd.uniform(800, 48000), 2)
            target = None
            twin = TWIN.get(ci, rnd.choice(others))
            distract = [inv(ci), inv(twin), inv(rnd.choice(others)), inv(rnd.choice(others), amount=round(amount + 100, 2))]
        invoices = ([target] if target else []) + distract
        invoices = invoices[:4]
        rnd.shuffle(invoices)
        opts, gold = {}, "review"
        for k, v in enumerate(invoices):
            key = f"inv_{k + 1}"
            opts[key] = (f"INV-{v['num']} | {CUSTOMERS[v['cust']][0]} | {money(v['amount'])} | due {v['due']}")
            if v is target:
                gold = key
        opts["review"] = "None of these invoices: send to manual review"
        day = f"2026-{rnd.choice(['10', '11'])}-{rnd.randint(1, 28):02d}"
        channel = "WIRE" if kind == "wire_fee" else rnd.choice(["ACH CREDIT", "ACH CREDIT", "CHECK DEPOSIT"])
        text = (f"Bank statement line, incoming payment:\n{day} | {channel} | {desc} | {memo} | +{money(amount)}\n"
                f"Task: match it to one open invoice in accounts receivable.")
        items.append({"id": n, "kind": kind, "gold": gold, "text": text, "options": opts})
    return items


# ---------------------------------------------------------------- runner
def ask(client, text, questions):
    t0 = time.time()
    ans, raw, wall = client.ask({"text": text}, questions)
    a = next(iter(ans.values()))
    usage = raw.get("usage", {})
    return {"choice": a.get("choice"), "probs": a.get("probabilities", {}), "conf": a.get("confidence"),
            "wall": round(wall, 3), "tokens": usage.get("input_tokens"), "cost": usage.get("cost"),
            "resolved": raw.get("model"), "t": round(time.time() - t0, 3)}


def run_model(name, client, tasks):
    out = {}
    for task, items in tasks.items():
        def one(it):
            q = it.get("q")
            if task == "recon":
                q = {"match": {"type": "choice", "instructions": RECON_Q_TEXT, "criteria": it["options"]}}
            try:
                return {"id": it["id"], "gold": it["gold"], **ask(client, it["text"], q)}
            except Exception as e:  # unknown model, refusal, network
                return {"id": it["id"], "gold": it["gold"], "error": str(e)[:200]}
        with ThreadPoolExecutor(4) as ex:
            out[task] = list(ex.map(one, items))
        errs = sum("error" in r for r in out[task])
        print(f"  {name:<34} {task:<8} done, {errs} errors", flush=True)
    return name, out


def clients():
    cs = {m: SystemOneClient(OPENROUTER_URL, load_key("OPENROUTER_API_KEY"), m) for m in OR_MODELS}
    if os.environ.get("USE_NACE") == "1":  # only when the user runs it themselves
        k = load_key("NACE_API_KEY", "~/.nace_key")
        cs["nace direct: drex-max-v1.2"] = SystemOneClient(NACE_URL, k, "drex-max-v1.2")
        cs["nace direct: drex-max-finance"] = SystemOneClient(NACE_URL, k, "drex-max-finance")
    return cs


def summarize(results, test, base_p, recon):
    y = [r["bad"] for r in test]
    kinds = {it["id"]: it["kind"] for it in recon}
    lines, table = [], {}
    for name, res in results.items():
        row = {}
        cr = res["credit"]
        if all("error" not in r for r in cr):
            p_bad = [r["probs"].get("bad", 1 - r["probs"].get("good", 0.5)) for r in cr]
            row["credit"] = credit_scores(y, p_bad)
        rt = [r for r in res["routing"] if "error" not in r]
        if rt:
            row["routing"] = {"acc": round(statistics.mean(float(r["choice"] == r["gold"]) for r in rt), 3), "n": len(rt)}
        rc = [r for r in res["recon"] if "error" not in r]
        if rc:
            by = {}
            for r in rc:
                by.setdefault(kinds[r["id"]], []).append(float(r["choice"] == r["gold"]))
            posted = [r for r in rc if r["choice"] != "review" and max(r["probs"].values() or [0]) >= 0.9]
            row["recon"] = {"acc": round(statistics.mean(float(r["choice"] == r["gold"]) for r in rc), 3),
                            "by_kind": {k: round(statistics.mean(v), 2) for k, v in by.items()},
                            "auto_posted_at_0.9": round(len(posted) / len(rc), 3),
                            "wrong_auto_posts": sum(r["choice"] != r["gold"] for r in posted),
                            "wrong_posts_any_confidence": sum(r["choice"] not in ("review", r["gold"]) for r in rc),
                            "sent_to_review_with_a_match": sum(r["choice"] == "review" and r["gold"] != "review" for r in rc)}
        allr = [r for t in res.values() for r in t if "error" not in r]
        if allr:
            row["ops"] = {"median_s": round(statistics.median(r["wall"] for r in allr), 3),
                          "tokens": round(statistics.mean(r["tokens"] or 0 for r in allr)),
                          "usd_per_1M_calls": round(sum(r["cost"] or 0 for r in allr) / len(allr) * 1e6, 2),
                          "resolved": sorted({str(r["resolved"]) for r in allr}),
                          "errors": sum("error" in r for t in res.values() for r in t)}
        table[name] = row
    table["baseline: logistic regression (800 train)"] = {"credit": credit_scores(y, base_p)}
    table["always approve"] = {"credit": credit_scores(y, [0.0] * len(y))}
    table["always decline"] = {"credit": credit_scores(y, [1.0] * len(y))}
    return table


if __name__ == "__main__":
    test, train = credit_items()
    tasks = {"credit": [{"id": i, "gold": "bad" if r["bad"] else "good", "text": credit_text(r), "q": CREDIT_Q}
                        for i, r in enumerate(test)],
             "routing": [{**it, "q": ROUTING_Q} for it in routing_items()],
             "recon": recon_items()}
    only = os.environ.get("ONLY")  # e.g. ONLY=3 for a smoke test
    if only:
        tasks = {k: v[:int(only)] for k, v in tasks.items()}
    base_p = logreg_baseline(train, test)
    if os.environ.get("RESUMMARIZE") == "1":
        results = json.loads((OUT / "raw.json").read_text())
        table = summarize(results, test, base_p, tasks["recon"])
        (OUT / "results.json").write_text(json.dumps({"date": json.loads((OUT / "results.json").read_text())["date"],
                                                      "summary": table}, indent=1))
        print(json.dumps(table, indent=1))
        sys.exit()
    t = time.time()
    cs = clients()
    with ThreadPoolExecutor(len(cs)) as ex:
        results = dict(ex.map(lambda kv: run_model(kv[0], kv[1], tasks), cs.items()))
    if only:
        print(json.dumps({k: {t2: v[t2][:2] for t2 in v} for k, v in results.items()}, indent=1)[:3000])
        sys.exit()
    OUT.mkdir(exist_ok=True)
    (OUT / "raw.json").write_text(json.dumps(results))
    table = summarize(results, test, base_p, tasks["recon"])
    (OUT / "results.json").write_text(json.dumps({"date": time.strftime("%Y-%m-%d %H:%M"), "summary": table}, indent=1))
    (OUT / "items.json").write_text(json.dumps({"credit_test_rows": test, "recon": tasks["recon"]}, indent=1))
    print(json.dumps(table, indent=1))
    print(f"{time.time() - t:.0f} s")
