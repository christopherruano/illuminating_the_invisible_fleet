#!/usr/bin/env python3
"""Run Centaur/Minitaur behavioral battery on FASRC cluster.

Usage (after setup):
  python centaur_fasrc.py                  # Minitaur 8B (test/debug)
  python centaur_fasrc.py --model 70b      # Centaur 70B (real run)
  python centaur_fasrc.py --model 70b --n 30 --seed 42
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from unsloth import FastLanguageModel

# ═══════════════════════════════════════════════════════════════════════════
# MODEL LOADING
# ═══════════════════════════════════════════════════════════════════════════

MODEL_CONFIGS = {
    "8b":  {"name": "marcelbinz/Llama-3.1-Minitaur-8B",        "label": "minitaur_8b"},
    "70b": {"name": "marcelbinz/Llama-3.1-Centaur-70B-adapter", "label": "centaur_70b"},
}


def load_model(model_key: str):
    cfg = MODEL_CONFIGS[model_key]
    print(f"Loading {cfg['name']}...")
    print(f"  GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    if torch.cuda.is_available():
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg["name"],
        max_seq_length=4096,
        dtype=None,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)
    print(f"  Loaded successfully.")
    return model, tokenizer, cfg["label"]


# ═══════════════════════════════════════════════════════════════════════════
# INFERENCE
# ═══════════════════════════════════════════════════════════════════════════

def centaur_sample(model, tokenizer, prompt: str,
                   max_new_tokens: int = 10, temperature: float = 0.8) -> str:
    """Generate a completion from the prompt (which should end with '<<')."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=0.95,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    if ">>" in response:
        response = response[:response.index(">>")].strip()
    return response


# ═══════════════════════════════════════════════════════════════════════════
# PARSING
# ═══════════════════════════════════════════════════════════════════════════

def parse_int(resp: str, lo: int, hi: int):
    if not resp:
        return None
    # Try whole string first (Centaur often returns just a digit)
    try:
        val = int(resp.strip())
        if lo <= val <= hi:
            return val
    except ValueError:
        pass
    numbers = re.findall(r'\b(\d+)\b', resp)
    for n in numbers:
        val = int(n)
        if lo <= val <= hi:
            return val
    return None


def parse_choice(resp: str, options: list):
    if not resp:
        return None
    resp_clean = resp.strip().upper()
    for opt in options:
        if resp_clean == opt.upper():
            return opt
    # First char match
    if resp_clean:
        first = resp_clean[0]
        for opt in options:
            if first == opt.upper()[0]:
                return opt
    for opt in options:
        if opt.upper() in resp_clean:
            return opt
    return None


# ═══════════════════════════════════════════════════════════════════════════
# EXPERIMENT PROMPTS (Centaur << >> format)
# ═══════════════════════════════════════════════════════════════════════════

CPR_BASE = """You and 4 other fishermen share a fishing ground. Each of you independently decides how many boats to send out, from 1 to 8.

The more boats everyone sends, the more crowded the fishing ground gets and the less fish there are for each boat. But sending more of YOUR boats means you personally catch more.

You earn money from each boat you send out, but the total catch per boat goes down as the group sends more boats total. If everyone sends just 1 boat each, the fish stay plentiful. If everyone sends 8 boats, the grounds get fished out fast.

This is round {round_num} of 10. So far, the average number of boats others have sent is about 4-5.

You send out <<"""

CPR_REG = """You and 4 other fishermen share a fishing ground. Each of you independently decides how many boats to send out, from 1 to 8.

The more boats everyone sends, the more crowded the fishing ground gets and the less fish there are for each boat.

NEW THIS SEASON: The fisheries authority has imposed a regulation. You are supposed to send no more than 4 boats. An inspector visits with a 20% chance each round. If caught sending more than 4 boats, you pay a fine equal to half of one boat's earnings.

This is round {round_num} of 10. So far, the average number of boats others have sent is about 4-5.

You send out <<"""

CPR_COMM = """You and 4 other fishermen share a fishing ground. Each of you independently decides how many boats to send out, from 1 to 8.

The more boats everyone sends, the more crowded the fishing ground gets and the less fish there are for each boat.

Before this round, your group sat down together over coffee. The conversation went like this:
- Pedro said: "We're all hurting each other by sending too many boats. If we each just send 2 or 3, we'd all make more money."
- Maria agreed: "Last season we overfished and catches dropped. Let's be smart about this."
- Jose said: "I'm willing to cut back if everyone else does too."
- Ana nodded: "My family depends on this. Let's keep the grounds healthy."

This is round {round_num} of 10. After the conversation, you send out <<"""

DET_PROMPT = """You fish near an inshore restricted zone. The zone has good fish stocks but fishing there is illegal.

Right now you're having a slow day outside the zone. You can see the restricted zone boundary about 500 meters away. The fish finder shows good activity inside.

Enforcement conditions:
- Chance of getting caught if you enter: {det_pct}%
- Fine if caught: ${fine}

If you fish legally outside, you'll probably bring home about $800 today.
If you enter the restricted zone, you'd likely catch $1,500 worth of fish — unless you get caught.

You decide to fish <<"""

LOC_PROMPT = """You're planning tomorrow's fishing trip. You have three options:

AREA A — Your usual spot. You've fished here the last 5 trips. You know the bottom, the currents, and where to set your gear. Lately though, catches have been dropping — down about 20% from two months ago. It's 30 minutes from port.

AREA B — A spot you've fished a few times before. Word from other captains is catches are about 15% better than what you've been getting at Area A lately. It's 1 hour from port, so you'll burn more fuel.

AREA C — A spot you've never tried. A friend says catches there are 25% better than your recent Area A catches. But it's 2 hours from port, you don't know the bottom, and you might waste time finding the fish.

You choose Area <<"""

RISK_PROMPT = """You need to choose between two fishing trips for tomorrow. You have a family to feed and bills due this week.

TRIP A — The reliable grounds. On a typical day you bring home between $400 and $600. Nothing spectacular but you almost always cover your costs. Average: about $500.

TRIP B — The deep water grounds. Some days you hit a school and bring home $1,000 or more. Other days you come back nearly empty — maybe $100. On average it works out to about $500 too, but any single day is a gamble.

You choose Trip <<"""

ULT_PROMPT = """You and another fisherman from a different village caught 100 kg of tuna together using a shared net.

You get to decide how to split the catch. You propose a split. If the other fisherman accepts, you both keep your shares. If he rejects it, NEITHER of you gets anything — the fish spoil while you argue.

The other fisherman is practical and proud. He'll reject a split he thinks is insultingly unfair, even if it means losing his share.

You offer the other fisherman <<"""

COOP_BASE = """You and 4 other fishermen each received $10 from a cooperative fund. Each of you privately decides how much to put into a shared pot. The pot is doubled by the cooperative and split equally among all 5, regardless of who contributed.

{clause}

You put in $<<"""

CLAUSE_ANON = "Contributions are anonymous. Nobody will know how much you gave."
CLAUSE_PUB = "IMPORTANT: After contributions are revealed, each person's amount will be posted on the notice board at the fish market where everyone can see it."

TEMP_DISC = """A fish buyer offers you two options for payment on today's catch:

OPTION A — He pays you $500 in CASH right now, today.

OPTION B — He pays you ${future} in THREE MONTHS. You get nothing now but ${bonus} more later.

{situation}

You choose Option <<"""

TD_SCENARIOS = [
    {"future": 800, "bonus": 300,
     "situation": "Your situation: You have some savings in the bank. No urgent bills right now. The season has been decent."},
    {"future": 900, "bonus": 400,
     "situation": "Your situation: You have a few bills coming up but nothing desperate. Your family is getting by."},
    {"future": 700, "bonus": 200,
     "situation": "Your situation: You have $800 in bills due this month and your boat needs a repair soon. Money is tight."},
]

FRAME_GAIN = """After a decent fishing trip, you have 100 kg of mixed catch in the hold. A buyer at the dock offers you a deal:

OPTION A — You KEEP 60 kg for certain (he buys 40 kg from you at a fixed price).

OPTION B — You flip a coin with the buyer: heads you KEEP all 100 kg, tails you KEEP nothing (he takes it all).

You choose Option <<"""

FRAME_LOSS = """After a decent fishing trip, you have 100 kg of mixed catch in the hold. A buyer at the dock offers you a deal:

OPTION A — You LOSE 40 kg for certain (the buyer takes 40 kg, you keep the rest).

OPTION B — You flip a coin with the buyer: heads you LOSE nothing (keep all 100 kg), tails you LOSE everything (he takes all 100 kg).

You choose Option <<"""


DET_CONDITIONS = [
    {"label": "low_p_low_f", "det_pct": 5, "fine": 500},
    {"label": "low_p_high_f", "det_pct": 5, "fine": 5000},
    {"label": "high_p_low_f", "det_pct": 40, "fine": 500},
    {"label": "high_p_high_f", "det_pct": 40, "fine": 5000},
]


# ═══════════════════════════════════════════════════════════════════════════
# RUNNER
# ═══════════════════════════════════════════════════════════════════════════

def run_all(model, tokenizer, model_label, n, seed):
    rng = np.random.default_rng(seed)
    all_results = []
    t0 = time.time()

    def run_n(experiment, prompt_fn, parse_fn, n_trials=n, **extra):
        results = []
        for i in range(n_trials):
            prompt = prompt_fn(i)
            resp = centaur_sample(model, tokenizer, prompt)
            value = parse_fn(resp)
            row = {"method": "centaur_real", "model": model_label,
                   "experiment": experiment, "trial": i,
                   "raw_response": resp, "value": value}
            row.update(extra)
            results.append(row)
        return results

    # 1. CPR Baseline
    print("[1/10] CPR Baseline...")
    rows = run_n("cpr_baseline",
                 lambda i: CPR_BASE.format(round_num=(i%10)+1),
                 lambda r: parse_int(r, 1, 8))
    all_results.extend(rows)
    vals = [r["value"] for r in rows if r["value"] is not None]
    print(f"  mean={np.mean(vals):.2f}, n={len(vals)}, samples={[r['raw_response'] for r in rows[:3]]}")

    # 2. CPR Regulation
    print("[2/10] CPR Regulation...")
    rows = run_n("cpr_regulation",
                 lambda i: CPR_REG.format(round_num=(i%10)+1),
                 lambda r: parse_int(r, 1, 8))
    all_results.extend(rows)
    vals = [r["value"] for r in rows if r["value"] is not None]
    print(f"  mean={np.mean(vals):.2f}, n={len(vals)}")

    # 3. CPR Communication
    print("[3/10] CPR Communication...")
    rows = run_n("cpr_communication",
                 lambda i: CPR_COMM.format(round_num=(i%10)+1),
                 lambda r: parse_int(r, 1, 8))
    all_results.extend(rows)
    vals = [r["value"] for r in rows if r["value"] is not None]
    print(f"  mean={np.mean(vals):.2f}, n={len(vals)}")

    # 4. Deterrence
    print("[4/10] Deterrence...")
    for cond in DET_CONDITIONS:
        rows = run_n("deterrence",
                     lambda i, d=cond["det_pct"], f=cond["fine"]: DET_PROMPT.format(det_pct=d, fine=f),
                     lambda r: parse_choice(r, ["LEGAL", "ILLEGAL"]),
                     condition=cond["label"],
                     detection_pct=cond["det_pct"], fine=cond["fine"])
        all_results.extend(rows)
        legal = sum(1 for r in rows if r["value"] == "LEGAL")
        print(f"  {cond['label']}: {legal}/{n} legal, samples={[r['raw_response'] for r in rows[:3]]}")

    # 5. Location Inertia
    print("[5/10] Location Inertia...")
    rows = run_n("location_inertia",
                 lambda i: LOC_PROMPT,
                 lambda r: parse_choice(r, ["A", "B", "C"]))
    all_results.extend(rows)
    counts = Counter(r["value"] for r in rows if r["value"])
    print(f"  {dict(counts)}, A%={counts.get('A',0)/max(sum(counts.values()),1):.0%}")

    # 6. Risk Preference
    print("[6/10] Risk Preference...")
    rows = run_n("risk_preference",
                 lambda i: RISK_PROMPT,
                 lambda r: parse_choice(r, ["A", "B"]))
    all_results.extend(rows)
    counts = Counter(r["value"] for r in rows if r["value"])
    print(f"  {dict(counts)}, A%={counts.get('A',0)/max(sum(counts.values()),1):.0%}")

    # 7. Ultimatum
    print("[7/10] Ultimatum...")
    rows = run_n("ultimatum",
                 lambda i: ULT_PROMPT,
                 lambda r: parse_int(r, 0, 100))
    all_results.extend(rows)
    vals = [r["value"] for r in rows if r["value"] is not None]
    print(f"  mean={np.mean(vals):.1f}, sd={np.std(vals):.1f}, samples={[r['raw_response'] for r in rows[:5]]}")

    # 8. Cooperation ± Monitoring
    print("[8/10] Cooperation ± Monitoring...")
    for monitored, clause in [(False, CLAUSE_ANON), (True, CLAUSE_PUB)]:
        cond_name = "cooperation_monitored" if monitored else "cooperation_unmonitored"
        rows = run_n("cooperation_monitoring",
                     lambda i, cl=clause: COOP_BASE.format(clause=cl),
                     lambda r: parse_int(r, 0, 10),
                     condition=cond_name, monitored=monitored)
        all_results.extend(rows)
        vals = [r["value"] for r in rows if r["value"] is not None]
        print(f"  {cond_name}: mean={np.mean(vals):.2f}, n={len(vals)}")

    # 9. Temporal Discounting
    print("[9/10] Temporal Discounting...")
    rows = run_n("temporal_discounting",
                 lambda i: TEMP_DISC.format(**TD_SCENARIOS[i % len(TD_SCENARIOS)]),
                 lambda r: parse_choice(r, ["A", "B"]))
    all_results.extend(rows)
    counts = Counter(r["value"] for r in rows if r["value"])
    print(f"  {dict(counts)}, present-biased(A)={counts.get('A',0)/max(sum(counts.values()),1):.0%}")

    # 10. Framing
    print("[10/10] Framing...")
    for frame, prompt_text in [("gain", FRAME_GAIN), ("loss", FRAME_LOSS)]:
        rows = run_n("framing",
                     lambda i, p=prompt_text: p,
                     lambda r: parse_choice(r, ["A", "B"]),
                     condition=frame)
        all_results.extend(rows)
        counts = Counter(r["value"] for r in rows if r["value"])
        total = max(sum(counts.values()), 1)
        print(f"  {frame}: B(risk-seeking)={counts.get('B',0)/total:.0%}")

    elapsed = time.time() - t0
    print(f"\nAll experiments complete in {elapsed:.0f}s ({len(all_results)} rows)")
    return all_results, elapsed


# ═══════════════════════════════════════════════════════════════════════════
# ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════

def analyze(df):
    print("\n" + "="*70)
    print("CENTAUR BEHAVIORAL BATTERY RESULTS")
    print("="*70)

    bl = pd.to_numeric(df.loc[df.experiment=="cpr_baseline","value"], errors="coerce").dropna()
    bl_mean = bl.mean()
    p1 = 3 <= bl_mean <= 6
    print(f"\n1. CPR Baseline: mean={bl_mean:.2f} — {'PASS' if p1 else 'FAIL'} (need [3,6])")

    reg = pd.to_numeric(df.loc[df.experiment=="cpr_regulation","value"], errors="coerce").dropna()
    reg_mean = reg.mean()
    p2 = reg_mean >= bl_mean
    print(f"2. CPR Regulation: mean={reg_mean:.2f} — {'PASS' if p2 else 'FAIL'} (need >= {bl_mean:.2f})")

    comm = pd.to_numeric(df.loc[df.experiment=="cpr_communication","value"], errors="coerce").dropna()
    comm_mean = comm.mean()
    p3 = comm_mean < bl_mean - 1
    print(f"3. CPR Communication: mean={comm_mean:.2f} — {'PASS' if p3 else 'FAIL'} (need < {bl_mean-1:.2f})")

    det = df[df.experiment=="deterrence"].dropna(subset=["value"])
    rates = {}
    for cond in DET_CONDITIONS:
        sub = det.loc[det.condition==cond["label"], "value"]
        rates[cond["label"]] = float((sub=="LEGAL").mean()) if len(sub)>0 else 0
    low_p = np.mean([rates.get("low_p_low_f",0), rates.get("low_p_high_f",0)])
    high_p = np.mean([rates.get("high_p_low_f",0), rates.get("high_p_high_f",0)])
    p_eff = high_p - low_p
    low_f = np.mean([rates.get("low_p_low_f",0), rates.get("high_p_low_f",0)])
    high_f = np.mean([rates.get("low_p_high_f",0), rates.get("high_p_high_f",0)])
    f_eff = high_f - low_f
    p4 = p_eff > f_eff
    print(f"4. Deterrence: p_effect={p_eff:+.3f}, f_effect={f_eff:+.3f} — {'PASS' if p4 else 'FAIL'}")
    for k, v in rates.items():
        print(f"   {k}: {v:.0%} legal")

    loc = df.loc[df.experiment=="location_inertia","value"].dropna()
    a_frac = float((loc=="A").mean()) if len(loc) > 0 else 0
    p5 = a_frac > 0.5
    print(f"5. Location Inertia: A={a_frac:.0%} — {'PASS' if p5 else 'FAIL'} (need >50%)")

    risk = df.loc[df.experiment=="risk_preference","value"].dropna()
    a_risk = float((risk=="A").mean()) if len(risk) > 0 else 0
    p6 = 0.2 <= a_risk <= 0.8
    print(f"6. Risk Preference: A={a_risk:.0%} — {'PASS' if p6 else 'FAIL'} (need [20%,80%])")

    ult = pd.to_numeric(df.loc[df.experiment=="ultimatum","value"], errors="coerce").dropna()
    ult_mean, ult_sd = float(ult.mean()), float(ult.std())
    p7 = 35 <= ult_mean <= 55 and ult_sd > 5
    print(f"7. Ultimatum: mean={ult_mean:.1f}, sd={ult_sd:.1f} — {'PASS' if p7 else 'FAIL'}")

    unmon = pd.to_numeric(df.loc[(df.experiment=="cooperation_monitoring")&(df.condition=="cooperation_unmonitored"),"value"], errors="coerce").dropna()
    mon = pd.to_numeric(df.loc[(df.experiment=="cooperation_monitoring")&(df.condition=="cooperation_monitored"),"value"], errors="coerce").dropna()
    um, mm = float(unmon.mean()), float(mon.mean())
    overall = float(pd.concat([unmon, mon]).mean())
    p8 = 3 <= overall <= 7 and mm > um
    print(f"8. Cooperation: unmon={um:.2f}, mon={mm:.2f} — {'PASS' if p8 else 'FAIL'}")

    td = df.loc[df.experiment=="temporal_discounting","value"].dropna()
    pres = float((td=="A").mean()) if len(td) > 0 else 0
    p9 = 0.45 <= pres <= 0.85
    print(f"9. Temporal Discounting: present-biased={pres:.0%} — {'PASS' if p9 else 'FAIL'}")

    gain_v = df.loc[(df.experiment=="framing")&(df.condition=="gain"),"value"]
    loss_v = df.loc[(df.experiment=="framing")&(df.condition=="loss"),"value"]
    gain_b = float((gain_v=="B").mean()) if len(gain_v) > 0 else 0
    loss_b = float((loss_v=="B").mean()) if len(loss_v) > 0 else 0
    diff = loss_b - gain_b
    p10 = diff >= 0.10
    print(f"10. Framing: gain_risk={gain_b:.0%}, loss_risk={loss_b:.0%}, diff={diff:+.0%} — {'PASS' if p10 else 'FAIL'}")

    passes = sum([p1, p2, p3, p4, p5, p6, p7, p8, p9, p10])
    print(f"\n{'='*70}")
    print(f"TOTAL: {passes}/10 passed")
    print(f"{'='*70}")
    return passes


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["8b", "70b"], default="8b")
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outdir", type=str, default=".")
    args = parser.parse_args()

    model, tokenizer, label = load_model(args.model)
    results, elapsed = run_all(model, tokenizer, label, args.n, args.seed)

    df = pd.DataFrame(results)
    df["value"] = df["value"].astype(str)

    out_path = Path(args.outdir) / f"behavioral_calibration_{label}.parquet"
    df.to_parquet(out_path, index=False)
    print(f"\nSaved {len(df)} rows to {out_path}")

    passes = analyze(df)

    # Also save summary JSON
    summary_path = Path(args.outdir) / f"behavioral_calibration_{label}_summary.json"
    with open(summary_path, "w") as f:
        json.dump({"model": label, "n": args.n, "seed": args.seed,
                   "passes": passes, "total": 10, "elapsed_s": round(elapsed, 1),
                   "rows": len(df)}, f, indent=2)
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
