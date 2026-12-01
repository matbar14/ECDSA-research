#!/usr/bin/env python3
"""ЭТАП 0: baseline-метрики eng_bsgs и kangaroo_benchmark для плана
«λ-инварианты -> многомерное разложение + дифференциальное ускорение».

Фиксирует: giant steps/second и build/search split у eng_bsgs (1M строк,
GLV, 16 потоков), шагов/секунду и steps/sqrt(W) у kangaroo_benchmark
(W=2^20, 2^22). Артефакт: results/plan_stage0_baseline.json.
"""

import json
import re
import subprocess
import time
from cryptography.hazmat.primitives.asymmetric import ec

START = 0x4000000000000000000000000000000000
OUT = "../results/plan_stage0_baseline.json"


def pub(scalar):
    n = ec.derive_private_key(scalar, ec.SECP256K1()).public_key().public_numbers()
    return f"{2 | (n.y & 1):02x}{n.x:064x}"


def main():
    results = {"date": time.strftime("%Y-%m-%d"), "engine": {}, "kangaroo": {}}

    # eng_bsgs: 1M baby rows, single segment, GLV
    target = pub(START + 500_000_000_000)
    r = subprocess.run(
        ["../keyhunt/eng_bsgs", "--target", target, "--start", hex(START),
         "--size", "1000000000000000", "--baby-rows", "1000000",
         "--threads", "16", "--glv-orbit"],
        text=True, capture_output=True, timeout=600)
    def grab(pattern, default=None):
        m = re.search(pattern, r.stdout)
        return m.group(1) if m else default
    results["engine"]["glv_1m"] = {
        "build_seconds": float(grab(r"table build seconds: ([0-9.]+)", 0)),
        "search_seconds": float(grab(r"giant search seconds: ([0-9.]+)", 0)),
        "giant_steps_per_second": float(grab(r"giant steps/second: ([0-9.e+]+)", 0)),
        "recovery_correct": grab(r"recovery correct: (\w+)"),
    }

    # kangaroo_benchmark baselines
    for bits, trials in ((20, 16), (22, 12)):
        r = subprocess.run(
            ["../keyhunt/kangaroo_benchmark", "--bits", str(bits), "--trials", str(trials),
             "--threads", "16", "--dp-bits", "6", "--seed", "20261118"],
            text=True, capture_output=True, timeout=600)
        solved = re.search(r"solved: (\d+)/(\d+)", r.stdout)
        steps = re.search(r"mean steps: ([0-9.]+)", r.stdout)
        sps = re.search(r"steps/second: ([0-9.e+]+)", r.stdout)
        over = re.search(r"steps/sqrt\(W\): ([0-9.]+)", r.stdout)
        results["kangaroo"][f"W=2^{bits}"] = {
            "solved": solved.group(0) if solved else None,
            "mean_steps": float(steps.group(1)) if steps else None,
            "steps_per_second": float(sps.group(1)) if sps else None,
            "steps_over_sqrt_w": float(over.group(1)) if over else None,
        }

    with open(OUT, "w") as handle:
        json.dump(results, handle, indent=1)
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
