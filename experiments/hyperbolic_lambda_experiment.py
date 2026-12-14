#!/usr/bin/env python3
"""Numerical sanity check for the proposed Lambda/hyperbolic picture.

This script deliberately separates exact finite-field facts from the optional
real visualisation a/p.  The latter is only a choice of representatives in
[0, 1), not an intrinsic boundary coordinate of H^2.
"""

import argparse
import csv
import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
W1_PATH = ROOT / "experiments" / "w1.py"
spec = importlib.util.spec_from_file_location("w1", W1_PATH)
w1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w1)

P = w1.FIELD_PRIME
N = w1.GROUP_ORDER


def read_scalars(path, limit):
    values = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        values.append(int(line, 0))
        if len(values) == limit:
            break
    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--representatives",
        default=str(ROOT / "tables" / "representatives_canonical_H50000.txt"),
    )
    parser.add_argument("--limit", type=int, default=256)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()

    analyzer = w1.DomeInvariantAnalyzer()
    rows = []
    sum_failures = 0
    undefined_rows = 0
    for k in read_scalars(args.representatives, args.limit):
        point = k * analyzer.base_point
        orbit = analyzer.analyze_endomorphism_orbit_silent(point)["points"]
        lambdas = [analyzer.compute_torus_invariant_lambda(q) for q in orbit]
        denominators = []
        for q in orbit:
            phi_base_x = w1.ENDOMORPHISM_BETA * analyzer.base_point.x % P
            phi_q_x = w1.ENDOMORPHISM_BETA * q.x % P
            denominators.append(
                ((analyzer.base_point.x - phi_q_x) *
                 (q.x - phi_base_x)) % P
            )
        defined = all(denominators)
        exact_sum = sum(lambdas) % P if defined else None
        if not defined:
            undefined_rows += 1
        elif exact_sum != 0:
            sum_failures += 1
        rows.append({
            "k": k,
            "lambda0": lambdas[0],
            "lambda1": lambdas[1],
            "lambda2": lambdas[2],
            "lambda0_over_p": lambdas[0] / P,
            "lambda1_over_p": lambdas[1] / P,
            "lambda2_over_p": lambdas[2] / P,
            "defined": defined,
            "sum_mod_p": "undefined" if exact_sum is None else exact_sum,
        })

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    print(f"rows: {len(rows)}")
    print(f"undefined boundary triples: {undefined_rows}")
    print(
        "exact Lambda triple sums equal 0 mod p: "
        f"{len(rows) - undefined_rows - sum_failures}/"
        f"{len(rows) - undefined_rows} defined triples"
    )
    print("The values Lambda_i/p below are affine representative coordinates only.")
    print("They are not hyperbolic distances or canonical points on ∂H².")
    for row in rows[: min(5, len(rows))]:
        print(
            f"k={row['k']}  "
            f"t=({row['lambda0_over_p']:.9f}, "
            f"{row['lambda1_over_p']:.9f}, "
            f"{row['lambda2_over_p']:.9f})  "
            f"sum_mod_p={row['sum_mod_p']}"
        )


if __name__ == "__main__":
    main()
