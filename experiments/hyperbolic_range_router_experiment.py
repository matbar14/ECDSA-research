#!/usr/bin/env python3
"""Test whether Lambda can predict a scalar-range bit.

The phase lift z = exp(2*pi*i*Lambda/p) is only a model feature.  It is
included to test the proposed range-router idea, not presented as a canonical
hyperbolic embedding.
"""

import argparse
import importlib.util
import math
import random
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("w1", ROOT / "experiments" / "w1.py")
w1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w1)


def pearson(xs, ys):
    mx, my = statistics.mean(xs), statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return num / den if den else 0.0


def best_threshold(train, test):
    """Best one-dimensional threshold, with orientation chosen on train."""
    best = (0.5, None, 1)
    for orientation in (1, -1):
        ordered = sorted((orientation * x, y) for x, y in train)
        left_ones = 0
        total_ones = sum(y for _, y in ordered)
        for i in range(len(ordered) + 1):
            if i:
                left_ones += ordered[i - 1][1]
            left_n = i
            right_n = len(ordered) - i
            right_ones = total_ones - left_ones
            correct = left_ones + (right_n - right_ones)
            score = correct / len(ordered)
            threshold = (
                ordered[0][0] - 1e-12 if i == 0 else
                ordered[-1][0] + 1e-12 if i == len(ordered) else
                (ordered[i - 1][0] + ordered[i][0]) / 2
            )
            if score > best[0]:
                best = (score, threshold, orientation)
    _, threshold, orientation = best
    if threshold is None:
        return 0.5
    return sum(
        int((orientation * x) <= threshold) == y for x, y in test
    ) / len(test)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=lambda x: int(x, 0), default=1 << 134)
    parser.add_argument("--size", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=20261118)
    args = parser.parse_args()
    if args.size < 16 or args.size % 2:
        raise SystemExit("--size must be an even integer >= 16")

    analyzer = w1.DomeInvariantAnalyzer()
    p = w1.FIELD_PRIME
    values = []
    for index in range(args.size):
        k = args.start + index
        point = k * analyzer.base_point
        orbit = analyzer.analyze_endomorphism_orbit_silent(point)["points"]
        lambdas = [analyzer.compute_torus_invariant_lambda(q) for q in orbit]
        # Boundary values are excluded from the metric sample.
        if any(value == 0 for value in lambdas):
            continue
        phases = [value / p for value in lambdas]
        values.append((k, phases))

    half = args.start + args.size // 2
    labels = [int(k >= half) for k, _ in values]
    rng = random.Random(args.seed)
    indices = list(range(len(values)))
    rng.shuffle(indices)
    cut = len(indices) * 2 // 3
    train_i, test_i = indices[:cut], indices[cut:]
    train = [values[i] for i in train_i]
    test = [values[i] for i in test_i]

    print(f"window: [{args.start}, {args.start + args.size})")
    print(f"usable rows: {len(values)}/{args.size}")
    print(f"train/test: {len(train)}/{len(test)}")
    print("baseline accuracy: 0.500000")

    names = ["Lambda0/p", "Lambda1/p", "Lambda2/p"]
    for column, name in enumerate(names):
        train_feature = [(row[1][column], int(row[0] >= half)) for row in train]
        test_feature = [(row[1][column], int(row[0] >= half)) for row in test]
        accuracy = best_threshold(train_feature, test_feature)
        print(f"threshold {name}: test_accuracy={accuracy:.6f}")

    # A cheap two-coordinate bucket router: learn the majority label per
    # quantized cell on train, then apply it to unseen cells/test rows.
    for bits in (4, 8, 12):
        cells = 1 << bits
        buckets = {}
        for k, phase in train:
            key = tuple(min(cells - 1, int(cells * x)) for x in phase[:2])
            total, ones = buckets.get(key, (0, 0))
            buckets[key] = (total + 1, ones + int(k >= half))
        correct = 0
        seen = 0
        for k, phase in test:
            key = tuple(min(cells - 1, int(cells * x)) for x in phase[:2])
            if key not in buckets:
                continue
            total, ones = buckets[key]
            correct += int((ones * 2 >= total) == (k >= half))
            seen += 1
        accuracy = correct / seen if seen else 0.5
        coverage = seen / len(test) if test else 0.0
        print(f"bucket {bits}+{bits}: coverage={coverage:.6f} accuracy={accuracy:.6f}")

    # Locality diagnostic for consecutive k: circular phase distance.
    for column, name in enumerate(names):
        distances = []
        index_gaps = []
        for (k0, a), (k1, b) in zip(values, values[1:]):
            delta = abs(a[column] - b[column])
            distances.append(min(delta, 1.0 - delta))
            index_gaps.append(k1 - k0)
        print(
            f"neighbor {name}: mean_circular_distance={statistics.mean(distances):.6f} "
            f"max={max(distances):.6f}"
        )
    print("Interpretation: accuracy near 0.5 and large neighbor distances reject")
    print("the proposed Lambda-based range router on this window.")


if __name__ == "__main__":
    main()
