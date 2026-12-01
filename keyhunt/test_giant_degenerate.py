#!/usr/bin/env python3
"""Регрессионный тест дегенераций x-only дифференциального гигант-обхода.

Дегенерации цепочки возникают ровно тогда, когда цель лежит на гигантской
сетке: offset = k*stride. Тогда в позиции k гигант = infinity (T=0-шаг в ∞
даёт Zp=0 - без явной проверки Zp.IsZero() цепочка умирает навсегда, было
512 ложных хитов), а в позициях k-1 (гигант = -stride*G) и k+1
(гигант = +stride*G) срабатывает resync по T=0. Тест гоняет движок с
on-grid целями на нескольких stride и положениях и требует recovery.

Запуск из keyhunt/: python3 test_giant_degenerate.py
"""
import re
import subprocess
import sys
from cryptography.hazmat.primitives.asymmetric import ec

ENGINE = "./eng_bsgs"
START = 0x4000000000000000000000000000000000


def pub(scalar):
    numbers = ec.derive_private_key(scalar, ec.SECP256K1()) \
        .public_key().public_numbers()
    return f"{2 | (numbers.y & 1):02x}{numbers.x:064x}"


def run(target, size, threads):
    proc = subprocess.run(
        [ENGINE, "--target", target, "--start", hex(START),
         "--size", str(size), "--threads", str(threads),
         "--progress-interval", "0", "--glv-orbit"],
        text=True, capture_output=True, timeout=600)
    recovered = re.search(r"recovery correct: (\w+)", proc.stdout)
    hits = re.search(r"search hits: (\d+)", proc.stdout)
    return (recovered.group(1) == "true" if recovered else False,
            int(hits.group(1)) if hits else -1, proc.returncode)


cases = [
    # (stride, k, size, threads) - цель на сетке: offset = k*stride
    (1024, 37, 200_000, 1),
    (1024, 1, 200_000, 1),        # первая гигант-позиция = ∞
    (97, 150, 50_000, 1),
    (97, 150, 50_000, 8),         # многопоточно: resync в разных воркерах
    (1_000_000, 500, 2_000_000_000, 8),
]

failures = 0
for stride, k, size, threads in cases:
    offset = k * stride
    ok, hits, rc = run(pub(START + offset), size, threads)
    status = "PASS" if ok else "FAIL"
    if not ok:
        failures += 1
    print(f"[{status}] stride={stride} k={k} threads={threads} "
          f"offset={offset}: recovered={ok} hits={hits} rc={rc}")

sys.exit(1 if failures else 0)
