#!/usr/bin/env python3
"""test_w1_uniqueness.py — уникальность инварианта из w1.py (без авто-детекции)."""
import argparse, importlib.util, math, os, random, sys
from collections import Counter

n_ord = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
p_mod = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
beta  = 0x7AE96A2B657C07106E64479EAC3434E99CF0497512F58995C1396C28719501EE
G = (0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798,
     0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8)

def padd(P, Q):
    if P is None: return Q
    if Q is None: return P
    x1, y1 = P; x2, y2 = Q
    if x1 == x2 and (y1 + y2) % p_mod == 0: return None
    m = ((3*x1*x1) * pow(2*y1, -1, p_mod) if P == Q
         else (y2 - y1) * pow(x2 - x1, -1, p_mod)) % p_mod
    x3 = (m*m - x1 - x2) % p_mod
    return (x3, (m*(x1 - x3) - y1) % p_mod)

def smul(k, P=G):
    k %= n_ord; R = None
    while k:
        if k & 1: R = padd(R, P)
        P = padd(P, P); k >>= 1
    return R

def phi(P): return None if P is None else ((beta * P[0]) % p_mod, P[1])
def neg(P): return None if P is None else (P[0], (-P[1]) % p_mod)

def hashable(s):
    if s is None: return None
    if isinstance(s, (int, str, bytes)): return s
    if isinstance(s, (list, tuple)): return tuple(hashable(x) for x in s)
    if isinstance(s, dict): return tuple(sorted((str(k), hashable(v)) for k, v in s.items()))
    if hasattr(s, 'x') and hasattr(s, 'y'): return (s.x, s.y)
    return str(s)

def bits_of(s):
    if s is None: return 0
    if isinstance(s, int): return s.bit_length()
    if isinstance(s, (tuple, list)): return sum(bits_of(x) for x in s)
    if isinstance(s, dict): return sum(bits_of(v) for v in s.values()) + sum(bits_of(k) for k in s.keys())
    return 0

def load_w1():
    for pth in ["experiments/w1.py", "w1.py"]:
        if os.path.exists(pth):
            spec = importlib.util.spec_from_file_location("w1", pth)
            m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
            print(f"[+] loaded {pth}"); return m
    print("[-] w1.py not found (looked in experiments/w1.py, w1.py)"); sys.exit(1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--N", type=int, default=10000)
    ap.add_argument("--orbits", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20261111)
    ap.add_argument("--mode", default="auto",
                    choices=["auto","lambda","torus","orbit_inv"])
    args = ap.parse_args()
    if args.quick: args.N, args.orbits = 2000, 100
    random.seed(args.seed)

    w1 = load_w1()
    analyzer = w1.DomeInvariantAnalyzer()
    ECP = w1.EllipticCurvePoint
    def to_ecp(P): return ECP(P[0], P[1])

    def sig_lambda(P):    return analyzer.compute_torus_invariant_lambda(to_ecp(P))
    def sig_torus(P):     return analyzer.torus_coordinates(to_ecp(P))
    def sig_orbit_inv(P):
        od = analyzer.analyze_endomorphism_orbit_silent(to_ecp(P))
        return analyzer.analyze_torus_invariants(od)

    cand = {"lambda": sig_lambda, "torus": sig_torus, "orbit_inv": sig_orbit_inv}

    print("\n=== PROBE (P = 12345*G) ===")
    P0 = smul(12345)
    working = {}
    for name, fn in cand.items():
        try:
            r = fn(P0)
            rh = hashable(r)
            b = bits_of(r)
            print(f"  {name:10s} → {rh}   (bits≈{b})")
            if rh is not None: working[name] = fn
        except Exception as e:
            print(f"  {name:10s} → EXC: {type(e).__name__}: {e}")

    if not working:
        print("[-] no working signature"); sys.exit(1)

    mode = args.mode
    if mode == "auto" or mode not in working:
        mode = list(working.keys())[0]
    fn = working[mode]
    print(f"\n[+] using mode: {mode}")

    print(f"\n=== [1] orbit uniqueness ({args.orbits} orbits) ===")
    dist = Counter()
    for _ in range(args.orbits):
        k = random.randrange(1, n_ord); P = smul(k)
        if P is None: continue
        orbit = [P, phi(P), phi(phi(P)), neg(P), neg(phi(P)), neg(phi(phi(P)))]
        try: sigs = {hashable(fn(pt)) for pt in orbit}
        except Exception: continue
        dist[len(sigs)] += 1
    print(f"  distinct-per-orbit: {dict(sorted(dist.items()))}")

    print(f"\n=== [2] birthday (N={args.N}) ===")
    buckets = Counter()
    for i in range(args.N):
        k = random.randrange(1, n_ord); P = smul(k)
        if P is None: continue
        try: buckets[hashable(fn(P))] += 1
        except Exception: pass
        if (i+1) % 5000 == 0: print(f"    {i+1}/{args.N}...")
    N = sum(buckets.values()); D = len(buckets)
    print(f"  distinct={D}/{N}, max bucket={max(buckets.values()) if buckets else 0}")
    if D < N and N > D:
        space = (N*N) / (2.0 * (N - D))
        b_est = math.log2(space) if space > 0 else 0
    else:
        b_est = float("inf")
    print(f"  birthday bits ≈ {b_est:.1f}")

    print("\n=== [3] verdict for 135-bit range ===")
    W = 2**135
    tot = sum(dist.values())
    mpo = (sum(k*v for k,v in dist.items()) / tot) if tot else 0
    if mpo < 1.5:     eff = W/6;   kind = "C6-invariant (1/orbit)"
    elif mpo < 4:     eff = W/3;   kind = "rotation-sensitive (3/orbit)"
    else:             eff = W;     kind = "point-level (6/orbit)"
    print(f"  mean distinct/orbit: {mpo:.2f}  ({kind})")
    print(f"  effective inputs: 2^{math.log2(eff):.1f}")
    raw_bits = bits_of(fn(P0))
    if raw_bits: print(f"  raw sig bits (sample): {raw_bits}")
    eb = math.log2(eff)
    if b_est == float("inf"):
        print(f"  no collisions at N={N} (unique up to this N, not proven beyond)")
    elif b_est >= eb:
        print(f"  bits ≥ effective ({b_est:.1f} ≥ {eb:.1f}) → potentially unique")
    else:
        print(f"  bits < effective ({b_est:.1f} < {eb:.1f}) → NOT unique")
        print(f"  short by {eb - b_est:.1f} bits = {2**(eb-b_est):.2e}× preimages")

    print("\n=== [4] memory if full table ===")
    sig_b = max(1, raw_bits // 8) if raw_bits else 32
    entry = sig_b + 17
    total = eff * entry
    print(f"  entry = {sig_b} B sig + 17 B scalar = {entry} B")
    print(f"  W = 2^135 → {eff:.2e} entries")
    print(f"  total = {total:.2e} B = {total/1e21:.2f} ZiB")
    print(f"  (all digital data 2023 ≈ 200 ZiB)")

if __name__ == "__main__":
    main()
