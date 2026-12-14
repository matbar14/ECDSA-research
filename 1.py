#!/usr/bin/env python3
"""angle_delta_test.py — есть ли зависимость Δθ от k или от θ(k)?"""
import importlib.util, random, statistics, math

n_ord = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
p_mod = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
G = (0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798,
     0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8)

def padd(P, Q):
    if P is None: return Q
    if Q is None: return P
    x1,y1 = P; x2,y2 = Q
    if x1==x2 and (y1+y2)%p_mod==0: return None
    m = ((3*x1*x1)*pow(2*y1,-1,p_mod) if P==Q else (y2-y1)*pow(x2-x1,-1,p_mod))%p_mod
    x3 = (m*m-x1-x2)%p_mod
    return (x3, (m*(x1-x3)-y1)%p_mod)

def smul(k, P=G):
    k %= n_ord; R=None
    while k:
        if k&1: R=padd(R,P)
        P=padd(P,P); k>>=1
    return R

spec = importlib.util.spec_from_file_location("w1","experiments/w1.py")
w1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(w1)
an = w1.DomeInvariantAnalyzer(); ECP = w1.EllipticCurvePoint
def theta(P): return an.compute_torus_invariant_lambda(ECP(P[0],P[1]))/p_mod

random.seed(42)
N = 1000
data = []  # (k, theta, delta_1)
for _ in range(N):
    k = random.randrange(1, n_ord)
    t  = theta(smul(k))
    t2 = theta(smul((k+1)%n_ord))
    d  = (t2 - t) % 1.0
    data.append((k, t, d))

# 1. Δθ vs θ: если h(θ), то Δθ = h(θ)
print("=== Δθ vs θ(k) ===")
# Разбить θ на 10 бакетов, посмотреть mean Δθ в каждом
buckets = [[] for _ in range(10)]
for k, t, d in data:
    buckets[int(t*10) % 10].append(d)
for i, b in enumerate(buckets):
    if b:
        print(f"  θ∈[{i/10:.1f},{(i+1)/10:.1f}): n={len(b):3d}  mean Δθ={statistics.mean(b):.4f}")

# 2. Δθ vs k: если g(k), то Δθ зависит от k напрямую
print("\n=== Δθ vs k (10 бакетов по k) ===")
data_sorted = sorted(data, key=lambda x: x[0])
buckets2 = [[] for _ in range(10)]
for i, (k, t, d) in enumerate(data_sorted):
    buckets2[i * 10 // len(data_sorted)].append(d)
for i, b in enumerate(buckets2):
    if b: print(f"  k-bucket {i}: mean Δθ={statistics.mean(b):.4f}")

# 3. Корреляция Δθ с θ и с k
thetas = [t for _, t, _ in data]
deltas = [d for _, _, d in data]
ks = [k/n_ord for k, _, _ in data]
def corr(a, b):
    ma, mb = statistics.mean(a), statistics.mean(b)
    num = sum((x-ma)*(y-mb) for x,y in zip(a,b))
    den = math.sqrt(sum((x-ma)**2 for x in a) * sum((y-mb)**2 for y in b))
    return num/den if den else 0

print(f"\n  corr(Δθ, θ) = {corr(deltas, thetas):.4f}")
print(f"  corr(Δθ, k) = {corr(deltas, ks):.4f}")
print("  (если h(θ) или g(k) — |corr| ≈ 1; если нет — ≈ 0)")
