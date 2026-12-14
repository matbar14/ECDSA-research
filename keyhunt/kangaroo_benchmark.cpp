/* Exact bounded Pollard-kangaroo benchmark for the local secp256k1 core.
 * This is a measurement harness, not a production key-search mode.
 */
#include <atomic>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <getopt.h>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "secp256k1/SECP256k1.h"

namespace {
constexpr char GROUP_ORDER_HEX[] =
    "FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141";

Int scalar_mod_order(int64_t value) {
  Int out;
  if (value >= 0) {
    out.SetInt64(static_cast<uint64_t>(value));
    return out;
  }
  Int magnitude;
  magnitude.SetInt64(static_cast<uint64_t>(-(value + 1)) + 1);
  out.SetBase16(GROUP_ORDER_HEX);
  out.Sub(&magnitude);
  return out;
}

struct Key {
  unsigned char bytes[64];
  bool operator==(const Key &o) const { return std::memcmp(bytes, o.bytes, 64) == 0; }
};
struct KeyHash {
  size_t operator()(const Key &k) const {
    uint64_t v0, v1;
    std::memcpy(&v0, k.bytes, 8);
    std::memcpy(&v1, k.bytes + 24, 8);
    uint64_t h = (v0 ^ (v1 * 0x9e3779b97f4a7c15ULL)) * 0xbf58476d1ce4e5b9ULL;
    return static_cast<size_t>(h ^ (h >> 31));
  }
};
struct Record {
  int kind;          // 0 = tame, 1 = wild
  int64_t distance;  // signed distance (needed for negation map)
  int8_t sign = 1;   // +1 or -1 (for wild under negation map)
  unsigned factor = 0;
};
struct Result {
  bool found = false;
  uint64_t steps = 0, records = 0, scalar = 0, cross_collisions = 0;
  uint64_t orbit_candidates = 0;
};

struct GLV {
  Int beta;
  Int factors[6];

  void init(Secp256K1 &curve) {
    beta.SetBase16("7AE96A2B657C07106E64479EAC3434E99CF0497512F58995C1396C28719501EE");
    factors[0].SetInt64(1);
    factors[1].SetBase16("5363AD4CC05C30E0A5261C028812645A122E22EA20816678DF02967C1B23BD72");
    factors[2].SetBase16("AC9C52B33FA3CF1F5AD9E3FD77ED9BA4A880B9FC8EC739C2E0CFC810B51283CE");
    for (unsigned i = 0; i < 3; ++i) {
      factors[i + 3].Set(&curve.order);
      factors[i + 3].Sub(&factors[i]);
      factors[i + 3].Mod(&curve.order);
    }
  }
};

Key key_of(Point &p) {
  p.Reduce();
  Key k{};
  p.x.Get32Bytes(k.bytes);
  p.y.Get32Bytes(k.bytes + 32);
  return k;
}

static inline bool distinguished_x(const Int &x, unsigned dp_bits) {
  if (dp_bits == 0) return true;
  if (dp_bits <= 64) {
    const uint64_t mask = (dp_bits == 64) ? ~0ULL : ((uint64_t{1} << dp_bits) - 1);
    return (x.bits64[0] & mask) == 0;
  }
  for (unsigned bit = 0; bit < dp_bits; ++bit) {
    if (const_cast<Int &>(x).GetBit(bit) != 0) return false;
  }
  return true;
}

// Orbit-invariant K3 = x^3 mod P: identical across all 6 GLV points
// {+/-P, +/-phi(P), +/-phi^2(P)}. Used as a fast DP predicate in GLV mode so
// canonical_orbit_key() only runs on DP hits (1 / 2^dp_bits of steps).
static inline bool distinguished_glv_k3(Secp256K1 &curve, Int &x, unsigned dp_bits) {
  if (dp_bits == 0) return true;
  Int k3;
  k3.ModSquareK1(&x);
  k3.ModMulK1(&x);
  while (k3.IsGreaterOrEqual(&curve.P)) k3.Sub(&curve.P);
  return distinguished_x(k3, dp_bits);
}

Point glv_transform(Secp256K1 &curve, GLV &glv, Point point, unsigned factor) {
  point.Reduce();
  const unsigned rotation = factor % 3;
  for (unsigned i = 0; i < rotation; ++i) {
    Int rotated_x;
    rotated_x.ModMulK1(&point.x, &glv.beta);
    point.x.Set(&rotated_x);
  }
  if (factor >= 3) point = curve.Negation(point);
  point.Reduce();
  return point;
}

struct OrbitKey {
  Key key;
  unsigned factor = 0;
};

OrbitKey canonical_orbit_key(Secp256K1 &curve, GLV &glv, Point &point) {
  OrbitKey best;
  bool have = false;
  for (unsigned factor = 0; factor < 6; ++factor) {
    Point transformed = glv_transform(curve, glv, point, factor);
    Key key = key_of(transformed);
    if (!have || std::memcmp(key.bytes, best.key.bytes, sizeof(key.bytes)) < 0) {
      best.key = key;
      best.factor = factor;
      have = true;
    }
  }
  return best;
}

unsigned inverse_factor(unsigned factor) {
  static constexpr unsigned inverse[6] = {0, 2, 1, 3, 5, 4};
  return inverse[factor];
}

bool point_matches_scalar(Secp256K1 &curve, Point &target, Int &scalar) {
  Point check = curve.ComputePublicKey(&scalar);
  check.Reduce();
  target.Reduce();
  return check.equals(target);
}

bool glv_transition_check(Secp256K1 &curve, GLV &glv) {
  Int scalar; scalar.SetInt64(7);
  Point source = curve.ComputePublicKey(&scalar);
  Point rotated = glv_transform(curve, glv, source, 1);
  Int expected_scalar;
  expected_scalar.Set(&glv.factors[1]);
  expected_scalar.ModMulK1order(&scalar);
  Point expected = curve.ComputePublicKey(&expected_scalar);
  expected.Reduce();
  if (!rotated.equals(expected)) return false;
  Point cycle = source;
  cycle = glv_transform(curve, glv, cycle, 1);
  cycle = glv_transform(curve, glv, cycle, 1);
  cycle = glv_transform(curve, glv, cycle, 1);
  cycle.Reduce();
  source.Reduce();
  return cycle.equals(source);
}

Result solve(Secp256K1 &curve, uint64_t start, uint64_t width,
             uint64_t target_scalar, unsigned dp_bits, unsigned jump_count,
             uint64_t seed, unsigned step_factor, bool glv_mode,
             unsigned herd_size, const std::string &jump_mode,
             bool negation_map) {
  std::mt19937_64 rng(seed);
  GLV glv;
  if (glv_mode) {
    glv.init(curve);
    if (!glv_transition_check(curve, glv)) {
      std::fprintf(stderr, "[E] GLV state transition self-check failed\n");
      return Result{};
    }
  }

  // Number of tame/wild kangaroos: herd_size = 2*m (m tame + m wild).
  // Legacy mode: herd_size == 2, jump_mode == "uniform", !negation_map.
  const unsigned m_half = std::max(1u, herd_size / 2);
  const unsigned B = 2 * m_half;

  double jump_scale = 1.0;
  if (const char *js = getenv("KANGAROO_JUMP_SCALE")) {
    try { jump_scale = std::stod(js); } catch (const std::exception &) {}
  }
  const unsigned half_bits = width == 0 ? 0 : (63 - __builtin_clzll(width)) / 2;
  const uint64_t root_jump = width == 0 ? 1 : (uint64_t{1} << half_bits);
  // van Oorschot-Wiener scaling: with m tame + m wild kangaroos, optimal mean
  // jump scales linearly with m (~0.60 * m * eff_root; legacy m=1 non-negmap
  // keeps exact 0.5 * sqrt(W) for bit-identical baseline reproducibility).
  // Under GPR dual-wild (--negation-map) centered at start + W/2, the positive
  // half-width is W/2 so eff_root = sqrt(W)/sqrt(2).
  const double eff_root = negation_map ? (double(root_jump) / 1.41421356237) : double(root_jump);
  const double herd_coeff = (m_half == 1)
      ? (negation_map ? 0.85 : 0.5)
      : (0.60 * double(m_half));
  const double target_mean = std::max(1.0, jump_scale * herd_coeff * eff_root);

  std::vector<uint64_t> jumps(jump_count);
  if (jump_mode == "uniform") {
    const uint64_t jump_max = std::max<uint64_t>(1, static_cast<uint64_t>(2.0 * target_mean));
    for (unsigned i = 0; i < jump_count; ++i) {
      jumps[i] = 1 + rng() % jump_max;
    }
  } else if (jump_mode == "pow2") {
    // Classic Pollard/JeanLucPons power-of-2 jump set: choose L such that
    // mean(2^0 .. 2^(L-1)) = (2^L - 1) / L is closest to target_mean.
    unsigned L = 1;
    double best_err = 1e30;
    for (unsigned cand = 1; cand <= 58; ++cand) {
      double mean = (double(uint64_t{1} << cand) - 1.0) / double(cand);
      double err = std::abs(std::log(mean / target_mean));
      if (err < best_err) { best_err = err; L = cand; }
    }
    for (unsigned i = 0; i < jump_count; ++i) {
      jumps[i] = uint64_t{1} << (i % L);
    }
  } else {
    // "geom": smooth geometric progression with mean calibrated to target_mean.
    // Find max jump J_max such that mean_{i=0..J-1} J_max^(i/(J-1)) == target_mean.
    double lo = 2.0, hi = std::max(4.0, target_mean * double(jump_count));
    for (int it = 0; it < 60; ++it) {
      double mid = 0.5 * (lo + hi);
      double sum = 0.0;
      for (unsigned i = 0; i < jump_count; ++i) {
        double frac = jump_count > 1 ? double(i) / double(jump_count - 1) : 1.0;
        sum += std::pow(mid, frac);
      }
      if (sum / double(jump_count) < target_mean) lo = mid; else hi = mid;
    }
    double jmax = 0.5 * (lo + hi);
    for (unsigned i = 0; i < jump_count; ++i) {
      double frac = jump_count > 1 ? double(i) / double(jump_count - 1) : 1.0;
      jumps[i] = std::max<uint64_t>(1, static_cast<uint64_t>(std::llround(std::pow(jmax, frac))));
    }
  }

  std::vector<Point> jump_points;
  jump_points.reserve(jump_count);
  for (unsigned i = 0; i < jump_count; ++i) {
    Int s; s.SetInt64(jumps[i]);
    Point jp = curve.ComputePublicKey(&s);
    jp.Reduce();
    jump_points.push_back(jp);
  }

  // Origin: start in standard mode; midpoint (start + width/2) under negation
  // map so relative_target = target - origin lies in [-W/2, W/2), halving the
  // effective search width under P ~ -P.
  const uint64_t origin = negation_map ? (start + width / 2) : start;
  Int target_int; target_int.SetInt64(target_scalar);
  Point target = curve.ComputePublicKey(&target_int);
  target.Reduce();
  Int origin_int; origin_int.SetInt64(origin);
  Point origin_point = curve.ComputePublicKey(&origin_int);
  Point neg_origin = curve.Negation(origin_point);
  Point relative_target = curve.Add(target, neg_origin);
  relative_target.Reduce();

  // Verify relative initialization scalar relation.
  {
    const int64_t rel_scalar = static_cast<int64_t>(target_scalar) - static_cast<int64_t>(origin);
    Int check_scalar = scalar_mod_order(rel_scalar);
    Point expected_wild = curve.ComputePublicKey(&check_scalar);
    expected_wild.Reduce();
    if (!relative_target.equals(expected_wild)) {
      std::fprintf(stderr, "[E] wild initialization scalar relation failed\n");
      return Result{};
    }
  }

  // Initialize B kangaroos: [0..m_half-1] tame, [m_half..B-1] wild.
  // Under --negation-map (Galbraith-Pollard-Ruprai dual-wild, cycle-free!):
  //   origin = start + W/2, so rel = target - origin lies in [-W/2, +W/2).
  //   We run monotonic walks (+jump, zero short cycles!) with:
  //     - Tame kangaroos starting near 0 (spread across [0, W/4])
  //     - Half of Wild kangaroos starting at +rel (sign = +1)
  //     - Half of Wild kangaroos starting at -rel (sign = -1)
  //   Since one of {+rel, -rel} lies in [-W/2, 0], it walks forward directly
  //   into the tame trail (distance <= W/2), AND any Wild(+1) vs Wild(-1)
  //   collision solves 2*rel = d_minus - d_plus immediately!
  //   Note: for B=2 with --negation-map, we use 1 Wild(+1) + 1 Wild(-1) + 1 Tame
  //   (3 kangaroos total, classic GPR 3-kangaroo!) so both signs are covered.
  const unsigned total_B = (negation_map && B == 2) ? 3 : B;
  std::vector<Point> pts(total_B);
  std::vector<int> kinds(total_B);
  std::vector<int64_t> dists(total_B);
  std::vector<int8_t> signs(total_B, 1);

  if (B == 2 && !negation_map) {
    // Exact legacy initialization for B=2 without negation map.
    kinds[0] = 0; dists[0] = static_cast<int64_t>(width);
    Int wi; wi.SetInt64(width);
    pts[0] = curve.ComputePublicKey(&wi); pts[0].Reduce();
    kinds[1] = 1; dists[1] = 0;
    pts[1] = relative_target;
  } else if (negation_map) {
    Point neg_rel_target = curve.Negation(relative_target);
    neg_rel_target.Reduce();
    const unsigned n_tame = (B == 2) ? 1 : m_half;
    const unsigned n_wild = total_B - n_tame;
    const uint64_t tame_spread = std::max<uint64_t>(1, width / 4);
    const uint64_t wild_step = std::max<uint64_t>(
        1, static_cast<uint64_t>(eff_root / std::max(2.0, double(n_wild))));
    for (unsigned i = 0; i < n_tame; ++i) {
      kinds[i] = 0;
      uint64_t off = (n_tame > 1) ? ((tame_spread * i) / (n_tame - 1)) : (width / 8);
      if (off == 0) off = 1;
      dists[i] = static_cast<int64_t>(off);
      Int s; s.SetInt64(off);
      pts[i] = curve.ComputePublicKey(&s);
      pts[i].Reduce();
    }
    for (unsigned i = 0; i < n_wild; ++i) {
      unsigned wi = n_tame + i;
      kinds[wi] = 1;
      int8_t sgn = (i & 1) == 0 ? 1 : -1;
      signs[wi] = sgn;
      Point &base_pt = (sgn == 1) ? relative_target : neg_rel_target;
      unsigned pair_idx = i / 2;
      int64_t woff = static_cast<int64_t>(pair_idx * wild_step);
      dists[wi] = woff;
      if (woff == 0) {
        pts[wi] = base_pt;
      } else {
        Int s; s.SetInt64(static_cast<uint64_t>(woff));
        Point dp = curve.ComputePublicKey(&s);
        pts[wi] = curve.Add(base_pt, dp);
        pts[wi].Reduce();
      }
    }
  } else {
    // Standard multi-kangaroo herd (B > 2): spread m_half tames across [W/2, W]
    // and m_half wilds around relative_target.
    const uint64_t tame_span = width / 2;
    const uint64_t tame_base = width / 2;
    const uint64_t wild_step = std::max<uint64_t>(
        1, static_cast<uint64_t>(eff_root / std::max(2.0, double(m_half))));
    for (unsigned i = 0; i < m_half; ++i) {
      kinds[i] = 0;
      uint64_t off = tame_base + (m_half > 1 ? (tame_span * i) / (m_half - 1) : (tame_span / 2));
      if (off == 0) off = 1;
      dists[i] = static_cast<int64_t>(off);
      Int s; s.SetInt64(off);
      pts[i] = curve.ComputePublicKey(&s);
      pts[i].Reduce();
    }
    for (unsigned i = 0; i < m_half; ++i) {
      unsigned wi = m_half + i;
      kinds[wi] = 1;
      int64_t woff = (i == 0) ? 0 : static_cast<int64_t>(i * wild_step);
      dists[wi] = woff;
      if (woff == 0) {
        pts[wi] = relative_target;
      } else {
        Int s; s.SetInt64(static_cast<uint64_t>(woff));
        Point dp = curve.ComputePublicKey(&s);
        pts[wi] = curve.Add(relative_target, dp);
        pts[wi].Reduce();
      }
    }
  }

  std::unordered_map<Key, Record, KeyHash> records;
  Result result;
  const uint64_t root = width > 0
      ? (uint64_t{1} << ((63 - __builtin_clzll(width)) / 2)) : 1;
  const uint64_t cap = step_factor > 0 && root <= UINT64_MAX / step_factor
      ? step_factor * root : UINT64_MAX;
  const uint64_t end = start + width;

  auto verify = [&](__int128 candidate) -> uint64_t {
    if (candidate < static_cast<__int128>(start) ||
        candidate >= static_cast<__int128>(end)) return 0;
    uint64_t c = static_cast<uint64_t>(candidate);
    Int s; s.SetInt64(c);
    Point check = curve.ComputePublicKey(&s);
    check.Reduce();
    return check.equals(target) ? c : 0;
  };
  auto verify_int = [&](Int &candidate) -> bool {
    Int low; low.SetInt64(start);
    Int high; high.SetInt64(end);
    if (candidate.IsLower(&low) || !candidate.IsLower(&high)) return false;
    return point_matches_scalar(curve, target, candidate);
  };
  auto orbit_candidate = [&](unsigned tame_factor, unsigned wild_factor,
                             int64_t tame_distance, int64_t wild_distance) {
    Int ratio;
    ratio.Set(&glv.factors[inverse_factor(wild_factor)]);
    ratio.ModMulK1order(&glv.factors[tame_factor]);
    Int tame_scalar = scalar_mod_order(tame_distance);
    Int term;
    term.Set(&ratio);
    term.ModMulK1order(&tame_scalar);
    Int candidate; candidate.SetInt64(origin);
    candidate.Mod(&curve.order);
    Int wild_offset = scalar_mod_order(wild_distance);
    if (candidate.IsLower(&wild_offset)) candidate.Add(&curve.order);
    candidate.Sub(&wild_offset);
    candidate.Mod(&curve.order);
    candidate.Add(&term);
    candidate.Mod(&curve.order);
    return candidate;
  };

  auto visit = [&](Point &point, int kind, int64_t distance, int8_t sign) -> uint64_t {
    OrbitKey orbit;
    Key k;
    unsigned factor = 0;
    if (glv_mode) {
      // Fast orbit-invariant DP check on K3 = x^3 mod P BEFORE 6x GLV canon.
      if (!distinguished_glv_k3(curve, point.x, dp_bits)) return 0;
      orbit = canonical_orbit_key(curve, glv, point);
      k = orbit.key;
      factor = orbit.factor;
    } else {
      // Fast DP check directly on affine point.x BEFORE 64-byte serialization.
      if (!distinguished_x(point.x, dp_bits)) return 0;
      k = key_of(point);
    }

    auto same = records.find(k);
    if (same != records.end()) {
      if (same->second.kind != kind) {
        ++result.cross_collisions;
        int64_t td = (kind == 0) ? distance : same->second.distance;
        int64_t wd = (kind == 1) ? distance : same->second.distance;
        int8_t ws = (kind == 1) ? sign : same->second.sign;
        if (glv_mode) {
          const unsigned tf = (kind == 0) ? factor : same->second.factor;
          const unsigned wf = (kind == 1) ? factor : same->second.factor;
          Int candidate = orbit_candidate(tf, wf, td, wd);
          ++result.orbit_candidates;
          if (verify_int(candidate)) return candidate.GetInt64();
        } else {
          // Tame: td*G == Wild: ws*(target - origin) + wd*G
          // => target = origin + ws*(td - wd)
          __int128 cand = static_cast<__int128>(origin) +
                          static_cast<__int128>(ws) * (static_cast<__int128>(td) - wd);
          if (uint64_t ok = verify(cand)) return ok;
        }
      } else if (negation_map && kind == 1 && same->second.sign != sign) {
        // Wild-Wild opposite-sign collision (Galbraith-Pollard-Ruprai bonus!):
        // sign*(target - origin) + d1 == -sign*(target - origin) + d2
        // => 2*sign*(target - origin) == d2 - d1
        ++result.cross_collisions;
        __int128 diff = static_cast<__int128>(same->second.distance) - distance;
        if ((diff & 1) == 0) {
          __int128 cand = static_cast<__int128>(origin) +
                          static_cast<__int128>(sign) * (diff / 2);
          if (uint64_t ok = verify(cand)) return ok;
        }
      }
    }

    if (!glv_mode && !negation_map) {
      Point np = curve.Negation(point);
      Key nk = key_of(np);
      auto other = records.find(nk);
      if (other != records.end() && other->second.kind != kind) {
        ++result.cross_collisions;
        int64_t td = (kind == 0) ? distance : other->second.distance;
        int64_t wd = (kind == 1) ? distance : other->second.distance;
        // Opposite-point collision: td*G == -(rel_target + wd*G) => rel_target = -td - wd
        __int128 cand = static_cast<__int128>(origin) - td - wd;
        if (uint64_t ok = verify(cand)) return ok;
      }
    }

    records.emplace(k, Record{kind, distance, sign, factor});
    return 0;
  };

  // Pre-allocated batch buffers (zero heap allocations inside hot loop).
  std::vector<unsigned> idx(total_B);
  std::vector<Int> dx(total_B), dy(total_B), prefix(total_B), inv(total_B);
  std::vector<unsigned> active(total_B);

  while (result.steps < cap) {
    unsigned n_active = 0;
    for (unsigned i = 0; i < total_B; ++i) {
      Point &p = pts[i];
      unsigned j_idx = static_cast<unsigned>(p.x.bits64[0] % jump_count);
      idx[i] = j_idx;
      Point &jp = jump_points[j_idx];
      dy[i].ModSub(&jp.y, &p.y);
      dx[i].ModSub(&jp.x, &p.x);
      if (!dx[i].IsZero()) {
        active[n_active++] = i;
      }
    }

    // Single Montgomery batch inversion for ALL active kangaroos in the herd!
    if (n_active > 0) {
      Int acc;
      acc.SetInt32(1);
      for (unsigned k = 0; k < n_active; ++k) {
        unsigned i = active[k];
        prefix[k].Set(&acc);
        acc.ModMulK1(&dx[i]);
      }
      acc.ModInv();
      for (unsigned k = n_active; k-- > 0;) {
        unsigned i = active[k];
        inv[i].ModMulK1(&acc, &prefix[k]);
        acc.ModMulK1(&dx[i]);
      }
    }

    for (unsigned i = 0; i < total_B; ++i) {
      Point &p = pts[i];
      Point &jp = jump_points[idx[i]];
      if (!dx[i].IsZero()) {
        Int lambda;
        lambda.ModMulK1(&dy[i], &inv[i]);
        Int x3, y3;
        x3.ModSquareK1(&lambda);
        x3.ModSub(&p.x);
        x3.ModSub(&jp.x);
        y3.ModSub(&p.x, &x3);
        y3.ModMulK1(&lambda);
        y3.ModSub(&p.y);
        p.x.Set(&x3);
        p.y.Set(&y3);
        p.z.SetInt32(1);
      } else {
        p = curve.Add(p, jp);
        p.Reduce();
      }
      dists[i] += static_cast<int64_t>(jumps[idx[i]]);
      ++result.steps;
    }

    for (unsigned i = 0; i < total_B; ++i) {
      uint64_t found = visit(pts[i], kinds[i], dists[i], signs[i]);
      if (found != 0) {
        if (getenv("KANGAROO_DEBUG")) {
          printf("DEBUG collide i=%u kind=%d dist=%lld sign=%d "
                 "rel_target=%lld width=%llu steps=%llu records=%zu\n",
                 i, kinds[i], (long long)dists[i], (int)signs[i],
                 (long long)(target_scalar - origin),
                 (unsigned long long)width,
                 (unsigned long long)result.steps, records.size());
        }
        result.found = true; result.scalar = found;
        result.records = records.size(); return result;
      }
    }
  }
  result.records = records.size();
  return result;
}
}

int main(int argc, char **argv) {
  unsigned bits = 20, trials = 16, threads = 1, dp_bits = 6, jumps = 64;
  unsigned step_factor = 1000;
  unsigned herd_size = 2;
  uint64_t start = uint64_t{1} << 40;
  uint64_t seed = 0x20261118ULL;
  bool glv_mode = false;
  bool negation_map = false;
  std::string jump_mode = "uniform";
  static option opts[] = {
    {"bits", required_argument, nullptr, 'b'}, {"trials", required_argument, nullptr, 't'},
    {"threads", required_argument, nullptr, 'T'}, {"dp-bits", required_argument, nullptr, 'd'},
    {"jumps", required_argument, nullptr, 'j'}, {"start", required_argument, nullptr, 's'},
    {"seed", required_argument, nullptr, 'S'}, {"step-factor", required_argument, nullptr, 'f'},
    {"glv-orbit", no_argument, nullptr, 'g'},
    {"herd", required_argument, nullptr, 'H'},
    {"jump-mode", required_argument, nullptr, 'J'},
    {"negation-map", no_argument, nullptr, 'N'},
    {nullptr, 0, nullptr, 0}};
  int c;
  while ((c = getopt_long(argc, argv, "b:t:T:d:j:s:S:f:gH:J:N", opts, nullptr)) != -1) {
    try {
      switch (c) {
        case 'b': bits = static_cast<unsigned>(std::stoul(optarg)); break;
        case 't': trials = static_cast<unsigned>(std::stoul(optarg)); break;
        case 'T': threads = static_cast<unsigned>(std::stoul(optarg)); break;
        case 'd': dp_bits = static_cast<unsigned>(std::stoul(optarg)); break;
        case 'j': jumps = static_cast<unsigned>(std::stoul(optarg)); break;
        case 's': start = std::stoull(optarg, nullptr, 0); break;
        case 'S': seed = std::stoull(optarg, nullptr, 0); break;
        case 'f': step_factor = static_cast<unsigned>(std::stoul(optarg)); break;
        case 'g': glv_mode = true; break;
        case 'H': herd_size = static_cast<unsigned>(std::stoul(optarg)); break;
        case 'J': jump_mode = optarg; break;
        case 'N': negation_map = true; break;
        default: return 2;
      }
    } catch (const std::exception &) {
      std::fprintf(stderr, "[E] invalid numeric option\n");
      return 2;
    }
  }
  if (bits == 0 || bits >= 63 || start == 0 || jumps == 0 ||
      threads == 0 || dp_bits > 256 || herd_size < 2 || (herd_size & 1) != 0) {
    std::fprintf(stderr, "[E] require 1 <= bits < 63, start > 0, "
                 "jumps/threads > 0, dp-bits <= 256, even herd >= 2\n");
    return 2;
  }
  if (jump_mode != "uniform" && jump_mode != "pow2" && jump_mode != "geom") {
    std::fprintf(stderr, "[E] jump-mode must be uniform, pow2, or geom\n");
    return 2;
  }
  if (glv_mode && negation_map) {
    std::fprintf(stderr, "[E] --negation-map cannot be combined with --glv-orbit\n");
    return 2;
  }
  const uint64_t width = uint64_t{1} << bits;
  if (start > UINT64_MAX - width) {
    std::fprintf(stderr, "[E] start + width overflows uint64\n");
    return 2;
  }
  std::atomic<unsigned> next{0}; std::atomic<unsigned> solved{0};
  std::atomic<uint64_t> total_steps{0}, total_records{0};
  std::atomic<uint64_t> total_cross_collisions{0}, total_orbit_candidates{0};
  Secp256K1 curve; curve.Init();
  auto worker = [&](unsigned worker_id) {
    uint64_t worker_steps = 0;
    unsigned worker_trials = 0;
    if (worker_id == 0) {
      Int a; a.SetInt64(start + 7); Point pa = curve.ComputePublicKey(&a);
      Int b; b.SetInt64(start); Point pb = curve.ComputePublicKey(&b);
      Point nb = curve.Negation(pb); Point diff = curve.Add(pa, nb); diff.Reduce();
      Int seven; seven.SetInt64(7); Point expected = curve.ComputePublicKey(&seven); expected.Reduce();
      if (!diff.equals(expected)) {
        std::fprintf(stderr, "[E] point subtraction self-check failed\n");
        return;
      }
    }
    for (;;) {
      unsigned trial = next.fetch_add(1); if (trial >= trials) break;
      std::mt19937_64 rng(seed + static_cast<uint64_t>(trial) * 1009);
      uint64_t target = start + rng() % width;
      Result r = solve(curve, start, width, target, dp_bits, jumps,
                       rng(), step_factor, glv_mode, herd_size, jump_mode,
                       negation_map);
      if (r.found && r.scalar == target) solved.fetch_add(1);
      if (r.steps == 0) {
        std::fprintf(stderr,
                     "[W] trial %u returned zero steps (init race or "
                     "self-check failure)\n", trial);
      }
      total_steps.fetch_add(r.steps); total_records.fetch_add(r.records);
      total_cross_collisions.fetch_add(r.cross_collisions);
      total_orbit_candidates.fetch_add(r.orbit_candidates);
      worker_steps += r.steps;
      ++worker_trials;
    }
    if (getenv("KANGAROO_DEBUG")) {
      std::printf("[worker %u] trials=%u steps=%llu\n", worker_id,
                  worker_trials, (unsigned long long)worker_steps);
    }
  };
  auto t0 = std::chrono::steady_clock::now();
  std::vector<std::thread> pool; for (unsigned i = 0; i < threads; ++i) pool.emplace_back(worker, i);
  for (auto &thread : pool) thread.join();
  double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("mode: %s\nherd: %u\njump-mode: %s\nnegation-map: %s\n"
              "seed: 0x%llx\nwidth bits: %u\ntrials: %u\nthreads: %u\n"
              "solved: %u/%u\nmean steps: %.2f\nmean steps/sqrt(W): %.4f\n"
              "mean DP records: %.2f\nmean cross collisions: %.2f\n"
              "mean orbit candidate checks: %.2f\nwall seconds: %.6f\n"
              "steps/second: %.2f\n",
              glv_mode ? "glv-orbit-cpp" : "exact-negation-aware-cpp",
              herd_size, jump_mode.c_str(), negation_map ? "true" : "false",
              (unsigned long long)seed,
              bits, trials, threads, solved.load(), trials,
              trials ? double(total_steps.load()) / trials : 0.0,
              trials ? double(total_steps.load()) / trials / (uint64_t{1} << (bits / 2)) : 0.0,
              trials ? double(total_records.load()) / trials : 0.0,
              trials ? double(total_cross_collisions.load()) / trials : 0.0,
              trials ? double(total_orbit_candidates.load()) / trials : 0.0,
              seconds,
              seconds > 0 ? double(total_steps.load()) / seconds : 0.0);
  return solved == trials ? 0 : 1;
}
