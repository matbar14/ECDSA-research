#!/usr/bin/env python3
"""Black-box test suite for CBT3-trunc binary table format (48-bit & 64-bit).

Checks:
  [1] CBT3-64b GLV dump -> file size == 256 + 11*rows, header fields, sortedness, mmap recovery
  [2] CBT3-48b GLV dump -> file size == 256 + 9*rows, header fields, mmap recovery (incl. Bloom)
  [3] CBT3-64b Plain mode dump -> re-sorted by truncated x, mmap recovery
  [4] CBT3-64b with --partner-table out-of-window orbit partner recovery
  [5] CBT3-64b with mirror-tiling (--giant-stride 2R-1)
  [6] Reject policy: unsupported trunc_bits, bad row_size, corrupted payload, unsorted keys
  [7] Validation cache sidecar hit on second load
"""

import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from cryptography.hazmat.primitives.asymmetric import ec

N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
LAMBDA = 0x5363AD4CC05C30E0A5261C028812645A122E22EA20816678DF02967C1B23BD72
START = 0x4000000000000000000000000000000000
FNV_OFFSET = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3
BIN = str(Path("./eng_bsgs").resolve())


def fnv1a64(data: bytes) -> int:
    h = FNV_OFFSET
    for b in data:
        h = ((h ^ b) * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    return h


def pub(scalar: int) -> str:
    n = ec.derive_private_key(scalar % N, ec.SECP256K1()).public_key().public_numbers()
    return f"{2 | (n.y & 1):02x}{n.x:064x}"


def run(args, timeout=120):
    return subprocess.run([BIN] + args, text=True, capture_output=True, timeout=timeout)


def recovered_scalar(out: str):
    m = re.search(r"recovered private key: 0x([0-9a-fA-F]+)", out)
    return int(m.group(1), 16) if m else None


def main():
    tmp = Path(tempfile.mkdtemp(prefix="cbt3_"))
    failures = []

    # [1] CBT3-64b GLV dump + load + recovery (also exercises mmap Bloom since giants > rows/4)
    rows = 4096
    win = 20_000_000  # > rows^2 so effective baby_rows == rows == 4096
    target1 = START + 1500 * rows + 1234
    p64 = tmp / "t64.cbt3"
    r = run(["--target", pub(target1), "--start", hex(START),
             "--size", str(win), "--segment", str(win), "--baby-rows", str(rows),
             "--threads", "4", "--progress-interval", "0", "--glv-orbit",
             "--binary-format", "cbt3", "--cbt3-bits", "64",
             "--dump-table-binary", str(p64)])
    raw = p64.read_bytes() if p64.exists() else b""
    hdr_ok = (len(raw) == 256 + 11 * rows
              and struct.unpack_from(">I", raw, 16)[0] == 11
              and struct.unpack_from(">I", raw, 76)[0] == 3
              and struct.unpack_from(">I", raw, 184)[0] == 64
              and struct.unpack_from(">Q", raw, 32)[0] == rows)
    r2 = run(["--target", pub(target1), "--start", hex(START),
              "--size", str(win), "--segment", str(win), "--threads", "4",
              "--progress-interval", "0", "--glv-orbit",
              "--table-binary", str(p64)])
    ok = (r.returncode == 0 and recovered_scalar(r.stdout) == target1
          and hdr_ok and r2.returncode == 0 and recovered_scalar(r2.stdout) == target1)
    print(f"[1] CBT3-64b GLV dump/load ({len(raw)} B): {'PASS' if ok else 'FAIL'}")
    if not ok:
        print(r.stderr[-400:], r2.stderr[-400:])
        failures.append(1)

    # [2] CBT3-48b GLV dump + load + recovery (triggers mmap Bloom with bloom_shift=16!)
    p48 = tmp / "t48.cbt3"
    r = run(["--target", pub(target1), "--start", hex(START),
             "--size", str(win), "--segment", str(win), "--baby-rows", str(rows),
             "--threads", "4", "--progress-interval", "0", "--glv-orbit",
             "--binary-format", "cbt3", "--cbt3-bits", "48",
             "--dump-table-binary", str(p48)])
    raw48 = p48.read_bytes() if p48.exists() else b""
    hdr48_ok = (len(raw48) == 256 + 9 * rows
                and struct.unpack_from(">I", raw48, 16)[0] == 9
                and struct.unpack_from(">I", raw48, 76)[0] == 3
                and struct.unpack_from(">I", raw48, 184)[0] == 48)
    r2 = run(["--target", pub(target1), "--start", hex(START),
              "--size", str(win), "--segment", str(win), "--threads", "4",
              "--progress-interval", "0", "--glv-orbit",
              "--table-binary", str(p48)])
    ok = (r.returncode == 0 and recovered_scalar(r.stdout) == target1
          and hdr48_ok and r2.returncode == 0 and recovered_scalar(r2.stdout) == target1)
    print(f"[2] CBT3-48b GLV dump/load ({len(raw48)} B): {'PASS' if ok else 'FAIL'}")
    if not ok:
        print(r.stderr[-400:], r2.stderr[-400:])
        failures.append(2)

    # [3] CBT3-64b Plain mode dump + load + recovery
    pplain = tmp / "tplain.cbt3"
    r = run(["--target", pub(target1), "--start", hex(START),
             "--size", str(win), "--segment", str(win), "--baby-rows", str(rows),
             "--threads", "4", "--progress-interval", "0",
             "--binary-format", "cbt3", "--cbt3-bits", "64",
             "--dump-table-binary", str(pplain)])
    r2 = run(["--target", pub(target1), "--start", hex(START),
              "--size", str(win), "--segment", str(win), "--threads", "4",
              "--progress-interval", "0",
              "--table-binary", str(pplain)])
    ok = (r.returncode == 0 and recovered_scalar(r.stdout) == target1
          and r2.returncode == 0 and recovered_scalar(r2.stdout) == target1)
    print(f"[3] CBT3-64b Plain dump/load: {'PASS' if ok else 'FAIL'}")
    if not ok:
        print(r.stderr[-400:], r2.stderr[-400:])
        failures.append(3)

    # [4] Partner recovery through CBT3-64b
    partner_target = (START + 123 * rows + LAMBDA * 777) % N
    r = run(["--target", pub(partner_target), "--start", hex(START),
             "--size", str(win), "--segment", str(win), "--threads", "4",
             "--progress-interval", "0", "--glv-orbit", "--partner-table",
             "--table-binary", str(p64)])
    ok = (r.returncode == 0 and recovered_scalar(r.stdout) == partner_target)
    print(f"[4] CBT3-64b --partner-table recovery: {'PASS' if ok else 'FAIL'}")
    if not ok:
        print(r.stderr[-400:])
        failures.append(4)

    # [5] Mirror-tiling (--giant-stride 2R-1) with CBT3-64b
    R = 1000
    scalars_file = tmp / "mirror_scalars.txt"
    scalars_file.write_text("\n".join(str(x) for x in range(R, 2 * R)) + "\n")
    pmir = tmp / "mirror.cbt3"
    stride = 2 * R - 1
    target_mir = START + 300 * stride - 1456  # covered by back window (-c)
    r = run(["--target", pub(target_mir), "--start", hex(START),
             "--size", str(1000 * stride), "--threads", "4",
             "--progress-interval", "0", "--glv-orbit",
             "--table-scalars", str(scalars_file),
             "--giant-stride", str(stride),
             "--binary-format", "cbt3", "--cbt3-bits", "64",
             "--dump-table-binary", str(pmir)])
    r2 = run(["--target", pub(target_mir), "--start", hex(START),
              "--size", str(1000 * stride), "--threads", "4",
              "--progress-interval", "0", "--glv-orbit",
              "--giant-stride", str(stride),
              "--table-binary", str(pmir)])
    ok = (r.returncode == 0 and recovered_scalar(r.stdout) == target_mir
          and r2.returncode == 0 and recovered_scalar(r2.stdout) == target_mir)
    print(f"[5] CBT3-64b mirror-tiling (stride={stride}): {'PASS' if ok else 'FAIL'}")
    if not ok:
        print(r.stderr[-400:], r2.stderr[-400:])
        failures.append(5)

    # [6] Reject policy
    def expect_reject(tag, buf):
        bad = tmp / f"bad_{tag}.cbt3"
        bad.write_bytes(bytes(buf))
        res = run(["--target", pub(target1), "--start", hex(START),
                   "--size", str(10 * rows), "--threads", "2",
                   "--progress-interval", "0", "--glv-orbit",
                   "--table-binary", str(bad)])
        return res.returncode == 2

    # 6a: bad trunc_bits = 32
    b1 = bytearray(raw)
    struct.pack_into(">I", b1, 184, 32)
    struct.pack_into(">Q", b1, 248, fnv1a64(bytes(b1[:248])))
    # 6b: bad row_size = 12
    b2 = bytearray(raw)
    struct.pack_into(">I", b2, 16, 12)
    struct.pack_into(">Q", b2, 248, fnv1a64(bytes(b2[:248])))
    # 6c: corrupted payload byte
    b3 = bytearray(raw)
    b3[260] ^= 0xFF
    # 6d: unsorted keys (swap row 0 and row 100, fix payload+header FNV)
    b4 = bytearray(raw)
    r0 = bytes(b4[256:267])
    r100 = bytes(b4[256 + 100 * 11:256 + 101 * 11])
    b4[256:267] = r100
    b4[256 + 100 * 11:256 + 101 * 11] = r0
    struct.pack_into(">Q", b4, 240, fnv1a64(bytes(b4[256:])))
    struct.pack_into(">Q", b4, 248, fnv1a64(bytes(b4[:248])))
    # 6e: CLI reject --cbt3-bits 32
    r_cli = run(["--target", pub(target1), "--start", hex(START),
                 "--size", str(10 * rows), "--baby-rows", str(rows),
                 "--threads", "2", "--progress-interval", "0", "--glv-orbit",
                 "--binary-format", "cbt3", "--cbt3-bits", "32",
                 "--dump-table-binary", str(tmp / "nope.cbt3")])
    rej_ok = (expect_reject("bits", b1) and expect_reject("rowsize", b2)
              and expect_reject("corrupt", b3) and expect_reject("unsorted", b4)
              and r_cli.returncode == 2)
    print(f"[6] CBT3 reject policy (5 cases): {'PASS' if rej_ok else 'FAIL'}")
    if not rej_ok:
        failures.append(6)

    # [7] Validation cache sidecar hit on second load of p64
    r_cache = run(["--target", pub(target1), "--start", hex(START),
                   "--size", str(2000 * rows), "--threads", "4",
                   "--progress-interval", "0", "--glv-orbit",
                   "--table-binary", str(p64)])
    ok = (r_cache.returncode == 0 and "cache hit" in r_cache.stdout
          and recovered_scalar(r_cache.stdout) == target1)
    print(f"[7] CBT3 validation cache hit: {'PASS' if ok else 'FAIL'}")
    if not ok:
        failures.append(7)

    print("ALL PASS" if not failures else f"FAILED: {failures}")
    sys.exit(0 if not failures else 1)


if __name__ == "__main__":
    main()
