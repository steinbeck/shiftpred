#!/usr/bin/env python3
"""Prune a fast-tier table by entry count per radius (smaller package, same lookup rule).

  fast_prune.py IN.spft OUT.spft MIN_COUNT_R0,MIN_COUNT_R1,...,MIN_COUNT_RMAX
An entry (r, key) is kept if its count >= the threshold for r. Lookup backs off to smaller radii, so
dropped high-radius entries fall back to their better-supported parents.
"""
import struct
import sys


def main():
    src, dst, thr = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")]
    with open(src, "rb") as f:
        magic = f.read(6)
        assert magic in (b"SPFT1\0", b"SPFT2\0"), magic
        rmax, n = struct.unpack("<II", f.read(8))
        rec = struct.Struct("<BQiII")
        data = f.read(rec.size * n)
    assert len(thr) == rmax + 1
    keep = [data[o:o + rec.size] for o in range(0, len(data), rec.size)
            if rec.unpack_from(data, o)[4] >= thr[rec.unpack_from(data, o)[0]]]
    with open(dst, "wb") as f:  # records stay in the original (sorted) order
        f.write(magic)
        f.write(struct.pack("<II", rmax, len(keep)))
        f.write(b"".join(keep))
    print(f"kept {len(keep)} of {n} entries")


if __name__ == "__main__":
    main()
