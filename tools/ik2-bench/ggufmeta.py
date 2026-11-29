"""Read a GGUF file's metadata only (no tensors), and print the keys this job needs."""
import struct, sys

T = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def rd(f, fmt):
    n = struct.calcsize(fmt)
    return struct.unpack(fmt, f.read(n))[0]


def rstr(f):
    n = rd(f, "<Q")
    return f.read(n).decode("utf-8", "replace")


def rval(f, t):
    if t in T:
        return rd(f, "<" + T[t])
    if t == 8:
        return rstr(f)
    if t == 9:  # array
        at, n = rd(f, "<I"), rd(f, "<Q")
        if at == 8:
            return [rstr(f) for _ in range(n)]
        return [rd(f, "<" + T[at]) for _ in range(n)]
    raise ValueError(f"type {t}")


if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
    print("usage: ggufmeta.py MODEL.gguf")
    raise SystemExit(0)
path = sys.argv[1]
with open(path, "rb") as f:
    assert f.read(4) == b"GGUF"
    ver, n_tensor, n_kv = rd(f, "<I"), rd(f, "<Q"), rd(f, "<Q")
    print(f"gguf v{ver}, {n_tensor} tensors, {n_kv} kv")
    for _ in range(n_kv):
        k = rstr(f)
        t = rd(f, "<I")
        v = rval(f, t)
        if isinstance(v, list) and len(v) > 12:
            v = f"[{len(v)} items] {v[:12]}..."
        print(f"{k} = {v}")
