#!/usr/bin/env python3
"""Shrink a GGUF's routed experts to 3-bit and leave every other tensor byte for byte as it is.

  python3 mac/make-q3-experts.py <in-00001-of-0000N.gguf> <out.gguf> [gate_up=q3_k] [down=q4_k]

Needs llama-quantize (brew install llama.cpp). Every non-expert tensor is pinned to its own type
in a --tensor-type-file, so llama-quantize copies it unchanged; only *_exps tensors are converted.
Re-quantizing from a 4-5 bit file stacks two roundings: a 3-bit file made from the original
weights (with an imatrix) will score better. Check quality before you switch (docs/mac/BENCHMARKING.md).
"""
import os, re, subprocess, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "c", "tools"))
from gguf_reader import GGUFReader

def parts(first):
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", first)
    if not m: return [first]
    n = int(m.group(2)); base = first[: m.start()]
    return ["%s-%05d-of-%05d.gguf" % (base, i, n) for i in range(1, n + 1)]

def main():
    if len(sys.argv) < 3: sys.exit(__doc__)
    src, dst = sys.argv[1], sys.argv[2]
    gate_up = sys.argv[3] if len(sys.argv) > 3 else "q3_k"
    down = sys.argv[4] if len(sys.argv) > 4 else "q4_k"
    lines = []
    for p in parts(src):
        with GGUFReader(p) as r:
            for t in r.tensors:
                if "_exps" not in t["name"]:
                    lines.append("^%s$=%s" % (re.escape(t["name"]), t["type_name"].lower()))
    lines += ["ffn_gate_exps=" + gate_up, "ffn_up_exps=" + gate_up, "ffn_down_exps=" + down]
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write("\n".join(lines) + "\n"); types = f.name
    print("pinned %d non-expert tensors; experts -> gate/up %s, down %s" % (len(lines) - 3, gate_up, down))
    try:
        subprocess.run(["llama-quantize", "--allow-requantize", "--tensor-type-file", types, src, dst, "Q4_K_M"], check=True)
    finally:
        os.unlink(types)

if __name__ == "__main__":
    main()
