"""Oracles derived straight from RULES.txt (kit), independent of main.py:
- answer = exact MST weight by naive Prim (dense scan, no heap) on raw edges,
  -1 if disconnected; 0 for n == 1. Loops never used; multiedges allowed.
- checker: an int claim must equal that oracle; -1 only when disconnected.
Weights per RULES: 0 <= w < 2^62, n >= 1. No negative/zero-vertex cases exist.
Run: python3.13 -m pytest test_main.py -q   (or plain python3.13 test_main.py)
"""
import importlib.util
import os
import random
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "u-hamsyh-minimum-spanning-tree-blitz-fastest-solver-0ebf78fa-kit")


def oracle(n, edges):
    if n == 1:
        return 0
    INF = None
    dist = [INF] * n
    dist[0] = 0
    used = [False] * n
    total = 0
    adj = [[] for _ in range(n)]
    for (u, v, w) in edges:
        if u == v:
            continue
        adj[u].append((v, w))
        adj[v].append((u, w))
    for _ in range(n):
        x = -1
        for i in range(n):
            if not used[i] and dist[i] is not None and (x < 0 or dist[i] < dist[x]):
                x = i
        if x < 0:
            return -1
        used[x] = True
        total += dist[x]
        for (y, w) in adj[x]:
            if not used[y] and (dist[y] is None or w < dist[y]):
                dist[y] = w
    return total


def load_main():
    spec = importlib.util.spec_from_file_location("mst_main", os.path.join(HERE, "main.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M = load_main()


def check_claim(n, edges, claim):
    """Independent checker: recompute from raw data, compare to claim."""
    want = oracle(n, edges)
    assert claim == want, f"claim {claim} != oracle {want} (n={n}, edges={edges})"
    return want


CASES = [
    ("one-vertex", 1, [], 0),
    ("two-no-edges", 2, [], -1),
    ("brief-ex1", 4, [(0, 1, 1), (1, 2, 2), (2, 3, 3), (0, 3, 4), (1, 3, 5)], 6),
    ("brief-ex2-disconnected", 3, [(0, 1, 7)], -1),
    ("brief-ex3", 5, [(0, 1, 2), (1, 2, 2), (2, 3, 2), (3, 4, 2), (0, 4, 9), (1, 3, 1)], 7),
    ("isolated-vertex", 4, [(0, 1, 5), (1, 2, 5)], -1),
    ("loops-only", 3, [(0, 0, 0), (1, 1, 9), (2, 2, 3)], -1),
    ("zero-weights", 3, [(0, 1, 0), (1, 2, 0), (0, 2, 7)], 0),
    ("multiedge-parallel", 2, [(0, 1, 9), (0, 1, 3), (1, 0, 5)], 3),
    ("equal-weights-triangle", 3, [(0, 1, 4), (1, 2, 4), (0, 2, 4)], 8),
]
BIG = 2**62 - 1


def to_bytes(n, edges):
    lines = [f"{n} {len(edges)}"] + [f"{u} {v} {w}" for (u, v, w) in edges]
    return ("\n".join(lines) + "\n").encode()


def test_table_cases():
    for name, n, edges, want in CASES:
        got = M.solve_bytes(to_bytes(n, edges))
        assert got == want, name
        check_claim(n, edges, got)


def test_giant_weights_exact():
    # ex5 from kit: loops, multiedges, >2^53 and 2^62-1 weights, answer > 2^63
    n, edges = 6, [(0, 0, 5), (0, 1, BIG), (1, 0, BIG - 1), (2, 2, 0),
                   (1, 2, BIG), (2, 3, 0), (3, 4, 9007199254740993),
                   (4, 3, 9007199254740995), (4, 5, BIG), (3, 5, BIG), (5, 5, 1)]
    got = M.solve_bytes(to_bytes(n, edges))
    assert got == 13844065254536904701
    check_claim(n, edges, got)


def test_random_small_vs_oracle():
    rng = random.Random(20261211)
    for trial in range(300):
        n = rng.randint(1, 9)
        m = rng.randint(0, 20)
        edges = []
        for _ in range(m):
            u = rng.randrange(n)
            v = rng.randrange(n)
            w = rng.choice([0, 1, 2, 3, rng.randint(0, 10**6), 2**53 + rng.randint(0, 3), BIG - rng.randint(0, 5)])
            edges.append((u, v, w))
        got = M.solve_bytes(to_bytes(n, edges))
        check_claim(n, edges, got)


def test_random_equal_weights_vs_oracle():
    # many equal weights (hidden suite shape): total must still be exact
    rng = random.Random(99)
    for trial in range(120):
        n = rng.randint(2, 30)
        edges = [(rng.randrange(n), rng.randrange(n), rng.choice([1, 2, 3])) for _ in range(rng.randint(0, 120))]
        check_claim(n, edges, M.solve_bytes(to_bytes(n, edges)))


def run_program_fileio(n, edges, tmp):
    """Grade exactly like RULES: the only file in /input, answer to /output/<id>.out.
    stdin closed, stdout ignored. Uses a private /input + /output pair."""
    ind, outd = os.path.join(tmp, "input"), os.path.join(tmp, "output")
    os.makedirs(ind)
    os.makedirs(outd)
    cid = "case1"
    with open(os.path.join(ind, cid + ".in"), "wb") as f:
        f.write(to_bytes(n, edges))
    env = dict(os.environ)
    # ponytail: path injection only so the local child can find /input; grader mounts real /input. Ceiling: if env ignored upstream, fallback listdir('/input') path in main is exercised by grade-local/docker parent review.
    env["MAKEFUN_INPUT_DIR"] = ind
    env["MAKEFUN_OUTPUT_DIR"] = outd
    r = subprocess.run([sys.executable, os.path.join(HERE, "main.py")],
                       stdin=subprocess.DEVNULL, capture_output=True, timeout=20, env=env)
    assert r.returncode == 0, r.stderr.decode()[:500]
    with open(os.path.join(outd, cid + ".out"), "rb") as f:
        return f.read().decode().strip()


def test_fileio_contract():
    with tempfile.TemporaryDirectory() as tmp:
        for name, n, edges, want in CASES:
            got = run_program_fileio(n, edges, tmp)
            assert int(got) == want, name
            shutil_clean(tmp)
        # disconnected + giant through the file contract too
        assert int(run_program_fileio(2, [], tmp)) == -1
        shutil_clean(tmp)
        assert int(run_program_fileio(3, [(0, 1, 0), (1, 2, BIG)], tmp)) == BIG


def shutil_clean(tmp):
    import shutil
    for d in (os.path.join(tmp, "input"), os.path.join(tmp, "output")):
        shutil.rmtree(d, ignore_errors=True)


def test_kit_examples_known_optimum():
    # known-optimum regression pinned from kit examples/reference/*.out
    import json
    man = json.load(open(os.path.join(KIT, "examples/reference/manifest.json")))
    for c in man["cases"]:
        cid = c["id"]
        raw = open(os.path.join(KIT, "examples/input", cid + ".in"), "rb").read()
        want = int(open(os.path.join(KIT, "examples/reference", cid + ".out")).read().strip())
        got = M.solve_bytes(raw)
        assert got == want, cid
        # independent checker agrees on the small ones; p1 cross-checked by oracle on a sample path:
        # reuse oracle only for n <= 60 (dense O(n^2) Prim would be 17600^2) -> pin covers the rest
        toks = list(map(int, raw.split()))
        n, m = toks[0], toks[1]
        if n <= 60:
            edges = [(toks[2 + 3 * i], toks[3 + 3 * i], toks[4 + 3 * i]) for i in range(m)]
            check_claim(n, edges, got)


if __name__ == "__main__":
    test_table_cases(); print("table ok")
    test_giant_weights_exact(); print("giant ok")
    test_random_small_vs_oracle(); print("random-small ok")
    test_random_equal_weights_vs_oracle(); print("random-equal ok")
    test_fileio_contract(); print("fileio ok")
    test_kit_examples_known_optimum(); print("kit-examples ok")
    print("ALL PASS")
