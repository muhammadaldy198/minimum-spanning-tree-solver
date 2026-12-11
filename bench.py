"""Falsifiable claim (official metric = CPU time, trimmed mean net of null control;
locally proxied by per-process CPU time over the same inputs, serial workers=1):

"Candidate packed-Kruskal (main.py) has lower median process-CPU than the plain
tuple Kruskal baseline on the kit practice input p1 and on RULES-shape suites
(dense / many-equal / star / chain / disconnected / loops+repeats / zeros+giants
rebuilt from the hidden-suite descriptions in competition.yaml), while agreeing
with the independent oracle on every small instance and with kit references."

Median/p90/worst/timeouts/effect size reported per suite; paired by instance.
Run: python3.13 bench.py
"""
import os
import random
import resource
import statistics
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import main as cand

KIT = os.path.join(HERE, "..", "u-hamsyh-minimum-spanning-tree-blitz-fastest-solver-0ebf78fa-kit")


def baseline_solve_bytes(data):
    # plain Kruskal: tuple (w,u,v) sort + function find (reference-program shape)
    a = list(map(int, data.split()))
    n, m = a[0], a[1]
    if n == 1:
        return 0
    edges = [(a[4 + 3 * i], a[2 + 3 * i], a[3 + 3 * i]) for i in range(m)]
    edges.sort()
    parent = list(range(n))
    size = [1] * n

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    total, used = 0, 0
    for w, u, v in edges:
        if u == v:
            continue
        ru, rv = find(u), find(v)
        if ru != rv:
            if size[ru] < size[rv]:
                ru, rv = rv, ru
            parent[rv] = ru
            size[ru] += size[rv]
            total += w
            used += 1
            if used == n - 1:
                break
    return total if used == n - 1 else -1


def oracle(n, edges):
    if n == 1:
        return 0
    adj = [[] for _ in range(n)]
    for (u, v, w) in edges:
        if u != v:
            adj[u].append((v, w)); adj[v].append((u, w))
    dist = [None] * n; dist[0] = 0; used = [False] * n; total = 0
    for _ in range(n):
        x = -1
        for i in range(n):
            if not used[i] and dist[i] is not None and (x < 0 or dist[i] < dist[x]):
                x = i
        if x < 0:
            return -1
        used[x] = True; total += dist[x]
        for (y, w) in adj[x]:
            if not used[y] and (dist[y] is None or w < dist[y]):
                dist[y] = w
    return total


def to_bytes(n, edges):
    return ("\n".join([f"{n} {len(edges)}"] + [f"{u} {v} {w}" for (u, v, w) in edges]) + "\n").encode()


def gen_suites():
    """Suites derived ONLY from RULES/competition.yaml hidden descriptions + bounds."""
    rng = random.Random(4717)
    suites = {}
    # dense 390 (scaled copies of the shape, n=390 full is 76k edges - keep full, it's fast to gen)
    n = 390
    edges = []
    seen = set()
    while len(edges) < 77865 - 2010:
        u, v = rng.randrange(n), rng.randrange(n)
        if u == v or (min(u, v), max(u, v)) in seen:
            continue
        seen.add((min(u, v), max(u, v)))
        edges.append((u, v, rng.randint(0, 2**62 - 1)))
    # every edge of v0 among heaviest 1%: bump all edges incident to 0
    edges = [(u, v, (2**62 - 1 - rng.randint(0, 2**56)) if u == 0 or v == 0 else w) for (u, v, w) in edges]
    for _ in range(2000):
        u, v = rng.randrange(n), rng.randrange(n)
        edges.append((u, v, rng.randint(0, 2**62 - 1)))
    for _ in range(10):
        edges.append((rng.randrange(n),) * 2 + (rng.randint(0, 1000),))
    edges = [(e[0], e[0], e[2]) if len(e) == 2 else e for e in edges]
    suites["dense390"] = (n, edges)
    # many repeated weights 1..3, n=2772 scaled (full 27720 too slow for oracle-free bench? gen smaller + one full-size timing only below)
    n = 2772
    edges = []
    for i in range(1, n):
        edges.append((rng.randrange(i), i, rng.choice([1, 2, 3])))
    while len(edges) < 8712:
        edges.append((rng.randrange(n), rng.randrange(n), rng.choice([1, 2, 3])))
    suites["equal-weights"] = (n, edges)
    # star 39600 scaled to 8000
    n = 8000
    edges = [(0, i, rng.randint(0, 2**62 - 1)) for i in range(1, n)]
    wmap = {i: edges[i - 1][2] for i in range(1, n)}
    for _ in range(3700):
        u, v = rng.randint(1, n - 1), rng.randint(1, n - 1)
        if u != v:
            edges.append((u, v, max(wmap[u], wmap[v]) + rng.choice([0, 0, 0, 1, 100])))
    suites["star"] = (n, edges)
    # long chain scaled 10000, extra edges >= heaviest path edge
    n = 10000
    order = list(range(n)); rng.shuffle(order)
    pedge = {}
    edges = []
    basew = []
    for i in range(n - 1):
        w = rng.randint(1, 10**6)
        basew.append(w)
        edges.append((order[i], order[i + 1], w))
        pedge[(order[i], order[i + 1])] = w
    pos = {v: i for i, v in enumerate(order)}
    # prefix max for range-heaviest queries (small)
    for _ in range(1840):
        a, b = rng.randrange(n), rng.randrange(n)
        if a == b:
            continue
        lo, hi = min(a, b), max(a, b)
        mx = max(basew[lo:hi]) if hi > lo else 0
        edges.append((order[a], order[b], mx + rng.choice([0, 0, 1, 7])))
    suites["chain"] = (n, edges)
    # loops + repeated edges, weights 2^53..2^54
    n = 3432
    edges = []
    for i in range(1, n):
        u, w = rng.randrange(i), rng.randint(2**53, 2**54)
        edges.append((u, i, w))
        for _ in range(rng.randint(1, 3)):
            edges.append((u, i, w + rng.choice([0, 1, 5])))
    for _ in range(792):
        v = rng.randrange(n)
        edges.append((v, v, rng.randint(0, 1000)))
    rng.shuffle(edges)
    suites["loops-repeats"] = (n, edges)
    # zeros and giants: tree mostly 0, ~1/8 near 2^62-1
    n = 4224
    edges = []
    for i in range(1, n):
        w = (2**62 - 1 - rng.randint(0, 1000)) if rng.random() < 0.125 else 0
        edges.append((rng.randrange(i), i, w))
    tw = {(min(u, v), max(u, v)): w for (u, v, w) in edges}
    for _ in range(8800):
        u, v = rng.randrange(n), rng.randrange(n)
        if u != v:
            edges.append((u, v, rng.choice([0, 2**62 - 1, rng.randint(0, 2**62 - 1)])))
    suites["zeros-giants"] = (n, edges)
    # disconnected: one isolated vertex
    n = 4224
    edges = []
    for i in range(1, n - 1):
        edges.append((rng.randrange(i), i, rng.randint(1, 10**9)))
    while len(edges) < 12144:
        edges.append((rng.randrange(n - 1), rng.randrange(n - 1), rng.randint(1, 10**9)))
    suites["disconnected-one"] = (n, edges)
    # disconnected two components, mixed digit lengths
    n = 9960
    edges = []
    half = n // 2
    for base, sz in ((0, half), (half, n - half)):
        for i in range(1, sz):
            edges.append((base + rng.randrange(i), base + i, rng.randint(1, 10**9)))
    while len(edges) < 11800:
        base = rng.choice([0, half]); sz = half
        w = rng.randint(1, 10 ** rng.choice([1, 3, 6, 9, 12, 15, 19]) - 1) if rng.random() < 0.9 else 10**18
        edges.append((base + rng.randrange(sz), base + rng.randrange(sz), w))
    suites["disconnected-two"] = (n, edges)
    return suites


def cpu_of(fn, data, reps):
    times = []
    r = None
    for _ in range(reps):
        t0 = time.process_time()
        r = fn(data)
        times.append(time.process_time() - t0)
    times.sort()
    return times, r  # all reps; caller derives median/p90/worst


def child_cpu_ms(script, data, tmp):
    ind, outd = os.path.join(tmp, "input"), os.path.join(tmp, "output")
    os.makedirs(ind, exist_ok=True); os.makedirs(outd, exist_ok=True)
    with open(os.path.join(ind, "c.in"), "wb") as f:
        f.write(data)
    env = dict(os.environ, MAKEFUN_INPUT_DIR=ind, MAKEFUN_OUTPUT_DIR=outd)
    ru0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    p = subprocess.run([sys.executable, script], stdin=subprocess.DEVNULL,
                       capture_output=True, timeout=30, env=env)
    ru1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = (ru1.ru_utime + ru1.ru_stime) - (ru0.ru_utime + ru0.ru_stime)
    assert p.returncode == 0, p.stderr.decode()[:300]
    out = open(os.path.join(outd, "c.out")).read().strip()
    for d in (ind, outd):
        for f in os.listdir(d):
            os.remove(os.path.join(d, f))
    return cpu, int(out)


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def main():
    suites = gen_suites()
    p1 = open(os.path.join(KIT, "examples/input/p1-practice.in"), "rb").read()
    suites["p1-practice"] = None  # sentinel: use raw bytes
    results = {}
    timeouts = {"cand": 0, "base": 0}
    print(f"{'suite':18} {'n':>6} {'m':>7} | candMedMs baseMedMs  ratio  candP90 candWorst baseP90 baseWorst | agree")
    # warmup
    cand.solve_bytes(p1[:200])
    for name, se in suites.items():
        if se is None:
            data = p1
            toks = data.split(); n, m = int(toks[0]), int(toks[1])
        else:
            n, edges = se
            m = len(edges)
            data = to_bytes(n, edges)
        # correctness: candidate == baseline; oracle check on a shrunk copy for non-sentinel small suites done in tests; here agreement + -1 shape
        ct_list, cr = cpu_of(cand.solve_bytes, data, 9)
        bt_list, br = cpu_of(baseline_solve_bytes, data, 9)
        ct, bt = statistics.median(ct_list), statistics.median(bt_list)
        agree = (cr == br)
        # per-process CPU (includes interpreter start, like grader qualifying trial), median of 3
        with tempfile.TemporaryDirectory() as tmp:
            base_script = os.path.join(tmp, "base.py")
            open(base_script, "w").write(
                "import os,sys\nsys.path.insert(0,%r)\nfrom bench import baseline_solve_bytes\n" % HERE +
                "ind=os.environ['MAKEFUN_INPUT_DIR']; out=os.environ['MAKEFUN_OUTPUT_DIR']\n"
                "name=os.listdir(ind)[0]\n"
                "data=open(os.path.join(ind,name),'rb').read()\n"
                "open(os.path.join(out,name[:-3]+'.out'),'w').write(str(baseline_solve_bytes(data))+'\\n')\n")
            ctimes, btimes = [], []
            for _ in range(3):
                try: ctimes.append(child_cpu_ms(os.path.join(HERE, "main.py"), data, tmp)[0])
                except subprocess.TimeoutExpired: timeouts["cand"] += 1
                try: btimes.append(child_cpu_ms(base_script, data, tmp)[0])
                except subprocess.TimeoutExpired: timeouts["base"] += 1
        results[name] = dict(n=n, m=m, cand_med=ct, base_med=bt,
                             cand_p90=pct(ct_list, .9), cand_worst=max(ct_list),
                             base_p90=pct(bt_list, .9), base_worst=max(bt_list), agree=agree,
                             proc_cand=statistics.median(ctimes) if ctimes else None,
                             proc_base=statistics.median(btimes) if btimes else None,
                             cand_r=cr, base_r=br)
        print(f"{name:18} {n:6} {m:7} | {ct*1000:9.1f} {bt*1000:9.1f}  {ct/bt if bt else 0:5.2f}  "
              f"{pct(ct_list,.9)*1000:7.1f} {max(ct_list)*1000:8.1f} {pct(bt_list,.9)*1000:7.1f} {max(bt_list)*1000:8.1f} | {agree} (proc med cand {results[name]['proc_cand']*1000 if results[name]['proc_cand'] else -1:.1f}ms base {results[name]['proc_base']*1000 if results[name]['proc_base'] else -1:.1f}ms)")
    wins = sum(1 for r in results.values() if r["cand_med"] < r["base_med"])
    ratios = [r["cand_med"] / r["base_med"] for r in results.values()]
    print(f"wins {wins}/{len(results)}  median-ratio {statistics.median(ratios):.3f}  min-ratio {min(ratios):.3f} max-ratio {max(ratios):.3f}  timeouts={timeouts}")
    print(f"effect: median paired ratio cand/base = {statistics.median(ratios):.3f}; "
          f"all-agree={all(r['agree'] for r in results.values())}")
    with open(os.path.join(HERE, "bench-results.json"), "w") as f:
        import json
        json.dump({"suites": results, "timeouts": timeouts, "wins": wins}, f, indent=1, default=str)
    print("wrote bench-results.json")


if __name__ == "__main__":
    main()
