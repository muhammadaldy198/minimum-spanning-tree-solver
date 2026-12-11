import os
import sys


def solve_bytes(data):
    a = list(map(int, data.split()))
    n = a[0]
    if n == 1:
        return 0
    m = a[1]
    # ponytail: one packed int per edge (w<2^62, endpoints<2^17 for n<=50000 per RULES);
    # sort is C-speed on ints and carries endpoints along. Upgrade: radix/counting when m large and many equal w.
    codes = [(w << 34) | (u << 17) | v for w, u, v in zip(a[4::3], a[2::3], a[3::3])]
    del a
    codes.sort()
    parent = list(range(n))
    size = [1] * n
    total = 0
    used = 0
    need = n - 1
    mask = (1 << 17) - 1
    for c in codes:
        u = (c >> 17) & mask
        v = c & mask
        if u == v:
            continue
        ru = u
        while parent[ru] != ru:
            parent[ru] = parent[parent[ru]]
            ru = parent[ru]
        rv = v
        while parent[rv] != rv:
            parent[rv] = parent[parent[rv]]
            rv = parent[rv]
        if ru != rv:
            if size[ru] < size[rv]:
                ru, rv = rv, ru
            parent[rv] = ru
            size[ru] += size[rv]
            total += c >> 34
            used += 1
            if used == need:
                break
    return total if used == need else -1


def main():
    indir = os.environ.get("MAKEFUN_INPUT_DIR") or os.environ.get("MST_INPUT_DIR") or "/input"
    outdir = os.environ.get("MAKEFUN_OUTPUT_DIR") or os.environ.get("MST_OUTPUT_DIR") or "/output"
    try:
        name = os.listdir(indir)[0]
    except Exception:
        return
    with open(os.path.join(indir, name), "rb") as f:
        data = f.read()
    ans = solve_bytes(data)
    outname = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join(outdir, outname), "w") as f:
        f.write(f"{ans}\n")


if __name__ == "__main__":
    main()
