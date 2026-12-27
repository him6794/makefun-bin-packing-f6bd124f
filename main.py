import os
import sys

sys.setrecursionlimit(10000)

# Exact 1D bin packing: minimum number of bins of capacity `cap` for the
# given item sizes. Upper bound from first/best fit decreasing; lower bounds
# ceil(sum/cap), a large-items bound and an items->cap/3 counting bound;
# exact search that fills one bin at a time: the largest remaining item
# always goes in the next bin, subsets of the other items are enumerated in
# decreasing order with a capacity cut, and a lower bound on the remainder
# prunes the search.


def _greedy(items, cap, best_fit):
    """First/best fit decreasing. Returns number of bins used."""
    bins = []  # remaining capacities
    for size in items:  # already sorted descending
        best_idx = -1
        best_rem = None
        for i, rem in enumerate(bins):
            if rem >= size:
                if not best_fit:
                    best_idx = i
                    break
                if best_rem is None or rem < best_rem:
                    best_rem = rem
                    best_idx = i
        if best_idx == -1:
            bins.append(cap - size)
        else:
            bins[best_idx] -= size
    return len(bins)


def _lower_bound(items, cap):
    """items: iterable of sizes (any order). Volume + counting bounds."""
    total = 0
    big = 0  # > cap/2
    third = 0  # > cap/3
    small_sum = 0
    half = cap // 2
    third_cap = cap // 3
    for size in items:
        total += size
        if size > half:
            big += 1
        elif size > third_cap:
            third += 1
        else:
            small_sum += size
    lb = -(-total // cap)
    if big:
        # each big item owns a bin with at most `half` free space
        overflow = small_sum - big * half
        if overflow > 0:
            cand = big + -(-overflow // cap)
            if cand > lb:
                lb = cand
    if big > lb:
        lb = big
    # third items: at most one per big-item bin, at most two per other bin
    if third > big:
        cand = big + -(-(third - big) // 2)
        if cand > lb:
            lb = cand
    return lb


def solve_one(items_in, cap):
    items = sorted(items_in, reverse=True)
    if not items:
        return 0
    if max(items) > cap:
        return -1  # not expected per brief
    ub = min(_greedy(items, cap, False), _greedy(items, cap, True))
    lb = _lower_bound(items, cap)
    if ub <= lb:
        return ub
    best = [ub]
    seen = {}  # remaining tuple -> smallest `used` already explored
    lb_cache = {}
    suf_cache = {}

    def lb_of(rem):
        v = lb_cache.get(rem)
        if v is None:
            v = _lower_bound(rem, cap)
            lb_cache[rem] = v
        return v

    def search(rem, used):
        if best[0] <= lb:
            return  # provably optimal already
        if not rem:
            if used < best[0]:
                best[0] = used
            return
        if used + lb_of(rem) >= best[0]:
            return
        prev_used = seen.get(rem)
        if prev_used is not None and prev_used <= used:
            return
        seen[rem] = used
        first = rem[0]
        rest = rem[1:]
        suf = suf_cache.get(rem)
        if suf is None:
            suf = [0] * (len(rest) + 1)
            for i in range(len(rest) - 1, -1, -1):
                suf[i] = suf[i + 1] + rest[i]
            suf_cache[rem] = suf

        all_bits = (1 << len(rest)) - 1
        def close(mask, _rest=rest, _ab=all_bits, _search=search, _used=used):
            inv = ~mask & _ab
            new_rem = []
            while inv:
                jb = inv & -inv
                inv ^= jb
                new_rem.append(_rest[jb.bit_length() - 1])
            _search(tuple(new_rem), _used + 1)

        def fill(i, load, mask, _rest=rest, _cap=cap, _best=best, _lb=lb, _suf=suf):
            _nr = len(_rest)
            if _best[0] <= _lb:
                return
            if i >= _nr:
                close(mask)
                return
            if load + _suf[i] <= _cap:
                # every remaining candidate fits: one forced close
                close(mask | (((1 << (_nr - i)) - 1) << i))
                return
            # skip candidates that cannot fit in the remaining space
            while i < _nr and load + _rest[i] > _cap:
                i += 1
            if i >= _nr:
                close(mask)
                return
            size = _rest[i]
            # include branch: skip when the previous equal-size candidate
            # was excluded (the two copies are interchangeable)
            if load + size <= _cap and not (
                i > 0 and _rest[i - 1] == size and not (mask >> (i - 1)) & 1
            ):
                fill(i + 1, load + size, mask | (1 << i))
            # exclude branch
            fill(i + 1, load, mask)

        fill(0, first, 0)

    search(tuple(items), 0)
    return best[0]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = None
    for fn in os.listdir(in_dir):
        if fn.endswith(".in"):
            name = fn
            break
    if name is None:
        return
    with open(os.path.join(in_dir, name), "rb") as f:
        tokens = f.read().split()
    pos = 0
    t = int(tokens[pos])
    pos += 1
    out_lines = []
    for _ in range(t):
        n = int(tokens[pos])
        cap = int(tokens[pos + 1])
        pos += 2
        items = list(map(int, tokens[pos:pos + n]))
        pos += n
        out_lines.append(str(solve_one(items, cap)))
    os.makedirs(out_dir, exist_ok=True)
    out_id = name[:-3] if name.endswith(".in") else name
    with open(os.path.join(out_dir, out_id + ".out"), "w") as f:
        f.write("\n".join(out_lines) + "\n")


if __name__ == "__main__":
    main()
