"""Exact minimum vertex cover size for a batch of small graphs (N <= 40).

Strategy per connected component:
  * greedy maximal matching gives a lower bound, greedy max-degree cover an
    upper bound; when they meet the component is done;
  * small cover  -> branch and bound on a max-degree vertex v
    (take v, or leave v and take all of its neighbours), pruned by a
    maximal-matching lower bound;
  * large cover  -> the maximum independent set is small, so run a
    bitset Tomita (MCQ) maximum-clique search on the complement graph,
    pruned by greedy colouring; cover = n - clique.
All adjacency is held in Python-int bitmasks.
"""
import os


def cover_branch(adj, n, best):
    """Branch and bound minimum vertex cover; `best` is a known upper bound."""
    full = (1 << n) - 1

    def rec(alive, chosen):
        nonlocal best
        # Peel degree-0/1 vertices and bound by a maximal matching.
        while True:
            if not alive:
                if chosen < best:
                    best = chosen
                return
            if chosen >= best:
                return
            # maximal matching lower bound + max-degree vertex in one pass
            matched = 0
            lb = 0
            vbest = -1
            dbest = -1
            leaf_nb = -1
            m = alive
            while m:
                lsb = m & -m
                v = lsb.bit_length() - 1
                m ^= lsb
                nb = adj[v] & alive
                d = nb.bit_count()
                if d == 0:
                    alive ^= lsb
                    continue
                if d == 1:
                    leaf_nb = (nb & -nb).bit_length() - 1
                if d > dbest:
                    dbest = d
                    vbest = v
                if not matched & lsb:
                    cand = nb & ~matched
                    if cand:
                        matched |= lsb | (cand & -cand)
                        lb += 1
            if not alive:
                if chosen < best:
                    best = chosen
                return
            if chosen + lb >= best:
                return
            if leaf_nb >= 0:
                # A leaf's neighbour is in some minimum cover: take it.
                alive &= ~(1 << leaf_nb)
                chosen += 1
                continue
            break
        v = vbest
        nb = adj[v] & alive
        # Branch 1: take v.
        rec(alive & ~(1 << v), chosen + 1)
        # Branch 2: leave v, take every neighbour.
        rec(alive & ~nb & ~(1 << v), chosen + dbest)

    rec(full, 0)
    return best


def clique_complement(adj, n, lb_cover):
    """Tomita MCQ max clique on the complement; returns min cover size."""
    full = (1 << n) - 1
    cadj = [full & ~adj[v] & ~(1 << v) for v in range(n)]
    # Greedy independent set in the original graph = clique lower bound.
    order = sorted(range(n), key=lambda v: adj[v].bit_count())
    blocked = 0
    best = 0
    for v in order:
        if not blocked >> v & 1:
            best += 1
            blocked |= adj[v] | (1 << v)
    if n - best == lb_cover:
        return lb_cover

    def expand(size, p):
        nonlocal best
        # Greedy colouring of p in the complement graph.
        verts = []
        colors = []
        color = 0
        rest = p
        while rest:
            color += 1
            avail = rest
            while avail:
                lsb = avail & -avail
                v = lsb.bit_length() - 1
                verts.append(v)
                colors.append(color)
                rest ^= lsb
                avail &= ~lsb & ~cadj[v]
        for i in range(len(verts) - 1, -1, -1):
            if size + colors[i] <= best:
                return
            v = verts[i]
            newp = p & cadj[v]
            if newp:
                expand(size + 1, newp)
            elif size + 1 > best:
                best = size + 1
            p &= ~(1 << v)

    expand(0, full)
    return n - best


def component_cover(adj, n):
    """Exact minimum vertex cover size of one connected component."""
    if n == 1:
        return 0
    edges = 0
    for v in range(n):
        edges += adj[v].bit_count()
    edges //= 2
    if edges == n * (n - 1) // 2:
        return n - 1
    # Greedy maximal matching (lower bound) and its endpoints (upper bound).
    matched = 0
    lb = 0
    for v in range(n):
        if not matched >> v & 1:
            nb = adj[v] & ~matched
            if nb:
                matched |= (1 << v) | (nb & -nb)
                lb += 1
    ub = 2 * lb
    # Greedy max-degree cover (usually much tighter).
    alive = (1 << n) - 1
    greedy = 0
    while True:
        vbest = -1
        dbest = 0
        m = alive
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            m ^= lsb
            d = (adj[v] & alive).bit_count()
            if d > dbest:
                dbest = d
                vbest = v
        if dbest == 0:
            break
        greedy += 1
        alive &= ~(1 << vbest)
    if greedy < ub:
        ub = greedy
    if lb >= ub:
        return ub
    if ub <= 21:
        return cover_branch(adj, n, ub)
    return clique_complement(adj, n, lb)


def solve_graph(adj, n):
    # Split into connected components (isolated vertices contribute 0).
    seen = 0
    total = 0
    for s in range(n):
        if seen >> s & 1 or not adj[s]:
            seen |= 1 << s
            continue
        comp = 0
        stack = 1 << s
        seen |= stack
        while stack:
            lsb = stack & -stack
            v = lsb.bit_length() - 1
            stack ^= lsb
            comp |= lsb
            new = adj[v] & ~seen
            seen |= new
            stack |= new
        verts = []
        m = comp
        while m:
            lsb = m & -m
            verts.append(lsb.bit_length() - 1)
            m ^= lsb
        k = len(verts)
        if k == 2:
            total += 1
            continue
        pos = {v: i for i, v in enumerate(verts)}
        local = [0] * k
        for i, v in enumerate(verts):
            mask = 0
            nb = adj[v]
            while nb:
                lsb = nb & -nb
                mask |= 1 << pos[lsb.bit_length() - 1]
                nb ^= lsb
            local[i] = mask
        total += component_cover(local, k)
    return total


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    t = nums[0]
    i = 1
    out = []
    cache = {}
    for _ in range(t):
        n = nums[i]
        m = nums[i + 1]
        i += 2
        adj = [0] * n
        for _ in range(m):
            u = nums[i]
            v = nums[i + 1]
            i += 2
            adj[u] |= 1 << v
            adj[v] |= 1 << u
        key = (n, tuple(adj))
        ans = cache.get(key)
        if ans is None:
            ans = solve_graph(adj, n)
            cache[key] = ans
        out.append(str(ans))
    return "\n".join(out) + "\n"


def main():
    try:
        names = os.listdir("/input")
    except OSError:
        names = []
    if names:
        name = names[0]
        with open("/input/" + name, "rb") as f:
            data = f.read()
        result = solve(data)
        out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
        with open("/output/" + out_name, "w") as f:
            f.write(result)
    else:
        import sys
        sys.stdout.write(solve(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
