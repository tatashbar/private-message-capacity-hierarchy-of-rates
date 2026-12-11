"""Exact check of the game table and of the ordered-outcome linear program.

Written from the text of Section 3 (table, gains, prior, objective, weights).
Part 1: for d = 2 and d = 3 check player and state counts, the prior,
        strategic complementarities (gains nondecreasing in the adopter set),
        strict monotonicity of the objective, and the score claims
        (maximum score 4 at G, 0 elsewhere; exact set of maximizing orders;
        deficit 3/2 of the full order in H).
Part 2: the value of the linear program over ordered outcomes
        (laws on states and ordered lists of adopters) with weak sequential
        obedience and low obedience, maximizing the expected objective.
        Solved by an exact simplex method in rational arithmetic (Bland's rule),
        and confirmed by an explicit dual certificate and an explicit primal point.
Usage: python3 -I check_game_and_ordered_lp.py [dmax]   (default dmax = 3)
"""
import sys
import time
from fractions import Fraction as Fr
from itertools import permutations, combinations


def build_game(d):
    """Players 0=A, 1=B, 2j=C_j, 2j+1=D_j (j=1..l). States: name -> (order, gains, v)."""
    l = d - 1
    A, B = 0, 1
    C = lambda j: 2 * j
    D = lambda j: 2 * j + 1
    st = {
        "G": ((A, B), (1, 1), Fr(1)),
        "M": ((B, A), (-1, -1), Fr(3)),
        "H": ((A, C(1)), (-2, 1), Fr(1, 2)),
        "W": ((B,), (-1,), Fr(1)),
    }
    for j in range(1, l + 1):
        st["E%d" % j] = ((C(j), D(j)), (-1, 1), Fr(1))
        if j < l:
            st["F%d" % j] = ((D(j), A, C(j), C(j + 1)), (-1, -2, 1, 1), Fr(1))
        else:
            st["F%d" % j] = ((D(j), A, C(j)), (-1, -1, 1), Fr(1))
        st["U%d" % j] = ((C(j),), (-1,), Fr(2))
    n = 2 * d
    lam = [2 if i % 2 == 0 else 1 for i in range(n)]  # A and C_j weight 2; B and D_j weight 1
    p = Fr(1, 4 + 3 * l)
    return n, st, lam, p


def gain(st, s, i, S):
    order, g, _ = st[s]
    if i not in order:
        return Fr(-10)
    k = order.index(i)
    return Fr(g[k]) - 10 * sum(1 for x in order[:k] if x not in S)


def payoff(st, s, S):
    order, _, v = st[s]
    S = set(S)
    return Fr(len(S), 10) + ((v - Fr(len(order), 10)) if set(order) <= S else 0)


def check_game(d):
    n, st, lam, p = build_game(d)
    assert n == 2 * d and len(st) == 3 * d + 1
    assert p * len(st) == 1
    players = range(n)
    # complementarities: gain_i(S) <= gain_i(S + {j}) for all S not containing i, j
    ncomp = 0
    for s in st:
        for i in players:
            others = [j for j in players if j != i]
            for r in range(len(others) + 1):
                for S in combinations(others, r):
                    for j in others:
                        if j not in S:
                            assert gain(st, s, i, set(S)) <= gain(st, s, i, set(S) | {j})
                            ncomp += 1
    # strict monotonicity of objective
    nmono = 0
    for s in st:
        for r in range(n + 1):
            for S in combinations(players, r):
                for i in players:
                    if i not in S:
                        assert payoff(st, s, set(S) | {i}) > payoff(st, s, S)
                        nmono += 1
    # score claims over every ordered list of distinct players (all players, outsiders included)
    nord = 0
    for s, (order, _, v) in st.items():
        top = 4 if s == "G" else 0
        for k in range(n + 1):
            for path in permutations(players, k):
                sc = payoff(st, s, path) + sum(lam[i] * gain(st, s, i, set(path[:m])) for m, i in enumerate(path))
                maximizer = (path == order and s != "H") or (len(path) == 0 and s != "G")
                assert sc <= top
                assert (sc == top) == maximizer, (s, path, sc)
                nord += 1
        sc_full = payoff(st, s, order) + sum(lam[i] * gain(st, s, i, set(order[:m])) for m, i in enumerate(order))
        if s == "H":
            assert top - sc_full == Fr(3, 2)
    return n, len(st), p, ncomp, nmono, nord


# ---------------- exact simplex (maximize c x, A_ub x <= b_ub (b_ub >= 0), A_eq x = b_eq (b_eq >= 0), x >= 0)
def simplex_max(c, A_ub, b_ub, A_eq, b_eq):
    n = len(c)
    mu, me = len(A_ub), len(A_eq)
    N = n + mu + me
    rows, basis = [], []
    for r in range(mu):
        assert b_ub[r] >= 0
        row = [Fr(0)] * (N + 1)
        for j, a in A_ub[r].items():
            row[j] = Fr(a)
        row[n + r] = Fr(1)
        row[N] = Fr(b_ub[r])
        rows.append(row)
        basis.append(n + r)
    for r in range(me):
        assert b_eq[r] >= 0
        row = [Fr(0)] * (N + 1)
        for j, a in A_eq[r].items():
            row[j] = Fr(a)
        row[n + mu + r] = Fr(1)
        row[N] = Fr(b_eq[r])
        rows.append(row)
        basis.append(n + mu + r)
    art = set(range(n + mu, N))

    def run(obj, allowed):
        pivots = 0
        while True:
            e = next((j for j in range(N) if j in allowed and obj[j] > 0), None)
            if e is None:
                return pivots
            best = None
            for i, row in enumerate(rows):
                if row[e] > 0:
                    ratio = row[N] / row[e]
                    key = (ratio, basis[i])
                    if best is None or key < best[0]:
                        best = (key, i)
            if best is None:
                raise RuntimeError("unbounded")
            pivot(best[1], e, obj)
            pivots += 1

    def pivot(i, e, obj):
        pr = rows[i]
        pe = pr[e]
        nz = [k for k in range(N + 1) if pr[k] != 0]
        for k in nz:
            pr[k] = pr[k] / pe
        for r2, row in enumerate(rows):
            if r2 != i and row[e] != 0:
                f = row[e]
                for k in nz:
                    row[k] -= f * pr[k]
        f = obj[e]
        if f != 0:
            for k in nz:
                obj[k] -= f * pr[k]
        basis[i] = e

    # phase I: maximize -sum(artificials)
    obj = [Fr(0)] * (N + 1)
    for r in range(mu, mu + me):
        for k in range(N + 1):
            if k not in art:
                obj[k] += rows[r][k]
    p1 = run(obj, set(range(N)))
    if obj[N] != 0:
        return "infeasible", None, None, None
    # drive basic artificials out
    for i in range(len(rows)):
        if basis[i] in art:
            e = next((j for j in range(n + mu) if rows[i][j] != 0), None)
            if e is not None:
                pivot(i, e, [Fr(0)] * (N + 1))
    # phase II
    cfull = [Fr(cj) for cj in c] + [Fr(0)] * (mu + me)
    obj = cfull[:] + [Fr(0)]
    for i, row in enumerate(rows):
        cb = cfull[basis[i]]
        if cb != 0:
            for k in range(N + 1):
                if row[k] != 0:
                    obj[k] -= cb * row[k]
    p2 = run(obj, set(range(n + mu)))
    x = [Fr(0)] * n
    for i, row in enumerate(rows):
        if basis[i] < n:
            x[basis[i]] = row[N]
    val = sum(c[j] * x[j] for j in range(n))
    assert val == -obj[N]
    return "optimal", val, x, p1 + p2


def ordered_lp(d):
    n, st, lam, p = build_game(d)
    players = range(n)
    var = []  # (state, path)
    for s in st:
        for k in range(n + 1):
            for path in permutations(players, k):
                var.append((s, path))
    c = [payoff(st, s, path) for s, path in var]
    A_ub = []
    # weak sequential obedience: -sum pi * gain_i(predecessors) <= 0
    for i in players:
        row = {}
        for v, (s, path) in enumerate(var):
            if i in path:
                g = gain(st, s, i, set(path[:path.index(i)]))
                if g != 0:
                    row[v] = -g
        A_ub.append(row)
    # low obedience: sum pi * gain_i(final adopters) <= 0 over atoms where i is not in the list
    for i in players:
        row = {}
        for v, (s, path) in enumerate(var):
            if i not in path:
                g = gain(st, s, i, set(path))
                if g != 0:
                    row[v] = g
        A_ub.append(row)
    A_eq, b_eq = [], []
    for s in st:
        A_eq.append({v: 1 for v, (s2, _) in enumerate(var) if s2 == s})
        b_eq.append(p)
    status, val, x, piv = simplex_max(c, A_ub, [0] * len(A_ub), A_eq, b_eq)
    # dual certificate: prices y_G = 4, y_other = 0, multipliers lam on sequential obedience, 0 on low obedience.
    # Dual feasibility: payoff(atom) + sum_i lam_i gain_i(atom) <= y_state for every atom.
    for s, path in var:
        sc = payoff(st, s, path) + sum(lam[i] * gain(st, s, i, set(path[:m])) for m, i in enumerate(path))
        assert sc <= (4 if s == "G" else 0)
    dual_bound = 4 * p
    # explicit primal point: G full order and M full order with mass p each, all else empty lists
    prim = {}
    for s in st:
        prim[(s, st[s][0] if s in ("G", "M") else ())] = p
    for i in players:
        assert sum(m * gain(st, s, i, set(path[:path.index(i)])) for (s, path), m in prim.items() if i in path) >= 0
        assert sum(m * gain(st, s, i, set(path)) for (s, path), m in prim.items() if i not in path) <= 0
    prim_val = sum(m * payoff(st, s, path) for (s, path), m in prim.items())
    assert prim_val == dual_bound
    return len(var), status, val, dual_bound, piv


def main():
    dmax = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    t0 = time.time()
    for d in range(2, dmax + 1):
        n, ns, p, ncomp, nmono, nord = check_game(d)
        print(f"d={d}: players={n} states={ns} prior={p} complementarity_checks={ncomp} "
              f"monotonicity_checks={nmono} ordered_lists_scored={nord} score_claims=OK")
    for d in range(2, dmax + 1):
        nv, status, val, db, piv = ordered_lp(d)
        _, _, _, p = build_game(d)
        print(f"d={d}: ordered LP variables={nv} status={status} exact_optimum={val} "
              f"4p={4 * p} dual_certificate={db} pivots={piv} equal={val == 4 * p == db}")
        assert val == 4 * p
    print(f"time {time.time() - t0:.1f}s")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
