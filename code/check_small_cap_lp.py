"""Best value with K messages per player for d = 2 (lower-bound check at small K).

Game: d = 2 table of Section 3 (players A, B, C1, D1; states G, M, H, W, E1, F1, U1; prior 1/7).
For every activation word (a sequence of players, each player at most K times; the r-th
occurrence of a player is that player's r-th label) we solve the linear program over ALL
joint laws of (state, label profile) in which
  * each label in the word has nonnegative unconditional gain against the labels earlier
    in the word (weak version of strict activation),
  * each label not in the word (one per player with fewer than K labels in the word; merging
    several such labels into one loses nothing) has nonpositive unconditional gain against all
    labels in the word,
  * state marginals equal the prior,
maximizing the designer's expected payoff. Every finite experiment with at most K labels per
player, with its smallest equilibrium, is feasible for the word given by its activation
sequence, so the maximum over words is an upper bound on V_K; 4p minus it is a lower bound
on V* - V_K (V* = 4p).
Words that begin with a player other than A are skipped: at the empty set the only strictly
positive gain is A's in G, so a weakly obedient first label of another player has probability
zero and the word reduces to a shorter word that is enumerated. (For K = 2 this is also
confirmed by solving all words.)
K = 2: every word is solved exactly (rational simplex, Bland's rule).
K = 3: every word is solved in floating point (scipy HiGHS, if installed); the best words are
then re-solved exactly.
Usage: python3 -I check_small_cap_lp.py K [workers]
"""
import sys
import time
from fractions import Fraction as Fr
from itertools import product

ST = {  # d = 2: players 0=A, 1=B, 2=C1, 3=D1
    "G": ((0, 1), (1, 1), Fr(1)),
    "M": ((1, 0), (-1, -1), Fr(3)),
    "H": ((0, 2), (-2, 1), Fr(1, 2)),
    "W": ((1,), (-1,), Fr(1)),
    "E1": ((2, 3), (-1, 1), Fr(1)),
    "F1": ((3, 0, 2), (-1, -1, 1), Fr(1)),
    "U1": ((2,), (-1,), Fr(2)),
}
STATES = list(ST)
N = 4
P = Fr(1, 7)


def gain(s, i, S):
    order, g, _ = ST[s]
    if i not in order:
        return Fr(-10)
    k = order.index(i)
    return Fr(g[k]) - 10 * sum(1 for x in order[:k] if x not in S)


def payoff(s, S):
    order, _, v = ST[s]
    return Fr(len(S), 10) + ((v - Fr(len(order), 10)) if set(order) <= set(S) else 0)


GT = {(s, i, m): gain(s, i, {j for j in range(N) if m >> j & 1}) for s in STATES for i in range(N) for m in range(16)}
WT = {(s, m): payoff(s, {j for j in range(N) if m >> j & 1}) for s in STATES for m in range(16)}


def words(K):
    out = []
    def rec(w, cnt):
        if w:
            out.append(tuple(w))
        for i in range(N):
            if cnt[i] < K and (w or i == 0):
                cnt[i] += 1
                w.append(i)
                rec(w, cnt)
                w.pop()
                cnt[i] -= 1
    rec([], [0] * N)
    return out


def all_words(K):
    out = []
    def rec(w, cnt):
        out.append(tuple(w))
        for i in range(N):
            if cnt[i] < K:
                cnt[i] += 1
                w.append(i)
                rec(w, cnt)
                w.pop()
                cnt[i] -= 1
    rec([], [0] * N)
    return out


def lp_data(word, K):
    """Returns (variables, objective, ub rows, eq rows) with exact coefficients."""
    cnt = [word.count(i) for i in range(N)]
    nlab = [cnt[i] + (1 if cnt[i] < K else 0) for i in range(N)]
    pos = {}
    occ = [0] * N
    for t, i in enumerate(word):
        pos[(i, occ[i])] = t
        occ[i] += 1
    INF = 10 ** 9
    tuples = list(product(*[range(nlab[i]) for i in range(N)]))
    var, obj = [], []
    rows = {(i, l): {} for i in range(N) for l in range(nlab[i])}
    for s in STATES:
        for t in tuples:
            ps = [pos.get((i, t[i]), INF) for i in range(N)]
            amask = sum(1 << j for j in range(N) if ps[j] < INF)
            v = len(var)
            var.append((s, t))
            obj.append(WT[(s, amask)])
            for i in range(N):
                bm = sum(1 << j for j in range(N) if j != i and ps[j] < ps[i])
                g = GT[(s, i, bm)]
                if g != 0:
                    rows[(i, t[i])][v] = (-g if ps[i] < INF else g)
    ub = list(rows.values())
    labels = list(rows.keys())
    eq = [{v: 1 for v, (s2, _) in enumerate(var) if s2 == s} for s in STATES]
    return var, obj, ub, labels, eq


# ---------------- exact simplex (same method as in check_game_and_ordered_lp.py)
def simplex_max(c, A_ub, b_ub, A_eq, b_eq):
    n = len(c)
    mu, me = len(A_ub), len(A_eq)
    NN = n + mu + me
    rows, basis = [], []
    for r in range(mu):
        row = [Fr(0)] * (NN + 1)
        for j, a in A_ub[r].items():
            row[j] = Fr(a)
        row[n + r] = Fr(1)
        row[NN] = Fr(b_ub[r])
        rows.append(row)
        basis.append(n + r)
    for r in range(me):
        row = [Fr(0)] * (NN + 1)
        for j, a in A_eq[r].items():
            row[j] = Fr(a)
        row[n + mu + r] = Fr(1)
        row[NN] = Fr(b_eq[r])
        rows.append(row)
        basis.append(n + mu + r)
    art = set(range(n + mu, NN))

    def pivot(i, e, obj):
        pr = rows[i]
        pe = pr[e]
        nz = [k for k in range(NN + 1) if pr[k] != 0]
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

    def run(obj, allowed):
        while True:
            e = next((j for j in allowed if obj[j] > 0), None)
            if e is None:
                return
            best = None
            for i, row in enumerate(rows):
                if row[e] > 0:
                    key = (row[NN] / row[e], basis[i])
                    if best is None or key < best[0]:
                        best = (key, i)
            if best is None:
                raise RuntimeError("unbounded")
            pivot(best[1], e, obj)

    obj = [Fr(0)] * (NN + 1)
    for r in range(mu, mu + me):
        for k in range(NN + 1):
            if k not in art:
                obj[k] += rows[r][k]
    run(obj, list(range(NN)))
    if obj[NN] != 0:
        return None, None
    for i in range(len(rows)):
        if basis[i] in art:
            e = next((j for j in range(n + mu) if rows[i][j] != 0), None)
            if e is not None:
                pivot(i, e, [Fr(0)] * (NN + 1))
    cfull = [Fr(cj) for cj in c] + [Fr(0)] * (mu + me)
    obj = cfull[:] + [Fr(0)]
    for i, row in enumerate(rows):
        cb = cfull[basis[i]]
        if cb != 0:
            for k in range(NN + 1):
                if row[k] != 0:
                    obj[k] -= cb * row[k]
    run(obj, list(range(n + mu)))
    x = [Fr(0)] * n
    for i, row in enumerate(rows):
        if basis[i] < n:
            x[basis[i]] = row[NN]
    return sum(c[j] * x[j] for j in range(n)), x


def exact_word(word, K):
    var, obj, ub, labels, eq = lp_data(word, K)
    val, x = simplex_max(obj, ub, [0] * len(ub), eq, [P] * len(eq))
    if val is not None:
        # independent feasibility re-check of the returned point
        for row in ub:
            assert sum(a * x[v] for v, a in row.items()) <= 0
        for row in eq:
            assert sum(x[v] for v in row) == P
        assert all(xi >= 0 for xi in x)
    return val, x, var, labels


def float_word(args):
    word, K = args
    import numpy as np
    from scipy.optimize import linprog
    var, obj, ub, labels, eq = lp_data(word, K)
    n = len(var)
    Aub = np.zeros((len(ub), n))
    for r, row in enumerate(ub):
        for v, a in row.items():
            Aub[r, v] = float(a)
    Aeq = np.zeros((len(eq), n))
    for r, row in enumerate(eq):
        for v in row:
            Aeq[r, v] = 1.0
    res = linprog(-np.array([float(o) for o in obj]), A_ub=Aub, b_ub=np.zeros(len(ub)),
                  A_eq=Aeq, b_eq=np.full(len(eq), 1 / 7), bounds=(0, None), method="highs")
    return word, (-res.fun if res.status == 0 else None)


def describe(word, x, var, labels):
    names = "ABCD"
    lines = ["  word (activation order): " + " ".join(names[i] + str(word[:t + 1].count(i)) for t, i in enumerate(word))]
    for (s, t), m in zip(var, x):
        if m != 0:
            lines.append(f"  state {s:2s} labels {''.join(names[i] + str(t[i] + 1) for i in range(N))} mass {m}")
    return "\n".join(lines)


def main():
    K = int(sys.argv[1])
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    t0 = time.time()
    four_p = 4 * P
    if K == 2:
        res = []
        ws = all_words(K)
        for w in ws:
            if not w:
                continue
            val, x, var, labels = exact_word(w, K)
            res.append((val, w, x, var, labels))
        ninf = sum(1 for r in res if r[0] is None)
        res = [r for r in res if r[0] is not None]
        res.sort(key=lambda r: r[0], reverse=True)
        bestA = max((r for r in res if r[1][0] == 0), key=lambda r: r[0])
        bestother = max((r[0] for r in res if r[1][0] != 0), default=None)
        print(f"K=2: words solved exactly = {len(res) + ninf} (all words; {ninf} infeasible); best word starting with A = {bestA[0]}; "
              f"best word starting otherwise = {bestother}")
        best = res[0]
    else:
        from multiprocessing import Pool
        ws = words(K)
        with Pool(workers) as pool:
            fl = pool.map(float_word, [(w, K) for w in ws], chunksize=200)
        ninf = sum(1 for w, v in fl if v is None)
        fl = [(w, v) for w, v in fl if v is not None]
        print(f"K={K}: {ninf} words infeasible (status not optimal)")
        fl.sort(key=lambda r: r[1], reverse=True)
        print(f"K={K}: words solved in floating point = {len(fl)} (all words beginning with A); "
              f"best float value = {fl[0][1]:.12f}; time {time.time() - t0:.1f}s")
        top = [w for w, v in fl if v >= fl[0][1] - 1e-6][:40]
        if len(top) < 10:
            top = [w for w, _ in fl[:10]]
        res = []
        for w in top:
            val, x, var, labels = exact_word(w, K)
            res.append((val, w, x, var, labels))
        res.sort(key=lambda r: r[0], reverse=True)
        best = res[0]
        print(f"  re-solved exactly: {len(res)} best words; best exact value = {best[0]} "
              f"(float {float(best[0]):.12f}); float gap to next word below the top group = "
              f"{fl[0][1] - fl[len(top)][1] if len(fl) > len(top) else 0:.3e}")
    val, w, x, var, labels = best
    gap = four_p - val
    print(f"K={K}: best weak value = {val} = {float(val):.10f}; 4p = {four_p}; "
          f"lower bound on V*-V_K: 4p - best = {gap} = {float(gap):.10f}; times K^2 = {float(gap * K * K):.6f}")
    print("best scheme:")
    print(describe(w, x, var, labels))
    print(f"time {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
