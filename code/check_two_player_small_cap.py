"""Best value with K messages per player in two-player examples (exact linear programs).

Games:
  openlog : the open-family example of Section 8 at its interior point: players A, B; states
            G (prior 1/10) and B0 (prior 9/10); in G first gains (1, 1), second gains
            (6/5, 11/10) for (A, B); in B0 first gain -2, second gain +1; objective = number
            of adopters. Claimed: supremum 16/25 (score ceiling), logarithmic order needed.
  inverse : the two-player example used by check_two_player_prices.py (it is not written
            out in the text): states 0, 1 with prior 1/2; state 0: A gain 1, B gain 1 after A
            and 1/2 alone; state 1: A gain -2 alone and -1 after B, B gain -1; objective 1 if
            both adopt, else 0. Expected: supremum 1, inverse rate.
For every activation word (sequence of players, each at most K times) we solve exactly (rational
simplex) the linear program over all joint laws of (state, label pair): labels in the word have
nonnegative unconditional gain against earlier labels in the word, the one extra label per player
with fewer than K labels in the word has nonpositive final gain, state marginals equal the prior;
maximize the expected objective. The maximum over words is an upper bound on V_K (every finite
experiment's smallest equilibrium gives a feasible point), and V* - (that maximum) is a lower
bound on V* - V_K.
K <= KALL: all words. Larger K: alternating words only (consecutive labels of the same player
can be pooled for two players: same opponent set before them); the K <= KALL rows check that the
two enumerations agree.
Usage: python3 -I check_two_player_small_cap.py GAME KMAX [KALL]
"""
import sys
import time
from fractions import Fraction as Fr
from itertools import product


def game(name):
    if name == "openlog":
        states = {"G": Fr(1, 10), "B0": Fr(9, 10)}
        def gain(s, i, other_high):
            if s == "G":
                return (Fr(6, 5) if i == 0 else Fr(11, 10)) if other_high else Fr(1)
            return Fr(1) if other_high else Fr(-2)
        def payoff(s, adopters):
            return Fr(len(adopters))
        vstar = Fr(16, 25)
    elif name == "inverse":
        states = {"S0": Fr(1, 2), "S1": Fr(1, 2)}
        def gain(s, i, other_high):
            if s == "S0":
                return Fr(1) if i == 0 else (Fr(1) if other_high else Fr(1, 2))
            return (Fr(-1) if other_high else Fr(-2)) if i == 0 else Fr(-1)
        def payoff(s, adopters):
            return Fr(1) if len(adopters) == 2 else Fr(0)
        vstar = Fr(1)
    else:
        raise SystemExit("unknown game")
    return states, gain, payoff, vstar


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


def solve_word(G, word, K):
    states, gain, payoff, _ = G
    cnt = [word.count(i) for i in (0, 1)]
    nlab = [cnt[i] + (1 if cnt[i] < K else 0) for i in (0, 1)]
    pos, occ = {}, [0, 0]
    for t, i in enumerate(word):
        pos[(i, occ[i])] = t
        occ[i] += 1
    INF = 10 ** 9
    var, obj = [], []
    rows = {(i, l): {} for i in (0, 1) for l in range(nlab[i])}
    for s in states:
        for t in product(range(nlab[0]), range(nlab[1])):
            ps = [pos.get((i, t[i]), INF) for i in (0, 1)]
            adopters = [i for i in (0, 1) if ps[i] < INF]
            v = len(var)
            var.append((s, t))
            obj.append(payoff(s, adopters))
            for i in (0, 1):
                g = gain(s, i, ps[1 - i] < ps[i])
                if g != 0:
                    rows[(i, t[i])][v] = -g if ps[i] < INF else g
    eq = [{v: 1 for v, (s2, _) in enumerate(var) if s2 == s} for s in states]
    val, x = simplex_max(obj, list(rows.values()), [0] * len(rows), eq, list(states.values()))
    if val is None:  # infeasible word (some low label would have to adopt)
        return Fr(-1), None, var
    for row in rows.values():
        assert sum(a * x[v] for v, a in row.items()) <= 0
    for row, s in zip(eq, states):
        assert sum(x[v] for v in row) == states[s]
    return val, x, var


def all_words(K):
    out = []
    def rec(w, cnt):
        out.append(tuple(w))
        for i in (0, 1):
            if cnt[i] < K:
                cnt[i] += 1
                w.append(i)
                rec(w, cnt)
                w.pop()
                cnt[i] -= 1
    rec([], [0, 0])
    return out


def alternating_words(K):
    out = [()]
    for first in (0, 1):
        for length in range(1, 2 * K + 1):
            w = tuple((first + k) % 2 for k in range(length))
            if w.count(0) <= K and w.count(1) <= K:
                out.append(w)
    return out


def main():
    name = sys.argv[1]
    KMAX = int(sys.argv[2])
    KALL = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    G = game(name)
    vstar = G[3]
    t0 = time.time()
    prev = None
    for K in range(1, KMAX + 1):
        t1 = time.time()
        alt = max((solve_word(G, w, K)[0], w) for w in alternating_words(K))
        line = f"{name} K={K}: best over alternating words = {alt[0]} ({float(alt[0]):.10f}); V* - best = {float(vstar - alt[0]):.6e}"
        if K <= KALL:
            full = max((solve_word(G, w, K)[0], w) for w in all_words(K))
            assert full[0] == alt[0], (full, alt)
            line += f"; all {len(all_words(K))} words agree"
        gap = vstar - alt[0]
        line += f"; gap*K = {float(gap * K):.4f}; gap ratio to K-1: " + (f"{float(gap / prev):.4f}" if K > 1 and prev else "-")
        prev = gap
        print(line + f" [{time.time() - t1:.1f}s]", flush=True)
    print(f"time {time.time() - t0:.1f}s")


if __name__ == "__main__":
    prev = None
    main()
