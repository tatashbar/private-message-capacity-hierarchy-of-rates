"""Exact checks of the worked examples of Sections 7-9 (written from the text).

1. Quadratic offset control (Section 9, "Scope of the converse"): three players, three states,
   gain columns (1,1,-2), (1,-2,1), (-2,1,1) for players (A,B,C), orders (A,B,C), (A,B,C), (A,C,B),
   consecutive offsets. Checks M(1)1 = 0, det M(X) = -3 X^2 (X-1)^2, rank M(1) = 2, and the
   anchored obstruction order d0 = 2, computed directly as the largest k for which some q
   regular at 1 with q(1) = 1 has M(X) q(X) = O((X-1)^k) (Taylor coefficients, exact linear algebra).
2. Open logarithmic example (Section 8): weights, scores, balancing masses, full row rank of M(1),
   a polynomial kernel with q(1) = 1; then for several T an actual finite experiment (geometric
   envelope with r = 6/5 over starting positions |t| <= T, followed by a repair that mixes in
   mass on the good state G, where both gains are positive alone), its smallest equilibrium
   computed from the joint law by iterated strict activation, the total variation distance of
   the resulting state/action law to the target, and the number of labels per player.
3. The interior point of the open family: random rational perturbations of all data within
   1/100 keep every strict inequality used in the text.
Usage: python3 -I check_algebra_examples.py
"""
import random
import time
from collections import defaultdict
from fractions import Fraction as Fr


# ---------------- polynomials as dicts {exponent: coefficient}
def padd(*ps):
    out = defaultdict(Fr)
    for p in ps:
        for k, v in p.items():
            out[k] += v
    return {k: v for k, v in out.items() if v != 0}


def pmul(a, b):
    out = defaultdict(Fr)
    for i, v in a.items():
        for j, w in b.items():
            out[i + j] += v * w
    return {k: v for k, v in out.items() if v != 0}


def pscale(a, c):
    return {k: c * v for k, v in a.items() if c * v != 0}


def det(M):
    n = len(M)
    if n == 1:
        return M[0][0]
    out = {}
    for j in range(n):
        minor = [row[:j] + row[j + 1:] for row in M[1:]]
        out = padd(out, pscale(pmul(M[0][j], det(minor)), Fr((-1) ** j)))
    return out


def taylor(p, order):
    """coefficients of p in powers of (X-1), up to the given order"""
    from math import comb
    return [sum(v * comb(k, m) for k, v in p.items() if k >= m) for m in range(order + 1)]


def rank(rows):
    rows = [r[:] for r in rows]
    rk, col = 0, 0
    ncol = len(rows[0]) if rows else 0
    while rk < len(rows) and col < ncol:
        piv = next((i for i in range(rk, len(rows)) if rows[i][col] != 0), None)
        if piv is None:
            col += 1
            continue
        rows[rk], rows[piv] = rows[piv], rows[rk]
        for i in range(len(rows)):
            if i != rk and rows[i][col] != 0:
                f = rows[i][col] / rows[rk][col]
                rows[i] = [a - f * b for a, b in zip(rows[i], rows[rk])]
        rk += 1
        col += 1
    return rk


def solvable(A, b):
    """exact test whether A y = b has a solution"""
    return rank(A) == rank([row + [bi] for row, bi in zip(A, b)])


def anchored_order(M, kmax=6):
    """largest k <= kmax such that exists q = sum_m q_m (X-1)^m with q_0 = 1 and M q = O((X-1)^k)"""
    n, m = len(M), len(M[0])
    T = [[taylor(M[i][j], kmax) for j in range(m)] for i in range(n)]
    best = 0
    for k in range(1, kmax + 1):
        # unknowns q_1..q_{k-1} (each in R^m); equations: coefficient c of (X-1)^c of M q, c=0..k-1
        unk = m * (k - 1)
        A, b = [], []
        for c in range(k):
            for i in range(n):
                row = [Fr(0)] * unk
                rhs = -sum(T[i][j][c] for j in range(m))  # from q_0 = 1
                for mm in range(1, c + 1):
                    for j in range(m):
                        row[(mm - 1) * m + j] += T[i][j][c - mm]
                A.append(row)
                b.append(rhs)
        if unk == 0:
            ok = all(v == 0 for v in b)
        else:
            ok = solvable(A, b)
        if ok:
            best = k
        else:
            break
    return best


def quadratic_control():
    gains = [(1, 1, -2), (1, -2, 1), (-2, 1, 1)]          # column j: gains of players A,B,C in atom j
    orders = [(0, 1, 2), (0, 1, 2), (0, 2, 1)]
    M = [[{orders[j].index(i): Fr(gains[j][i])} for j in range(3)] for i in range(3)]
    for i in range(3):
        assert sum(sum(M[i][j].values()) for j in range(3)) == 0
    D = det(M)
    target = pscale(pmul({2: Fr(1)}, pmul({1: Fr(1), 0: Fr(-1)}, {1: Fr(1), 0: Fr(-1)})), Fr(-3))
    assert D == target, D
    M1 = [[sum(M[i][j].values()) for j in range(3)] for i in range(3)]
    r1 = rank(M1)
    d0 = anchored_order(M)
    # also the column-gain reading "in order of the list": same numbers, since B and C both get 1 in atom 3
    print(f"quadratic control: det M(X) = {dict(sorted(D.items()))} = -3 X^2 (X-1)^2; rank M(1) = {r1}; "
          f"anchored obstruction order d0 = {d0}")
    assert r1 == 2 and d0 == 2


# ---------------- open logarithmic example
P_G = Fr(1, 10)


def gain_ol(s, i, other_high):
    if s == "G":
        return (Fr(6, 5) if i == 0 else Fr(11, 10)) if other_high else Fr(1)
    return Fr(1) if other_high else Fr(-2)


def open_log_algebra():
    aA = aB = Fr(2)
    bA = bB = Fr(1)
    assert aA * aB > bA * bB
    # lam_A aA - lam_B bB = 2, lam_B aB - lam_A bA = 2
    det_ = aA * aB - bA * bB
    lA = (2 * aB + 2 * bB) / det_
    lB = (2 * aA + 2 * bA) / det_
    assert lA * aA - lB * bB == 2 and lB * aB - lA * bA == 2 and lA > 0 and lB > 0
    lam = (lA, lB)
    def score(s, order):
        return len(order) + sum(lam[i] * gain_ol(s, i, k == 1) for k, i in enumerate(order))
    orders = [(), (0,), (1,), (0, 1), (1, 0)]
    sG = {o: score("G", o) for o in orders}
    sB = {o: score("B0", o) for o in orders}
    assert max(sG.values()) == sG[(1, 0)] and sorted(sG.values())[-2] < sG[(1, 0)]
    assert sB[()] == sB[(0, 1)] == sB[(1, 0)] == 0 and sB[(0,)] < 0 and sB[(1,)] < 0
    # balancing masses for G mass P_G on order (B,A): A gain 6/5 p, B gain 1 p
    gA, gB = Fr(6, 5) * P_G, P_G
    # m1 on (A,B): A -2, B +1 ; m2 on (B,A): A +1, B -2
    # -2 m1 + m2 = -gA ; m1 - 2 m2 = -gB
    m2 = (2 * gB + gA) / 3
    m1 = 2 * m2 - gB
    assert -2 * m1 + m2 == -gA and m1 - 2 * m2 == -gB
    assert m1 > 0 and m2 > 0 and m1 + m2 < 1 - P_G
    ceiling = P_G * sG[(1, 0)]
    value = 2 * (P_G + m1 + m2)
    assert value == ceiling == Fr(16, 25)
    print(f"open logarithmic example: weights {lA},{lB}; good-state scores {[str(sG[o]) for o in orders]}; "
          f"bad-state scores {[str(sB[o]) for o in orders]}; balancing masses {m1},{m2}; value = ceiling = {value}")
    return m1, m2


def kernel_open(m1, m2):
    atoms = [("G", (1, 0), P_G), ("B0", (0, 1), m1), ("B0", (1, 0), m2)]
    M = []
    for i in (0, 1):
        row = []
        for s, order, x in atoms:
            k = order.index(i)
            row.append({k: x * gain_ol(s, i, k == 1)})
        M.append(row)
    M1 = [[sum(e.values()) for e in row] for row in M]
    assert all(sum(r) == 0 for r in M1) and rank(M1) == 2
    # B = columns 1,2 ; C = column 0
    B = [[M[0][1], M[0][2]], [M[1][1], M[1][2]]]
    dB = det(B)
    dB1 = sum(dB.values())
    adj = [[M[1][2], pscale(M[0][2], Fr(-1))], [pscale(M[1][1], Fr(-1)), M[0][1]]]
    Cc = [M[0][0], M[1][0]]
    q0 = pscale(dB, 1 / dB1)
    q1 = pscale(padd(pmul(adj[0][0], Cc[0]), pmul(adj[0][1], Cc[1])), Fr(-1) / dB1)
    q2 = pscale(padd(pmul(adj[1][0], Cc[0]), pmul(adj[1][1], Cc[1])), Fr(-1) / dB1)
    q = [q0, q1, q2]
    assert all(sum(f.values()) == 1 for f in q)
    for i in (0, 1):
        assert padd(*(pmul(M[i][j], q[j]) for j in range(3))) == {}
    return atoms, q


def experiment(atoms, q, T, r=Fr(6, 5)):
    """finite table from the envelope, repaired on G; returns TV distance, labels, checks"""
    rho = lambda t: r ** (-abs(t))
    law = defaultdict(Fr)   # (state, labelA, labelB) -> mass; label None = low
    for (s, order, x), f in zip(atoms, q):
        seq = {t: sum(v * rho(t - k) for k, v in f.items()) for t in range(-T, T + 1)}
        assert min(seq.values()) > 0
        z = sum(seq.values())
        for t, v in seq.items():
            lab = [None, None]
            for i in (0, 1):
                lab[i] = t + order.index(i)
            law[(s, lab[0], lab[1])] += x * v / z
    law[("B0", None, None)] += (1 - P_G) - sum(x for s, _, x in atoms if s == "B0")
    assert sum(law.values()) == 1

    def ordered_gains(tab):
        g = [defaultdict(Fr), defaultdict(Fr)]
        for (s, a, b), v in tab.items():
            lab = (a, b)
            for i in (0, 1):
                if lab[i] is not None:
                    other = lab[1 - i]
                    g[i][lab[i]] += v * gain_ol(s, i, other is not None and other < lab[i])
        return g
    g = ordered_gains(law)
    deficit = sum(max(Fr(0), -v) for row in g for v in row.values())
    # repair: delta of the prior goes to G atoms whose labels pay every label's deficit plus a margin
    eta = Fr(1, 10 ** 6) * rho(T)
    need = [{t: max(Fr(0), -v) + eta for t, v in row.items()} for row in g]
    delta = 3 * (deficit + 2 * (2 * T + 2) * eta) / P_G + rho(T)
    delta = min(delta, Fr(1, 2))
    rep = defaultdict(Fr, {k: (1 - delta) * v for k, v in law.items()})
    # G mass delta*P_G split: for each label of A with need w, an atom (G, label, label of B) ...
    # use independent product of two margin laws proportional to (need + slack)
    GM = delta * P_G
    margins = []
    for row in need:
        tot = sum(row.values())
        assert tot < GM / 2
        mar = {t: w for t, w in row.items()}
        mar[min(mar)] += GM - tot   # rest to the earliest label (positive gain in G)
        margins.append(mar)
    for a, wa in margins[0].items():
        for b, wb in margins[1].items():
            rep[("G", a, b)] += wa * wb / GM
    rep[("B0", None, None)] += delta * (1 - P_G)
    assert sum(rep.values()) == 1
    assert sum(v for (s, _, _), v in rep.items() if s == "G") == P_G
    # smallest equilibrium from the joint law: iterate strict activation
    inc = defaultdict(list)
    for (s, a, b), v in rep.items():
        inc[(0, a)].append((s, b, v))
        inc[(1, b)].append((s, a, v))
    on = set()
    while True:
        new = set()
        for (i, lab), lst in inc.items():
            if (i, lab) in on:
                continue
            u = sum(v * gain_ol(s, i, (1 - i, o) in on) for s, o, v in lst)
            if u > 0:
                new.add((i, lab))
        if not new:
            break
        on |= new
    # resulting state/action law vs target
    out = defaultdict(Fr)
    for (s, a, b), v in rep.items():
        out[(s, (0, a) in on, (1, b) in on)] += v
    m1, m2 = atoms[1][2], atoms[2][2]
    target = {("G", True, True): P_G, ("B0", True, True): m1 + m2, ("B0", False, False): 1 - P_G - m1 - m2}
    keys = set(out) | set(target)
    tv = sum(abs(out.get(k, 0) - target.get(k, 0)) for k in keys) / 2
    nlabels = [len({lab for (i, lab) in inc if i == pl}) for pl in (0, 1)]
    value = sum(v * (int(a) + int(b)) for (s, a, b), v in out.items())
    return deficit, delta, tv, nlabels, value, (None in [lab for (i, lab) in on])


def perturbation_check(trials=2000, seed=1):
    rnd = random.Random(seed)
    for _ in range(trials):
        e = lambda: Fr(rnd.randint(-100, 100), 10000)
        aA, aB, bA, bB = 2 + e(), 2 + e(), 1 + e(), 1 + e()
        g1A, g1B, g2A, g2B = 1 + e(), 1 + e(), Fr(6, 5) + e(), Fr(11, 10) + e()
        pG = Fr(1, 10) + e() / 10
        assert aA * aB > bA * bB
        d = aA * aB - bA * bB
        lA, lB = (2 * aB + 2 * bB) / d, (2 * aA + 2 * bA) / d
        assert lA > 0 and lB > 0
        sBA = 2 + lB * g1B + lA * g2A
        sAB = 2 + lA * g1A + lB * g2B
        assert sBA > sAB and sBA > 1 + lA * g1A and sBA > 1 + lB * g1B and sBA > 0
        assert 1 - lA * aA < 0 and 1 - lB * aB < 0
        # supermodularity in G and B0
        assert g2A >= g1A and g2B >= g1B and bA > -aA and bB > -aB
        gA, gB = g2A * pG, g1B * pG
        # m1 (A,B): A -aA, B +bB ; m2 (B,A): A +bA, B -aB
        # -aA m1 + bA m2 = -gA ; bB m1 - aB m2 = -gB
        m1 = (gA * aB + bA * gB) / d
        m2 = (aA * gB + bB * gA) / d
        assert -aA * m1 + bA * m2 == -gA and bB * m1 - aB * m2 == -gB
        assert m1 > 0 and m2 > 0 and m1 + m2 < 1 - pG
    return trials


def main():
    t0 = time.time()
    quadratic_control()
    m1, m2 = open_log_algebra()
    atoms, q = kernel_open(m1, m2)
    neg = any(v < 0 for f in q for v in f.values())
    print(f"open logarithmic example: polynomial kernel with q(1)=1 found; degrees {[max(f) for f in q]}; "
          f"some negative coefficient: {neg}")
    for T in (4, 8, 12, 16, 24, 32):
        deficit, delta, tv, nl, value, lowon = experiment(atoms, q, T)
        assert not lowon
        print(f"  T={T}: labels per player (A,B) incl. low = {nl}; pre-repair negative gain = {float(deficit):.3e}; "
              f"repair mass = {float(delta):.3e}; smallest-equilibrium TV distance to target = {float(tv):.3e}; "
              f"value = {float(value):.6f} (ceiling 0.64)")
    n = perturbation_check()
    print(f"open family: {n} random perturbations (all data within 1/100) keep every strict inequality: OK")
    print(f"time {time.time() - t0:.1f}s")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
