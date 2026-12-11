"""Exact check of the construction of Section 5 (upper bound), written from the text.

For given d and q: builds the joint law of (state, label of every player) packet by packet
as described in the text (seed, tiers, main pair, strict version with xi = 1 - h),
fills each state's remaining prior with the all-low tuple, then computes the smallest
equilibrium directly from the joint law (start from all labels low; switch every label whose
unconditional gain against the currently switched labels is strictly positive; repeat until
no change; indifferent labels stay low). Reports: messages used per player (positive-
probability labels, low label included), the weak loss (should be exactly 3h/2), the strict
loss 4p - value (V* = 4p), loss * K^d with K = max messages per player, and checks that the
smallest equilibrium switches exactly the scheduled labels.
All arithmetic is exact (fractions). Usage: python3 -I check_construction.py
"""
import time
from collections import defaultdict
from fractions import Fraction as Fr


def build_game(d):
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
    return 2 * d, st, Fr(1, 4 + 3 * l)


def gain(st, s, i, S):
    order, g, _ = st[s]
    if i not in order:
        return Fr(-10)
    k = order.index(i)
    return Fr(g[k]) - 10 * sum(1 for x in order[:k] if x not in S)


def payoff(st, s, S):
    order, _, v = st[s]
    return Fr(len(S), 10) + ((v - Fr(len(order), 10)) if set(order) <= set(S) else 0)


def construct(d, q, strict):
    l = d - 1
    n, st, p = build_game(d)
    A, B = 0, 1
    C = lambda j: 2 * j
    D = lambda j: 2 * j + 1
    a = lambda j: 2 if j < l else 1
    u = p / q
    h = u / (2 + sum(a(j) * q ** j for j in range(1, l + 1)))
    b = lambda j: q ** (j - 1) * h
    xi = (1 - h) if strict else Fr(1)
    schedule = []          # labels in prescribed activation order: (player, name)
    def lab(i, name):
        schedule.append((i, name))
        return (i, name)
    packets = []           # (state, mass, {player: label})
    def pk(s, m, labels):
        assert m > 0
        assert set(labels) == set(st[s][0]), (s, labels)
        packets.append((s, m, dict(labels)))
        return m
    # labels are created in chronological order; the packet's tuple is fixed when it begins
    A0 = lab(A, "a0")
    B1 = (B, "b1")  # first main B label (created later in the schedule)
    first_c = {j: (C(j), "c%d_1" % j) for j in range(1, l + 1)}
    Hm = pk("H", xi * h, {A: A0, C(1): first_c[1]})
    pk("G", 2 * h, {A: A0, B: B1})
    incoming_next_tier = None
    for j in range(1, l + 1):
        Fprev = None          # F_j packet of the preceding group: (mass, dict) to be completed
        Fdone = []            # completed F_j packets (mass) carried to the next tier
        pending_F = []
        for r in range(1, q + 1):
            cl = lab(C(j), "c%d_%d" % (j, r))
            if r == 1:
                credit = Hm if j == 1 else incoming_next_tier
            else:
                credit = pending_F[-1][0]
            Em = xi * credit
            dl = lab(D(j), "d%d_%d" % (j, r))
            pk("E%d" % j, Em, {C(j): cl, D(j): dl})
            Fm = xi * Em
            al = lab(A, "a%d_%d" % (j, r))
            pending_F.append((Fm, {D(j): dl, A: al}))
            pk("G", a(j) * b(j), {A: al, B: B1})
        tail = lab(C(j), "c%d_%d" % (j, q + 1))
        pk("U%d" % j, xi * pending_F[-1][0], {C(j): tail})
        # each F_j packet r gets C_j label of group r+1 (tail for r=q), and C_{j+1} first label if j<l
        for r, (Fm, labels) in enumerate(pending_F, start=1):
            labels[C(j)] = (C(j), "c%d_%d" % (j, r + 1))
            if j < l:
                labels[C(j + 1)] = first_c[j + 1]
            pk("F%d" % j, Fm, labels)
        incoming_next_tier = sum(Fm for Fm, _ in pending_F)
    # main pair
    for r in range(1, q + 1):
        bl = lab(B, "b%d" % r)
        if r < q:
            ml = lab(A, "m%d" % r)
            pk("M", xi * u, {B: bl, A: ml})
            pk("G", u, {A: ml, B: (B, "b%d" % (r + 1))})
        else:
            pk("W", xi * u, {B: bl})
    # remaining prior to all-low tuples
    used = defaultdict(Fr)
    for s, m, _ in packets:
        used[s] += m
    assert used["G"] == p  # text: the total G mass is qu = p
    for s in st:
        assert used[s] <= p, (s, used[s], p)
        if used[s] < p:
            packets.append((s, p - used[s], {}))
    assert sum(m for _, m, _ in packets) == 1
    G_total = sum(m for s, m, _ in packets if s == "G" and _)
    return n, st, p, h, xi, schedule, packets, G_total


def full_label(i, labels):
    return labels.get(i, (i, "low"))


def smallest_equilibrium(n, st, packets):
    inc = defaultdict(list)
    for s, m, labels in packets:
        for i in range(n):
            inc[full_label(i, labels)].append((s, m, labels))
    def ugain(lbl, on):
        i = lbl[0]
        return sum(m * gain(st, s, i, {k for k in range(n) if k != i and full_label(k, labels) in on})
                   for s, m, labels in inc[lbl])
    on = set()
    while True:
        new = {v for v in inc if v not in on and ugain(v, on) > 0}
        if not new:
            break
        on |= new
    return on, inc, ugain


def run(d, q):
    out = {}
    for strict in (False, True):
        n, st, p, h, xi, schedule, packets, Gt = construct(d, q, strict)
        value = sum(m * payoff(st, s, {i for i in range(n) if full_label(i, labels) in set(schedule)})
                    for s, m, labels in packets)
        if not strict:
            assert 4 * p - value == Fr(3, 2) * h, (d, q)
            # weak balances: every scheduled label's unconditional gain at its activation time is exactly 0
            on = set()
            _, inc, ugain = smallest_equilibrium(n, st, packets)
            for v in schedule:
                assert ugain(v, on) == 0, (v, ugain(v, on))
                on.add(v)
            out["weak_loss"] = 4 * p - value
            out["h"] = h
            continue
        # strict: prescribed sequence strictly profitable, low labels strictly negative at the end
        eq, inc, ugain = smallest_equilibrium(n, st, packets)
        on = set()
        for v in schedule:
            assert ugain(v, on) > 0, v
            on.add(v)
        assert eq == set(schedule), "smallest equilibrium differs from schedule"
        lows = [v for v in inc if v not in eq]
        assert all(ugain(v, eq) < 0 for v in lows)
        val_eq = sum(m * payoff(st, s, {i for i in range(n) if full_label(i, labels) in eq})
                     for s, m, labels in packets)
        assert val_eq == value
        counts = [sum(1 for v in inc if v[0] == i) for i in range(n)]
        K = max(counts)
        assert K <= d * q + 1
        loss = 4 * p - value
        out.update(K=K, counts=counts, loss=loss, p=p, Gtotal=Gt, nlab=len(inc))
    return out


def main():
    t0 = time.time()
    names = lambda d: ["A", "B"] + [x + str(j) for j in range(1, d) for x in ("C", "D")]
    for d, qs in ((2, range(1, 11)), (3, range(1, 7))):
        for q in qs:
            t1 = time.time()
            o = run(d, q)
            K, loss, h = o["K"], o["loss"], o["h"]
            print(f"d={d} q={q} messages_per_player={dict(zip(names(d), o['counts']))} K={K} "
                  f"weak_loss=3h/2={o['weak_loss']} strict_loss={float(loss):.6e} "
                  f"strict_loss/h={float(loss / h):.4f} loss*K^d={float(loss * K ** d):.4f} "
                  f"[{time.time() - t1:.1f}s]")
    print(f"time {time.time() - t0:.1f}s")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
