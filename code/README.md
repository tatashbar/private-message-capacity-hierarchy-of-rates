# Code

Nine self-contained Python 3 programs. They use only the standard library and exact rational arithmetic (`fractions.Fraction`); `check_small_cap_lp.py` also uses scipy and numpy, if they are installed, only to screen activation orders in floating point for K = 3. No program reads data files or uses the network. The saved output of each program is in `outputs/`; the first line of each file is the command and the last lines are the timing reported by the shell.

Run times below were measured with Python 3.11 on a Windows 11 machine that was running other work at the same time; they are indicative only. Section numbers refer to the paper.

## check_game_and_ordered_lp.py

Command: `python3 -I check_game_and_ordered_lp.py 3` (about 3 minutes).

What it checks: for d = 2 and d = 3 (4 and 6 players, 7 and 10 states, prior 1/7 and 1/10) the game of Section 3: complementarities on all sets of players, the strict monotonicity of the objective, and the score of every ordered list of players (455 and 19,570 lists), with maximum 4 in G and 0 elsewhere at exactly the stated orders. It then solves the linear program over ordered outcomes (weak sequential obedience and low obedience) by an exact simplex method; the optimum is 4p, matched by the dual certificate (price 4 on G, weights 2 and 1) and by the primal point with the full G and M orders.

What it does not check: d >= 4; the lower bound of Theorem 1.

Last line of output: `ALL CHECKS PASSED`.

## check_hierarchy_construction.py

Command: `python3 -I check_hierarchy_construction.py` (about 2 minutes).

What it checks: the score claims of Section 3 over all ordered lists for d = 2, 3, and the weak and strict experiments of Section 5 for d = 2 to 5 and q = 3, 4, 10: the prior, the weak loss 3h/2, strictly positive gains of the scheduled labels at xi = 1 - h, nonpositive final gains of the low labels, the least equilibrium iterated from the joint law of labels, and the number of labels.

What it does not check: the lower bound of Theorem 1.

Last line of output: `PASS`.

## check_construction.py

Command: `python3 -I check_construction.py` (about 20 seconds).

What it checks: the construction of Section 5, written separately from the text, for d = 2 (q = 1 to 10) and d = 3 (q = 1 to 6): messages per player, weak loss exactly 3h/2 with every scheduled label at gain exactly 0, strict incentives at xi = 1 - h (every scheduled label strictly profitable, every low label strictly negative), the least equilibrium iterated from the joint law, and the loss times K^d.

What it does not check: the lower bound of Theorem 1.

Last line of output: `ALL CHECKS PASSED`.

## check_small_cap_lp.py

Command: `python3 -I check_small_cap_lp.py 2` (about 50 minutes).

What it checks: for d = 2 and K = 2 messages per player, the best payoff over all joint laws of labels and all activation orders, with weak incentive inequalities, by an exact linear program for every order (7,364 orders). This is an upper bound on V_2; the output gives 13/28, a gap of 3/28 to 4p. The program also accepts `3 12` (K = 3, with screening in floating point and exact solution of the best orders); that run takes more than an hour and its output is not saved here.

What it does not check: K >= 3 in the saved output; d >= 3.

Last line of output: `time ...` (the run time).

## check_algebra_controls.py

Command: `python3 -I check_algebra_controls.py` (under 30 seconds).

What it checks: the determinant -3X^2(X-1)^2 of the example of Section 9; for the open family of Section 8 at its interior point, the scores, the balancing masses, a polynomial kernel, the geometric envelope and a repaired strict table.

What it does not check: the order d0 = 2 (printed, not computed here; see `check_algebra_examples.py`); the logarithmic lower bound; openness.

Last line of output: `Open logarithmic control: exact exposure, signed kernel and actual strict repair PASS`.

## check_algebra_examples.py

Command: `python3 -I check_algebra_examples.py` (about 2 minutes).

What it checks: for the example of Section 9, the determinant, the rank of M(1) and the anchored order d0 = 2, computed. For the open family of Section 8 at its interior point: weights, scores, balancing masses 17/150 and 8/75, value 16/25, a polynomial kernel with q(1) = 1; actual finite experiments for T = 4 to 32 (11 to 67 labels per player), with the least equilibrium computed from the joint law and the total variation distance to the target; and 2,000 random rational perturbations of all data within 1/100, which keep every strict inequality.

What it does not check: the general theorems; openness is tested on random points, not proved.

Last line of output: `ALL CHECKS PASSED`.

## check_two_player_small_cap.py

Commands: `python3 -I check_two_player_small_cap.py openlog 10 4` (about 20 seconds) and `python3 -I check_two_player_small_cap.py inverse 12 4` (about 4 minutes).

What it checks: the best value with K messages per player, by an exact linear program for every activation order (all orders for K <= 4, alternating orders up to K = 10 or 12; the two agree for K <= 4), in two games.
- `openlog`: the open family of Section 8 at its interior point (states G with prior 1/10 and B0 with prior 9/10; in G first gains (1, 1) and second gains (6/5, 11/10) for (A, B); in B0 first gain -2 and second gain 1; objective the number of adopters). The gap to 16/25 is 0.64, 0.255 and then exactly a quarter of the previous gap at each further label.
- `inverse`: a two-player example of the inverse class, not written out in the paper: states 0 and 1, each with prior 1/2; in state 0, A gains 1, and B gains 1 after A and 1/2 alone; in state 1, A gains -2 alone and -1 after B, and B gains -1; the objective is 1 if both adopt and 0 otherwise. The best value is (6K-9)/(6K-8) for K = 2 to 12.

What it does not check: other games; the general classification of Theorem 5.

Last line of output: `time ...` (the run time).

## check_two_player_prices.py

Command: `python3 -I check_two_player_prices.py` (under a minute).

What it checks: for the `inverse` example above, explicit dual prices that bound its weak chart value by 1 - 1/(100k) for k = 2 to 40; and that the open family of Section 8 has no crossing pair of parallel rows.

What it does not check: the two-player classification in general.

Last line of output: `Open logarithmic control: no crossing parallel pair PASS`.

## check_interleaved_variant.py

Command: `python3 -I check_interleaved_variant.py` (about 20 minutes).

What it checks: a variant of the game that the paper does not treat. In the states F_j with j < l the designated order is D_j, A, C_{j+1}, C_j instead of D_j, A, C_j, C_{j+1}; the schedule interleaves the tiers, the masses are binomial, and xi = 1 - e/(10(m+l+1)). For l = 1 to 8 and five values of m it checks the score claims over designated orders, the cost of outsiders, the weak loss 3e/2, the strict schedule and an independently computed least equilibrium, with loss between 3e/2 and 3e.

What it does not check: the game of the paper for two or more tiers; the lower bound.

Last line of output: `True weak welfare, strict legal schedules and independently computed smallest equilibrium: 40`.

The programs check particular instances. The general statements are proved in the paper.
