# The Value of Private Message Capacity: Algebraic Criteria and a Hierarchy of Rates

Tohid Atashbar. Version v1.0, 11 December 2026. Not yet peer reviewed.

Archived on Zenodo: https://doi.org/10.5281/zenodo.25105799 (all versions). Version 1.0: https://doi.org/10.5281/zenodo.25105800 .

## What this is

A paper (`paper/message_capacity.pdf`, with its LaTeX source `paper/message_capacity.tex`) and the programs that
check its game, its constructions and its worked examples, with their saved outputs.

- `paper/`: the paper and its source.
- `code/`: nine Python programs and `README.md`, which describes every program.
- `code/outputs/`: the saved output of each program.

## The question

A designer sends private, correlated messages to the players of a binary-action supermodular game and is judged
by the smallest equilibrium. Morris, Oyama and Takahashi (2024) characterize what can be approached in this way
with type spaces of unbounded size and leave the number of types as a separate question. The paper asks how fast
the designer's best payoff improves as the number K of messages per player grows, and how this compares with
approximating one fixed target law.

## What is in the paper

1. A hierarchy of power rates (Theorem 1). For every d >= 2 there is a fixed game with 2d players, 3d+1 equally
   likely states and an objective that is strictly increasing in adoption in every state, in which the gap between
   the best payoff with K messages per player and its supremum lies between c_d K^(-d) and C_d K^(-d), with
   explicit constants. No finite experiment attains the supremum. The lower bound holds for every finite joint
   signal structure and rests on cut inequalities (Lemma 1); the upper bound is an explicit experiment with strict
   incentives.
2. Value and fixed targets differ (Proposition 1). In the same games every fixed optimal target law needs order
   1/eps messages per player for total variation error eps.
3. A logarithmic certificate (Theorem 2). If a polynomial matrix built from an ordered lift of the target has a
   kernel vector equal to one at X = 1 (for example, if the matrix at X = 1 has full row rank), order log(1/eps)
   messages suffice. A repair lemma (Lemma 2) makes the scheme strict without a dominance state.
4. Logarithmic budgets are generic (Theorem 3). Outside a finite union of proper algebraic sets of payoff tables,
   every limiting law at a fixed prior is reached within eps with C log(1/eps) messages, C not depending on the
   law. On an open set of two-player games this order is needed for the value.
5. Fixed offset schedules (Theorem 4). For a fixed ordered lift with fixed offsets, a local Smith form gives the
   exact order N^(-d_0) of the smallest incentive deficit with N starting positions.
6. Two players (Theorem 5). For an objective that is the minimum of finitely many affine functions, the value gap
   is eventually zero, geometric in K, or of order 1/K, and nothing else; the same holds for approximating a fixed
   limiting law.

## What is known and is used as such

- Morris, Oyama and Takahashi (2024) characterize smallest-equilibrium implementation by sequential obedience; the
  paper uses that logic. Their Section 6.5 raises the number of types as a question, and their supplement (Section
  B.2.4) notes a finite version of their construction with a uniform offset, which is in substance the uniform
  shift behind the 1/eps bound for a fixed target.
- The two companion texts (Atashbar 2026, "How Many Private Messages Does Coordination Require?" and "When Do
  Finitely Many Private Messages Suffice?") give the 1/eps bound for every limiting law and a fixed target for
  which it is needed. The paper quotes from the second that infinite type spaces do not raise the value.
- The reachability criterion for continuous Petri nets of Fraca and Haddad (2015) is used in the two-player proof.
  The paper proves the form of Rado's (1942) independence theorem that it uses.
- Li, Song and Zhao (2023) find the optimal policy with at most K signals in a regime-change game with a continuum
  of agents; Aybas and Turkel (2026) study the value of coarse communication with one receiver.

## Limits

- Binary actions, finite supermodular games, finitely many messages.
- The hierarchy is an existence result, one game for each d; by Theorem 3 the power rates occur only on an
  exceptional set of payoff tables.
- Theorem 4 concerns a fixed ordered lift with fixed offsets, not unrestricted experiments.
- In the two-player proof the uniformity of the constants over the first and last ranks of a chart is not written
  out. The polynomial-time tests are proved but not implemented.
- Several checks of Sections 8 to 10 are floating-point linear programs; they are evidence, not proof.
- The checks share the limits of AI-assisted checking. The results have not yet been peer reviewed.

## How to check

The programs need Python 3 and use only the standard library and exact rational arithmetic
(`check_small_cap_lp.py` also uses scipy, if it is installed, to screen activation orders for K = 3). Run every
command from the folder `code/`:

- `python3 -I check_game_and_ordered_lp.py 3` (about 3 minutes): the game for d = 2, 3 and the exact linear
  program over ordered outcomes, with optimum 4p.
- `python3 -I check_hierarchy_construction.py` (about 2 minutes): the score table for d = 2, 3 and the weak and
  strict experiments of Section 5 for d = 2 to 5.
- `python3 -I check_construction.py` (about 20 seconds): the same experiments built separately for d = 2, 3.
- `python3 -I check_small_cap_lp.py 2` (about 50 minutes): for d = 2, the best payoff with two messages per player
  under weak incentive inequalities, over all activation orders.
- `python3 -I check_algebra_controls.py` (under 30 seconds) and `python3 -I check_algebra_examples.py` (about 2
  minutes): the example of Section 9 and the open family of Section 8.
- `python3 -I check_two_player_small_cap.py openlog 10 4` and `python3 -I check_two_player_small_cap.py inverse 12 4`
  (about 4 minutes together): exact best values with small alphabets for the open family and for a two-player
  example of the inverse class.
- `python3 -I check_two_player_prices.py` (under a minute): explicit dual prices for that example.
- `python3 -I check_interleaved_variant.py` (about 20 minutes): a variant of the game that the paper does not treat.

`code/README.md` says what each program checks and what it does not check. The saved outputs are in
`code/outputs/`.

To build the paper, run `pdflatex message_capacity.tex` three times in `paper/`. The reference list is written out
in the source, so no bibliography program is needed.

## How this work was carried out

The modeling work in this paper was carried out by the author with the use of two AI systems, Astra 6.2 (OpenAI)
and Claude Fable 5.2 (Anthropic), inside his own AI modeling tool, Economic Modeling Studio ("The Studio"),
https://github.com/tatashbar/Economic-Modeling-Studio, under the author's direction and step-by-step guidance;
the results, their proofs, the first programs and the first draft were obtained mainly with Astra 6.2; Claude
Fable 5.2 was used for separate checks and for the corrections that came out of them. See the section of that
name in the paper. The author has read the statements of the results and followed the overall structure of the proofs, but has not checked every argument line by line. The line-by-line verification was delegated to a second AI system, Claude Fable 5.2, which checked the arguments separately and corrected them where needed. The author is responsible for the content and for any errors.

The views expressed are those of the author and do not necessarily represent the views of the IMF, its Executive
Board, or IMF management.

## Licence

Paper, saved outputs and text: CC BY 4.0. Programs: MIT License. See `LICENSE`.

> This repository is part of my **experiments** with [my AI Studio](https://github.com/tatashbar/Economic-Modeling-Studio), using different AI models ([summary of all repositories](https://github.com/tatashbar/tatashbar/blob/main/REPOSITORIES.md)). I choose each problem, suggest how to attack it, and guide the work step by step. I follow the main reasoning, and accept it, reject it, or suggest another way. I usually do not read every line of the texts or the code, except in specific cases. So if you ask me later about a specific line, I will most probably need to go back and read it to refresh my memory. Any errors are mine. The results are not yet peer reviewed.
