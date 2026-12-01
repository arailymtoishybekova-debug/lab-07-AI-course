# DECOMPOSITION — the task in named parts, before any code

**The task.** Given the shop, obtain an ordering policy by each of three routes (order-up-to sweep, value
iteration, Q-learning), score all three by one rule, see what changes when one condition of the shop changes,
and recommend one route in writing.

## 1. The subproblems

I split the task into a fixed frame that every route shares (S1), the three routes (S2 to S4, two of them split
further into parts that can be tested on their own), the experiments that use the routes (S5 to S7) and the
write-up (S8).

| | Subproblem | What it does | Boundary: what it does **not** do |
|---|---|---|---|
| S1 | Shop and scoring rule | Defines the shop (states 0..10, legal orders, daily reward, optional delivery fee K), its exact model `P`, `R`, and the one scoring rule: exact expected discounted return from stock 5, endless shop, γ = 0.95. | Does not choose a policy. Supplied; I only use it. |
| S2 | Order-up-to sweep | Simulates every level S = 0..10 for a number of 100-day episodes and keeps the level with the best mean simulated return. | Never reads `P` or `R`; never considers a policy outside "top up to S". |
| S3a | Bellman backup | Turns a value vector V into the one-step lookahead Q(s, a) = R(s, a) + γ Σ P(s'│s, a) V(s'). | Does not iterate, stop or pick a policy. |
| S3b | Value-iteration driver | Repeats S3a, sets V(s) = max over legal a, stops when V moves by less than a tolerance, returns the greedy policy. | Does not compute the lookahead itself. Supplied. |
| S4a | ε-greedy choice | Given Q and a stock, returns a legal order: random with probability ε, otherwise the best-looking one. | Does not learn. |
| S4b | Q-learning update | Moves one entry Q(s, a) towards r + γ max Q(s', ·) by the step size it is given. | Does not choose actions, decay α or touch other entries. |
| S4c | Experience loop | Lives the days: S4a → shop → S4b, resets at the 100-day calendar cut, returns the greedy policy. | Never reads `P` or `R`. Supplied. |
| S5 | Fair comparison | Runs S2, S3, S4 on one shop and one γ, repeats the random routes over the same ten seeds, reports score spread, regret and cost (days, backups, seconds). | Does not interpret the numbers. |
| S6 | Change one condition | Measures how far the best order-up-to rule is from the optimum for several fees, chooses one fee K > 0, reruns S5 there. | Changes only the fee; everything else as in S5. |
| S7 | Budget study | Gives S2 and S4 the same number of days (1,000 to 100,000) at fee K and compares regret. | Does not include S3, which uses no days. |
| S8 | Report | Writes `results.json` and the written choice, using only numbers the notebook printed. | Computes nothing new. |

**Completeness and overlap.** A reader can check completeness by mapping each thing the README asks for to one
row: the two functions to write (S3a, S4a, S4b), the side-by-side table (S5), the fee table and the chosen fee
(S6), the equal-budget table (S7), `results.json` and the two written documents (S8). Every deliverable lands in
exactly one row. The only shared piece is S1, and it is shared on purpose: it is used by all routes and changed by
none of them, which is what makes the comparison fair.

**Could the set be smaller?** S3a and S3b could be one function, and so could S4a and S4b. I keep them apart
because each part has its own check (`check_bellman_backup`, `check_q_learning`) and its own failure: a wrong axis
in the sum is a different bug from a wrong stopping rule. S6 and S7 could be merged as "Part 4", but they answer
different questions: S6 asks whether the sweep's policy class can reach the optimum at all, S7 asks what a budget
of days buys.

## 2. Inputs, outputs and data flow

| | Input | Output |
|---|---|---|
| S1 | `ShopParams` (capacity 10, prices, demand probabilities, start stock 5, fee K ≥ 0) | `p_next` (actions × states × states) = (11, 11, 11); `reward`, `mask` (states × actions) = (11, 11); `score_policy(policy) → float` (tenge) |
| S2 | shop, γ, episodes per level, seed | one order-up-to policy (11 × 11 table), days used = 11 × episodes × 100 |
| S3a | `p_next`, `reward`, `mask`, `v` (11,), γ | `q` (11, 11), `-inf` where the order does not fit |
| S3b | shop, γ, S3a, tolerance 1e-6 | greedy policy, number of sweeps, backups = sweeps × legal pairs |
| S4a | `q` (11, 11), state (int), ε, `mask`, random generator | order (int), always legal |
| S4b | `q`, s, a, r (float), s', α, γ, `mask` | nothing; `q[s, a]` changed in place |
| S4c | shop, γ, days, seed, S4a, S4b, α, half-life, ε | greedy policy, days = backups = budget |
| S5 | shop, γ, ten seeds, S2 to S4 settings | per route: score mean, sd, min, max, regret, days, backups, seconds |
| S6 | fees (0 to 400) and S3 | regret of the best order-up-to rule per fee, chosen K, S5 rerun at K |
| S7 | shop at K, budgets, seeds | per budget: regret mean, sd, max for S4; regret mean, max and days actually used for S2 |
| S8 | the outputs of S5 to S7 | `results.json`, `JUSTIFICATION.md` |

**Data flow.**

1. S1 builds the shop; S1's `P`, `R`, `mask` go to S3a.
2. S3b iterates S3a → optimal policy → S1 scores it → **optimum**. Regret needs the optimum, so S3 runs first in every comparison.
3. S2 (simulation only) and S4c (S4a + S4b, samples only) each return a policy → S1 scores it.
4. S5 collects scores, computes regret = optimum − score, and the spread across seeds.
5. S6 reuses S3 and S5 with fee K; S7 reuses S2 and S4 at the same K and the optimum from S6.
6. S8 reads the numbers from S5 to S7.

**Wrong inputs and unusable results.** S3a must return shape (11, 11) with finite values on legal pairs; S3b
raises an error on a wrong shape or a non-finite legal value, and raises if V has not settled after the sweep limit
(non-convergence is reported, never silently accepted). S4a must never return an order that does not fit; the shop
itself raises an error on an illegal order, so the bug surfaces on the first day. Every policy goes through the
policy-table validator, which rejects weight on an illegal order. S2 needs at least two episodes per level, so at
small budgets it uses more days than given, and S7 must report the days it actually used.

## 3. Constraints, assumptions and the reason for the split

**Constraints.** numpy only. One γ (0.95), one start stock (5), one scoring rule and the same ten seeds for all
routes (S5 to S7). S2 may simulate but never read `P` or `R`; S4 may only see (s, a, r, s'); only S3 may read the
model. The score must have no simulation noise, so that differences between routes come from the routes. Every
number in S8 must come from the notebook.

**Assumptions.**

- The model `P`, `R` is the true shop (matters for S3 and for the scoring rule in S1: "optimum" means optimum for this model).
- Stock on the shelf is a Markov state: lead time zero, lost sales (matters for S3 and S4, both rely on it).
- The 100-day calendar cut is truncation, not termination, so S4b always looks ahead.
- Ten seeds are enough to see the spread of S2 and S4 (matters for S5 to S7).
- The default step-size rule and ε are reasonable without further tuning (matters for S4 and S7).

**Why this split.** It follows what each route is allowed to know: simulation only (S2), the model (S3), samples
only (S4). That is exactly the axis the task asks me to compare, so keeping it as the boundary of the subproblems
keeps information from leaking between routes.

**An alternative I rejected:** splitting by notebook part (Part 1, Part 2a, ..., Part 5). It mixes the routes with
the experiments: the sweep would appear in Parts 1, 3, 4a, 4b and 4c, and the same scoring and seeding logic
would be described five times. A bug in one route would not have one home. Splitting by route and then by
experiment gives each piece one place and one test.

**The assumption that would hurt most if wrong:** that `P` and `R` describe the real shop. Value iteration and the
scoring rule both use them, so if the real demand differs, the "optimum" is the optimum of the wrong shop, and the
whole regret scale shifts. Only Q-learning, which learns from days, would not depend on it.
