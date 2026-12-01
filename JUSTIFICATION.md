# JUSTIFICATION: which route, and why

All numbers below were printed by `lab07_three_routes.ipynb` and are in `results.json`. Unless a sentence says
otherwise, the conditions are: γ = 0.95, score from start stock 5 in the endless shop (`score_policy`), seeds 0 to 9,
Q-learning with the default step rule α = 0.5 / (1 + n / 50) and ε = 0.2 (not changed), sweep with 30 episodes per
level. "Lecture shop" means fee K = 0, "fee shop" means K = 200 tenge per delivery.

## 1. What was held identical

I wrote three functions. `bellman_backup` computes the lookahead Q(s, a) = R(s, a) + γ Σ P(s'│s, a) V(s') as one
matrix product over the next state, with `-inf` on orders that do not fit. `epsilon_greedy` draws a uniformly random
legal order with probability ε and otherwise takes the best legal order, breaking ties at random. `q_update` takes one
step, in place, towards r + γ max over legal a' of Q(s', a'). It always looks ahead, because the cut at 100 days is
truncation. The shop, the drivers, the sweep, the scoring rule and the comparison were supplied in `lab07_core.py`,
which I did not change.

Both checks passed (Parts 2a and 2b, and again in Part 5). `check_bellman_backup` tests V = 0 (lookahead = R), a
constant V (rows of P sum to one, discount applied) and a lumpy V against averages over demand computed day by day.
`check_q_learning` tests the greedy choice at ε = 0, that ε = 1 only draws legal orders and spreads over them, that
ε = 0.2 picks the greedy order 80 to 93 % of the time, and one update to 18.7 that touches no other entry. They do
not test convergence of the whole loop, how ties are broken, or behaviour over many days. The comparison tables are
the test of that.

Each table uses one shop, one γ, one scoring rule, and the same ten seeds for the two random routes
(`compare_strategies` in Parts 3 and 4b; the 4c loop uses `SEEDS` too). The days were not identical. Value iteration
used 0 days (it reads the table), the sweep 33,000 and Q-learning 100,000 in Parts 3 and 4b. Part 4c equalises the
days, except that the sweep needs at least 2,200 days, so at budgets of 1,000 and 3,000 it used 2,200 (more than
Q-learning at 1,000).

## 2. Why each route behaves as it does

### Value iteration: the Bellman optimality operator is a contraction with factor γ

Each sweep shrinks the distance to the optimal V* by a factor of at least γ = 0.95, from any start, so V converges to
the unique fixed point and its greedy policy is optimal. Expectation: a finite number of sweeps, geometric in the
tolerance, and regret 0 by construction. Run: 386 sweeps (25,476 backups of a state and action pair) on the lecture
shop, 0 days, 0.01 s. It defines the optimum (8,460.2 tenge at K = 0; 6,065.5 at K = 200).

Its limits: without `P` and `R` it cannot run at all. If the model is wrong, it is exactly optimal for the wrong
shop. The cost of one sweep grows with states² × actions, so a large state (several products, orders in transit)
makes the table impractical. As γ → 1 the contraction weakens and the number of sweeps grows roughly like
1 / (1 − γ).

### Order-up-to sweep: search inside one policy class, by Monte Carlo

Inventory theory says that with no fixed ordering cost an order-up-to (base stock) rule is optimal, and with a fixed
cost the optimal rule has the (s, S) form: order up to S only when stock has fallen to s or below. Expectation: at
K = 0 the sweep can reach the optimum; at K > 0 it has a floor it cannot go below. Run: at K = 0 value iteration's
policy is "order up to 4 when stock ≤ 3", which *is* the order-up-to rule with level 4, and all ten sweeps picked
level 4: regret 0.0. In Part 4a value iteration's policy changes to an (s, S) rule as soon as K > 0 ("order up to 5
when stock ≤ 2" at K = 50 and 100, "up to 6 when stock ≤ 2" at 200), and the best order-up-to rule falls behind by
54.3, 352.1, 983.3, 1,896.2 and 2,864.5 tenge at K = 50, 100, 200, 300, 400. In 4c the sweep's regret stays at 983.3
from 30,000 days on, because more days cannot fix a wrong policy class.

Its limits: any shop whose optimal rule is not order-up-to (a fee, a minimum order size), and shops where two levels
are close, so noise picks the wrong one. With only 2 or 9 episodes per level (budgets up to 10,000 days) its mean
regret was 1,004.2, worse than its own floor, worst run 1,192.5.

### Q-learning: stochastic approximation of the same Bellman fixed point

Each update is a noisy sample of the backup value iteration computes exactly. It converges to Q* if every legal pair
keeps being tried (ε = 0.2 ensures that) and the step sizes satisfy Σα = ∞, Σα² < ∞ (α / (1 + n / 50) behaves like
1/n, which does). Expectation: regret falls with days, slowly and noisily, and unlike the sweep it has no floor,
because it can represent (s, S) rules. Run at K = 200: mean regret 1,327.5, 392.3, 187.2, 73.7 at 1,000, 3,000,
10,000, 30,000 days; at 100,000 days it was 97.6 (sd 128.9), not lower than at 30,000. That rise is smaller than the
spread (sd 60.0 and 128.9), so I do not read it as a finding (section 5). The noise shows even at 100,000 days on the
lecture shop: seed 0's policy was [4, 4, 2, 2, 0, ...], "irregular", regret 71.8, because orders that are nearly tied
flip the greedy choice.

Its limits: days that are real and expensive (100,000 days ≈ 274 years), a state space too large for a table, and
demand that drifts, because a decaying α stops tracking changes.

## 3. What was measured

Conditions as in the header. Running the notebook top to bottom reproduces every number (everything is seeded; only
sec/run depends on the machine, and the times below are from my Colab run).

### Lecture shop (K = 0), Part 3

Optimum 8,460.2 tenge.

| route | regret mean | score sd | score min to max | days | backups | sec/run |
|---|---|---|---|---|---|---|
| order-up-to sweep | 0.0 | 0.0 | 8,460.2 to 8,460.2 | 33,000 | 0 | 0.69 |
| value iteration | 0.0 | n/a | n/a | 0 | 25,476 | 0.01 |
| Q-learning | 71.8 | 128.0 | 8,029.1 to 8,460.2 | 100,000 | 100,000 | 6.10 |

### Fee shop (K = 200), Part 4b

Optimum 6,065.5 tenge; value iteration's policy: order up to 6 when stock ≤ 2.

| route | regret mean | score sd | score min to max | days | backups | sec/run |
|---|---|---|---|---|---|---|
| order-up-to sweep (level 4, all seeds) | 983.3 | 0.0 | 5,082.2 to 5,082.2 | 33,000 | 0 | 0.68 |
| value iteration | 0.0 | n/a | n/a | 0 | 24,882 | 0.03 |
| Q-learning | 97.6 | 128.9 | 5,649.8 to 6,054.2 | 100,000 | 100,000 | 6.03 |

### Equal days at K = 200, Part 4c

Regret in tenge, ten seeds.

| days | Q-learning mean / sd / max | sweep days used | sweep mean / max |
|---|---|---|---|
| 1,000 | 1,327.5 / 326.0 / 1,770.9 | 2,200 | 1,004.2 / 1,192.5 |
| 3,000 | 392.3 / 254.6 / 755.0 | 2,200 | 1,004.2 / 1,192.5 |
| 10,000 | 187.2 / 211.7 / 714.4 | 9,900 | 1,004.2 / 1,192.5 |
| 30,000 | 73.7 / 60.0 / 193.2 | 29,700 | 983.3 / 983.3 |
| 100,000 | 97.6 / 128.9 / 415.7 | 99,000 | 983.3 / 983.3 |

Q-learning's mean regret is below the sweep's at 3,000 days and above.

### Why K = 200

It equals one unit's margin (500 − 300), so it is a natural size for a delivery fee in this shop. In Part 4a the
best order-up-to rule loses clearly there (983.3 tenge, against 54.3 at K = 50 and 352.1 at K = 100), so the
difference between the routes is far larger than any seed spread, while the scores stay positive. The README also
reports its Q-learning measurements at this fee, so the run can be set beside them.

### Why regret

With a fee the optimum moves (8,460.2 → 6,065.5) and scores can be negative, so a raw score or a percentage cannot
be compared across shops. Regret measures every route against the best possible policy of the same shop, in tenge.

### Why the same seeds

They give common random numbers. Both random routes face the same demand streams, so the demand cannot explain a
difference between them. The spread across the ten seeds says how far one run can be trusted.

## 4. The choice, and what would reverse it

I recommend value iteration for a manager who knows the shop's model, meaning the demand distribution and the
prices and costs (from which `P` and `R` follow). For that manager it is exact (regret 0 on both shops), needs 0 days
of experience and takes 0.01 to 0.03 s (Colab). At K = 200 it beats the order-up-to sweep by 983.3 tenge, a gap the
sweep cannot close with any budget (983.3 at 30,000 and 100,000 days), and beats Q-learning by a mean of 97.6 tenge
after 100,000 days, with a worst seed 415.7 behind. At K = 0 it ties the sweep (both 0.0) and beats Q-learning by a
mean of 71.8.

A manager who knows only the days that have passed pays one real day for each day of experience. Q-learning needed
3,000 days (about 8 years) to beat the sweep on average at K = 200, and 30,000 days (about 82 years) to bring mean
regret under 100 tenge; at 1,000 days (about 3 years) its mean regret was 1,327.5. Neither route that learns from
samples is a realistic option for that manager. My reasoning here, which this lab did not measure: such a manager
does observe the daily demand, so a better plan is to estimate the demand distribution from the past days and run
value iteration on the estimated model.

What would change the choice:

- No model, but a cheap simulator the manager trusts, and an optimal rule that is not order-up-to: Q-learning.
  From 3,000 simulated days on it beat the sweep at K = 200, and 100,000 simulated days took about 6 s per run in
  Colab.
- No fee (K = 0) and a need for a rule people can follow: the order-up-to sweep. It was exactly optimal at K = 0
  (regret 0.0, every seed) and gives "top the shelf up to 4", a rule anyone can apply.
- A state space too large for a table (many products, deliveries in transit): none of the three tabular routes as
  written. This lab does not measure that case.
- A model believed to be wrong or drifting: value iteration loses its advantage, because it is only optimal for the
  model it is given.

## 5. What this comparison cannot settle

- One shop family: one demand distribution, one set of prices, one γ, a score from one start stock (5), and only
  two fees run in full (0 and 200). The ranking may differ for other shops. Part 4a suggests the sweep's loss grows
  with the fee, but for the other fees I computed only the optimum and the best order-up-to rule.
- Ten seeds. The rise of Q-learning's mean regret from 73.7 (30,000 days) to 97.6 (100,000 days) is smaller than the
  spread at either budget (sd 60.0 and 128.9), so I cannot say whether more days helped or hurt there. At K = 0
  Q-learning's regret 71.8 has sd 128.0: the size of its gap is uncertain, though its sign is not, because no policy
  can score above the optimum. The large differences (983.3 for the sweep at K = 200; 392.3 against 1,004.2 at 3,000
  days) are many times the spread, and I treat them as findings.
- Learner settings were not varied. α, its decay constant (50) and ε stayed at the defaults, and ties were broken at
  random. Another setting could change the Q-learning numbers, in particular its budget curve. The sweep's 30
  episodes per level were also fixed.
- Value iteration on an *estimated* model was not tested, and my recommendation for the manager with only past days
  relies on it. I argued for it; I did not measure it.

Next I would run 50 or more seeds for Q-learning at 30,000 and 100,000 days, a small grid over ε and the decay
constant, value iteration on a demand distribution estimated from 100 to 1,000 simulated days and scored on the true
shop, and the full comparison at K = 100 and 300. Until then the claim in section 4 holds firmly for the large gaps
(value iteration and Q-learning over the sweep when there is a fee) and only loosely for the exact size of
Q-learning's regret.

## 6. AI-use declaration

<!-- Edit this section so that it describes what actually happened. -->

I used Claude (Anthropic) in a chat for two things: I asked whether I had printed and reported the results correctly, and I asked it to edit the wording of this document, without changing any numbers. I wrote the three functions and ran the notebook in Colab myself. I can explain each principle cited in section 2 (the contraction argument for value iteration, the convergence conditions for Q-learning, and why the (s, S) form appears with a fixed ordering cost). The numbers above are those my notebook printed.
