# Experiments

One file per experiment of the report. Run one with

```bash
python run_experiments.py experiments/E1_learner_vs_fixed.json
```

Each file sets how many seeds to run (`runs`) and how many initial episodes to leave out of the final means (`warmup`). Unless written otherwise, every experiment uses:

- 3,000 episodes of 200 ticks;
- ε decay 0.998, so ε reaches its minimum around episode 2,300 (hence `warmup` 2300: the means only use the episodes where the learners have stopped exploring);
- seed 0, so `runs` 5 uses seeds 0 to 4;
- every other parameter at its default (α = 0.1, γ = 0.9, memory reset every episode, LearnerExt memory 3, one Q-table per partner).

Each experiment changes one thing compared with its reference. One run takes from one to a few minutes.

| File | Question | Runs |
|---|---|---|
| `E1_learner_vs_fixed` | Does the learner find the best response to each fixed strategy? | 10 |
| `E2_memory_length` | Does remembering 2 to 5 games help? | 5 |
| `E2_memory_length_6000_episodes` | Is a longer memory only slower, or does it learn something different? | 3 |
| `E3_discount_factor` | How far ahead must the learner look to cooperate? | 5 |
| `E4_learning_rate` | How fast must the learner update its values? | 5 |
| `E5_learners_only` | Can cooperation emerge when learners only meet learners? | 5 |
| `E5_learners_only_10000_episodes` | Does cooperation among learners settle, and where? | 3 |
| `E6_grid_density` | Does a denser grid favour reciprocity? | 5 |
| `E7_share_of_defectors` | How many Defectors can a population absorb? | 5 |
| `E8a_shared_table_fixed` | With one Q-table for all partners, does learning transfer? | 5 |
| `E8b_shared_table_mixed` | And in a mixed population? | 5 |
| `E8c_shared_table_learners` | And among learners alone? | 3 |
| `E8d_teachers` | How many TitForTat do learners with one table need to cooperate? | 3 |

## E1 · Learner against fixed strategies

10 Learners against 50 agents of a single strategy, on a 10×10 grid (60% full, so the same partners meet often). The last experiment has 60 Learners alone.

| Opponent | Best response | Why |
|---|---|---|
| Cooperator | D | 5 instead of 3, and the Cooperator never retaliates |
| Defector | D | 1 instead of 0 |
| TitForTat | C | a defection earns 5 once and then only 1s; with γ = 0.9 cooperating is worth more |
| Unforgiving | C | a single defection is punished for the rest of the episode |
| Learners only | open question | do learners that learn from each other end up cooperating? |

## E2 · Memory length

E1 repeated with LearnerExt and a memory of 2, 3, 4 and 5 games (20 experiments). Memory 1 is E1 itself: a LearnerExt with memory 1 is exactly the Learner. The states per partner grow from 5 to 21, 85, 341 and 1,365, so each one is visited less often. It is the longest file (about an hour per seed).

`E2_memory_length_6000_episodes` gives every memory length twice the time: memory 1 to 5 against TitForTat and Unforgiving, 6,000 episodes, ε decay 0.999 (minimum around episode 4,600, hence `warmup` 4600). If cooperation at memory 2–5 approaches that of memory 1, the drop in E2 was slow learning; if not, the longer state leads to a different policy.

## E3 · Discount factor γ

γ = 0, 0.5, 0.9 and 0.99, first with 10 Learners against 50 TitForTat, then with 10 agents of every strategy on a 15×15 grid. With γ = 0 the learner only sees the immediate payoff and should always defect.

## E4 · Learning rate α

α = 0.05, 0.1 and 0.3, first with 10 Learners against 50 TitForTat, then with 60 Learners alone. α = 0.1 is the reference and reproduces E1.

## E5 · Learners only

60 Learners alone. In E1 cooperation first falls from 50% to about 8% while they explore, then rises again once ε is at its minimum. The hypothesis: exploratory defections break every cooperative sequence. Five variants of the reference:

| Variant | Question |
|---|---|
| 6,000 episodes | Does cooperation keep rising, level off, or fall back? |
| γ = 0.99 | Does valuing the future more help? |
| ε decay 0.99 (minimum around episode 460) | If the hypothesis is right, the rise starts much earlier |
| ε decay 0.995 (minimum around episode 920) | Same, in between |
| Memory kept across episodes | Do lasting relationships help? |

`E5_learners_only_10000_episodes` runs the reference for 10,000 episodes. Here the curves matter more than the final means: look at `coop_ratio_Learner` in `episodes.csv`.

## E6 · Grid density

10 agents of every strategy on grids from 10×10 (60% full) to 50×50 (2% full). On denser grids agents meet the same partners more often, which should favour TitForTat and Unforgiving over Defectors. Look also at the games per agent.

## E7 · Share of Defectors

10 agents of every strategy on a 15×15 grid plus 0, 10, 30 and 60 Defectors: above which share does cooperation collapse? Then two invasions: 2 Defectors among 58 TitForTat, and 2 Defectors among 58 Cooperators.

## E8 · One Q-table for all partners

With `shared_table` a learner keeps a single Q-table instead of one per partner; the state is unchanged.

- **E8a**, 10 Learners against 50 agents of one strategy, with one table. Against TitForTat and Unforgiving also with a fast ε decay (0.99), with and without the shared table: with little exploration, does only the shared table still find cooperation?
- **E8b**, 10 agents of every strategy on the 10×10 grid: one table per partner (the reference, as "Grid 10x10" of E6), then one table with LearnerExt memory 2 and 3.
- **E8c**, 60 Learners with one table for 6,000 episodes, to compare with the 6,000-episode run of E5.
- **E8d**, 60 agents on the 10×10 grid: k TitForTat and 60 − k Learners, k = 0, 3, 6, 12 and 20, with one table and with one table per partner. The measure is the learners' cooperation **with other learners**, in `pairs.csv` (rows where both `strategy` and `partner_strategy` are Learner). A sharp threshold in k would be an effect of the population, not of a single pair.
