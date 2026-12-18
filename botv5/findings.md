# V5 Q-learning findings

Updated: 2026-12-18

## Summary

The latest evaluation shows v5 is consistently worse than the basic-strategy
baseline. The primary problem is the learned playing policy, not just the
count-based bet spread. More training improved the paired result slightly, but
did not close the gap.

## Saved 1,000-shoe evaluations

Both reports used evaluation seed `1000000000` and the same 1,000 paired shoes.
The first run migrated `botv4/q_table.json`; the second resumed the v5 table.
Returns below are net reward per initial wager, and the intervals are the
reported 95% confidence intervals.

| V5 training total | Q-learning | Standard strategy | Paired difference (Q - standard) |
| ---: | ---: | ---: | ---: |
| 100,000 rounds | -5.31% [-6.61%, -4.21%] | -1.12% [-2.13%, +0.02%] | -4.35 pp [-5.65, -3.06] |
| 10,100,000 rounds | -4.90% [-6.04%, -3.89%] | -1.12% [-2.13%, +0.02%] | -3.91 pp [-5.12, -2.70] |

The paired-difference intervals exclude zero in both runs, so the gap is not
well explained by random variation across these shoes. The later result is
better by about 0.44 percentage points, but remains clearly below the
baseline.

Reports:

- [100,000-round report](./results/training_20261218T052403.844223Z_786ba011.json)
- [10,100,000-round report](./results/training_20261218T054843.487995Z_fc5a3c86.json)

## Playing policy versus betting

A one-off diagnostic on the same 1,000 shoes separated the Q action policy
from the count-based betting rule:

| Playing actions | Initial betting | Return per initial wager | Paired difference vs. flat basic strategy |
| --- | --- | ---: | ---: |
| Learned Q policy | Flat 1 unit | -5.68% | -4.58 pp [-5.70, -3.46] |
| Learned Q policy | Hi-Lo spread, capped at 4 | -4.90% | -3.91 pp [-5.18, -2.76] |
| Basic strategy | Flat 1 unit | -1.12% | Baseline |
| Basic strategy | Hi-Lo spread, capped at 4 | -0.55% | +0.46 pp [-0.03, +0.96] |

The basic-strategy actions with the same count betting performed close to the
flat-bet baseline; its paired interval includes zero. The learned actions
remained substantially worse with either betting approach. This points to
poor learned action values as the main issue, rather than the bet spread.

## Likely causes

These are hypotheses supported by the results, not individually proven causes:

- The saved v5 table has about 216,000 states. State visits are highly
  uneven, and pending split-hand card details increase the number of rare
  state combinations.
- The basic-strategy prior guides some exploration and breaks Q-value ties, but
  it does not prevent an unreliable, non-tied Q-value from overriding the
  baseline.
- The tabular learner uses a constant learning rate and does not save
  state-action visit counts or estimate action-value uncertainty. Its
  max-over-actions bootstrap can also overvalue noisy actions.
- V5 was initialized from the v4 table. That is useful for retaining prior
  learning, but it can also carry forward inaccurate action values.

The saved reports show more training alone has not solved the problem. Avoid
assuming that increasing episodes or the bet cap will make the policy better.

## Recommended next steps

1. Compare a fresh v5 run (`--fresh`) against a v4-migrated run using identical
   training settings. This will test whether inherited values are a major
   source of the poor policy.
2. Track per-state/action visit counts and uncertainty. Keep basic strategy as
   the fallback where evidence is weak; allow a learned action to replace it
   only when its estimated advantage has adequate support.
3. Reduce state sparsity, especially the exact pending-hand card tuples, while
   preserving information needed for split decisions and count awareness.
4. Evaluate each candidate on the same paired shoes during development, but
   reserve a new seed set for the final comparison. Reusing the current
   evaluation seed repeatedly can overfit decisions to that holdout.

## Reproduction

Run the v5 tests:

```bash
python -m unittest discover -s tests -p "test_botv5.py"
```

The normal training command resumes the current v5 model. To test a fresh
model without overwriting it, choose a separate output and results directory:

```bash
python -m botv5.train_q_learning --fresh --episodes 10000000 --evaluation-shoes 1000 --max-bet 4 --output botv5/q_table_fresh.json --results-dir botv5/results_fresh
```

This command trains and writes files; it is not an evaluation-only command.
