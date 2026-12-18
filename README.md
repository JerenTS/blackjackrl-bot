# blackjack rl bot
## FP1
For my final project I will be creating a representation of the game called "Chutes and ladders" using the pygame library for python. After creating this representation I will attempt to train, through the use of reinforcement learing, a bot that is capable of playing the game, at a human level, against a human or another bot. After the training of the bot I plan on creating a visual representation of the game that would allow for a human to either play against the bot or watch the bot play against another bot.
For my minimal coding milestone I plan to at least have the representation of the game, that the bot can train on, completed. 
My first experiment after completing this representation will be seeing how long it takes for the bot to at the very lease be able to finish a game.

## FP 2
In the time between FP1 and FP2 I have come to the understanding that I knew less about chutes and ladders then I originally thought and have pivoted to a more stimulating game: Blackjack (who doesn't love gambling). I feel there is more strategy for the bot to learn as it goes through the motions of the game.

So far I have completed the actual game with some help from AI when i've gotten stuck and it is now playable for a human. Now comes what I think will be the hardest part: making the bot. I don't really know where or how to start this part so I will propably be taking lessons from some forum threads or claude to see how to go about this. 

As far as experiments go I haven't completed any besides playing about 20 hands of the completed game but hopefully I will have trained the bot to be a blackjack master by Saturday night and maybe if I can also figure it out I'll make the current game keep a "real" deck of cards and I'll try and get the bot to learn how to count cards (cheat). Also not entirely sure what that would look like but that is for the future.

As for the poster and and written report I should have that done by Tuesday, if not sooner if I don't choose to pursue the counting cards idea. 

## Reinforcement-learning bot

The headless simulator and a tabular Q-learning trainer live in `bot/`. The
simulator supports `hit` and `stand`, treats aces as 1 or 11, and rewards a
win/loss/tie as +1/-1/0. For a simple first learning problem, it uses an
infinite-deck approximation; the playable game above uses a finite deck.

From the repository root, run the focused environment tests and train the bot:

```bash
python -m unittest discover -s tests
python -m bot.train_q_learning --episodes 100000
```

Training compares the learned policy with a hit/stand basic-strategy baseline
on the same seeded deals. The baseline uses no doubles or splits, matching the
simulator's available actions. Both records and a per-hand head-to-head count
are printed and saved in a uniquely named JSON report under `bot/results/`.
The Q-table is saved to `bot/q_table.json`. Use `--seed` for repeatable runs,
`--evaluation-hands` to change the comparison size, `--output` to choose a
different Q-table path, or `--results-dir` to choose a different results
folder.

## Six-deck environment (v2)

`botv2/blackjack_env.py` provides a separate persistent six-deck shoe, with a
reshuffle after about 75% penetration, dealer hits soft 17, 3:2 blackjack
payout, doubling, and splitting. Split hands are capped at four; split Aces
receive one card and cannot be resplit. Insurance and surrender are omitted.
The observation includes exposed rank counts and cards remaining, but does not
reveal the dealer's hole card before the round ends.

The legal actions (`hit`, `stand`, `double`, `split`) are returned in
`info['legal_actions']`. `reset()` returns `(observation, info)` and `step()`
returns `(observation, reward, terminated, truncated, info)`. Rewards are net
units of the original wager, summed across split hands. Run the v2 tests with:

```bash
python -m unittest discover -s tests -p "test_blackjack_env_v2.py"
```

Train the v2 Q-learning bot and compare it with the rule-matched standard
strategy baseline:

```bash
python -m botv2.train_q_learning --episodes 100000 --evaluation-hands 10000
```

The trainer uses a tabular state abstraction with a Hi-Lo true-count bucket.
It saves the learned Q-table to `botv2/q_table.json` and a uniquely named
comparison report to `botv2/results/`. Evaluation uses paired seeded initial
deals. Change the training seed, hand counts, Q-table path, or results folder
with `--seed`, `--episodes`, `--evaluation-hands`, `--output`, and
`--results-dir`.

## Full-shoe training and evaluation (v3)

`botv3` reuses the v2 six-deck rules and Q-learning state, so the public Hi-Lo
count continues across rounds until the cut-card reshuffle. Its evaluator now
compares complete shoe sessions starting from the same seeded shoe order;
later deals can differ as the policies consume different cards. Bets remain
fixed at one initial unit.

```bash
python -m unittest discover -s tests -p "test_botv3_full_shoes.py"
python -m botv3.train_q_learning --episodes 100000 --evaluation-shoes 250
```

The v3 trainer saves its Q-table to `botv3/q_table.json` and one comparison
report per run under `botv3/results/`. The report includes results per round,
per shoe, and the head-to-head comparison across paired shoe sessions.

## Resumable training (v4)

`botv4` continues updating its saved Q-table on every run. It loads
`botv4/q_table.json` automatically, checkpoints every 25,000 rounds by
default, and stores the cumulative training-round count so exploration keeps
decaying across runs. Initial wagers use a Hi-Lo true-count spread: 1 unit
below +2, 2 at +2, 4 at +3, and 8 at +4 or above. The default maximum is 8
units and can be changed with `--max-bet`; the standard-strategy comparison
continues to flat-bet 1 unit. Full-shoe reports include reward per round,
initial wager units, and reward per initial wager.

The existing v3 Q-table remains usable: unseen wager states are initialized
from their equivalent 1-unit states, then learned separately at their actual
wager size. The count-based betting rule itself is deterministic and is not
learned by Q-learning.

The current v4 checkpoint has been initialized from the existing v3 Q-table,
preserving its 1,000,000 previously trained rounds. Future runs can use the
normal command below to continue from that checkpoint.

```bash
python -m unittest discover -s tests -p "test_botv4_resumable_training.py"
python -m botv4.train_q_learning --episodes 100000 --evaluation-shoes 250
# Optionally cap the spread below 8 units:
python -m botv4.train_q_learning --episodes 100000 --evaluation-shoes 250 --max-bet 4
```

Each run saves a timestamped report under `botv4/results/`. To initialize v4
from an existing v2 or v3 table, provide `--resume-from botv3/q_table.json`;
after that, v4 automatically resumes from its own checkpoint.

## Shared-policy training and held-out evaluation (v5)

V5 removes the initial wager and pending-hand wager amounts from its playing
state, so decisions learned at different bet sizes share the same Q-values.
Round rewards are divided by the initial wager during training. When importing
v4, it collapses wager-specific states and normalizes their values, preferring
the lowest-wager estimate when available. The v4 checkpoint is read-only; v5
saves its own resumable model to `botv5/q_table.json`.

The six-deck basic strategy guides 75% of epsilon-exploration actions and
breaks greedy ties; learned Q-values take precedence when they differ.
Evaluation uses separate seeded shoes not used in training, pairs both policies
on the same starting shoe orders, and reports 95% confidence intervals for
shoe-level returns and the maximum losing-round streak observed in any shoe.
At least two evaluation shoes are required for confidence intervals. V5 uses
a 4-unit maximum bet by default.

```bash
python -m unittest discover -s tests -p "test_botv5.py"
python -m botv5.train_q_learning --episodes 100000 --evaluation-shoes 1000 --max-bet 4
```

V5 automatically imports `botv4/q_table.json` the first time, then resumes
from its own checkpoint on later runs. Use `--fresh` to start with an empty
table, or `--resume-from PATH` to migrate a different v4-format checkpoint.
For current results and follow-up recommendations, see the
[v5 findings note](./botv5/findings.md).
