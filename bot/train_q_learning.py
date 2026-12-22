# Written with copilot

"""Train and evaluate a tabular Q-learning blackjack player."""

import argparse
import json
import random
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from bot.blackjack_env import ACTIONS, HIT, STAND, Action, BlackjackEnv, Observation

QTable = dict[Observation, list[float]]
Metrics = dict[str, int | float]
Comparison = dict[str, int]


def train(
    env: BlackjackEnv,
    episodes: int,
    seed: int | None = None,
    learning_rate: float = 0.1,
    discount: float = 0.95,
    min_epsilon: float = 0.05,
) -> QTable:
    """Learn action values with epsilon-greedy, one-step Q-learning."""
    if episodes <= 0:
        raise ValueError('episodes must be greater than zero')

    rng = random.Random(seed)
    q_table: QTable = {}

    for episode in range(episodes):
        epsilon = max(min_epsilon, 1.0 - episode / episodes)
        observation = env.reset()
        done = False

        while not done:
            values = q_table.setdefault(observation, [0.0, 0.0])
            if rng.random() < epsilon:
                action_index = rng.randrange(len(ACTIONS))
            else:
                action_index = _best_action_index(values)
            action = ACTIONS[action_index]

            next_observation, reward, done = env.step(action)
            next_values = q_table.setdefault(next_observation, [0.0, 0.0])
            future_value = 0.0 if done else max(next_values)
            target = reward + discount * future_value
            values[action_index] += learning_rate * (target - values[action_index])
            observation = next_observation

    return q_table


def basic_strategy_action(observation: Observation) -> Action:
    """Choose hit or stand using a basic-strategy chart without doubles/splits."""
    player_total, dealer_upcard, usable_ace = observation

    if usable_ace:
        if player_total >= 19:
            return STAND
        if player_total == 18 and 2 <= dealer_upcard <= 8:
            return STAND
        return HIT

    if player_total >= 17:
        return STAND
    if 13 <= player_total <= 16 and 2 <= dealer_upcard <= 6:
        return STAND
    if player_total == 12 and 4 <= dealer_upcard <= 6:
        return STAND
    return HIT


def evaluate_same_hands(
    q_table: QTable, hands: int, seed: int
) -> tuple[Metrics, Metrics, Comparison]:
    """Compare both policies on identical seeded deals and draw streams."""
    if hands <= 0:
        raise ValueError('hands must be greater than zero')

    q_learning = _empty_metrics()
    basic_strategy = _empty_metrics()
    comparison = {
        'q_learning_better_hands': 0,
        'basic_strategy_better_hands': 0,
        'equal_hands': 0,
    }

    for hand_number in range(hands):
        hand_seed = seed + hand_number
        q_reward = _play_hand(
            BlackjackEnv(seed=hand_seed),
            lambda observation: _q_learning_action(q_table, observation),
        )
        basic_reward = _play_hand(
            BlackjackEnv(seed=hand_seed), basic_strategy_action
        )
        _record_reward(q_learning, q_reward)
        _record_reward(basic_strategy, basic_reward)

        if q_reward > basic_reward:
            comparison['q_learning_better_hands'] += 1
        elif q_reward < basic_reward:
            comparison['basic_strategy_better_hands'] += 1
        else:
            comparison['equal_hands'] += 1

    return (
        _finalize_metrics(q_learning, hands),
        _finalize_metrics(basic_strategy, hands),
        comparison,
    )


def _play_hand(
    env: BlackjackEnv, choose_action: Callable[[Observation], Action]
) -> float:
    observation = env.reset()
    done = False
    reward = 0.0
    while not done:
        action = choose_action(observation)
        observation, reward, done = env.step(action)
    return reward


def _q_learning_action(q_table: QTable, observation: Observation) -> Action:
    values = q_table.get(observation, [0.0, 0.0])
    return ACTIONS[_best_action_index(values)]


def _empty_metrics() -> dict[str, int]:
    return {'wins': 0, 'losses': 0, 'ties': 0}


def _record_reward(metrics: dict[str, int], reward: float) -> None:
    if reward > 0:
        metrics['wins'] += 1
    elif reward < 0:
        metrics['losses'] += 1
    else:
        metrics['ties'] += 1


def _finalize_metrics(metrics: dict[str, int], hands: int) -> Metrics:
    return {
        **metrics,
        'win_rate': metrics['wins'] / hands,
        'loss_rate': metrics['losses'] / hands,
        'tie_rate': metrics['ties'] / hands,
        'average_reward_per_hand': (metrics['wins'] - metrics['losses']) / hands,
    }


def save_q_table(q_table: QTable, path: Path) -> None:
    """Write learned action values to a portable JSON file."""
    entries = [
        {
            'state': list(state),
            'hit': values[0],
            'stand': values[1],
        }
        for state, values in sorted(q_table.items())
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries, indent=2) + '\n', encoding='utf-8')


def save_results(results: dict[str, object], directory: Path) -> Path:
    """Save one run's metrics to a uniquely named JSON file."""
    directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    path = directory / f'training_{timestamp}_{uuid4().hex[:8]}.json'
    path.write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
    return path


def _best_action_index(values: list[float]) -> int:
    # Prefer standing when the values are tied, including for unseen states.
    return 0 if values[0] > values[1] else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', type=int, default=100_000)
    parser.add_argument('--evaluation-hands', type=int, default=10_000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument(
        '--output',
        type=Path,
        default=Path(__file__).with_name('q_table.json'),
    )
    parser.add_argument(
        '--results-dir',
        type=Path,
        default=Path(__file__).with_name('results'),
    )
    args = parser.parse_args()

    q_table = train(BlackjackEnv(seed=args.seed), args.episodes, seed=args.seed)
    q_learning, basic_strategy, comparison = evaluate_same_hands(
        q_table, args.evaluation_hands, seed=args.seed + 1
    )
    save_q_table(q_table, args.output)

    results = {
        'trained_at_utc': datetime.now(timezone.utc).isoformat(),
        'episodes': args.episodes,
        'evaluation_hands': args.evaluation_hands,
        'seed': args.seed,
        'evaluation': {
            'q_learning': q_learning,
            'basic_strategy': basic_strategy,
            'paired_comparison': comparison,
        },
    }
    results_path = save_results(results, args.results_dir)

    print(f'Trained for {args.episodes:,} hands.')
    print(f'Paired evaluation on {args.evaluation_hands:,} seeded hands:')
    for label, metrics in (
        ('Q-learning', q_learning),
        ('Basic strategy', basic_strategy),
    ):
        print(
            f'{label}: {metrics["wins"]:,} wins, {metrics["losses"]:,} losses, '
            f'{metrics["ties"]:,} ties ({metrics["win_rate"]:.1%} win rate, '
            f'{metrics["average_reward_per_hand"]:.3f} average reward per hand).'
        )
    print(
        'Head-to-head by hand: '
        f'Q-learning better {comparison["q_learning_better_hands"]:,}, '
        f'basic strategy better {comparison["basic_strategy_better_hands"]:,}, '
        f'equal {comparison["equal_hands"]:,}.'
    )
    print(f'Saved Q-table to {args.output}.')
    print(f'Saved run results to {results_path}.')


if __name__ == '__main__':
    main()
