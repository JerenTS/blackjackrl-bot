# Written with copilot
"""Resume Q-learning from checkpoints and evaluate over complete shoe sessions."""

import argparse
import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from botv2.blackjack_env import BlackjackEnv, BettingObservation
from botv2.blackjack_env import Action
from botv2.train_q_learning import QTable, save_results, train
from botv3.train_q_learning import evaluate_full_shoes

CHECKPOINT_FORMAT_VERSION = 1
VALID_ACTIONS = {'hit', 'stand', 'double', 'split'}


def choose_count_bet(observation: BettingObservation, max_bet: int = 8) -> int:
    """Use a capped 1-2-4-8 unit Hi-Lo spread before each round."""
    if max_bet < 1:
        raise ValueError('max_bet must be at least one unit')

    true_count = observation.true_count
    if true_count >= 4:
        suggested_bet = 8
    elif true_count == 3:
        suggested_bet = 4
    elif true_count == 2:
        suggested_bet = 2
    else:
        suggested_bet = 1
    return min(suggested_bet, max_bet)


def load_checkpoint(path: Path) -> tuple[QTable, int]:
    """Load a v4 checkpoint or a legacy v2/v3 Q-table JSON file."""
    if not path.exists():
        return {}, 0

    data = json.loads(path.read_text(encoding='utf-8'))
    if isinstance(data, list):
        entries = data
        episodes_trained = 0
    elif isinstance(data, dict):
        if data.get('format_version') != CHECKPOINT_FORMAT_VERSION:
            raise ValueError(f'Unsupported Q-table format in {path}.')
        episodes_trained = data.get('episodes_trained')
        entries = data.get('q_table')
        if (
            not isinstance(episodes_trained, int)
            or isinstance(episodes_trained, bool)
            or episodes_trained < 0
        ):
            raise ValueError(f'Invalid episodes_trained value in {path}.')
    else:
        raise ValueError(f'Invalid Q-table data in {path}.')

    if not isinstance(entries, list):
        raise ValueError(f'Invalid Q-table entries in {path}.')

    q_table: QTable = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError(f'Invalid Q-table entry in {path}.')
        raw_state = entry.get('state')
        action_values = entry.get('action_values')
        if not isinstance(raw_state, list) or not isinstance(action_values, dict):
            raise ValueError(f'Invalid state or action values in {path}.')

        state = tuple(_freeze(value, path) for value in raw_state)
        if state in q_table:
            raise ValueError(f'Duplicate state in Q-table {path}.')

        q_values: dict[Action, float] = {}
        for action, value in action_values.items():
            if action not in VALID_ACTIONS:
                raise ValueError(f'Invalid action {action!r} in Q-table {path}.')
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
            ):
                raise ValueError(f'Invalid Q-value for {action!r} in {path}.')
            q_values[action] = float(value)  # type: ignore[literal-required]
        q_table[state] = q_values

    return q_table, episodes_trained


def _freeze(value: object, path: Path) -> object:
    if isinstance(value, list):
        return tuple(_freeze(item, path) for item in value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise ValueError(f'Unsupported value in Q-table {path}.')


def save_checkpoint(q_table: QTable, episodes_trained: int, path: Path) -> None:
    """Atomically save the Q-table and cumulative training count."""
    if episodes_trained < 0:
        raise ValueError('episodes_trained must not be negative')

    entries = [
        {'state': state, 'action_values': values}
        for state, values in sorted(q_table.items(), key=lambda item: repr(item[0]))
    ]
    data = {
        'format_version': CHECKPOINT_FORMAT_VERSION,
        'episodes_trained': episodes_trained,
        'q_table': entries,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
    try:
        temporary_path.write_text(
            json.dumps(data, indent=2) + '\n',
            encoding='utf-8',
        )
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', type=int, default=100_000)
    parser.add_argument('--evaluation-shoes', type=int, default=250)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--checkpoint-every', type=int, default=25_000)
    parser.add_argument('--epsilon-decay-episodes', type=int, default=1_000_000)
    parser.add_argument('--max-bet', type=int, default=8)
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
    parser.add_argument(
        '--resume-from',
        type=Path,
        help='Initialize from a legacy v2/v3 Q-table when the v4 output is absent.',
    )
    args = parser.parse_args()

    if args.max_bet < 1:
        parser.error('--max-bet must be at least one unit')

    if args.resume_from is not None:
        if args.output.exists():
            parser.error('--resume-from cannot be used when --output already exists')
        if not args.resume_from.is_file():
            parser.error(f'Q-table to resume from does not exist: {args.resume_from}')
        q_table, episodes_before_run = load_checkpoint(args.resume_from)
    else:
        q_table, episodes_before_run = load_checkpoint(args.output)

    def checkpoint(current_table: QTable, total_episodes: int) -> None:
        save_checkpoint(current_table, total_episodes, args.output)

    training_seed = args.seed + episodes_before_run
    q_table = train(
        BlackjackEnv(seed=training_seed),
        episodes=args.episodes,
        seed=training_seed + 1,
        progress=True,
        initial_q_table=q_table,
        episode_offset=episodes_before_run,
        epsilon_decay_episodes=args.epsilon_decay_episodes,
        checkpoint_interval=args.checkpoint_every,
        checkpoint_callback=checkpoint,
        bet_selector=lambda observation: choose_count_bet(
            observation, max_bet=args.max_bet
        ),
    )
    total_episodes = episodes_before_run + args.episodes
    save_checkpoint(q_table, total_episodes, args.output)

    q_learning, standard, comparison = evaluate_full_shoes(
        q_table,
        args.evaluation_shoes,
        seed=args.seed + 2,
        q_bet_selector=lambda observation: choose_count_bet(
            observation, max_bet=args.max_bet
        ),
    )
    results = {
        'trained_at_utc': datetime.now(timezone.utc).isoformat(),
        'episodes_before_run': episodes_before_run,
        'episodes_this_run': args.episodes,
        'episodes_trained_total': total_episodes,
        'evaluation_shoes': args.evaluation_shoes,
        'seed': args.seed,
        'checkpoint_path': str(args.output),
        'max_bet_units': args.max_bet,
        'betting_spread': (
            '1u below TC 2; 2u at TC 2; 4u at TC 3; '
            f'min(8u, {args.max_bet}u) at TC 4+'
        ),
        'q_learning': q_learning,
        'standard_strategy': standard,
        'paired_comparison': comparison,
    }
    results_path = save_results(results, args.results_dir)

    print(
        f'Added {args.episodes:,} rounds; '
        f'{total_episodes:,} total rounds trained.'
    )
    print(
        f'Full-shoe evaluation over {args.evaluation_shoes:,} paired shoes: '
        f'Q-learning {q_learning["average_reward_per_round"]:.3f} reward/round; '
        f'{q_learning["average_reward_per_initial_wager"]:.3%} per initial wager '
        f'(avg bet {q_learning["initial_wager_units"] / q_learning["rounds"]:.2f}u); '
        f'standard strategy '
        f'{standard["average_reward_per_round"]:.3f} reward/round, '
        f'{standard["average_reward_per_initial_wager"]:.3%} per initial wager.'
    )
    print(
        'By shoe average return per initial wager: '
        f'Q-learning better {comparison["q_learning_better_shoes"]:,}, '
        f'standard strategy better '
        f'{comparison["standard_strategy_better_shoes"]:,}, '
        f'equal {comparison["equal_shoes"]:,}; mean return difference '
        f'{comparison["mean_q_learning_minus_standard_return_per_initial_wager"]:.3%} '
        'per initial wager.'
    )
    print(f'Saved resumable Q-table to {args.output}.')
    print(f'Saved run results to {results_path}.')


if __name__ == '__main__':
    main()
