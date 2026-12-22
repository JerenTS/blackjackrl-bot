# Written with copilot
"""Train a wager-independent Q policy with a basic-strategy prior."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

from botv2.blackjack_env import (
    Action,
    BettingObservation,
    BlackjackEnv,
    BlackjackObservation,
)
from botv2.train_q_learning import (
    QTable,
    StateKey,
    _state_key,
    basic_strategy_action,
    save_results,
    train,
)
from botv3.train_q_learning import evaluate_full_shoes
from botv4.train_q_learning import load_checkpoint, save_checkpoint

DEFAULT_MAX_BET = 4
EVALUATION_SEED_OFFSET = 1_000_000_000


def shared_wager_state_key(
    observation: BlackjackObservation,
    legal_actions: tuple[Action, ...],
) -> StateKey:
    """Encode a playing state without wagers, retaining all decision features."""
    state = _state_key(observation, legal_actions)
    pending_hands = tuple(
        (hand[0], hand[2], hand[3]) for hand in state[9]
    )
    return state[:6] + (state[7], state[8], pending_hands, state[10])


def migrate_v4_q_table(q_table: QTable) -> QTable:
    """Collapse wager-specific v4 values into normalized shared states."""
    selected_values: dict[
        StateKey, dict[Action, tuple[int, float, int]]
    ] = {}

    for state, action_values in q_table.items():
        if len(state) != 11:
            raise ValueError('V4 Q-table contains a state with an unexpected schema.')
        wager = state[6]
        if not isinstance(wager, int) or isinstance(wager, bool) or wager < 1:
            raise ValueError('V4 Q-table contains an invalid wager state.')
        pending_hands = tuple(
            (hand[0], hand[2], hand[3]) for hand in state[9]
        )
        shared_state = (
            state[:6] + (state[7], state[8], pending_hands, state[10])
        )
        actions = selected_values.setdefault(shared_state, {})

        for action, value in action_values.items():
            previous = actions.get(action)
            normalized_value = value / wager
            if previous is None or wager < previous[0]:
                actions[action] = (wager, normalized_value, 1)
            elif wager == previous[0]:
                actions[action] = (
                    wager,
                    previous[1] + normalized_value,
                    previous[2] + 1,
                )

    return {
        state: {
            action: value_sum / count
            for action, (_, value_sum, count) in values.items()
        }
        for state, values in selected_values.items()
    }


def choose_count_bet(
    observation: BettingObservation,
    max_bet: int = DEFAULT_MAX_BET,
) -> int:
    """Use a capped 1-2-4-8 unit Hi-Lo spread."""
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


def _print_metrics(label: str, metrics: dict[str, int | float]) -> None:
    print(
        f'{label}: {metrics["average_reward_per_round"]:.3f} reward/round; '
        f'{metrics["average_reward_per_initial_wager"]:.3%} per initial wager; '
        f'max losing streak {metrics["max_losing_streak"]} rounds.'
    )
    if metrics['shoe_return_95_ci_available']:
        print(
            '  95% CI for mean shoe return per initial wager: '
            f'{metrics["shoe_return_95_ci_lower"]:.3%} to '
            f'{metrics["shoe_return_95_ci_upper"]:.3%}.'
        )
    else:
        print('  More than one evaluation shoe is needed for a confidence interval.')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', type=int, default=100_000)
    parser.add_argument('--evaluation-shoes', type=int, default=1_000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--checkpoint-every', type=int, default=25_000)
    parser.add_argument('--epsilon-decay-episodes', type=int, default=1_000_000)
    parser.add_argument('--max-bet', type=int, default=DEFAULT_MAX_BET)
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
        default=Path(__file__).resolve().parents[1] / 'botv4' / 'q_table.json',
        help='V4 checkpoint to migrate when the v5 output does not exist.',
    )
    parser.add_argument(
        '--fresh',
        action='store_true',
        help='Start with an empty v5 Q-table instead of migrating v4.',
    )
    args = parser.parse_args()

    if args.episodes <= 0:
        parser.error('--episodes must be greater than zero')
    if args.evaluation_shoes < 2:
        parser.error('--evaluation-shoes must be at least two for confidence intervals')
    if args.checkpoint_every <= 0:
        parser.error('--checkpoint-every must be greater than zero')
    if args.epsilon_decay_episodes <= 0:
        parser.error('--epsilon-decay-episodes must be greater than zero')
    if args.max_bet < 1:
        parser.error('--max-bet must be at least one unit')
    if args.fresh and args.output.exists():
        parser.error('--fresh cannot be used when the v5 output already exists')

    if args.output.exists():
        q_table, episodes_before_run = load_checkpoint(args.output)
        source_checkpoint = str(args.output)
    elif args.fresh:
        q_table, episodes_before_run = {}, 0
        source_checkpoint = None
    else:
        if not args.resume_from.is_file():
            parser.error(f'V4 checkpoint does not exist: {args.resume_from}')
        v4_q_table, _ = load_checkpoint(args.resume_from)
        q_table = migrate_v4_q_table(v4_q_table)
        episodes_before_run = 0
        source_checkpoint = str(args.resume_from)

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
        state_encoder=shared_wager_state_key,
        normalize_rewards_by_initial_wager=True,
        action_prior=basic_strategy_action,
        prior_exploration_probability=0.75,
    )
    total_episodes = episodes_before_run + args.episodes
    save_checkpoint(q_table, total_episodes, args.output)

    evaluation_seed = args.seed + EVALUATION_SEED_OFFSET
    q_learning, standard, comparison = evaluate_full_shoes(
        q_table,
        args.evaluation_shoes,
        seed=evaluation_seed,
        q_bet_selector=lambda observation: choose_count_bet(
            observation, max_bet=args.max_bet
        ),
        q_state_encoder=shared_wager_state_key,
        q_action_prior=basic_strategy_action,
    )
    results = {
        'trained_at_utc': datetime.now(timezone.utc).isoformat(),
        'episodes_before_run': episodes_before_run,
        'episodes_this_run': args.episodes,
        'episodes_trained_total': total_episodes,
        'evaluation_shoes': args.evaluation_shoes,
        'training_seed': args.seed,
        'evaluation_seed': evaluation_seed,
        'source_checkpoint': source_checkpoint,
        'checkpoint_path': str(args.output),
        'max_bet_units': args.max_bet,
        'prior_policy': (
            'six-deck H17 basic strategy used to break Q-value ties and guide '
            '75% of epsilon-exploration actions'
        ),
        'reward_normalization': 'round reward divided by initial wager',
        'q_learning': q_learning,
        'standard_strategy': standard,
        'paired_comparison': comparison,
    }
    results_path = save_results(results, args.results_dir)

    print(
        f'Added {args.episodes:,} rounds; '
        f'{total_episodes:,} v5 rounds trained.'
    )
    print(
        f'Held-out evaluation over {args.evaluation_shoes:,} paired shoes '
        f'(seed {evaluation_seed}):'
    )
    _print_metrics('Q-learning', q_learning)
    _print_metrics('Standard strategy', standard)
    print(
        'Paired mean return difference per initial wager: '
        f'{comparison["mean_q_learning_minus_standard_return_per_initial_wager"]:.3%}; '
        f'95% CI '
        f'{comparison["paired_return_difference_95_ci_lower"]:.3%} to '
        f'{comparison["paired_return_difference_95_ci_upper"]:.3%}.'
    )
    print(f'Saved resumable v5 Q-table to {args.output}.')
    print(f'Saved run results to {results_path}.')


if __name__ == '__main__':
    main()
