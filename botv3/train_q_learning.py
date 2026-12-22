# Written with copilot
"""Train the count-aware policy and compare it over complete six-deck shoes."""

import argparse
import random
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from botv2.blackjack_env import (
    DECKS,
    CARDS_PER_DECK,
    RESHUFFLE_PENETRATION,
    Action,
    BettingObservation,
    BlackjackEnv,
    BlackjackObservation,
)
from botv2.train_q_learning import (
    ActionPrior,
    QTable,
    StateEncoder,
    basic_strategy_action,
    save_q_table,
    save_results,
    select_q_action,
    train,
)

CUT_CARD = int(DECKS * CARDS_PER_DECK * RESHUFFLE_PENETRATION)
Policy = Callable[[BlackjackObservation, tuple[Action, ...]], Action]
BetSelector = Callable[[BettingObservation], int]
Metrics = dict[str, int | float]


def evaluate_full_shoes(
    q_table: QTable,
    shoes: int,
    seed: int,
    q_bet_selector: BetSelector | None = None,
    standard_bet_selector: BetSelector | None = None,
    q_state_encoder: StateEncoder | None = None,
    q_action_prior: ActionPrior | None = None,
) -> tuple[Metrics, Metrics, dict[str, int | float]]:
    """Compare policies over paired starting shoes, preserving counts per shoe."""
    if shoes <= 0:
        raise ValueError('shoes must be greater than zero')

    q_learning = _empty_aggregate()
    standard = _empty_aggregate()
    q_learning_better = standard_better = equal = 0
    reward_difference_sum = 0.0
    reward_difference_sum_squares = 0.0

    for shoe_number in range(shoes):
        shoe_seed = seed + shoe_number
        q_rng = random.Random(shoe_seed + shoes)
        q_shoe = _play_full_shoe(
            BlackjackEnv(seed=shoe_seed),
            lambda observation, legal: select_q_action(
                observation,
                legal,
                q_table,
                q_rng,
                state_encoder=q_state_encoder,
                action_prior=q_action_prior,
            ),
            q_bet_selector,
        )
        standard_shoe = _play_full_shoe(
            BlackjackEnv(seed=shoe_seed),
            basic_strategy_action,
            standard_bet_selector,
        )
        _add_shoe(q_learning, q_shoe)
        _add_shoe(standard, standard_shoe)

        difference = (
            q_shoe['average_reward_per_initial_wager']
            - standard_shoe['average_reward_per_initial_wager']
        )
        reward_difference_sum += difference
        reward_difference_sum_squares += difference * difference
        if difference > 0:
            q_learning_better += 1
        elif difference < 0:
            standard_better += 1
        else:
            equal += 1

    difference_mean, difference_se, difference_low, difference_high = (
        _sample_summary(
            reward_difference_sum,
            reward_difference_sum_squares,
            shoes,
        )
    )
    comparison = {
        'q_learning_better_shoes': q_learning_better,
        'standard_strategy_better_shoes': standard_better,
        'equal_shoes': equal,
        'mean_q_learning_minus_standard_return_per_initial_wager': (
            difference_mean
        ),
        'standard_error_of_paired_return_difference': difference_se,
        'paired_return_difference_95_ci_lower': difference_low,
        'paired_return_difference_95_ci_upper': difference_high,
        'paired_return_difference_95_ci_available': shoes >= 2,
    }
    return (
        _finalize_aggregate(q_learning),
        _finalize_aggregate(standard),
        comparison,
    )


def _play_full_shoe(
    env: BlackjackEnv,
    choose_action: Policy,
    bet_selector: BetSelector | None = None,
) -> Metrics:
    initial_wager = (
        1 if bet_selector is None else bet_selector(env.betting_observation())
    )
    observation, _ = env.reset(wager=initial_wager)
    rounds = wins = losses = ties = 0
    current_losing_streak = max_losing_streak = 0
    total_reward = 0.0
    initial_wager_units = initial_wager

    while True:
        terminated = False
        reward = 0.0
        while not terminated:
            legal_actions = env.available_actions()
            action = choose_action(observation, legal_actions)
            observation, reward, terminated, truncated, info = env.step(action)
            if truncated:
                raise RuntimeError('The blackjack environment truncated a round.')

        rounds += 1
        total_reward += reward
        if reward > 0:
            wins += 1
            current_losing_streak = 0
        elif reward < 0:
            losses += 1
            current_losing_streak += 1
            max_losing_streak = max(
                max_losing_streak, current_losing_streak
            )
        else:
            ties += 1
            current_losing_streak = 0

        cards_dealt = info.get('cards_dealt_since_shuffle')
        if not isinstance(cards_dealt, int):
            raise RuntimeError('Environment did not report shoe penetration.')
        if cards_dealt >= CUT_CARD:
            break
        initial_wager = (
            1 if bet_selector is None else bet_selector(env.betting_observation())
        )
        observation, _ = env.reset(wager=initial_wager)
        initial_wager_units += initial_wager

    return {
        'rounds': rounds,
        'wins': wins,
        'losses': losses,
        'ties': ties,
        'total_reward': total_reward,
        'max_losing_streak': max_losing_streak,
        'initial_wager_units': initial_wager_units,
        'average_reward_per_round': total_reward / rounds,
        'average_reward_per_initial_wager': (
            total_reward / initial_wager_units
        ),
    }


def _empty_aggregate() -> dict[str, int | float]:
    return {
        'shoes': 0,
        'rounds': 0,
        'wins': 0,
        'losses': 0,
        'ties': 0,
        'total_reward': 0.0,
        'initial_wager_units': 0,
        'sum_of_shoe_average_rewards': 0.0,
        'sum_of_shoe_average_returns': 0.0,
        'sum_of_shoe_average_returns_squared': 0.0,
        'max_losing_streak': 0,
    }


def _add_shoe(aggregate: dict[str, int | float], shoe: Metrics) -> None:
    aggregate['shoes'] += 1
    for key in (
        'rounds',
        'wins',
        'losses',
        'ties',
        'total_reward',
        'initial_wager_units',
    ):
        aggregate[key] += shoe[key]
    aggregate['sum_of_shoe_average_rewards'] += shoe['average_reward_per_round']
    aggregate['sum_of_shoe_average_returns'] += (
        shoe['average_reward_per_initial_wager']
    )
    aggregate['sum_of_shoe_average_returns_squared'] += (
        shoe['average_reward_per_initial_wager'] ** 2
    )
    aggregate['max_losing_streak'] = max(
        aggregate['max_losing_streak'], shoe['max_losing_streak']
    )


def _finalize_aggregate(aggregate: dict[str, int | float]) -> Metrics:
    shoes = aggregate['shoes']
    rounds = aggregate['rounds']
    shoe_return_mean, shoe_return_se, shoe_return_low, shoe_return_high = (
        _sample_summary(
            aggregate['sum_of_shoe_average_returns'],
            aggregate['sum_of_shoe_average_returns_squared'],
            shoes,
        )
    )
    return {
        'shoes': shoes,
        'rounds': rounds,
        'wins': aggregate['wins'],
        'losses': aggregate['losses'],
        'ties': aggregate['ties'],
        'total_reward': aggregate['total_reward'],
        'initial_wager_units': aggregate['initial_wager_units'],
        'max_losing_streak': aggregate['max_losing_streak'],
        'win_rate': aggregate['wins'] / rounds,
        'loss_rate': aggregate['losses'] / rounds,
        'tie_rate': aggregate['ties'] / rounds,
        'average_reward_per_round': aggregate['total_reward'] / rounds,
        'average_reward_per_initial_wager': (
            aggregate['total_reward'] / aggregate['initial_wager_units']
        ),
        'average_reward_per_shoe': aggregate['total_reward'] / shoes,
        'mean_of_shoe_average_rewards': (
            aggregate['sum_of_shoe_average_rewards'] / shoes
        ),
        'mean_of_shoe_average_returns_per_initial_wager': shoe_return_mean,
        'shoe_return_standard_error': shoe_return_se,
        'shoe_return_95_ci_lower': shoe_return_low,
        'shoe_return_95_ci_upper': shoe_return_high,
        'shoe_return_95_ci_available': shoes >= 2,
        'average_rounds_per_shoe': rounds / shoes,
    }


def _sample_summary(
    total: float, sum_of_squares: float, samples: int
) -> tuple[float, float, float, float]:
    mean = total / samples
    if samples < 2:
        return mean, 0.0, mean, mean

    sample_variance = max(
        0.0,
        (sum_of_squares - samples * mean * mean) / (samples - 1),
    )
    standard_error = (sample_variance / samples) ** 0.5
    margin = 1.96 * standard_error
    return mean, standard_error, mean - margin, mean + margin


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', type=int, default=100_000)
    parser.add_argument('--evaluation-shoes', type=int, default=250)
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

    q_table = train(
        BlackjackEnv(seed=args.seed),
        episodes=args.episodes,
        seed=args.seed + 1,
        progress=True,
    )
    q_learning, standard, comparison = evaluate_full_shoes(
        q_table, args.evaluation_shoes, seed=args.seed + 2
    )
    save_q_table(q_table, args.output)

    results = {
        'trained_at_utc': datetime.now(timezone.utc).isoformat(),
        'episodes': args.episodes,
        'evaluation_shoes': args.evaluation_shoes,
        'seed': args.seed,
        'evaluation_method': (
            'paired starting shoes; count persists until cut-card reshuffle'
        ),
        'initial_wager_units': 1,
        'q_learning': q_learning,
        'standard_strategy': standard,
        'paired_comparison': comparison,
    }
    results_path = save_results(results, args.results_dir)

    print(f'Full-shoe evaluation over {args.evaluation_shoes:,} paired shoes:')
    for label, metrics in (
        ('Q-learning', q_learning),
        ('Standard strategy', standard),
    ):
        print(
            f'{label}: {metrics["rounds"]:,} rounds, '
            f'{metrics["wins"]:,} net-winning, {metrics["losses"]:,} net-losing, '
            f'{metrics["ties"]:,} zero-net rounds; '
            f'{metrics["average_reward_per_round"]:.3f} reward/round, '
            f'{metrics["average_reward_per_shoe"]:.2f} reward/shoe.'
        )
    print(
        'By shoe average return per initial wager: '
        f'Q-learning better {comparison["q_learning_better_shoes"]:,}, '
        f'standard strategy better '
        f'{comparison["standard_strategy_better_shoes"]:,}, '
        f'equal {comparison["equal_shoes"]:,}; '
        f'mean difference '
        f'{comparison["mean_q_learning_minus_standard_return_per_initial_wager"]:.3f}.'
    )
    print(f'Saved Q-table to {args.output}.')
    print(f'Saved results to {results_path}.')


if __name__ == '__main__':
    main()
