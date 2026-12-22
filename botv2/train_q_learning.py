# Written with copilot
"""Train Q-learning on the six-deck environment and compare it to basic strategy."""

import argparse
import json
import random
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from botv2.blackjack_env import (
    DOUBLE,
    HIT,
    SPLIT,
    STAND,
    Action,
    BettingObservation,
    BlackjackEnv,
    BlackjackObservation,
    card_value,
    hi_lo_true_count,
    hand_value,
)

StateKey = tuple[object, ...]
QTable = dict[StateKey, dict[Action, float]]
Metrics = dict[str, int | float]
BetSelector = Callable[[BettingObservation], int]
StateEncoder = Callable[
    [BlackjackObservation, tuple[Action, ...]], StateKey
]
ActionPrior = Callable[
    [BlackjackObservation, tuple[Action, ...]], Action
]


def basic_strategy_action(
    observation: BlackjackObservation, legal_actions: tuple[Action, ...]
) -> Action:
    """Choose from a six-deck H17, 3:2, DAS basic-strategy chart."""
    hand = observation.active_hand
    dealer = card_value(observation.dealer_upcard)
    cards = hand.cards

    if SPLIT in legal_actions and cards[0] == cards[1]:
        pair_value = card_value(cards[0])
        split = (
            pair_value == 1
            or pair_value == 8
            or (pair_value in (2, 3) and 2 <= dealer <= 7)
            or (pair_value == 4 and 5 <= dealer <= 6)
            or (pair_value == 6 and 2 <= dealer <= 6)
            or (pair_value == 7 and 2 <= dealer <= 7)
            or (pair_value == 9 and (2 <= dealer <= 6 or 8 <= dealer <= 9))
        )
        if split:
            return SPLIT

    total, usable_ace = hand_value(cards)
    preferred = _soft_strategy(total, dealer) if usable_ace else _hard_strategy(total, dealer)
    if preferred in legal_actions:
        return preferred
    if preferred == DOUBLE and HIT in legal_actions:
        return HIT
    return STAND if STAND in legal_actions else legal_actions[0]


def _soft_strategy(total: int, dealer: int) -> Action:
    if total <= 14:
        return DOUBLE if 5 <= dealer <= 6 else HIT
    if total <= 16:
        return DOUBLE if 4 <= dealer <= 6 else HIT
    if total == 17:
        return DOUBLE if 3 <= dealer <= 6 else HIT
    if total == 18:
        if 3 <= dealer <= 6:
            return DOUBLE
        return STAND if dealer in (2, 7, 8) else HIT
    if total == 19 and dealer == 6:
        return DOUBLE
    return STAND


def _hard_strategy(total: int, dealer: int) -> Action:
    if total == 9:
        return DOUBLE if 3 <= dealer <= 6 else HIT
    if total == 10:
        return DOUBLE if 2 <= dealer <= 9 else HIT
    if total == 11:
        return DOUBLE if 2 <= dealer <= 10 or dealer == 1 else HIT
    if total == 12:
        return STAND if 4 <= dealer <= 6 else HIT
    if 13 <= total <= 16:
        return STAND if 2 <= dealer <= 6 else HIT
    return STAND if total >= 17 else HIT


def train(
    env: BlackjackEnv,
    episodes: int,
    seed: int | None = None,
    learning_rate: float = 0.1,
    discount: float = 1.0,
    min_epsilon: float = 0.05,
    progress: bool = False,
    initial_q_table: QTable | None = None,
    episode_offset: int = 0,
    epsilon_decay_episodes: int | None = None,
    checkpoint_interval: int | None = None,
    checkpoint_callback: Callable[[QTable, int], None] | None = None,
    bet_selector: BetSelector | None = None,
    state_encoder: StateEncoder | None = None,
    normalize_rewards_by_initial_wager: bool = False,
    action_prior: ActionPrior | None = None,
    prior_exploration_probability: float = 0.0,
) -> QTable:
    """Train a tabular Q-learner; one episode is one round, including splits."""
    if episodes <= 0:
        raise ValueError('episodes must be greater than zero')
    if not 0 < learning_rate <= 1:
        raise ValueError('learning_rate must be in (0, 1]')
    if not 0 <= discount <= 1:
        raise ValueError('discount must be in [0, 1]')
    if not 0 <= min_epsilon <= 1:
        raise ValueError('min_epsilon must be in [0, 1]')
    if not 0 <= prior_exploration_probability <= 1:
        raise ValueError('prior_exploration_probability must be in [0, 1]')
    if episode_offset < 0:
        raise ValueError('episode_offset must not be negative')
    if epsilon_decay_episodes is not None and epsilon_decay_episodes <= 0:
        raise ValueError('epsilon_decay_episodes must be greater than zero')
    if checkpoint_interval is not None and checkpoint_interval <= 0:
        raise ValueError('checkpoint_interval must be greater than zero')

    rng = random.Random(seed)
    q_table = initial_q_table if initial_q_table is not None else {}
    encode_state = state_encoder or _state_key
    progress_interval = max(episodes // 10, 1)

    for episode in range(episodes):
        if epsilon_decay_episodes is None:
            epsilon_progress = episode / episodes
        else:
            epsilon_progress = (episode_offset + episode) / epsilon_decay_episodes
        epsilon = max(min_epsilon, 1.0 - epsilon_progress)
        wager = (
            1
            if bet_selector is None
            else bet_selector(env.betting_observation())
        )
        observation, reset_info = env.reset(wager=wager)
        initial_wager = reset_info['initial_wager']
        if not isinstance(initial_wager, int):
            raise RuntimeError('Environment did not report the initial wager.')
        terminated = False

        while not terminated:
            legal_actions = env.available_actions()
            state = encode_state(observation, legal_actions)
            if state not in q_table:
                base_state = (
                    _base_wager_state(state)
                    if state_encoder is None
                    else state
                )
                q_table[state] = dict(q_table.get(base_state, {}))
            values = q_table[state]
            for action in legal_actions:
                values.setdefault(action, 0.0)

            if rng.random() < epsilon:
                if (
                    action_prior is not None
                    and rng.random() < prior_exploration_probability
                ):
                    action = action_prior(observation, legal_actions)
                else:
                    action = rng.choice(legal_actions)
            else:
                action = _greedy_action(
                    observation,
                    legal_actions,
                    values,
                    rng,
                    action_prior=action_prior,
                )

            next_observation, reward, terminated, _, _ = env.step(action)
            if normalize_rewards_by_initial_wager:
                reward /= initial_wager
            if terminated:
                target = reward
            else:
                next_actions = env.available_actions()
                next_state = encode_state(next_observation, next_actions)
                next_values = q_table.get(next_state)
                if next_values is None and state_encoder is None:
                    next_values = q_table.get(_base_wager_state(next_state), {})
                if next_values is None:
                    next_values = {}
                target = reward + discount * max(
                    (next_values.get(next_action, 0.0) for next_action in next_actions),
                    default=0.0,
                )
            values[action] += learning_rate * (target - values[action])
            observation = next_observation

        completed_episodes = episode + 1
        if checkpoint_callback is not None and (
            completed_episodes == episodes
            or (
                checkpoint_interval is not None
                and completed_episodes % checkpoint_interval == 0
            )
        ):
            checkpoint_callback(q_table, episode_offset + completed_episodes)

        if progress and (
            completed_episodes % progress_interval == 0
            or completed_episodes == episodes
        ):
            print(f'Training progress: {completed_episodes:,}/{episodes:,} rounds.')

    return q_table


def evaluate_same_deals(
    q_table: QTable, hands: int, seed: int
) -> tuple[Metrics, Metrics, dict[str, int]]:
    """Compare policies using identical shuffled shoes for each paired deal."""
    if hands <= 0:
        raise ValueError('hands must be greater than zero')

    learned = _empty_metrics()
    standard = _empty_metrics()
    comparison = {
        'q_learning_better_hands': 0,
        'standard_strategy_better_hands': 0,
        'equal_hands': 0,
    }
    q_learning_rng = random.Random(seed + hands)

    for hand_number in range(hands):
        hand_seed = seed + hand_number
        learned_reward = _play_round(
            BlackjackEnv(seed=hand_seed),
            lambda observation, legal: select_q_action(
                observation, legal, q_table, q_learning_rng
            ),
        )
        standard_reward = _play_round(
            BlackjackEnv(seed=hand_seed), basic_strategy_action
        )
        _record_reward(learned, learned_reward)
        _record_reward(standard, standard_reward)

        if learned_reward > standard_reward:
            comparison['q_learning_better_hands'] += 1
        elif learned_reward < standard_reward:
            comparison['standard_strategy_better_hands'] += 1
        else:
            comparison['equal_hands'] += 1

    return (
        _finalize_metrics(learned, hands),
        _finalize_metrics(standard, hands),
        comparison,
    )


def _play_round(
    env: BlackjackEnv,
    choose_action: Callable[
        [BlackjackObservation, tuple[Action, ...]], Action
    ],
) -> float:
    observation, _ = env.reset()
    terminated = False
    reward = 0.0
    while not terminated:
        legal_actions = env.available_actions()
        action = choose_action(observation, legal_actions)
        observation, reward, terminated, _, _ = env.step(action)
    return reward


def select_q_action(
    observation: BlackjackObservation,
    legal_actions: tuple[Action, ...],
    q_table: QTable,
    rng: random.Random,
    state_encoder: StateEncoder | None = None,
    action_prior: ActionPrior | None = None,
) -> Action:
    state = (state_encoder or _state_key)(observation, legal_actions)
    values = q_table.get(state)
    if values is None and state_encoder is None:
        values = q_table.get(_base_wager_state(state), {})
    if values is None:
        values = {}
    best_value = max((values.get(action, 0.0) for action in legal_actions), default=0.0)
    best_actions = [
        action
        for action in legal_actions
        if values.get(action, 0.0) == best_value
    ]
    if action_prior is not None:
        preferred_action = action_prior(observation, legal_actions)
        if preferred_action in best_actions:
            return preferred_action
    return rng.choice(best_actions)


def _greedy_action(
    observation: BlackjackObservation,
    legal_actions: tuple[Action, ...],
    values: dict[Action, float],
    rng: random.Random,
    action_prior: ActionPrior | None = None,
) -> Action:
    best_value = max(values[action] for action in legal_actions)
    best_actions = [
        action for action in legal_actions if values[action] == best_value
    ]
    if action_prior is not None:
        preferred_action = action_prior(observation, legal_actions)
        if preferred_action in best_actions:
            return preferred_action
    return rng.choice(best_actions)


def _state_key(
    observation: BlackjackObservation, legal_actions: tuple[Action, ...]
) -> StateKey:
    hand = observation.active_hand
    total, usable_ace = hand_value(hand.cards)
    pair_rank = hand.cards[0] if SPLIT in legal_actions else 0
    pending_hands = tuple(
        (other.cards, other.wager, other.from_split, other.split_aces)
        for other in observation.hands[observation.active_hand_index + 1 :]
        if not other.complete
    )
    true_count = hi_lo_true_count(
        observation.seen_card_counts,
        observation.cards_remaining,
    )

    return (
        total,
        card_value(observation.dealer_upcard),
        usable_ace,
        hand.natural,
        hand.from_split,
        hand.split_aces,
        hand.wager,
        pair_rank,
        legal_actions,
        pending_hands,
        true_count,
    )


def _base_wager_state(state: StateKey) -> StateKey:
    if len(state) != 11:
        return state
    pending_hands = tuple(
        (hand[0], 1, hand[2], hand[3]) for hand in state[9]
    )
    return state[:6] + (1, state[7], state[8], pending_hands, state[10])


def _empty_metrics() -> dict[str, int | float]:
    return {'wins': 0, 'losses': 0, 'ties': 0, 'total_reward': 0.0}


def _record_reward(metrics: dict[str, int | float], reward: float) -> None:
    metrics['total_reward'] += reward
    if reward > 0:
        metrics['wins'] += 1
    elif reward < 0:
        metrics['losses'] += 1
    else:
        metrics['ties'] += 1


def _finalize_metrics(metrics: dict[str, int | float], hands: int) -> Metrics:
    return {
        **metrics,
        'win_rate': metrics['wins'] / hands,
        'loss_rate': metrics['losses'] / hands,
        'tie_rate': metrics['ties'] / hands,
        'average_reward_per_hand': metrics['total_reward'] / hands,
    }


def save_q_table(q_table: QTable, path: Path) -> None:
    entries = [
        {'state': state, 'action_values': values}
        for state, values in sorted(q_table.items(), key=lambda item: repr(item[0]))
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries, indent=2) + '\n', encoding='utf-8')


def save_results(results: dict[str, object], directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    path = directory / f'training_{timestamp}_{uuid4().hex[:8]}.json'
    path.write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
    return path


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

    q_table = train(
        BlackjackEnv(seed=args.seed),
        episodes=args.episodes,
        seed=args.seed + 1,
        progress=True,
    )
    q_learning, standard, comparison = evaluate_same_deals(
        q_table, args.evaluation_hands, seed=args.seed + 2
    )
    save_q_table(q_table, args.output)

    results = {
        'trained_at_utc': datetime.now(timezone.utc).isoformat(),
        'episodes': args.episodes,
        'evaluation_hands': args.evaluation_hands,
        'seed': args.seed,
        'evaluation_method': 'paired seeded initial deals',
        'q_learning': q_learning,
        'standard_strategy': standard,
        'paired_comparison': comparison,
    }
    results_path = save_results(results, args.results_dir)

    print(f'Paired evaluation on {args.evaluation_hands:,} seeded deals:')
    for label, metrics in (
        ('Q-learning', q_learning),
        ('Standard strategy', standard),
    ):
        print(
            f'{label}: {metrics["wins"]:,} wins, {metrics["losses"]:,} losses, '
            f'{metrics["ties"]:,} ties ({metrics["win_rate"]:.1%} win rate, '
            f'{metrics["average_reward_per_hand"]:.3f} average reward per hand).'
        )
    print(
        'Head-to-head by deal: '
        f'Q-learning better {comparison["q_learning_better_hands"]:,}, '
        f'standard strategy better '
        f'{comparison["standard_strategy_better_hands"]:,}, '
        f'equal {comparison["equal_hands"]:,}.'
    )
    print(f'Saved Q-table to {args.output}.')
    print(f'Saved results to {results_path}.')


if __name__ == '__main__':
    main()
