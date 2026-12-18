import random
import tempfile
import unittest
from pathlib import Path

from botv2.blackjack_env import BlackjackEnv, BettingObservation
from botv2.train_q_learning import (
    QTable,
    _base_wager_state,
    _state_key,
    save_q_table,
    select_q_action,
    train,
)
from botv3.train_q_learning import evaluate_full_shoes
from botv4.train_q_learning import (
    choose_count_bet,
    load_checkpoint,
    save_checkpoint,
)


class ResumableTrainingTests(unittest.TestCase):
    def test_checkpoint_round_trip_preserves_q_values_and_round_count(self) -> None:
        q_table = train(BlackjackEnv(seed=1), episodes=20, seed=2)

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'q_table.json'
            save_checkpoint(q_table, episodes_trained=20, path=path)

            restored, episodes_trained = load_checkpoint(path)

        self.assertEqual(restored, q_table)
        self.assertEqual(episodes_trained, 20)

    def test_legacy_q_table_can_be_imported_for_v4(self) -> None:
        q_table = train(BlackjackEnv(seed=3), episodes=20, seed=4)

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'legacy_q_table.json'
            save_q_table(q_table, path)

            restored, episodes_trained = load_checkpoint(path)

        self.assertEqual(restored, q_table)
        self.assertEqual(episodes_trained, 0)

    def test_missing_checkpoint_starts_with_an_empty_table(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            q_table, episodes_trained = load_checkpoint(
                Path(temp_dir) / 'not_created.json'
            )

        self.assertEqual(q_table, {})
        self.assertEqual(episodes_trained, 0)

    def test_training_updates_a_loaded_table_and_checkpoints_cumulative_rounds(self) -> None:
        q_table: QTable = {}
        checkpoints: list[int] = []

        train(
            BlackjackEnv(seed=5),
            episodes=5,
            seed=6,
            initial_q_table=q_table,
            episode_offset=20,
            epsilon_decay_episodes=100,
            checkpoint_interval=2,
            checkpoint_callback=lambda _, total: checkpoints.append(total),
        )

        self.assertTrue(q_table)
        self.assertEqual(checkpoints, [22, 24, 25])

    def test_count_bet_spread_and_maximum(self) -> None:
        def observation(low_count: int = 0, high_count: int = 0) -> BettingObservation:
            counts = [0] * 13
            counts[1] = low_count
            counts[9] = high_count
            return BettingObservation(tuple(counts), cards_remaining=52)

        self.assertEqual(choose_count_bet(observation(low_count=1)), 1)
        self.assertEqual(choose_count_bet(observation(low_count=2)), 2)
        self.assertEqual(choose_count_bet(observation(low_count=3)), 4)
        self.assertEqual(choose_count_bet(observation(low_count=4)), 8)
        self.assertEqual(
            choose_count_bet(observation(low_count=4), max_bet=3), 3
        )
        self.assertEqual(choose_count_bet(observation(high_count=2)), 1)

    def test_training_uses_the_bet_selector_and_separates_wager_states(self) -> None:
        selected_wagers: list[int] = []
        q_table = train(
            BlackjackEnv(seed=23),
            episodes=5,
            seed=24,
            bet_selector=lambda _: selected_wagers.append(4) or 4,
        )

        self.assertEqual(selected_wagers, [4] * 5)
        self.assertTrue(any(state[6] == 4 for state in q_table))

    def test_unseen_higher_wager_uses_equivalent_one_unit_values(self) -> None:
        env = BlackjackEnv(seed=31)
        observation, _ = env.reset(wager=3)
        legal_actions = env.available_actions()
        state = _state_key(observation, legal_actions)
        base_state = _base_wager_state(state)
        preferred_action = legal_actions[0]
        q_table = {base_state: {preferred_action: 1.0}}

        selected = select_q_action(
            observation,
            legal_actions,
            q_table,
            random.Random(32),
        )

        self.assertEqual(selected, preferred_action)

    def test_variable_bet_full_shoe_reports_initial_wager_units(self) -> None:
        q_learning, standard, _ = evaluate_full_shoes(
            {},
            shoes=1,
            seed=15,
            q_bet_selector=lambda _: 3,
        )

        self.assertEqual(
            q_learning['initial_wager_units'],
            q_learning['rounds'] * 3,
        )
        self.assertEqual(standard['initial_wager_units'], standard['rounds'])
        self.assertEqual(
            q_learning['average_reward_per_initial_wager'],
            q_learning['total_reward'] / q_learning['initial_wager_units'],
        )


if __name__ == '__main__':
    unittest.main()
