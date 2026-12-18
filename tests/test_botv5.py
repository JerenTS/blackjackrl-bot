import random
import unittest

from botv2.blackjack_env import (
    Action,
    BlackjackEnv,
    BlackjackObservation,
)
from botv2.train_q_learning import (
    basic_strategy_action,
    select_q_action,
    train,
)
from botv3.train_q_learning import evaluate_full_shoes
from botv5.train_q_learning import (
    migrate_v4_q_table,
    shared_wager_state_key,
)


class BotV5TrainingTests(unittest.TestCase):
    def test_playing_state_is_shared_across_initial_wagers(self) -> None:
        one_unit_env = BlackjackEnv(seed=41)
        four_unit_env = BlackjackEnv(seed=41)
        one_unit, _ = one_unit_env.reset(seed=41, wager=1)
        four_units, _ = four_unit_env.reset(seed=41, wager=4)

        one_unit_key = shared_wager_state_key(
            one_unit, one_unit_env.available_actions()
        )
        four_unit_key = shared_wager_state_key(
            four_units, four_unit_env.available_actions()
        )

        self.assertEqual(one_unit_key, four_unit_key)
        self.assertEqual(len(one_unit_key), 10)

    def test_v4_migration_normalizes_values_and_prefers_lowest_wager(self) -> None:
        legal_actions = ('hit', 'stand')
        one_unit_state = (
            18, 10, False, False, False, False, 1, 0, legal_actions, (), 0
        )
        four_unit_state = (
            18, 10, False, False, False, False, 4, 0, legal_actions, (), 0
        )
        high_wager_only_state = (
            16, 10, False, False, False, False, 4, 0, legal_actions, (), 1
        )

        migrated = migrate_v4_q_table(
            {
                one_unit_state: {'hit': -0.1, 'stand': 0.2},
                four_unit_state: {'hit': 8.0, 'stand': 4.0},
                high_wager_only_state: {'hit': -4.0, 'stand': 4.0},
            }
        )

        self.assertEqual(
            migrated[(18, 10, False, False, False, False, 0, legal_actions, (), 0)],
            {'hit': -0.1, 'stand': 0.2},
        )
        self.assertEqual(
            migrated[(16, 10, False, False, False, False, 0, legal_actions, (), 1)],
            {'hit': -1.0, 'stand': 1.0},
        )

    def test_basic_strategy_prior_breaks_uninformed_q_value_ties(self) -> None:
        env = BlackjackEnv(seed=53)
        observation, _ = env.reset()
        legal_actions = env.available_actions()
        preferred = basic_strategy_action(observation, legal_actions)

        selected = select_q_action(
            observation,
            legal_actions,
            {},
            random.Random(54),
            state_encoder=shared_wager_state_key,
            action_prior=basic_strategy_action,
        )

        self.assertEqual(selected, preferred)

    def test_strategy_prior_guides_epsilon_exploration(self) -> None:
        class RecordingEnv(BlackjackEnv):
            def __init__(self) -> None:
                super().__init__(seed=71)
                self.actions: list[Action] = []

            def step(
                self, action: Action
            ) -> tuple[
                BlackjackObservation, float, bool, bool, dict[str, object]
            ]:
                self.actions.append(action)
                return super().step(action)

        env = RecordingEnv()
        prior_actions: list[Action] = []

        def prior(
            _observation: BlackjackObservation,
            legal_actions: tuple[Action, ...],
        ) -> Action:
            action = legal_actions[0]
            prior_actions.append(action)
            return action

        train(
            env,
            episodes=1,
            seed=72,
            action_prior=prior,
            prior_exploration_probability=1.0,
        )

        self.assertTrue(env.actions)
        self.assertEqual(env.actions, prior_actions)

    def test_full_shoe_evaluation_reports_uncertainty_and_losing_streaks(self) -> None:
        q_learning, standard, comparison = evaluate_full_shoes(
            {},
            shoes=3,
            seed=61,
            q_state_encoder=shared_wager_state_key,
            q_action_prior=basic_strategy_action,
        )

        for metrics in (q_learning, standard):
            self.assertTrue(metrics['shoe_return_95_ci_available'])
            self.assertGreaterEqual(metrics['shoe_return_standard_error'], 0)
            self.assertGreaterEqual(metrics['max_losing_streak'], 0)
        self.assertTrue(comparison['paired_return_difference_95_ci_available'])
        self.assertLessEqual(
            comparison['paired_return_difference_95_ci_lower'],
            comparison['paired_return_difference_95_ci_upper'],
        )


if __name__ == '__main__':
    unittest.main()
