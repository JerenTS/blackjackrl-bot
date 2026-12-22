import unittest

from botv2.blackjack_env import BlackjackEnv, STAND
from botv3.train_q_learning import evaluate_full_shoes


class BotV3FullShoeTests(unittest.TestCase):
    def test_count_carries_between_rounds_in_the_same_shoe(self) -> None:
        env = BlackjackEnv(seed=41)
        env.reset()
        terminal_observation, _, terminated, _, info = env.step(STAND)

        self.assertTrue(terminated)
        before_next_round = sum(terminal_observation.seen_card_counts)
        next_observation, _ = env.reset()

        self.assertEqual(
            sum(next_observation.seen_card_counts),
            before_next_round + 3,
        )
        self.assertGreater(info['cards_dealt_since_shuffle'], 0)

    def test_evaluation_compares_full_shoes_deterministically(self) -> None:
        first = evaluate_full_shoes({}, shoes=3, seed=11)
        second = evaluate_full_shoes({}, shoes=3, seed=11)

        self.assertEqual(first, second)
        q_learning, standard, comparison = first
        self.assertEqual(q_learning['shoes'], 3)
        self.assertEqual(standard['shoes'], 3)
        self.assertGreater(q_learning['rounds'], 3)
        self.assertEqual(
            comparison['q_learning_better_shoes']
            + comparison['standard_strategy_better_shoes']
            + comparison['equal_shoes'],
            3,
        )


if __name__ == '__main__':
    unittest.main()
