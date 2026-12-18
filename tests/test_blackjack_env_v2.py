import unittest
from collections import Counter

from botv2.blackjack_env import (
    DOUBLE,
    HIT,
    SPLIT,
    STAND,
    BlackjackEnv,
)


class FixedShoeEnv(BlackjackEnv):
    def __init__(self, draw_order: list[int]) -> None:
        super().__init__(seed=0)
        shoe = [
            rank
            for _ in range(6)
            for _ in range(4)
            for rank in range(1, 14)
        ]
        for rank in draw_order:
            shoe.remove(rank)
        self._shoe = shoe + list(reversed(draw_order))
        self._seen_card_counts = [0] * 13
        self._cards_dealt_since_shuffle = 0


class BlackjackV2EnvironmentTests(unittest.TestCase):
    def test_initial_shoe_has_six_of_each_complete_deck(self) -> None:
        env = BlackjackEnv(seed=0)

        self.assertEqual(len(env._shoe), 312)
        self.assertEqual(set(Counter(env._shoe).values()), {24})

    def test_shoe_starts_with_six_decks_and_deals_a_natural(self) -> None:
        env = FixedShoeEnv([1, 10, 13, 9])

        observation, info = env.reset()

        self.assertEqual(env.cards_remaining, 308)
        self.assertEqual(observation.player_total, 21)
        self.assertEqual(info['legal_actions'], (STAND,))
        _, reward, terminated, truncated, info = env.step(STAND)

        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(reward, 1.5)
        self.assertEqual(info['dealer_hand'], (10, 9))

    def test_dealer_natural_beats_non_natural_and_pushes_natural(self) -> None:
        env = FixedShoeEnv([10, 1, 9, 13])
        env.reset()
        _, reward, terminated, _, info = env.step(STAND)
        self.assertTrue(terminated)
        self.assertEqual(reward, -1.0)
        self.assertEqual(info['dealer_hand'], (1, 13))

        env = FixedShoeEnv([1, 1, 13, 13])
        env.reset()
        _, reward, terminated, _, _ = env.step(STAND)
        self.assertTrue(terminated)
        self.assertEqual(reward, 0.0)

    def test_dealer_hits_soft_17(self) -> None:
        env = FixedShoeEnv([10, 1, 7, 6, 10])
        env.reset()

        _, reward, terminated, _, info = env.step(STAND)

        self.assertTrue(terminated)
        self.assertEqual(reward, 0.0)
        self.assertEqual(info['dealer_hand'], (1, 6, 10))

    def test_double_doubles_wager_and_draws_exactly_one_card(self) -> None:
        env = FixedShoeEnv([5, 6, 6, 10, 10, 5])
        env.reset(wager=3)

        observation, _, terminated, _, _ = env.step(DOUBLE)

        self.assertTrue(terminated)
        self.assertEqual(observation.hands[0].wager, 6)
        self.assertEqual(observation.hands[0].cards, (5, 6, 10))

    def test_split_hands_inherit_the_initial_wager(self) -> None:
        env = FixedShoeEnv([8, 6, 8, 10, 2, 3, 5])
        env.reset(wager=4)

        observation, _, _, _, _ = env.step(SPLIT)

        self.assertEqual([hand.wager for hand in observation.hands], [4, 4])

    def test_betting_observation_exposes_true_count_between_rounds(self) -> None:
        env = BlackjackEnv(seed=0)
        env._seen_card_counts[1] = 12

        self.assertEqual(env.betting_observation().true_count, 2)

    def test_betting_observation_resets_count_when_cut_card_is_due(self) -> None:
        env = BlackjackEnv(seed=0)
        env._seen_card_counts[1] = 12
        env._cards_dealt_since_shuffle = 234

        observation = env.betting_observation()

        self.assertEqual(observation.true_count, 0)
        self.assertEqual(observation.cards_remaining, 312)

    def test_invalid_initial_wager_is_rejected(self) -> None:
        env = BlackjackEnv(seed=0)

        for wager in (0, -1, 1.5, True):
            with self.subTest(wager=wager), self.assertRaises(ValueError):
                env.reset(wager=wager)  # type: ignore[arg-type]

    def test_split_creates_two_hands_and_advances_between_them(self) -> None:
        env = FixedShoeEnv([8, 6, 8, 10, 2, 3, 5])
        env.reset()

        observation, _, terminated, _, info = env.step(SPLIT)

        self.assertFalse(terminated)
        self.assertEqual(len(observation.hands), 2)
        self.assertEqual(observation.hands[0].cards, (8, 2))
        self.assertEqual(observation.hands[1].cards, (8, 3))
        self.assertIn(DOUBLE, info['legal_actions'])

        observation, _, terminated, _, _ = env.step(STAND)
        self.assertFalse(terminated)
        self.assertEqual(observation.active_hand_index, 1)

        _, reward, terminated, _, _ = env.step(STAND)
        self.assertTrue(terminated)
        self.assertEqual(reward, -2.0)

    def test_split_aces_receive_one_card_and_cannot_be_resplit(self) -> None:
        env = FixedShoeEnv([1, 6, 1, 10, 10, 9, 5])
        env.reset()

        observation, reward, terminated, _, _ = env.step(SPLIT)

        self.assertTrue(terminated)
        self.assertEqual(reward, -1.0)
        self.assertTrue(all(hand.split_aces for hand in observation.hands))
        self.assertEqual([len(hand.cards) for hand in observation.hands], [2, 2])

    def test_invalid_action_is_rejected(self) -> None:
        env = FixedShoeEnv([5, 6, 6, 10])
        env.reset()

        with self.assertRaises(ValueError):
            env.step('surrender')  # type: ignore[arg-type]

    def test_hitting_is_available_on_an_ordinary_hand(self) -> None:
        env = FixedShoeEnv([5, 6, 6, 10])
        _, info = env.reset()

        self.assertIn(HIT, info['legal_actions'])
        self.assertIn(STAND, info['legal_actions'])

    def test_shoe_reshuffles_at_cut_card_between_rounds(self) -> None:
        env = FixedShoeEnv([5, 6, 6, 10])
        env._cards_dealt_since_shuffle = 234

        observation, _ = env.reset()

        self.assertEqual(observation.cards_remaining, 308)
        self.assertEqual(sum(observation.seen_card_counts), 3)


if __name__ == '__main__':
    unittest.main()
