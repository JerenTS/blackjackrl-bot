import unittest

from bot.blackjack_env import HIT, STAND, BlackjackEnv


class FixedCardEnv(BlackjackEnv):
    def __init__(self, cards: list[int]) -> None:
        super().__init__(seed=0)
        self.cards = iter(cards)

    def _draw_card(self) -> int:
        return next(self.cards)


class BlackjackEnvTests(unittest.TestCase):
    def test_reset_reports_usable_ace_as_eleven(self) -> None:
        env = FixedCardEnv([1, 6, 10, 7])

        self.assertEqual(env.reset(), (17, 10, True))

    def test_hit_downgrades_ace_before_busting(self) -> None:
        env = FixedCardEnv([1, 9, 10, 7, 5])
        env.reset()

        observation, reward, done = env.step(HIT)

        self.assertEqual(observation, (15, 10, False))
        self.assertEqual(reward, 0.0)
        self.assertFalse(done)

    def test_bust_ends_hand_with_loss(self) -> None:
        env = FixedCardEnv([10, 9, 10, 7, 5])
        env.reset()

        _, reward, done = env.step(HIT)

        self.assertTrue(done)
        self.assertEqual(reward, -1.0)

    def test_stand_resolves_dealer_and_tie(self) -> None:
        env = FixedCardEnv([10, 7, 10, 7])
        env.reset()

        _, reward, done = env.step(STAND)

        self.assertTrue(done)
        self.assertEqual(reward, 0.0)

    def test_invalid_action_is_rejected(self) -> None:
        env = FixedCardEnv([10, 7, 10, 7])
        env.reset()

        with self.assertRaises(ValueError):
            env.step('double')  # type: ignore[arg-type]


if __name__ == '__main__':
    unittest.main()
