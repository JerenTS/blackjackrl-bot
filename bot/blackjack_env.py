# Written with copilot
"""A small, headless blackjack environment for reinforcement learning."""

import random
from typing import Literal

Action = Literal['hit', 'stand']
Observation = tuple[int, int, bool]

HIT: Action = 'hit'
STAND: Action = 'stand'
ACTIONS = (HIT, STAND)


class BlackjackEnv:
    """Blackjack with hit/stand actions and an infinite-deck approximation.

    The dealer stands on all 17s. A win is +1, a loss is -1, and a tie is 0.
    Natural blackjacks do not receive a special payout.
    """

    def __init__(self, seed: int | None = None) -> None:
        self._rng = random.Random(seed)
        self.player_hand: list[int] = []
        self.dealer_hand: list[int] = []
        self._done = True

    def reset(self) -> Observation:
        """Start a new hand and return (player total, dealer upcard, usable ace)."""
        self.player_hand = [self._draw_card(), self._draw_card()]
        self.dealer_hand = [self._draw_card(), self._draw_card()]
        self._done = False
        return self._observation()

    def step(self, action: Action) -> tuple[Observation, float, bool]:
        """Apply hit or stand; return the next observation, reward, and done flag."""
        if self._done:
            raise RuntimeError('The hand is over; call reset() before step().')
        if action not in ACTIONS:
            raise ValueError(f'Action must be one of {ACTIONS}, got {action!r}.')

        if action == HIT:
            self.player_hand.append(self._draw_card())
            player_total, _ = self._hand_value(self.player_hand)
            if player_total > 21:
                self._done = True
                return self._observation(), -1.0, True
            return self._observation(), 0.0, False

        while self._hand_value(self.dealer_hand)[0] < 17:
            self.dealer_hand.append(self._draw_card())

        player_total, _ = self._hand_value(self.player_hand)
        dealer_total, _ = self._hand_value(self.dealer_hand)
        self._done = True

        if dealer_total > 21 or player_total > dealer_total:
            reward = 1.0
        elif player_total < dealer_total:
            reward = -1.0
        else:
            reward = 0.0
        return self._observation(), reward, True

    def _draw_card(self) -> int:
        """Draw a value from a freshly shuffled, effectively infinite deck."""
        rank = self._rng.randint(1, 13)
        return min(rank, 10)

    @staticmethod
    def _hand_value(hand: list[int]) -> tuple[int, bool]:
        total = sum(hand)
        aces = hand.count(1)
        usable_ace = aces > 0 and total + 10 <= 21
        if usable_ace:
            total += 10
        return total, usable_ace

    def _observation(self) -> Observation:
        player_total, usable_ace = self._hand_value(self.player_hand)
        return player_total, self.dealer_hand[0], usable_ace
