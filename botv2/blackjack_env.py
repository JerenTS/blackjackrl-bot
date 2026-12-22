# Written with copilot
"""Six-deck blackjack environment with common casino rules."""

import random
from dataclasses import dataclass
from typing import Literal

Action = Literal['hit', 'stand', 'double', 'split']

HIT: Action = 'hit'
STAND: Action = 'stand'
DOUBLE: Action = 'double'
SPLIT: Action = 'split'
ACTIONS: tuple[Action, ...] = (HIT, STAND, DOUBLE, SPLIT)

DECKS = 6
CARDS_PER_DECK = 52
RESHUFFLE_PENETRATION = 0.75
MAX_SPLIT_HANDS = 4


@dataclass(frozen=True)
class HandState:
    cards: tuple[int, ...]
    wager: int
    from_split: bool
    split_aces: bool
    natural: bool
    complete: bool
    busted: bool


@dataclass(frozen=True)
class BlackjackObservation:
    dealer_upcard: int
    hands: tuple[HandState, ...]
    active_hand_index: int
    seen_card_counts: tuple[int, ...]
    cards_remaining: int

    @property
    def active_hand(self) -> HandState:
        return self.hands[self.active_hand_index]

    @property
    def player_total(self) -> int:
        return hand_value(self.active_hand.cards)[0]

    @property
    def usable_ace(self) -> bool:
        return hand_value(self.active_hand.cards)[1]


@dataclass(frozen=True)
class BettingObservation:
    seen_card_counts: tuple[int, ...]
    cards_remaining: int

    @property
    def true_count(self) -> int:
        return hi_lo_true_count(self.seen_card_counts, self.cards_remaining)


@dataclass
class _Hand:
    cards: list[int]
    wager: int = 1
    from_split: bool = False
    split_aces: bool = False
    natural: bool = False
    complete: bool = False
    busted: bool = False


def card_value(rank: int) -> int:
    """Return a card's blackjack value; ranks are Ace=1 through King=13."""
    if not 1 <= rank <= 13:
        raise ValueError(f'Card rank must be between 1 and 13, got {rank}.')
    return min(rank, 10)


def hand_value(cards: tuple[int, ...] | list[int]) -> tuple[int, bool]:
    """Return a hand total and whether an Ace is currently valued at 11."""
    total = sum(card_value(rank) for rank in cards)
    aces = sum(rank == 1 for rank in cards)
    usable_ace = aces > 0 and total + 10 <= 21
    if usable_ace:
        total += 10
    return total, usable_ace


def hi_lo_true_count(seen_card_counts: tuple[int, ...], cards_remaining: int) -> int:
    if len(seen_card_counts) != 13:
        raise ValueError('seen_card_counts must contain counts for all 13 ranks')
    if cards_remaining <= 0:
        raise ValueError('cards_remaining must be greater than zero')

    running_count = sum(seen_card_counts[1:6]) - sum(
        seen_card_counts[index] for index in (0, 9, 10, 11, 12)
    )
    decks_remaining = max(cards_remaining / CARDS_PER_DECK, 0.25)
    return max(-5, min(5, round(running_count / decks_remaining)))


class BlackjackEnv:
    """A persistent six-deck shoe with hit, stand, double, and split actions.

    The dealer hits soft 17. A natural blackjack pays 3:2, doubles are allowed
    on any two-card hand (including after a split), and pairs can be split into
    at most four hands. Split Aces receive one card and cannot be resplit.
    Insurance and surrender are not offered. Pair splitting requires identical
    ranks, so different ten-valued ranks cannot be split together.

    Rewards are net units of the original wager, summed across split hands.
    reset() returns (observation, info); step() returns the Gymnasium-style
    (observation, reward, terminated, truncated, info) tuple. A dealer or player
    natural is resolved by the only legal action, stand.
    """

    def __init__(self, seed: int | None = None) -> None:
        self._rng = random.Random(seed)
        self._shoe: list[int] = []
        self._seen_card_counts = [0] * 13
        self._cards_dealt_since_shuffle = 0
        self._hands: list[_Hand] = []
        self._dealer_cards: list[int] = []
        self._dealer_hole_revealed = False
        self._dealer_upcard = 0
        self._dealer_has_blackjack = False
        self._active_hand_index = 0
        self._initial_wager = 1
        self._done = True
        self._round_reward = 0.0
        self._new_shoe()

    @property
    def cards_remaining(self) -> int:
        return len(self._shoe)

    def betting_observation(self) -> BettingObservation:
        """Return public count information available before the next deal."""
        if not self._done:
            raise RuntimeError('Betting information is available between rounds.')

        cut_card = int(DECKS * CARDS_PER_DECK * RESHUFFLE_PENETRATION)
        if self._cards_dealt_since_shuffle >= cut_card:
            return BettingObservation(
                seen_card_counts=(0,) * 13,
                cards_remaining=DECKS * CARDS_PER_DECK,
            )
        return BettingObservation(
            seen_card_counts=tuple(self._seen_card_counts),
            cards_remaining=len(self._shoe),
        )

    def reset(
        self, seed: int | None = None, wager: int = 1
    ) -> tuple[BlackjackObservation, dict[str, object]]:
        """Deal a new round, reshuffling at the cut card or when reseeded."""
        if not self._done:
            raise RuntimeError('The round is active; finish it before reset().')
        if not isinstance(wager, int) or isinstance(wager, bool) or wager < 1:
            raise ValueError('wager must be a positive integer')

        if seed is not None:
            self._rng = random.Random(seed)
            self._new_shoe()
        elif self._cards_dealt_since_shuffle >= int(
            DECKS * CARDS_PER_DECK * RESHUFFLE_PENETRATION
        ):
            self._new_shoe()

        player_first = self._draw_card(exposed=True)
        self._dealer_upcard = self._draw_card(exposed=True)
        player_second = self._draw_card(exposed=True)
        dealer_hole = self._draw_card(exposed=False)
        self._dealer_cards = [self._dealer_upcard, dealer_hole]
        self._dealer_hole_revealed = False
        self._initial_wager = wager

        player_natural = hand_value([player_first, player_second])[0] == 21
        self._hands = [
            _Hand(
                cards=[player_first, player_second],
                wager=wager,
                natural=player_natural,
            )
        ]
        self._dealer_has_blackjack = hand_value(self._dealer_cards)[0] == 21
        self._active_hand_index = 0
        self._round_reward = 0.0
        self._done = False
        return self._observation(), self._info()

    def available_actions(self) -> tuple[Action, ...]:
        """Return the legal actions for the active hand."""
        if self._done:
            return ()

        hand = self._hands[self._active_hand_index]
        total, _ = hand_value(hand.cards)
        if (
            self._dealer_has_blackjack
            or hand.natural
            or hand.split_aces
            or total >= 21
        ):
            return (STAND,)

        actions: list[Action] = [HIT, STAND]
        if len(hand.cards) == 2:
            actions.append(DOUBLE)
            can_split = (
                hand.cards[0] == hand.cards[1]
                and len(self._hands) < MAX_SPLIT_HANDS
                and not hand.split_aces
            )
            if can_split:
                actions.append(SPLIT)
        return tuple(actions)

    def step(
        self, action: Action
    ) -> tuple[BlackjackObservation, float, bool, bool, dict[str, object]]:
        """Apply one legal action and return observation, reward, and status."""
        if self._done:
            raise RuntimeError('The round is over; call reset() before step().')
        legal_actions = self.available_actions()
        if action not in legal_actions:
            raise ValueError(
                f'Action must be one of {legal_actions}, got {action!r}.'
            )

        hand = self._hands[self._active_hand_index]
        if action == STAND:
            hand.complete = True
        elif action == HIT:
            self._hit(hand)
        elif action == DOUBLE:
            hand.wager *= 2
            self._hit(hand)
            hand.complete = True
        else:
            self._split_active_hand()

        self._advance_or_settle()
        return (
            self._observation(),
            self._round_reward,
            self._done,
            False,
            self._info(),
        )

    def _hit(self, hand: _Hand) -> None:
        hand.cards.append(self._draw_card(exposed=True))
        total, _ = hand_value(hand.cards)
        if total > 21:
            hand.busted = True
            hand.complete = True
        elif total == 21:
            hand.complete = True

    def _split_active_hand(self) -> None:
        hand = self._hands[self._active_hand_index]
        first_card, second_card = hand.cards
        is_aces = first_card == 1
        first_hand = _Hand(
            cards=[first_card, self._draw_card(exposed=True)],
            wager=hand.wager,
            from_split=True,
            split_aces=is_aces,
            complete=is_aces,
        )
        second_hand = _Hand(
            cards=[second_card, self._draw_card(exposed=True)],
            wager=hand.wager,
            from_split=True,
            split_aces=is_aces,
            complete=is_aces,
        )
        self._hands[self._active_hand_index : self._active_hand_index + 1] = [
            first_hand,
            second_hand,
        ]

    def _advance_or_settle(self) -> None:
        while self._active_hand_index < len(self._hands):
            if not self._hands[self._active_hand_index].complete:
                return
            self._active_hand_index += 1

        self._round_reward = self._settle_round()
        self._active_hand_index = len(self._hands) - 1
        self._done = True

    def _settle_round(self) -> float:
        self._reveal_dealer_hole()
        dealer_total, dealer_soft = hand_value(self._dealer_cards)
        any_live_hand = any(not hand.busted for hand in self._hands)

        if not self._dealer_has_blackjack and any_live_hand:
            while dealer_total < 17 or (dealer_total == 17 and dealer_soft):
                self._dealer_cards.append(self._draw_card(exposed=True))
                dealer_total, dealer_soft = hand_value(self._dealer_cards)

        dealer_bust = dealer_total > 21
        reward = 0.0
        for hand in self._hands:
            player_total, _ = hand_value(hand.cards)
            if hand.busted:
                reward -= hand.wager
            elif self._dealer_has_blackjack:
                if not hand.natural:
                    reward -= hand.wager
            elif hand.natural:
                reward += 1.5 * hand.wager
            elif dealer_bust or player_total > dealer_total:
                reward += hand.wager
            elif player_total < dealer_total:
                reward -= hand.wager
        return reward

    def _draw_card(self, exposed: bool) -> int:
        if not self._shoe:
            raise RuntimeError('The shoe ran out of cards before the round ended.')
        rank = self._shoe.pop()
        self._cards_dealt_since_shuffle += 1
        if exposed:
            self._seen_card_counts[rank - 1] += 1
        return rank

    def _reveal_dealer_hole(self) -> None:
        if not self._dealer_hole_revealed:
            self._seen_card_counts[self._dealer_cards[1] - 1] += 1
            self._dealer_hole_revealed = True

    def _new_shoe(self) -> None:
        self._shoe = [
            rank
            for _ in range(DECKS)
            for _ in range(4)
            for rank in range(1, 14)
        ]
        self._rng.shuffle(self._shoe)
        self._seen_card_counts = [0] * 13
        self._cards_dealt_since_shuffle = 0

    def _observation(self) -> BlackjackObservation:
        hands = tuple(
            HandState(
                cards=tuple(hand.cards),
                wager=hand.wager,
                from_split=hand.from_split,
                split_aces=hand.split_aces,
                natural=hand.natural,
                complete=hand.complete,
                busted=hand.busted,
            )
            for hand in self._hands
        )
        return BlackjackObservation(
            dealer_upcard=self._dealer_upcard,
            hands=hands,
            active_hand_index=self._active_hand_index,
            seen_card_counts=tuple(self._seen_card_counts),
            cards_remaining=len(self._shoe),
        )

    def _info(self) -> dict[str, object]:
        info: dict[str, object] = {
            'legal_actions': self.available_actions(),
            'cards_remaining': len(self._shoe),
            'cards_dealt_since_shuffle': self._cards_dealt_since_shuffle,
            'initial_wager': self._initial_wager,
        }
        if self._done:
            info['dealer_hand'] = tuple(self._dealer_cards)
        return info
