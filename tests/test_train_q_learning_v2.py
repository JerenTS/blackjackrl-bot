import json
import tempfile
import unittest
from pathlib import Path

from botv2.blackjack_env import (
    DOUBLE,
    HIT,
    SPLIT,
    STAND,
    BlackjackEnv,
    BlackjackObservation,
    HandState,
)
from botv2.train_q_learning import (
    basic_strategy_action,
    evaluate_same_deals,
    save_q_table,
    save_results,
    train,
)


def observation_for(cards: tuple[int, ...], dealer_upcard: int) -> BlackjackObservation:
    hand = HandState(
        cards=cards,
        wager=1,
        from_split=False,
        split_aces=False,
        natural=False,
        complete=False,
        busted=False,
    )
    return BlackjackObservation(
        dealer_upcard=dealer_upcard,
        hands=(hand,),
        active_hand_index=0,
        seen_card_counts=(0,) * 13,
        cards_remaining=300,
    )


class V2TrainingTests(unittest.TestCase):
    def test_standard_strategy_uses_splits_doubles_and_hit_stand_chart(self) -> None:
        pair_eights = observation_for((8, 8), 10)
        hard_eleven = observation_for((5, 6), 1)
        soft_eighteen = observation_for((1, 7), 9)

        self.assertEqual(
            basic_strategy_action(pair_eights, (HIT, STAND, DOUBLE, SPLIT)),
            SPLIT,
        )
        self.assertEqual(
            basic_strategy_action(hard_eleven, (HIT, STAND, DOUBLE)),
            DOUBLE,
        )
        self.assertEqual(
            basic_strategy_action(soft_eighteen, (HIT, STAND, DOUBLE)),
            HIT,
        )

    def test_training_and_paired_evaluation_are_repeatable(self) -> None:
        q_table = train(BlackjackEnv(seed=13), episodes=100, seed=14)
        first = evaluate_same_deals(q_table, hands=30, seed=15)
        second = evaluate_same_deals(q_table, hands=30, seed=15)

        self.assertTrue(q_table)
        self.assertEqual(first, second)
        learned, standard, comparison = first
        for metrics in (learned, standard):
            self.assertEqual(
                metrics['wins'] + metrics['losses'] + metrics['ties'], 30
            )
        self.assertEqual(sum(comparison.values()), 30)

    def test_saves_q_table_and_each_run_report(self) -> None:
        q_table = train(BlackjackEnv(seed=1), episodes=20, seed=2)
        learned, standard, comparison = evaluate_same_deals(
            q_table, hands=10, seed=3
        )
        results = {
            'episodes': 20,
            'q_learning': learned,
            'standard_strategy': standard,
            'paired_comparison': comparison,
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            q_table_path = root / 'q_table.json'
            results_dir = root / 'results'
            save_q_table(q_table, q_table_path)
            result_path = save_results(results, results_dir)

            self.assertTrue(json.loads(q_table_path.read_text()))
            self.assertEqual(json.loads(result_path.read_text()), results)
            self.assertEqual(result_path.parent, results_dir)


if __name__ == '__main__':
    unittest.main()
