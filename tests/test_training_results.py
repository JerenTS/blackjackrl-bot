import json
import tempfile
import unittest
from pathlib import Path

from bot.train_q_learning import (
    basic_strategy_action,
    evaluate_same_hands,
    save_results,
)
from bot.blackjack_env import HIT, STAND


class StrategyComparisonTests(unittest.TestCase):
    def test_basic_strategy_uses_hit_stand_chart(self) -> None:
        self.assertEqual(basic_strategy_action((16, 10, False)), HIT)
        self.assertEqual(basic_strategy_action((13, 6, False)), STAND)
        self.assertEqual(basic_strategy_action((18, 7, True)), STAND)
        self.assertEqual(basic_strategy_action((18, 9, True)), HIT)

    def test_policies_are_compared_deterministically_on_all_hands(self) -> None:
        first_result = evaluate_same_hands({}, hands=25, seed=17)
        second_result = evaluate_same_hands({}, hands=25, seed=17)

        self.assertEqual(first_result, second_result)
        q_learning, basic_strategy, comparison = first_result
        for metrics in (q_learning, basic_strategy):
            self.assertEqual(
                metrics['wins'] + metrics['losses'] + metrics['ties'], 25
            )
        self.assertEqual(
            comparison['q_learning_better_hands']
            + comparison['basic_strategy_better_hands']
            + comparison['equal_hands'],
            25,
        )


class SaveResultsTests(unittest.TestCase):
    def test_saves_each_run_to_a_unique_json_file(self) -> None:
        results = {'wins': 5, 'losses': 3, 'ties': 2, 'win_rate': 0.5}

        with tempfile.TemporaryDirectory() as temp_dir:
            results_dir = Path(temp_dir) / 'results'
            first_path = save_results(results, results_dir)
            second_path = save_results(results, results_dir)

            self.assertNotEqual(first_path, second_path)
            self.assertEqual(json.loads(first_path.read_text()), results)
            self.assertEqual(json.loads(second_path.read_text()), results)


if __name__ == '__main__':
    unittest.main()
