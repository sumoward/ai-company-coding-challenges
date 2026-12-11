import unittest

from best_of_n import (
    MathProblem,
    ScoredCandidate,
    analyze_scaling_by_n,
    evaluate_problem,
    extract_boxed_answer,
    filter_math_problems,
    generate_dataset_card,
    select_majority_vote,
    select_max_reward,
    select_weighted_best_of_n,
    sigmoid,
)


class TestBestOfN(unittest.TestCase):
    def test_extract_boxed_nested_braces(self):
        sol = "First simplify \\boxed{1}, wait actually the answer is \\boxed{\\frac{3}{4}}."
        self.assertEqual(extract_boxed_answer(sol), "\\frac{3}{4}")
        self.assertIsNone(extract_boxed_answer("No boxed answer here"))
        self.assertIsNone(extract_boxed_answer("Broken \\boxed{1 + {2"))

    def test_weighted_selection_beats_majority_vote_when_prm_is_calibrated(self):
        # 3 wrong candidates with low PRM scores vs 2 right candidates with high PRM scores
        cands = [
            ScoredCandidate("wrong", "7", [0.2, 0.15]),
            ScoredCandidate("wrong", "7", [0.3, 0.20]),
            ScoredCandidate("wrong", "7", [0.25, 0.10]),
            ScoredCandidate("right", "4", [0.85, 0.92]),
            ScoredCandidate("right", "4", [0.90, 0.88]),
        ]
        self.assertEqual(select_majority_vote(cands), "7")
        self.assertEqual(select_weighted_best_of_n(cands), "4")
        self.assertEqual(select_max_reward(cands), "4")

    def test_filter_math_problems_level_1_to_3(self):
        probs = [MathProblem(f"p{i}", "q", "1", level=(i % 5) + 1) for i in range(50)]
        filtered = filter_math_problems(probs, max_level=3, limit=20)
        self.assertEqual(len(filtered), 20)
        self.assertTrue(all(1 <= p.level <= 3 for p in filtered))

    def test_scaling_analysis_and_dataset_card(self):
        p1 = MathProblem("p1", "1+1", "2", level=1)
        p2 = MathProblem("p2", "2+2", "4", level=2)
        c1 = [
            ScoredCandidate("wrong", "3", [0.1]),
            ScoredCandidate("right", "2", [0.9]),
            ScoredCandidate("right", "2", [0.85]),
            ScoredCandidate("wrong", "5", [0.2]),
        ]
        c2 = [
            ScoredCandidate("right", "4", [0.95]),
            ScoredCandidate("right", "4", [0.90]),
            ScoredCandidate("wrong", "5", [0.1]),
            ScoredCandidate("wrong", "6", [0.1]),
        ]
        scaling = analyze_scaling_by_n([p1, p2], [c1, c2], ns=(1, 2, 4))
        self.assertAlmostEqual(scaling[1]["weighted_bon"], 0.5)
        self.assertAlmostEqual(scaling[2]["weighted_bon"], 1.0)
        self.assertAlmostEqual(scaling[4]["weighted_bon"], 1.0)

        results = [
            evaluate_problem(p1, "\\boxed{3}", c1),
            evaluate_problem(p2, "\\boxed{4}", c2),
        ]
        card = generate_dataset_card(results, n_samples=4)
        self.assertIn("Greedy (N=1) | 50.0%", card)
        self.assertIn("Weighted Best-of-N (N=4) | 100.0%", card)
        self.assertIn("p1", card)

    def test_sigmoid_bounds(self):
        self.assertAlmostEqual(sigmoid(0.0), 0.5)
        self.assertGreater(sigmoid(10.0), 0.999)
        self.assertLess(sigmoid(-10.0), 0.001)


if __name__ == "__main__":
    unittest.main()
