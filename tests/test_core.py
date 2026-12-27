"""Rules, deterministic generation and grading regression tests."""
import copy
import unittest

import chess
from chesslab.core import (
    DataError, dataset_hash, evaluate, expected, generate, make_mate, parse_board,
    prompt, replay, special_cases, validate_cases,
)


class ChessRulesTests(unittest.TestCase):
    def setUp(self):
        self.special = {c["category"]: c for c in special_cases()}

    def test_castling_both_sides_and_rights(self):
        self.assertEqual(expected(self.special["special_castling"]), [
            "r1bq1rk1/ppppbppp/2n2n2/4p3/4P3/5N1P/PPPPBPP1/RNBQ1RK1 w - - 1 6"
        ])

    def test_en_passant_capture_and_recapture(self):
        self.assertEqual(expected(self.special["special_en_passant"]), [
            "rnbqkbnr/1p2pppp/p2p4/8/8/8/PPPP1PPP/RNBQKBNR w KQkq - 0 4"
        ])

    def test_underpromotion(self):
        self.assertEqual(expected(self.special["special_underpromotion"]), [
            "N6k/8/8/8/8/8/8/7K b - - 0 1"
        ])

    def test_capture_promotion(self):
        self.assertEqual(expected(self.special["special_capture_promotion"]), [
            "1Q5k/8/8/8/8/8/8/7K b - - 0 1"
        ])

    def test_standard_fen_en_passant_target_even_if_not_capturable(self):
        case = self.special["special_double_push"]
        correct = expected(case)[0]
        self.assertTrue(correct.endswith("b KQkq e3 0 1"))
        no_ep = correct.replace("e3", "-")
        self.assertEqual(evaluate([case], [{"id": case["id"], "answer": no_ep}], "test", "tool-free")["passed"], 0)

    def test_illegal_uci_rejected(self):
        with self.assertRaises(DataError):
            replay(chess.STARTING_FEN, ["e2e5"])

    def test_incomplete_fen_rejected(self):
        with self.assertRaises(DataError):
            parse_board("8/8/8/8/8/8/8/8")

    def test_multi_mate_all_answers_accepted(self):
        case = make_mate("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1", "synthetic_valid_position")
        self.assertEqual(set(expected(case)), {"f7f8", "f7e8", "f7h7", "f7g7"})
        for answer in expected(case):
            self.assertEqual(evaluate([case], [{"id": case["id"], "answer": answer}], "test", "tool-free")["passed"], 1)
        self.assertEqual(evaluate([case], [{"id": case["id"], "answer": "f7f6"}], "test", "tool-free")["passed"], 0)


class GradeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = generate(42, 4, 5, [8,16,24,40])
        cls.predictions = [{"id": c["id"], "answer": expected(c)[0]} for c in cls.cases]

    def test_deterministic(self):
        self.assertEqual(self.cases, generate(42,4,5,[8,16,24,40]))
        self.assertNotEqual(dataset_hash(self.cases),dataset_hash(generate(43,4,5,[8,16,24,40])))

    def test_order_independent_hash(self):
        self.assertEqual(dataset_hash(self.cases),dataset_hash(list(reversed(self.cases))))

    def test_oracle(self):
        run = evaluate(self.cases,self.predictions,"oracle","oracle")
        self.assertEqual(run["accuracy"],1)
        self.assertEqual(run["total"],14)
        self.assertEqual(sum(c["total"] for c in run["by_category"].values()),14)

    def test_absent_is_failed(self):
        run = evaluate(self.cases,self.predictions[:-1],"partial","tool-free")
        self.assertEqual((run["passed"],run["missing"],run["attempted"]),(13,1,13))

    def test_duplicate_and_unknown(self):
        with self.assertRaises(DataError):
            evaluate(self.cases,self.predictions+[self.predictions[0]],"test","tool-free")
        with self.assertRaises(DataError):
            evaluate(self.cases,[{"id":"unknown","answer":"e2e4"}],"test","tool-free")

    def test_reveal_opt_in(self):
        self.assertNotIn("accepted_answers", evaluate(self.cases,self.predictions,"x","tool-free")["results"][0])
        self.assertIn("accepted_answers", evaluate(self.cases,self.predictions,"x","tool-free",True)["results"][0])

    def test_prompt_answer_format_and_cardinality(self):
        mate = self.cases[-1]
        self.assertNotIn("mate_multiple", prompt(mate))
        self.assertIn("UCI", prompt(mate))
        state = self.cases[0]
        self.assertIn(state["start_fen"],prompt(state))
        self.assertIn(state["moves"][0],prompt(state))

    def test_case_tampering(self):
        altered = copy.deepcopy(self.cases)
        altered[0]["id"] = "wrong"
        with self.assertRaises(DataError):
            validate_cases(altered)


if __name__ == "__main__":
    unittest.main()
