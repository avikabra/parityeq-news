"""Regression checks for deterministic ranking and reader/reference pairing."""
import itertools
import random
import tempfile
import threading
import unittest
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import run_flow
from parityeq import flow, parallel, questionnaire


class ParallelFlowTests(unittest.TestCase):
    def test_an_available_swap_worker_can_start_the_next_pair(self):
        later_started = threading.Event()

        def score(candidate):
            if candidate == 0:
                self.assertTrue(later_started.wait(timeout=3))
            if candidate == 2:
                later_started.set()
            return candidate

        with parallel.workers(1, 2):
            self.assertEqual(list(parallel.map_swaps(score, range(5))), list(range(5)))

    def test_format_audit_records_missing_and_different_answers(self):
        def ready(value):
            future = Future()
            future.set_result(value)
            return future

        observations = [("date1", "digest", "reader", [2, 3], ready([2, 3])),
                        ("date1", "digest", "reader", [1, 2], ready([3, 2])),
                        ("date1", "full coverage", "reader", [2, 1], ready(None))]
        with tempfile.TemporaryDirectory() as temp, patch.object(run_flow, "OUT", Path(temp)):
            run_flow.write_format_audit(observations, ["reader"])
            table = pd.read_csv(Path(temp) / "format_validation.csv").set_index("source")
        self.assertEqual(table.loc["digest", "identical_vectors"], 1)
        self.assertEqual(table.loc["digest", "different_items"], 1)
        self.assertEqual(table.loc["digest", "paired_items"], 4)
        self.assertEqual(table.loc["full coverage", "administrations"], 1)
        self.assertEqual(table.loc["full coverage", "both_valid"], 0)

    def test_direct_schema_uses_the_exact_existing_fallback_request(self):
        state = {"name": "Reader", "affinity": {}, "beliefs": {}}
        questions = [{"question": "Scale item?", "contested": True}]
        calls = []
        def response(model, prompt, **kwargs):
            calls.append((model, prompt, kwargs))
            return {"answers": [4], "reasoning": "Some evidence."} if kwargs.get("response_schema") else {"answers": []}
        with patch.object(questionnaire.llm, "chat_json", response):
            ordinary = questionnaire.administer(state, questions, model="test")
            direct = questionnaire.administer(state, questions, model="test", structured_only=True)
        self.assertEqual(ordinary, direct)
        self.assertEqual(ordinary, [4])
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[1], calls[2])

    def test_exact_pruning_preserves_steepest_swap_with_ties_and_missing_readers(self):
        orders = list(itertools.permutations(range(5), 3))
        people = list(range(6))
        questions = [{"contested": True, "options": ["a", "b", "c", "d", "e"]}]
        inputs = (list(range(5)), {}, {}, people, [[3]] * len(people), questions)
        for seed in range(20):
            rng = random.Random(seed)
            costs = {order: rng.randrange(4) / 10 for order in orders}
            responses = {order: [rng.choice([None, 1, 2, 3, 4, 5]) for _ in people]
                         for order in orders}

            def read(group, feed, questions, model):
                order = tuple(article for article, _ in feed)
                return [None if responses[order][p] is None else [responses[order][p]]
                        for p in group]

            with self.subTest(seed=seed), patch.object(flow.C, "DIGEST_SIZE", 3), \
                    patch.object(flow, "article_score", lambda pool, order: costs[tuple(order)]), \
                    patch.object(flow, "read_and_answer", read):
                serial = flow.choose(*inputs)
                with parallel.workers(8, 4, 2):
                    self.assertEqual(flow.choose(*inputs), serial)

    def test_overlapping_shuffles_preserves_reader_means_and_missing_order_counts(self):
        people = [0, 1, 2, 3, 4]
        articles = [1, 2, 3, 4]
        def read(person, feed, model):
            first = feed[0][0]
            return None if (person + first) % 4 == 0 else (person, first)

        def answer(state, qs, model):
            person, first = state
            return [person + 1, None if person == 0 else first]

        args = (people, articles, {}, [1, 2], "test")
        with patch.object(flow.readers, "read_feed", read), patch.object(flow.questionnaire, "administer", answer):
            expected_counts, actual_counts = [], []
            expected = flow.reference(*args, valid_orders=expected_counts)
            actual = flow.reference(*args, workers=4, valid_orders=actual_counts)
        self.assertEqual(expected, actual)
        self.assertEqual(expected_counts, actual_counts)


if __name__ == "__main__":
    unittest.main()
