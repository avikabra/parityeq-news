"""Regression checks for deterministic ranking and reader/reference pairing."""
import itertools
import random
import unittest
from unittest.mock import patch

from parityeq import flow, parallel


class ParallelFlowTests(unittest.TestCase):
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
