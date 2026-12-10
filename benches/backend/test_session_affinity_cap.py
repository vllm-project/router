import unittest
from collections import deque

from bench_session_affinity_cap import Pending, holds_under_fair_share, replay, route, workload


class SessionAffinityCapTest(unittest.TestCase):
    def test_fair_share_matches_soft_affinity_boundary_examples(self):
        for loads, pinned, stays in (
            ([1, 1, 1], 0, True),
            ([2, 2, 1], 0, False),
            ([2, 2, 1], 1, False),
            ([0, 3, 3], 0, True),
            ([5, 1, 0], 0, False),
        ):
            with self.subTest(loads=loads, pinned=pinned):
                self.assertEqual(holds_under_fair_share(loads, pinned), stays)

    def test_at_cap_can_spill_to_a_higher_load_worker(self):
        pins = {0: 0, 7: 2}
        queues = [deque([Pending(0, 28), Pending(0, 56)]), deque([Pending(8, 8)] * 5), deque()]
        self.assertEqual(route(0, pins, queues, [0, 1, 2], None), (0, False))
        self.assertEqual(route(0, pins, queues, [0, 1, 2], 2), (1, True))
        self.assertEqual(pins[0], 0)
        self.assertEqual(route(0, pins, queues, [0, 1, 2], 2, require_lighter_worker=True), (2, True))

    def test_cap_counts_only_the_same_session(self):
        pins = {0: 0}
        queues = [deque([Pending(0, 28), Pending(8, 36)]), deque([Pending(8, 8)] * 4), deque()]
        self.assertEqual(route(0, pins, queues, [0, 1, 2], 2), (0, False))

    def test_cap_keeps_its_pin_when_no_lighter_worker_is_eligible(self):
        pins = {0: 0}
        queues = [deque([Pending(0, 28), Pending(0, 56)]), deque([Pending(8, 8)] * 3), deque()]
        self.assertEqual(route(0, pins, queues, [0, 1], 2, require_lighter_worker=True), (0, False))
        self.assertEqual(route(0, pins, queues, [0], 2), (0, False))

    def test_fair_share_rejection_still_places_by_session_counts(self):
        pins = {0: 0, 7: 2, 8: 2}
        queues = [deque([Pending(0, 28)] * 5), deque([Pending(8, 8)]), deque()]
        self.assertEqual(route(0, pins, queues, [0, 1, 2], 2), (1, False))

    def test_serial_control_matches_for_both_caps(self):
        arrivals = workload(0, 160, 1)
        baseline = replay(arrivals, seed=0, cap=None)
        self.assertEqual(replay(arrivals, seed=0, cap=2), baseline)
        self.assertEqual(replay(arrivals, seed=0, cap=2, require_lighter_worker=True), baseline)


if __name__ == "__main__":
    unittest.main()
