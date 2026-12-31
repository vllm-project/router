import unittest

from bench_encode_item_load import Arrival, MockEncoder, replay, workload


class EncodeLoadReplayTest(unittest.TestCase):
    def test_unequal_batches_with_equal_batch_counts(self):
        arrivals = [Arrival(0, 8, 0), Arrival(0, 1, 1), Arrival(1, 1)]
        batches = replay(arrivals, count_items=False)
        items = replay(arrivals, count_items=True)

        self.assertEqual(batches["probe_routes"], [0])
        self.assertEqual(batches["probe_queue_p95_ms"], 65)
        self.assertEqual(items["probe_routes"], [1])
        self.assertEqual(items["probe_queue_p95_ms"], 9)

    def test_share_of_pending_batches_can_invert_the_item_count(self):
        arrivals = [Arrival(0, 8, 0), Arrival(0, 1, 1), Arrival(0, 1, 1), Arrival(1, 1)]
        self.assertEqual(replay(arrivals, count_items=False)["probe_routes"], [0])
        self.assertEqual(replay(arrivals, count_items=True)["probe_routes"], [1])

    def test_pending_counts_include_queued_and_executing_until_completion(self):
        encoder = MockEncoder()
        first = encoder.submit(Arrival(0, 2, 0))
        second = encoder.submit(Arrival(1, 1, 0))
        self.assertEqual(second.start_ms, first.finish_ms)
        encoder.advance(first.finish_ms - 1)
        self.assertEqual(encoder.outstanding_items(), 3)
        encoder.advance(first.finish_ms)
        self.assertEqual(encoder.outstanding_items(), 1)
        encoder.advance(second.finish_ms)
        self.assertEqual(encoder.outstanding_items(), 0)

    def test_policies_agree_when_each_batch_has_one_item(self):
        arrivals = workload(0, 32, mixed=False)
        self.assertEqual(replay(arrivals, count_items=False), replay(arrivals, count_items=True))

        busy = [Arrival(0, 1, 0), Arrival(0, 1, 0), Arrival(0, 1, 1), Arrival(1, 1)]
        expected = replay(busy, count_items=False)
        self.assertEqual(expected["probe_routes"], [1])
        self.assertEqual(replay(busy, count_items=True), expected)

    def test_ties_rotate_between_encoders(self):
        arrivals = [Arrival(0, 1), Arrival(15, 1), Arrival(30, 1)]
        self.assertEqual(replay(arrivals, count_items=False)["probe_routes"], [0, 1, 0])


if __name__ == "__main__":
    unittest.main()
