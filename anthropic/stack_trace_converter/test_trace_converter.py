import unittest

from trace_converter import StackSample, TraceEvent, compute_function_times, samples_to_trace


class TestStackTraceConverter(unittest.TestCase):
    def test_basic_conversion_and_closing(self):
        samples = [
            StackSample(0.0, ("main", "a", "b")),
            StackSample(1.0, ("main", "a", "c")),
            StackSample(2.0, ("main", "d")),
            StackSample(3.0, ("main", "d")),
        ]
        events = samples_to_trace(samples, close_at=4.0)
        expected = [
            TraceEvent("enter", "main", 0.0),
            TraceEvent("enter", "a", 0.0),
            TraceEvent("enter", "b", 0.0),
            TraceEvent("exit", "b", 1.0),
            TraceEvent("enter", "c", 1.0),
            TraceEvent("exit", "c", 2.0),
            TraceEvent("exit", "a", 2.0),
            TraceEvent("enter", "d", 2.0),
            TraceEvent("exit", "d", 4.0),
            TraceEvent("exit", "main", 4.0),
        ]
        self.assertEqual(events, expected)

        times = compute_function_times(events)
        self.assertEqual(times["main"], {"inclusive": 4.0, "self": 0.0})
        self.assertEqual(times["a"], {"inclusive": 2.0, "self": 0.0})
        self.assertEqual(times["b"], {"inclusive": 1.0, "self": 1.0})
        self.assertEqual(times["c"], {"inclusive": 1.0, "self": 1.0})
        self.assertEqual(times["d"], {"inclusive": 2.0, "self": 2.0})

    def test_recursive_stack(self):
        samples = [
            StackSample(0.0, ("f",)),
            StackSample(1.0, ("f", "f")),
            StackSample(3.0, ("f",)),
        ]
        events = samples_to_trace(samples, close_at=5.0)
        times = compute_function_times(events)
        self.assertEqual(times["f"]["inclusive"], 5.0)
        self.assertEqual(times["f"]["self"], 5.0)

    def test_empty_samples(self):
        self.assertEqual(samples_to_trace([]), [])


if __name__ == "__main__":
    unittest.main()
