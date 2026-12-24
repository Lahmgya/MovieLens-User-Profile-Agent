import unittest
from unittest.mock import patch
import io
import json
from assistant import ask, lookup
from main import evaluate, ratio, build


class Checks(unittest.TestCase):
    def test_tie(self):
        self.assertEqual(evaluate([([1], 0, 0), ([1], 1, 0)], [0])["auc"], .5)

    def test_empty_profile(self):
        self.assertEqual(ratio((0, 0)), .5)
        self.assertIn("error", lookup("profile", -1))

    def test_time_batch(self):
        movies = [{"movieId": "1", "genres": "Drama"}]
        events = [dict(timestamp=str(t), movieId="1", userId=str(u), rating="5")
                  for t, u in [(1, 1), (1, 2), (2, 3), (3, 4)]]
        with patch("main.read_table", side_effect=[movies, events]):
            samples, _, _ = build()
        self.assertEqual(samples[0][0], samples[1][0])
        self.assertGreater(samples[2][0][2], 0)

    def test_agent(self):
        replies = [{"role": "assistant", "tool_calls": [{"function": {"name": "profile"}}]},
                   {"role": "assistant", "content": "ok"}]
        with patch("assistant.urlopen", side_effect=[
                io.BytesIO(json.dumps({"message": r}).encode()) for r in replies]) as api:
            self.assertEqual(ask("偏好", 1, "mock"), "ok")
            body = json.loads(api.call_args.args[0].data)
            self.assertEqual(json.loads(body["messages"][-1]["content"]), lookup("profile", 1))

    def test_guard(self):
        with self.assertRaises(ValueError):
            lookup("shell", 1)
