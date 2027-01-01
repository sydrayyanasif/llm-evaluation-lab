import unittest

import experiment as e


class Tests(unittest.TestCase):
    def test_weighted_control(self):
        import benchmark

        result = benchmark.benchmark()
        matched = result.query("group == 'Matched' and detector == 'length_only'").iloc[
            0
        ]
        self.assertAlmostEqual(matched.AUC, 0.5)
        self.assertEqual(matched.weight, 464)
        e.pd.testing.assert_frame_equal(
            result, e.pd.read_csv("docs/benchmark.csv"), atol=1e-6
        )

    def test_reported_group_results(self):
        df = e.pd.read_csv("docs/grouped.csv")
        self.assertEqual(set(df.detector), {"overlap", "logistic", "length_only"})
        self.assertTrue((df.answers == 4002).all() and (df.groups == 1988).all())
        self.assertTrue(((df.lower <= df.F1) & (df.upper >= df.F1)).all())

    def test_numbers(self):
        self.assertEqual(e.evidence("cost 24", "cost 22")[1], 1)

    def test_no_pair_leakage(self):
        data = [{"question": str(i % 10)} for i in range(30)]
        a, b = e.split(data)
        self.assertFalse(set(a % 10) & set(b % 10))

    def test_perfect(self):
        self.assertEqual(e.measure(e.np.array([0, 1]), e.np.array([0.1, 0.8]))["F1"], 1)

    def test_source_groups(self):
        groups = e.source_groups(
            [
                dict(question=q, knowledge=k)
                for q, k in [("a", "A"), ("b", "a "), ("B", "new"), ("z", "zz")]
            ]
        )
        self.assertEqual(len(set(groups[:3])), 1)
        self.assertNotEqual(groups[0], groups[3])

    def test_bad_cache(self):
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            p = e.Path(d) / "data.json"
            p.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "checksum"):
                e.load(p)

    def test_browser_snapshot(self):
        text = e.Path("docs/data.js").read_text("utf8").strip()
        rows = e.json.loads(text.removeprefix("const rows=").removesuffix(";"))
        e.pd.testing.assert_frame_equal(
            e.pd.read_csv("scores.csv"), e.pd.DataFrame(rows)
        )
