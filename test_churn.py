import json
import unittest
import numpy as np
from fastapi.testclient import TestClient
from api import app
from cohort import generate
from pipeline import OUT, split, features, segments, load, score


class ChurnTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = generate()
        cls.bundle = load()
        cls.client = TestClient(app)
        cls.example = {"contract": "Monthly", "tenure": 6, "monthly_bill": 700}

    def test_reproducible_cohort(self):
        self.assertTrue(self.data.equals(generate()))
        self.assertTrue(self.data.account_id.is_unique)

    def test_split_integrity(self):
        parts = split(self.data)
        self.assertEqual([len(f) for f in parts], [4800, 1600, 1600])
        self.assertEqual(len(set.union(*(set(f.account_id) for f in parts))), len(self.data))

    def test_features(self):
        x = features(self.data)
        self.assertEqual(x.shape[1], 21)
        self.assertTrue({"churn", "account_id"}.isdisjoint(x.columns))
        self.assertEqual(set(x.columns), set(self.bundle[1]))

    def test_sql_reconciliation(self):
        seg = segments(self.data)
        self.assertEqual(seg.accounts.sum(), len(self.data))
        self.assertEqual(seg.cancellations.sum(), self.data.churn.sum())
        self.assertEqual(seg.missing_bills.sum(), self.data.monthly_bill.isna().sum())

    def test_validation_and_test(self):
        report = json.loads((OUT / "metrics.json").read_text())
        self.assertEqual(report["selected"], report["validation"][0]["model"])
        self.assertEqual(len(report["validation"]), 6)
        self.assertTrue(0 <= report["test"]["roc_auc"] <= 1)

    def test_api_matches_direct_prediction(self):
        self.assertEqual(self.client.get("/health").status_code, 200)
        response = self.client.post("/predict", json=self.example)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), score(self.bundle, self.example))
        self.assertTrue(0 <= response.json()["probability"] <= 1)

    def test_invalid_payload(self):
        for key, val in [("churn", 1), ("tenure", -1), ("contract", "unknown"), ("monthly_bill", 0)]:
            response = self.client.post("/predict", json={**self.example, key: val})
            self.assertEqual(response.status_code, 422)

    def test_missing_values(self):
        probs = self.bundle[0].predict_proba(features(self.data[self.data.monthly_bill.isna()]))
        self.assertTrue(np.isfinite(probs).all())
