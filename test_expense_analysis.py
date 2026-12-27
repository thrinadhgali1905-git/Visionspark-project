import unittest
import pandas as pd
import numpy as np
from expense_analysis import clean_expenses, analyze_expenses

class ExpenseCleaningTests(unittest.TestCase):
    def test_normal_case(self):
        df = pd.DataFrame([
            ["2026-01-01", " food ", "Lunch", 100, "upi"],
            ["2026-01-01", " food ", "Lunch", 100, "upi"],  # exact duplicate
            ["2026-01-02", None, "Travel", np.nan, None],
        ], columns=["date", "category", "description", "amount", "payment_method"])
        clean = clean_expenses(df)
        self.assertEqual(len(clean), 2)
        self.assertIn("Food", clean["category"].tolist())
        self.assertIn("Uncategorized", clean["category"].tolist())
        self.assertFalse(clean["amount"].isna().any())
        self.assertIn("Unknown", clean["payment_method"].tolist())

    def test_empty_dataset(self):
        df = pd.DataFrame(columns=["date", "category", "description", "amount", "payment_method"])
        clean = clean_expenses(df)
        self.assertEqual(len(clean), 0)

    def test_all_amounts_missing(self):
        df = pd.DataFrame([
            ["2026-01-01", "Food", "Lunch", np.nan, "UPI"],
            ["2026-01-02", "Travel", "Bus", np.nan, "Cash"],
        ], columns=["date", "category", "description", "amount", "payment_method"])
        clean = clean_expenses(df)
        self.assertTrue((clean["amount"] == 0).all())

    def test_negative_amount(self):
        df = pd.DataFrame([
            ["2026-01-01", "Food", "Lunch", 100, "UPI"],
            ["2026-01-02", "Travel", "Bus", -50, "Cash"],
        ], columns=["date", "category", "description", "amount", "payment_method"])
        clean = clean_expenses(df)
        self.assertTrue((clean["amount"] >= 0).all())

if __name__ == "__main__":
    unittest.main()
