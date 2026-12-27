import gc
import tempfile
import unittest
from pathlib import Path

import pandas as pd

import db
from dataset_config import department_for, departments_for
from hmm import (
    HMM_EXAMPLES,
    build_hmm_model,
    emission_probabilities,
    transition_probabilities,
    viterbi,
    viterbi_with_trace,
)
from model_registry import load_models
from nlp import CFPB_DATASET, analyze, preprocess, train, validate_dataset
from reports import complaints_csv, pdf_report


class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models, cls.metrics = train(save_models=False)

    def test_preprocess_preserves_negation(self):
        result = preprocess("I did not receive the package")
        self.assertIn("not", result["filtered"])
        self.assertIn("packag", result["stems"])

    def test_models_and_manual_review(self):
        for model in self.models.values():
            refund = analyze("My refund has not arrived", model)
            self.assertEqual(refund["category"], "Refund")
            urgent = analyze("An unauthorized transaction used my card.", model)
            self.assertEqual(urgent["priority"], "High")
            unknown = analyze("zzzzzz qqqqqq", model)
            self.assertEqual(unknown["category"], "Manual Review")
            self.assertTrue(unknown["manual_review"])

    def test_stratified_metrics_are_actual(self):
        for result in self.metrics.values():
            self.assertGreater(result["accuracy"], 0)
            self.assertGreater(result["train_size"], 0)
            self.assertGreater(result["test_size"], 0)
            self.assertIn("report", result)

    def test_database_ticket_tracking_updates_and_notes(self):
        old_db = db.DB
        with tempfile.TemporaryDirectory() as directory:
            try:
                db.DB = Path(directory) / "test.db"
                result = analyze("My refund has not arrived", next(iter(self.models.values())))
                ticket = db.save("My refund has not arrived", result, "Refund issue")
                detail = db.get_by_ticket(ticket)
                self.assertIsNotNone(detail)
                self.assertTrue(detail["ticket_id"].startswith("CIQ-"))
                db.update_status(ticket, "Resolved")
                db.assign_department(ticket, "Finance")
                db.add_note(ticket, "Customer provided the invoice.")
                updated = db.get_by_ticket(ticket)
                self.assertEqual(updated["status"], "Resolved")
                self.assertEqual(updated["department"], "Finance")
                self.assertEqual(updated["notes"][0]["note"], "Customer provided the invoice.")
                self.assertGreaterEqual(len(updated["status_history"]), 2)
                cfpb_result = {
                    "category": "Credit card",
                    "department": department_for("cfpb", "Credit card"),
                    "sentiment": "Negative",
                    "priority": "High",
                    "confidence": 0.9,
                }
                cfpb_ticket = db.save(
                    "A disputed card transaction.",
                    cfpb_result,
                    "Card dispute",
                    dataset_key="cfpb",
                )
                cfpb_detail = db.get_by_ticket(cfpb_ticket)
                self.assertEqual(cfpb_detail["dataset_key"], "cfpb")
                self.assertEqual(cfpb_detail["category"], "Credit card")
                self.assertEqual(len(db.all_rows("cfpb")), 1)
                self.assertEqual(len(db.all_rows("synthetic")), 1)
            finally:
                db.DB = old_db
                gc.collect()

    def test_dataset_validation(self):
        df, stats = validate_dataset()
        self.assertEqual(set(df.columns), {"text", "category"})
        self.assertGreater(stats["usable_count"], 0)

    def test_csv_and_pdf_reports(self):
        frame = pd.DataFrame([{
            "ticket_id": "CIQ-TEST",
            "title": "Test",
            "category": "Refund",
            "department": "Refund Department",
            "priority": "Medium",
            "status": "Pending",
            "created_at": "2026-12-26",
        }])
        self.assertIn(b"ticket_id", complaints_csv(frame))
        self.assertTrue(pdf_report(frame).startswith(b"%PDF"))

    def test_hmm_viterbi(self):
        tokens = ["The", "dog", "barks"]
        tags = ["DT", "NN", "VBZ"]
        emissions = emission_probabilities(tokens, tags)
        transitions = transition_probabilities(tags)
        path, probability, steps = viterbi(
            tokens,
            sorted(set(tags)),
            {"DT": 1.0, "NN": 0.0, "VBZ": 0.0},
            emissions,
            transitions,
        )
        self.assertEqual(path, tags)
        self.assertGreater(probability, 0)
        self.assertEqual(len(steps), len(tokens))

    def test_cfpb_dataset_is_clean_and_uses_product_labels(self):
        frame, stats = validate_dataset(CFPB_DATASET)
        self.assertEqual(stats["usable_count"], 1106)
        self.assertEqual(frame["category"].nunique(), 12)
        self.assertEqual(
            frame["category"].value_counts()["Credit reporting, credit repair services, or other personal consumer reports"],
            6,
        )
        self.assertNotIn("Delivery", set(frame["category"]))
        self.assertIn("date_received", frame.columns)

    def test_cfpb_model_trains_and_evaluates_its_own_taxonomy(self):
        models, metrics = load_models("cfpb")
        self.assertEqual(set(metrics), set(models))
        for result in metrics.values():
            self.assertEqual(result["dataset_key"], "cfpb")
            self.assertEqual(result["dataset_stats"]["usable_count"], 1106)
            self.assertEqual(result["train_size"] + result["test_size"], 1106)
            self.assertEqual(len(result["labels"]), 12)
            self.assertGreaterEqual(result["accuracy"], 0)
            self.assertLessEqual(result["accuracy"], 1)
            self.assertEqual(len(result["matrix"]), 12)
        card_complaint = pd.read_csv(CFPB_DATASET).query(
            "category == 'Credit card'"
        ).iloc[0]["text"]
        classification = analyze(
            card_complaint,
            models["Logistic Regression"],
            dataset_key="cfpb",
        )
        self.assertIn(
            classification["department"],
            set(departments_for("cfpb").values()) | {"Manual Review"},
        )
        self.assertEqual(department_for("cfpb", "Credit card"), "Credit Card Services")
        self.assertEqual(department_for("synthetic", "Credit card"), "Manual Review")

    def test_assignment_examples_match_pdf_viterbi_paths_and_scores(self):
        expected = [
            (["P", "MD", "V", "N"], "8/7875"),
            (["P", "MD", "V", "N"], "1/32000"),
            (["DET", "N", "V", "N"], "3/4000"),
        ]
        for example, (expected_path, expected_probability) in zip(
            HMM_EXAMPLES, expected
        ):
            model = build_hmm_model(example["sentences"], example["states"])
            path, probability, _, trace = viterbi_with_trace(
                example["tokens"],
                example["states"],
                model["emissions"],
                model["transitions"],
            )
            self.assertEqual(path, expected_path)
            self.assertEqual(str(probability), expected_probability)
            self.assertTrue(
                any(str(row["Emission used"]) == "1/1000" for row in trace)
            )
            self.assertIn("<S>", model["transitions"])
            self.assertEqual(
                sum(
                    model["transition_counts"][state].get("<E>", 0)
                    for state in example["states"]
                ),
                len(example["sentences"]),
            )


if __name__ == "__main__":
    unittest.main()
