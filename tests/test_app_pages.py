import csv
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import db
import pandas as pd
from dataset_config import DATASETS
from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]
APP_FILE = ROOT / "app.py"
PAGE_FILES = [
    "app_pages/dashboard.py",
    "app_pages/submit.py",
    "app_pages/manage.py",
    "app_pages/tracking.py",
    "app_pages/analytics.py",
    "app_pages/evaluation.py",
    "app_pages/dataset.py",
    "app_pages/hmm.py",
    "app_pages/reports.py",
    "app_pages/about.py",
]
SYNTHETIC_CATEGORIES = [
    "Delivery",
    "Payment",
    "Product Quality",
    "Technical",
    "Customer Service",
    "Refund",
]


class AppPageTests(unittest.TestCase):
    def setUp(self):
        self.previous_db = db.DB
        self.temp_dir = tempfile.TemporaryDirectory()
        db.DB = Path(self.temp_dir.name) / "app_test.db"

    def tearDown(self):
        db.DB = self.previous_db
        self.temp_dir.cleanup()

    def start_app(self):
        app = AppTest.from_file(str(APP_FILE)).run(timeout=60)
        self.assertFalse(app.exception, [error.message for error in app.exception])
        return app

    def test_every_page_renders(self):
        app = self.start_app()
        for page_file in PAGE_FILES:
            with self.subTest(page=page_file):
                app.switch_page(page_file).run(timeout=60)
                self.assertFalse(
                    app.exception, [error.message for error in app.exception]
                )

    def test_submission_tracking_management_analytics_and_reports(self):
        app = self.start_app()
        app.switch_page("app_pages/submit.py").run(timeout=60)
        app.text_input(key="submit_title").set_value("Refund has not arrived")
        app.text_area(key="submit_text").set_value("My refund has not arrived.")
        app.form_submit_button(key="submit_complaint_button").click().run(timeout=60)
        self.assertFalse(app.exception, [error.message for error in app.exception])
        rows = db.all_rows("synthetic")
        self.assertEqual(len(rows), 1)
        ticket = rows[0]["ticket_id"]
        self.assertEqual(rows[0]["category"], "Refund")
        self.assertEqual(rows[0]["dataset_key"], "synthetic")

        app.switch_page("app_pages/tracking.py").run()
        app.text_input(key="track_ticket_id").set_value(ticket).run()
        self.assertFalse(app.exception, [error.message for error in app.exception])
        self.assertTrue(app.success)

        app.switch_page("app_pages/manage.py").run()
        app.selectbox(key="manage_status").select("In Progress").run()
        app.button(key="manage_update_status").click().run()
        app.selectbox(key="manage_department").select("Refund Department").run()
        app.button(key="manage_assign_department").click().run()
        app.text_area(key="manage_internal_note").set_value("Reviewed the return.")
        app.button(key="manage_add_note").click().run()
        detail = db.get_by_ticket(ticket)
        self.assertEqual(detail["status"], "In Progress")
        self.assertEqual(detail["department"], "Refund Department")
        self.assertEqual(detail["notes"][0]["note"], "Reviewed the return.")
        self.assertGreaterEqual(len(detail["status_history"]), 2)
        self.assertGreaterEqual(len(detail["assignments"]), 2)

        app.switch_page("app_pages/dashboard.py").run()
        self.assertFalse(app.exception, [error.message for error in app.exception])
        self.assertEqual(len(app.echarts_chart), 2)
        self.assertEqual(app.metric[0].value, "1")

        app.switch_page("app_pages/analytics.py").run()
        self.assertFalse(app.exception, [error.message for error in app.exception])
        self.assertEqual(len(app.echarts_chart), 4)

        app.switch_page("app_pages/reports.py").run()
        self.assertFalse(app.exception, [error.message for error in app.exception])
        self.assertEqual(len(app.download_button), 2)

    def test_dataset_import_rejects_mixed_taxonomy_and_exports_data(self):
        with tempfile.TemporaryDirectory() as directory:
            temporary_dataset = Path(directory) / "synthetic.csv"
            source_dataset = DATASETS["synthetic"]["path"]
            temporary_dataset.write_bytes(source_dataset.read_bytes())
            app = self.start_app()
            with patch.dict(DATASETS["synthetic"], {"path": temporary_dataset}):
                app.switch_page("app_pages/dataset.py").run()
                app.file_uploader(key="synthetic_dataset_upload").upload(
                    "cfpb.csv",
                    b"text,category\nA disputed credit card charge,Credit card\n",
                ).run()
                self.assertTrue(app.error)
                self.assertIn("Unexpected", app.error[0].value)

                rows = [
                    (f"synthetic complaint {index}", category)
                    for category in SYNTHETIC_CATEGORIES
                    for index in range(2)
                ]
                content_file = io.StringIO(newline="")
                writer = csv.writer(content_file)
                writer.writerow(["text", "category"])
                writer.writerows(rows)
                content_file.seek(0)
                valid_csv = content_file.read().encode("utf-8")
                content_file.close()

                app.file_uploader(key="synthetic_dataset_upload").upload(
                    "synthetic.csv", valid_csv
                ).run()
                app.button(key="save_synthetic_dataset").click().run()
                self.assertFalse(
                    app.exception, [error.message for error in app.exception]
                )
                self.assertEqual(len(pd.read_csv(temporary_dataset)), 12)
                self.assertEqual(len(app.download_button), 1)

    def test_z_cfpb_evaluation_and_all_assignment_examples(self):
        app = self.start_app()
        app.selectbox(key="active_dataset").select("Real-World CFPB Data").run()
        app.switch_page("app_pages/evaluation.py").run(timeout=180)
        self.assertFalse(app.exception, [error.message for error in app.exception])
        self.assertTrue(any("1,106" in item.value for item in app.caption))
        self.assertEqual(len(app.dataframe[0].value), 2)

        app.switch_page("app_pages/hmm.py").run()
        self.assertFalse(app.exception, [error.message for error in app.exception])
        self.assertEqual(app.metric[-1].value, "0.00101587")
        for example_id, expected_probability in [
            ("question_2", "0.00003125"),
            ("question_3", "0.00075000"),
        ]:
            app.selectbox(key="hmm_example").select(example_id).run()
            self.assertFalse(
                app.exception, [error.message for error in app.exception]
            )
            self.assertEqual(app.metric[-1].value, expected_probability)


if __name__ == "__main__":
    unittest.main()
