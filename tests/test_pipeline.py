"""Unit tests. Run from the project root with:

    python -m unittest discover -v
"""

import logging
import tempfile
import unittest
from datetime import date
from decimal import Decimal
from pathlib import Path

from pipeline.analytics import AnalyticsEngine
from pipeline.cleaner import DataCleaner
from pipeline.models import (
    DuplicateOrderError,
    InvalidAmountError,
    InvalidDateError,
    InvalidStatusError,
    MissingFieldError,
    SchemaError,
    Status,
    Transaction,
    TransactionError,
)

def setUpModule():
    logging.disable(logging.CRITICAL)  # keep test output free of expected warnings


def tearDownModule():
    logging.disable(logging.NOTSET)


HEADER = "order_id,customer_id,customer_name,product,quantity,unit_price,order_date,status"


def make_row(**overrides: str) -> dict[str, str]:
    """A known-good raw row; each test overrides only the field it cares about."""
    row = {
        "order_id": "ORD-1",
        "customer_id": "C001",
        "customer_name": "Alice Johnson",
        "product": "Wireless Mouse",
        "quantity": "2",
        "unit_price": "25.99",
        "order_date": "2024-01-05",
        "status": "completed",
    }
    row.update(overrides)
    return row


def make_txn(order_id: str, customer_id: str, name: str, qty: int, price: str,
             day: str, status: Status = Status.COMPLETED) -> Transaction:
    """Build a Transaction directly (bypasses CSV parsing)."""
    return Transaction(order_id, customer_id, name, "Widget", qty,
                       Decimal(price), date.fromisoformat(day), status)


class TestTransaction(unittest.TestCase):
    def test_valid_transaction_is_created_and_parsed(self):
        txn = Transaction.from_dict(make_row(status=" Completed "))
        self.assertEqual(txn.order_date, date(2024, 1, 5))
        self.assertEqual(txn.status, Status.COMPLETED)       # normalised
        self.assertEqual(txn.total, Decimal("51.98"))        # 2 x 25.99, exact

    def test_bad_data_raises_specific_exceptions(self):
        cases = [
            ({"unit_price": "-5.00"}, InvalidAmountError),
            ({"quantity": "0"}, InvalidAmountError),
            ({"unit_price": "abc"}, InvalidAmountError),
            ({"customer_id": ""}, MissingFieldError),
            ({"order_date": "2024-13-45"}, InvalidDateError),
            ({"order_date": "03/15/2024"}, InvalidDateError),
            ({"status": "shipped_maybe"}, InvalidStatusError),
        ]
        for overrides, expected in cases:
            with self.subTest(overrides=overrides):  # report each case separately
                with self.assertRaises(expected):
                    Transaction.from_dict(make_row(**overrides))

    def test_all_validation_errors_share_a_base_class(self):
        # Callers can catch TransactionError to handle any bad record at once.
        with self.assertRaises(TransactionError):
            Transaction.from_dict(make_row(unit_price="-1"))


class TestDataCleaner(unittest.TestCase):
    def _write_csv(self, *lines: str) -> Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)  # deleted automatically after the test
        path = Path(tmp.name) / "raw.csv"
        path.write_text("\n".join([HEADER, *lines]) + "\n", encoding="utf-8")
        return path

    def test_deduplicates_and_logs_rejected_rows(self):
        path = self._write_csv(
            "ORD-1,C001,Alice,Mouse,1,10.00,2024-01-01,completed",
            "ORD-1,C001,Alice,Mouse,1,10.00,2024-01-01,completed",   # duplicate
            "ORD-2,C002,Brian,Keyboard,1,-5.00,2024-01-02,completed",  # negative
            "ORD-3,C003,Carla,Hub,1,20.00,2024-01-03,completed",
            "ORD-4,C004,David",                                        # too short
        )
        cleaner = DataCleaner()
        result = cleaner.clean(path)

        self.assertEqual([t.order_id for t in result], ["ORD-1", "ORD-3"])
        self.assertEqual(cleaner.rows_read, 5)
        self.assertEqual(
            [e.error_type for e in cleaner.errors],
            ["DuplicateOrderError", "InvalidAmountError", "MissingFieldError"],
        )

    def test_missing_header_columns_raise_schema_error(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "bad.csv"
        path.write_text("order_id,customer_id\nORD-1,C001\n", encoding="utf-8")
        with self.assertRaises(SchemaError):
            DataCleaner().clean(path)


class TestAnalyticsEngine(unittest.TestCase):
    def setUp(self):
        # Runs before EVERY test -> each test gets a fresh, independent fixture.
        self.engine = AnalyticsEngine([
            make_txn("A", "C1", "Alice", 2, "50.00", "2024-01-05"),                  # 100
            make_txn("B", "C2", "Brian", 1, "30.00", "2024-01-05"),                  # 30
            make_txn("C", "C1", "Alice", 1, "20.00", "2024-02-10"),                  # 20
            make_txn("D", "C3", "Carla", 5, "99.00", "2024-02-11", Status.PENDING),  # ignored
            make_txn("E", "C2", "Brian", 1, "10.00", "2024-02-12", Status.REFUNDED), # ignored
        ])

    def test_total_revenue_and_average_order_value(self):
        self.assertEqual(self.engine.total_revenue, Decimal("150.00"))
        self.assertEqual(self.engine.average_order_value, Decimal("50.00"))  # 150 / 3

    def test_aov_is_zero_when_there_are_no_orders(self):
        self.assertEqual(AnalyticsEngine([]).average_order_value, Decimal("0"))

    def test_top_customers_and_period_summaries(self):
        top = self.engine.top_customers(2)
        self.assertEqual([(c.name, c.total_spent) for c in top],
                         [("Alice", Decimal("120.00")), ("Brian", Decimal("30.00"))])

        self.assertEqual(self.engine.daily_revenue(), {
            date(2024, 1, 5): Decimal("130.00"),
            date(2024, 2, 10): Decimal("20.00"),
        })
        self.assertEqual(self.engine.monthly_revenue(), {
            "2024-01": Decimal("130.00"),
            "2024-02": Decimal("20.00"),
        })


if __name__ == "__main__":
    unittest.main()
    