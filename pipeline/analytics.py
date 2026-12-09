"""Metrics over cleaned transactions.

The core metrics use plain dicts / defaultdict / Counter / heapq (hash-map
aggregation, O(n) single pass). pandas and numpy are used for the two things
they are genuinely better at: group-by reporting and statistics.
"""

import heapq
from collections import Counter, defaultdict
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from typing import Iterable

import numpy as np
import pandas as pd

from pipeline.models import Customer, Transaction

CENTS = Decimal("0.01")
ZERO = Decimal("0")


class AnalyticsEngine:
    """Computes business metrics from a list of validated ``Transaction``s."""

    def __init__(self, transactions: Iterable[Transaction]) -> None:
        self._transactions: list[Transaction] = list(transactions)
        # Pre-filter once so every metric uses the same definition of "revenue".
        self._revenue_txns: list[Transaction] = [
            t for t in self._transactions if t.counts_as_revenue
        ]
        # Hash map: customer_id -> Customer gives O(1) lookup while grouping.
        self._customers: dict[str, Customer] = {}
        for txn in self._transactions:
            if txn.customer_id not in self._customers:
                self._customers[txn.customer_id] = Customer(txn.customer_id, txn.customer_name)
            self._customers[txn.customer_id].add_transaction(txn)

    # -- headline metrics ----------------------------------------------------

    @property
    def total_revenue(self) -> Decimal:
        return sum((t.total for t in self._revenue_txns), start=ZERO)

    @property
    def revenue_order_count(self) -> int:
        return len(self._revenue_txns)

    @property
    def average_order_value(self) -> Decimal:
        """Total revenue / number of revenue orders (0 if there are none)."""
        if not self._revenue_txns:  # guard against ZeroDivisionError
            return ZERO
        return (self.total_revenue / len(self._revenue_txns)).quantize(
            CENTS, rounding=ROUND_HALF_UP
        )

    def top_customers(self, n: int = 3) -> list[Customer]:
        """The ``n`` biggest spenders.

        ``heapq.nlargest`` is O(m log n) for m customers, which beats sorting
        everyone (O(m log m)) when n is small.
        """
        return heapq.nlargest(n, self._customers.values(), key=lambda c: c.total_spent)

    # -- time series (dictionary aggregation) ----------------------------------

    def daily_revenue(self) -> dict[date, Decimal]:
        """Revenue per calendar day, ordered chronologically."""
        totals: defaultdict[date, Decimal] = defaultdict(Decimal)
        for txn in self._revenue_txns:
            totals[txn.order_date] += txn.total
        return dict(sorted(totals.items()))

    def monthly_revenue(self) -> dict[str, Decimal]:
        """Revenue per month, keyed 'YYYY-MM' (sorts correctly as text)."""
        totals: defaultdict[str, Decimal] = defaultdict(Decimal)
        for txn in self._revenue_txns:
            totals[txn.order_date.strftime("%Y-%m")] += txn.total
        return dict(sorted(totals.items()))

    def status_counts(self) -> Counter[str]:
        """How many orders are in each status (Counter is a dict subclass)."""
        return Counter(t.status.value for t in self._transactions)

    # -- numpy / pandas helpers -------------------------------------------------

    def order_value_stats(self) -> dict[str, float]:
        """Distribution of order totals using numpy (floats are fine for stats)."""
        if not self._revenue_txns:
            return {"median": 0.0, "std_dev": 0.0, "p90": 0.0}
        values = np.array([float(t.total) for t in self._revenue_txns])
        return {
            "median": float(np.median(values)),
            "std_dev": float(np.std(values)),
            "p90": float(np.percentile(values, 90)),
        }

    def to_dataframe(self) -> pd.DataFrame:
        """All transactions as a DataFrame (totals as float for analysis)."""
        return pd.DataFrame(
            {
                "order_id": t.order_id,
                "customer_id": t.customer_id,
                "product": t.product,
                "quantity": t.quantity,
                "total": float(t.total),
                "order_date": pd.Timestamp(t.order_date),
                "status": t.status.value,
            }
            for t in self._transactions
        )

    def revenue_by_product(self, n: int = 5) -> pd.Series:
        """Top ``n`` products by completed-order revenue via a pandas group-by."""
        df = self.to_dataframe()
        if df.empty:
            return pd.Series(dtype=float)
        completed = df[df["status"] == "completed"]
        return completed.groupby("product")["total"].sum().nlargest(n)