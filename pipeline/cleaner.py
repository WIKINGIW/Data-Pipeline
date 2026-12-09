"""CSV ingestion: parse, validate, deduplicate, and log rejected rows."""

import csv
import logging
from dataclasses import dataclass
from pathlib import Path

from pipeline.models import (
    REQUIRED_FIELDS,
    DuplicateOrderError,
    MalformedRowError,
    SchemaError,
    Transaction,
    TransactionError,
)

logger = logging.getLogger(__name__)

# DictReader stores surplus cells under this key, letting us detect rows
# that have MORE columns than the header (otherwise they'd be silently lost).
_EXTRA_KEY = "_extra"


@dataclass(frozen=True, slots=True)
class RejectedRow:
    """One entry in the error log."""

    line_number: int
    order_id: str
    error_type: str
    reason: str


class DataCleaner:
    """Turns a dirty CSV file into a list of valid, unique ``Transaction``s.

    Rejected rows are kept in ``self.errors`` (in-memory list) and can be
    written to disk with ``write_error_report``.
    """

    def __init__(self) -> None:
        self.errors: list[RejectedRow] = []
        self.rows_read: int = 0

    @property
    def error_count(self) -> int:
        return len(self.errors)

    def clean(self, csv_path: str | Path) -> list[Transaction]:
        """Read ``csv_path`` and return the valid, de-duplicated transactions.

        Raises:
            FileNotFoundError: if the file does not exist (caller decides how to react).
            SchemaError: if the header is missing/incomplete (nothing is salvageable).
        """
        self.errors.clear()
        self.rows_read = 0

        transactions: list[Transaction] = []
        # A set gives O(1) membership checks -> deduplication is O(n) overall.
        seen_order_ids: set[str] = set()

        # newline="" is what the csv docs require (handles embedded newlines);
        # utf-8-sig silently strips the BOM that Excel adds to CSV exports.
        with open(csv_path, newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle, restkey=_EXTRA_KEY)
            self._check_header(reader.fieldnames)

            for row in reader:
                self.rows_read += 1
                try:
                    transaction = self._parse_row(row)
                    # Dedup AFTER validation: if the first copy of an order was
                    # invalid but a later copy is valid, we keep the valid one.
                    if transaction.order_id in seen_order_ids:
                        raise DuplicateOrderError(
                            f"order_id '{transaction.order_id}' already ingested"
                        )
                except TransactionError as exc:
                    # Catch ONLY our own exception family. A genuine bug
                    # (TypeError, KeyError...) should crash loudly, not be hidden.
                    self._reject(reader.line_num, row, exc)
                    continue

                seen_order_ids.add(transaction.order_id)
                transactions.append(transaction)

        logger.info("Cleaned %d rows: %d valid, %d rejected",
                    self.rows_read, len(transactions), self.error_count)
        return transactions

    def write_error_report(self, path: str | Path) -> Path:
        """Write all rejected rows to a CSV file and return its path."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=["line_number", "order_id", "error_type", "reason"]
            )
            writer.writeheader()
            for rejected in self.errors:
                writer.writerow({
                    "line_number": rejected.line_number,
                    "order_id": rejected.order_id,
                    "error_type": rejected.error_type,
                    "reason": rejected.reason,
                })
        return path

    # -- internals -----------------------------------------------------------

    @staticmethod
    def _check_header(fieldnames: list[str] | None) -> None:
        if not fieldnames:
            raise SchemaError("CSV file is empty or has no header row")
        missing = [name for name in REQUIRED_FIELDS if name not in fieldnames]
        if missing:
            raise SchemaError(f"CSV header is missing columns: {', '.join(missing)}")

    @staticmethod
    def _parse_row(row: dict[str, str | None]) -> Transaction:
        if row.get(_EXTRA_KEY):
            raise MalformedRowError("row has more columns than the header")
        return Transaction.from_dict(row)

    def _reject(self, line_number: int, row: dict, exc: TransactionError) -> None:
        order_id = (row.get("order_id") or "").strip() or "<unknown>"
        self.errors.append(
            RejectedRow(line_number, order_id, type(exc).__name__, str(exc))
        )
        logger.warning("Line %d (%s) rejected: %s", line_number, order_id, exc)
        