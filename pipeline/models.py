"""Domain models and custom exceptions.

Design notes (good interview talking points):
  * One exception hierarchy lets callers catch *narrowly* (InvalidDateError)
    or *broadly* (TransactionError) depending on what they can handle.
  * Money uses ``Decimal`` instead of ``float`` to avoid binary rounding
    errors (0.1 + 0.2 != 0.3 with floats).
  * ``Transaction`` is an immutable (frozen) dataclass: once validated,
    it can never become invalid, and it is safe to share between objects.
"""

from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from typing import Mapping

# --------------------------------------------------------------------------
# Custom exception hierarchy
# --------------------------------------------------------------------------


class PipelineError(Exception):
    """Root of every exception this project raises on purpose."""


class SchemaError(PipelineError):
    """The file itself is unusable (empty, or required columns are missing)."""


class TransactionError(PipelineError):
    """A single record is bad. The pipeline logs it and moves on."""


class MissingFieldError(TransactionError):
    """A required field is absent or blank."""

    def __init__(self, field_name: str) -> None:
        super().__init__(f"Missing required field: '{field_name}'")
        self.field_name = field_name


class InvalidAmountError(TransactionError):
    """Quantity or unit price is non-numeric, zero, or negative."""


class InvalidDateError(TransactionError):
    """The order date is not a real calendar date in YYYY-MM-DD format."""


class InvalidStatusError(TransactionError):
    """The status is not one of the known order statuses."""


class DuplicateOrderError(TransactionError):
    """An order_id was already ingested earlier in the file."""


class MalformedRowError(TransactionError):
    """The CSV row has a structural problem (e.g. too many columns)."""


# --------------------------------------------------------------------------
# Domain models
# --------------------------------------------------------------------------

DATE_FORMAT = "%Y-%m-%d"

# Single source of truth for the schema. The cleaner checks the CSV header
# against this tuple, and Transaction.from_dict iterates over it.
REQUIRED_FIELDS: tuple[str, ...] = (
    "order_id",
    "customer_id",
    "customer_name",
    "product",
    "quantity",
    "unit_price",
    "order_date",
    "status",
)


class Status(StrEnum):
    """Allowed order statuses. An Enum makes typos impossible after parsing."""

    COMPLETED = "completed"
    PENDING = "pending"
    CANCELLED = "cancelled"
    REFUNDED = "refunded"


@dataclass(frozen=True, slots=True)
class Transaction:
    """One validated order line.

    Validation lives in ``__post_init__`` so that *every* construction path
    (from a CSV row, from a unit test, from future code) is checked.
    """

    order_id: str
    customer_id: str
    customer_name: str
    product: str
    quantity: int
    unit_price: Decimal
    order_date: date
    status: Status

    def __post_init__(self) -> None:
        # Text fields must be non-blank strings.
        for name in ("order_id", "customer_id", "customer_name", "product"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise MissingFieldError(name)

        if self.quantity <= 0:
            raise InvalidAmountError(f"quantity must be positive, got {self.quantity}")

        # NaN/Infinity parse as valid Decimals, and comparing NaN raises,
        # so check finiteness before the sign.
        if not self.unit_price.is_finite() or self.unit_price <= 0:
            raise InvalidAmountError(
                f"unit_price must be a positive number, got {self.unit_price}"
            )

        if not isinstance(self.order_date, date):
            raise InvalidDateError(f"order_date must be a date, got {self.order_date!r}")

        if not isinstance(self.status, Status):
            raise InvalidStatusError(f"status must be a Status, got {self.status!r}")

    # -- derived values ----------------------------------------------------

    @property
    def total(self) -> Decimal:
        """Line total: quantity x unit price."""
        return self.unit_price * self.quantity

    @property
    def counts_as_revenue(self) -> bool:
        """Only completed orders count toward revenue (not pending/refunded)."""
        return self.status is Status.COMPLETED

    # -- alternate constructor ---------------------------------------------

    @classmethod
    def from_dict(cls, row: Mapping[str, str | None]) -> "Transaction":
        """Build a Transaction from a raw CSV row (all values are strings).

        This is the *parsing* step (strings -> typed values); ``__post_init__``
        is the *validation* step (are the typed values sensible?).
        """
        values: dict[str, str] = {}
        for name in REQUIRED_FIELDS:
            raw = row.get(name)
            # csv.DictReader gives None for columns missing from a short row.
            if raw is None or not raw.strip():
                raise MissingFieldError(name)
            values[name] = raw.strip()

        return cls(
            order_id=values["order_id"],
            customer_id=values["customer_id"],
            customer_name=values["customer_name"],
            product=values["product"],
            quantity=_parse_quantity(values["quantity"]),
            unit_price=_parse_price(values["unit_price"]),
            order_date=_parse_date(values["order_date"]),
            status=_parse_status(values["status"]),
        )


@dataclass
class Customer:
    """A customer and the transactions attached to them (mutable aggregate)."""

    customer_id: str
    name: str
    transactions: list[Transaction] = field(default_factory=list)

    def add_transaction(self, transaction: Transaction) -> None:
        """Attach a transaction, refusing one that belongs to someone else."""
        if transaction.customer_id != self.customer_id:
            raise ValueError(
                f"Transaction {transaction.order_id} belongs to "
                f"{transaction.customer_id}, not {self.customer_id}"
            )
        self.transactions.append(transaction)

    @property
    def total_spent(self) -> Decimal:
        """Lifetime spend across completed orders only."""
        return sum(
            (t.total for t in self.transactions if t.counts_as_revenue),
            start=Decimal("0"),
        )

    @property
    def order_count(self) -> int:
        return len(self.transactions)


# --------------------------------------------------------------------------
# Private parsing helpers (string -> typed value, or a *specific* exception)
# --------------------------------------------------------------------------


def _parse_quantity(text: str) -> int:
    try:
        return int(text)
    except ValueError:
        raise InvalidAmountError(f"quantity must be a whole number, got '{text}'") from None


def _parse_price(text: str) -> Decimal:
    try:
        return Decimal(text)
    except InvalidOperation:
        raise InvalidAmountError(f"unit_price must be numeric, got '{text}'") from None


def _parse_date(text: str) -> date:
    try:
        return datetime.strptime(text, DATE_FORMAT).date()
    except ValueError:
        raise InvalidDateError(f"order_date must be YYYY-MM-DD, got '{text}'") from None


def _parse_status(text: str) -> Status:
    try:
        return Status(text.lower())  # tolerate 'Completed' / 'COMPLETED'
    except ValueError:
        valid = ", ".join(s.value for s in Status)
        raise InvalidStatusError(f"status '{text}' not in [{valid}]") from None