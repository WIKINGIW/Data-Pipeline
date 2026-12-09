"""Entry point: ingest -> clean -> analyze -> print a report.

Usage:  python main.py [path/to/raw.csv]
"""

import argparse
import logging
import sys
from pathlib import Path

from pipeline.analytics import AnalyticsEngine
from pipeline.cleaner import DataCleaner
from pipeline.models import SchemaError

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = BASE_DIR / "data" / "raw_transactions.csv"
ERROR_REPORT = BASE_DIR / "output" / "rejected_rows.csv"

WIDTH = 64


def section(title: str) -> None:
    print(f"\n{title}\n{'-' * WIDTH}")


def print_report(cleaner: DataCleaner, engine: AnalyticsEngine) -> None:
    print("=" * WIDTH)
    print("E-COMMERCE PIPELINE REPORT".center(WIDTH))
    print("=" * WIDTH)

    section("DATA QUALITY")
    print(f"Rows read:        {cleaner.rows_read}")
    print(f"Valid rows:       {cleaner.rows_read - cleaner.error_count}")
    print(f"Rejected rows:    {cleaner.error_count}")
    for rejected in cleaner.errors:
        print(f"  line {rejected.line_number:>3} {rejected.order_id:<10} "
              f"{rejected.error_type}")

    section("HEADLINE METRICS (completed orders only)")
    print(f"Total revenue:    ${engine.total_revenue:>12,.2f}")
    print(f"Revenue orders:   {engine.revenue_order_count:>13}")
    print(f"Avg order value:  ${engine.average_order_value:>12,.2f}")
    stats = engine.order_value_stats()
    print(f"Median / P90:     ${stats['median']:>12,.2f} / ${stats['p90']:,.2f}")

    section("ORDER STATUS BREAKDOWN")
    for status, count in engine.status_counts().most_common():
        print(f"{status:<14}{count:>3}")

    section("TOP CUSTOMERS BY SPEND")
    for rank, customer in enumerate(engine.top_customers(3), start=1):
        print(f"{rank}. {customer.name:<20} ${customer.total_spent:>10,.2f}")

    section("MONTHLY REVENUE")
    for month, amount in engine.monthly_revenue().items():
        print(f"{month}   ${amount:>12,.2f}")

    section("DAILY REVENUE")
    for day, amount in engine.daily_revenue().items():
        print(f"{day.isoformat()}   ${amount:>12,.2f}")

    section("TOP PRODUCTS (pandas group-by)")
    for product, amount in engine.revenue_by_product(3).items():
        print(f"{product:<28} ${amount:>10,.2f}")
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E-commerce data pipeline")
    parser.add_argument("csv_path", nargs="?", type=Path, default=DEFAULT_INPUT)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.ERROR)  # keep the report clean

    cleaner = DataCleaner()
    try:
        transactions = cleaner.clean(args.csv_path)
    except FileNotFoundError:
        print(f"Error: file not found: {args.csv_path}", file=sys.stderr)
        return 1
    except SchemaError as exc:
        print(f"Error: unusable input file: {exc}", file=sys.stderr)
        return 1

    report_path = cleaner.write_error_report(ERROR_REPORT)
    print_report(cleaner, AnalyticsEngine(transactions))
    print(f"Rejected rows written to: {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())