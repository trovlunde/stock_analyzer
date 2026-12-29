from sqlalchemy import (
    Boolean,
    Column,
    Date,
    DateTime,
    Float,
    Index,
    Integer,
    LargeBinary,
    MetaData,
    Table,
    Text,
    UniqueConstraint,
    create_engine,
    event,
    inspect,
    text,
)
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError

metadata = MetaData()

cache_entries = Table(
    "cache_entries",
    metadata,
    Column("key", Text, primary_key=True),
    Column("payload", LargeBinary, nullable=False),
    Column("created_at", DateTime, nullable=False),
    Column("metadata", Text, nullable=True),
)

paper_portfolios = Table(
    "paper_portfolios",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("name", Text, nullable=False, unique=True),
    Column("cash", Float, nullable=False),
    Column("created_at", DateTime, nullable=False),
    Column("updated_at", DateTime, nullable=False),
    Column("kill_switch_tripped_at", DateTime, nullable=True),
    Column("kill_switch_reason", Text, nullable=True),
    Column("live_confirmed_at", DateTime, nullable=True),
)

paper_positions = Table(
    "paper_positions",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("portfolio_id", Integer, nullable=False),
    Column("ticker", Text, nullable=False),
    Column("shares", Float, nullable=False),
    Column("avg_cost", Float, nullable=False),
    Column("opened_at", DateTime, nullable=False),
    UniqueConstraint("portfolio_id", "ticker", name="uq_paper_positions_portfolio_ticker"),
)

paper_orders = Table(
    "paper_orders",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("portfolio_id", Integer, nullable=False),
    Column("run_id", Integer, nullable=True),
    Column("ticker", Text, nullable=False),
    Column("side", Text, nullable=False),
    Column("shares", Float, nullable=False),
    Column("status", Text, nullable=False),
    Column("signal_reason", Text, nullable=True),
    Column("fill_price", Float, nullable=True),
    Column("commission", Float, nullable=True),
    Column("slippage", Float, nullable=True),
    Column("created_at", DateTime, nullable=False),
    Column("filled_at", DateTime, nullable=True),
    Column("fill_date", Date, nullable=True),
    Column("client_order_id", Text, nullable=True),
    Column("broker_order_id", Text, nullable=True),
    Column("broker_status", Text, nullable=True),
)

# Partial unique index — NULLs (orders with no client_order_id, e.g. legacy PaperBroker
# rows) are unaffected; only guards against two rows sharing the same idempotency key,
# which would otherwise mean a race let two processes both decide to submit it.
Index(
    "uq_paper_orders_client_order_id",
    paper_orders.c.client_order_id,
    unique=True,
    sqlite_where=paper_orders.c.client_order_id.isnot(None),
)

# Dividends and splits already applied to a portfolio. The unique key is what stops
# a second run on the same day from paying a dividend twice.
paper_corporate_actions = Table(
    "paper_corporate_actions",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("portfolio_id", Integer, nullable=False),
    Column("ticker", Text, nullable=False),
    Column("kind", Text, nullable=False),
    Column("ex_date", Date, nullable=False),
    Column("value", Float, nullable=False),
    Column("shares", Float, nullable=False),
    Column("amount", Float, nullable=False),
    Column("applied_at", DateTime, nullable=False),
    UniqueConstraint(
        "portfolio_id", "ticker", "kind", "ex_date", name="uq_paper_corporate_actions"
    ),
)

paper_runs = Table(
    "paper_runs",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("portfolio_id", Integer, nullable=False),
    Column("started_at", DateTime, nullable=False),
    Column("finished_at", DateTime, nullable=True),
    Column("status", Text, nullable=False),
    Column("summary_json", Text, nullable=True),
    Column("dry_run", Boolean, nullable=False, default=False),
)

paper_signals = Table(
    "paper_signals",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("run_id", Integer, nullable=False),
    Column("ticker", Text, nullable=False),
    Column("action", Text, nullable=False),
    Column("reason", Text, nullable=False),
    Column("metadata_json", Text, nullable=True),
)

# Append-only: what an LLM said about each filing, and when. Times are UTC.
filing_scores = Table(
    "filing_scores",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("accession_no", Text, nullable=False),
    Column("cik", Integer, nullable=False),
    Column("ticker", Text, nullable=False),
    Column("form", Text, nullable=False),
    Column("previous_accession_no", Text, nullable=True),
    Column("accepted_at", DateTime, nullable=True),
    Column("scored_at", DateTime, nullable=False),
    Column("mode", Text, nullable=True),
    Column("model_id", Text, nullable=False),
    Column("model_cutoff", Date, nullable=False),
    Column("prompt_version", Text, nullable=False),
    Column("input_hash", Text, nullable=True),
    Column("status", Text, nullable=False),
    Column("error", Text, nullable=True),
    Column("scores_json", Text, nullable=True),
    Column("raw_response", Text, nullable=True),
    Column("input_tokens", Integer, nullable=True),
    Column("output_tokens", Integer, nullable=True),
)
Index(
    "uq_filing_scores_ok",
    filing_scores.c.accession_no,
    filing_scores.c.model_id,
    filing_scores.c.prompt_version,
    filing_scores.c.input_hash,
    unique=True,
    sqlite_where=filing_scores.c.status == "ok",
)


def create_engine_for_url(database_url: str) -> Engine:
    engine = create_engine(database_url, future=True)
    if database_url.startswith("sqlite:"):
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA busy_timeout=30000")
            cursor.close()
    return engine


_NEW_COLUMNS = {
    "paper_portfolios": [
        ("kill_switch_tripped_at", "DATETIME"),
        ("kill_switch_reason", "TEXT"),
        ("live_confirmed_at", "DATETIME"),
    ],
    "paper_orders": [
        ("client_order_id", "TEXT"),
        ("broker_order_id", "TEXT"),
        ("broker_status", "TEXT"),
    ],
}


def run_light_migrations(engine: Engine) -> None:
    """Add newly-introduced nullable columns to existing tables. SQLite supports
    ADD COLUMN without a table rewrite — this is the project's standard no-Alembic
    migration approach (see docs/database-cache-plan.md).

    The existence check and the ALTER aren't atomic across processes — two containers
    starting up against the same fresh-but-old DB file could both decide a column is
    missing. Tolerate that race rather than crash: SQLite's error message for it is
    stable ("duplicate column name"), so swallow only that one case."""
    inspector = inspect(engine)
    with engine.begin() as conn:
        for table, columns in _NEW_COLUMNS.items():
            if table not in inspector.get_table_names():
                continue
            existing = {c["name"] for c in inspector.get_columns(table)}
            for name, sqltype in columns:
                if name not in existing:
                    try:
                        conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {name} {sqltype}"))
                    except OperationalError as exc:
                        if "duplicate column name" not in str(exc).lower():
                            raise

        if "paper_orders" in inspector.get_table_names():
            conn.execute(
                text(
                    "CREATE UNIQUE INDEX IF NOT EXISTS uq_paper_orders_client_order_id "
                    "ON paper_orders(client_order_id) WHERE client_order_id IS NOT NULL"
                )
            )


def init_db(engine: Engine) -> None:
    metadata.create_all(engine)
    run_light_migrations(engine)
