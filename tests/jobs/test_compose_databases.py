"""The trader's database must not be shared with anything run outside its container."""

from pathlib import Path

import yaml

from stock_analysis.storage import DEFAULT_DATABASE_URL

COMPOSE = Path(__file__).resolve().parents[2] / "docker-compose.yml"


def _database_file(service: dict) -> str:
    environment = dict(item.split("=", 1) for item in service["environment"])
    return environment["DATABASE_URL"].rsplit("/", 1)[-1]


def test_trader_has_a_database_of_its_own_in_the_mounted_data_folder():
    services = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))["services"]
    trader = services["trader"]

    assert _database_file(trader) != _database_file(services["stock-analysis"])
    # The default is what local commands on the host open
    assert _database_file(trader) != DEFAULT_DATABASE_URL.rsplit("/", 1)[-1]
    # Outside the mounted folder the history would vanish with the container
    assert "DATABASE_URL=sqlite:////app/data/trader.db" in trader["environment"]
    assert "./data:/app/data" in trader["volumes"]
