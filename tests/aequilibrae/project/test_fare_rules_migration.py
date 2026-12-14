import sqlite3
from contextlib import closing

from aequilibrae.project.database_specification.project_migrations.v0001 import convert_fare_rule_zones


def test_migration_stores_fare_rule_zones_as_text():
    """Test that the 2.0 migration declares fare rule zones as text and keeps existing rules."""
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute(
            "CREATE TABLE fare_rules (fare_id INTEGER, route_id INTEGER, origin, destination, contains INTEGER)"
        )
        rows = [(1, 10, "A", "B", "Z1"), (2, None, "07", None, 7)]
        conn.executemany("INSERT INTO fare_rules VALUES (?, ?, ?, ?, ?)", rows)

        convert_fare_rule_zones(conn)

        conn.execute("INSERT INTO fare_rules (fare_id, contains) VALUES (3, '07')")
        migrated = conn.execute(
            "SELECT fare_id, route_id, origin, destination, contains FROM fare_rules ORDER BY fare_id"
        )
        assert migrated.fetchall() == [
            (1, 10, "A", "B", "Z1"),
            (2, None, "07", None, "7"),
            (3, None, None, None, "07"),
        ]
