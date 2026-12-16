import errno
import logging
import os
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path
from zipfile import ZipFile

import openmatrix as omx
import pytest

from aequilibrae import Project
from aequilibrae.project.tools import migration_manager
from aequilibrae.utils.spatialite_utils import connect_spatialite

_PROJECT_DB = "project_database.sqlite"


@pytest.fixture
def legacy_example(tmp_path):
    archive = Path(__file__).with_name("data") / "coquimbo_schema_v0.zip"
    with ZipFile(archive) as bundle:
        bundle.extractall(tmp_path)
    return tmp_path


def _version(path):
    with closing(sqlite3.connect(path)) as conn:
        return conn.execute("PRAGMA user_version").fetchone()[0]


def _add_scenario(root):
    scenario = root / "scenarios" / "future"
    scenario.mkdir(parents=True)
    with closing(sqlite3.connect(root / _PROJECT_DB)) as conn, conn:
        conn.execute("INSERT INTO scenarios (scenario_name, description) VALUES ('future', 'Future network')")
    shutil.copy2(root / _PROJECT_DB, scenario / _PROJECT_DB)
    return scenario


def _add_legacy_matrix(root):
    path = root / "matrices" / "demand.omx"
    path.parent.mkdir()
    with omx.open_file(path, mode="w"):
        pass
    with closing(sqlite3.connect(root / _PROJECT_DB)) as conn, conn:
        conn.execute(
            "INSERT INTO matrices (name, file_name, description) VALUES (?, ?, ?)",
            ("demand", path.name, "Legacy demand"),
        )
    return path


def test_upgrade(legacy_example):
    scenario = _add_scenario(legacy_example)
    matrix = _add_legacy_matrix(legacy_example)
    original = matrix.read_bytes()
    unregistered = matrix.with_name("unregistered.omx")
    shutil.copy2(matrix, unregistered)
    # A closed WAL database should upgrade without manual checkpointing.
    with closing(sqlite3.connect(scenario / _PROJECT_DB)) as conn:
        assert conn.execute("PRAGMA journal_mode = WAL").fetchone() == ("wal",)
    backup = Project.upgrade(legacy_example)

    for folder in (legacy_example, scenario):
        for path in folder.glob("*.sqlite"):
            assert _version(path) == 1
            assert _version(backup / path.relative_to(legacy_example)) == 0
            with closing(sqlite3.connect(path)) as conn:
                assert not conn.execute("SELECT 1 FROM sqlite_schema WHERE name='migrations'").fetchone()
    with omx.open_file(matrix, mode="r") as migrated:
        assert migrated.attrs["description"] == "Legacy demand"
    for path in (matrix, unregistered):
        assert (backup / path.relative_to(legacy_example)).read_bytes() == original
    assert unregistered.read_bytes() == original

    with (
        closing(connect_spatialite(legacy_example / _PROJECT_DB)) as upgraded,
        closing(sqlite3.connect(backup / _PROJECT_DB)) as original_db,
    ):
        # Compare the geometry, row IDs, endpoints and Field Editor columns as well as ordinary link fields.
        columns = ", ".join(
            f'"{name}"' for (name,) in original_db.execute("SELECT name FROM pragma_table_info('links')")
        )
        query = f"SELECT {columns} FROM links ORDER BY ogc_fid"
        assert upgraded.execute(query).fetchall() == original_db.execute(query).fetchall()
        assert upgraded.execute("SELECT CheckSpatialIndex('links', 'geometry')").fetchone() == (1,)
        definition = upgraded.execute("SELECT sql FROM sqlite_schema WHERE name='links'").fetchone()[0]
        for column in ("a_node", "b_node"):
            assert f"CONSTRAINT links_integer_{column} CHECK (TYPEOF({column}) IN ('integer', 'null'))" in definition

    assert Project.upgrade(legacy_example) is None


@pytest.mark.parametrize(
    ("filename", "error", "message"),
    [
        ("missing.omx", FileNotFoundError, r"missing matrix file: .*missing\.omx"),
        ("nested/demand.omx", ValueError, "directly in the matrices folder: 'nested/demand.omx'"),
    ],
)
def test_upgrade_checks_all_catalogued_matrix_paths(legacy_example, filename, error, message):
    matrix = _add_legacy_matrix(legacy_example)
    original = matrix.read_bytes()
    if filename.startswith("nested/"):
        nested = matrix.parent / filename
        nested.parent.mkdir()
        shutil.copy2(matrix, nested)

    with closing(sqlite3.connect(legacy_example / _PROJECT_DB)) as conn, conn:
        conn.execute("INSERT INTO matrices (name, file_name, timestamp) VALUES ('other', ?, NULL)", (filename,))

    with pytest.raises(error, match=message):
        Project.upgrade(legacy_example)

    assert matrix.read_bytes() == original


def test_upgrade_names_missing_result_table(legacy_example):
    with closing(sqlite3.connect(legacy_example / _PROJECT_DB)) as conn, conn:
        conn.execute("""
            CREATE TABLE results (
                table_name TEXT NOT NULL PRIMARY KEY, procedure TEXT NOT NULL, procedure_id TEXT NOT NULL,
                procedure_report TEXT NOT NULL, timestamp DATETIME, description TEXT, year TEXT, scenario TEXT,
                reference_table TEXT
            )
        """)
        conn.execute("""
            INSERT INTO results (table_name, procedure, procedure_id, procedure_report)
            VALUES ('missing_assignment', 'assignment', '1', '{}')
        """)
    (legacy_example / "results_database.sqlite").touch()

    with pytest.raises(ValueError, match="Result metadata references missing tables: .*missing_assignment"):
        Project.upgrade(legacy_example)


def test_unreadable_matrix_directory_aborts_upgrade(legacy_example, monkeypatch):
    matrix = _add_legacy_matrix(legacy_example)
    unreadable = (matrix.parent / "unreadable").resolve()
    unreadable.mkdir()
    scandir = os.scandir

    def scan_directory(path):
        if path in (unreadable, str(unreadable)):
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), path)
        return scandir(path)

    def fail_if_migrating(*args):
        pytest.fail("Migration started before the matrix backup completed")

    monkeypatch.setattr(os, "scandir", scan_directory)
    monkeypatch.setitem(migration_manager._MIGRATIONS, 1, fail_if_migrating)
    with pytest.raises(PermissionError) as exc:
        Project.upgrade(legacy_example)

    assert Path(exc.value.filename) == unreadable
    assert _version(legacy_example / _PROJECT_DB) == 0


def test_next_migration_sees_omx_edits_before_sqlite_commit(legacy_example, monkeypatch):
    matrix = _add_legacy_matrix(legacy_example)
    original = matrix.read_bytes()

    def next_migration(network, transit, results, folder, matrices):
        with omx.open_file(matrix, mode="r") as migrated:
            assert migrated.attrs["description"] == "Legacy demand"
        raise ValueError("Second migration failed")

    monkeypatch.setattr(migration_manager, "CURRENT_SCHEMA_VERSION", 2)
    monkeypatch.setitem(migration_manager._MIGRATIONS, 2, next_migration)
    with pytest.raises(ValueError, match="Second migration failed") as exc:
        Project.upgrade(legacy_example)

    assert _version(legacy_example / _PROJECT_DB) == 0
    (backup,) = legacy_example.glob(".aequilibrae-backup-*")
    assert (backup / "matrices" / matrix.name).read_bytes() == original
    assert any(str(backup) in note for note in exc.value.__notes__)


def test_transit_foreign_keys_remain_enabled_across_migrations(legacy_example, monkeypatch):
    path = legacy_example / "public_transport.sqlite"
    with closing(connect_spatialite(path)) as conn, conn:
        # The example has route_links but no links exercising ON DELETE RESTRICT.
        stop_id = conn.execute("SELECT stop_id FROM stops LIMIT 1").fetchone()[0]
        conn.execute(
            """
            INSERT INTO links (link_id, period_id, a_node, b_node, modes, stop_id, trav_time, freq, geometry)
            VALUES (1, 1, 1, 2, 'b', ?, 1, 1, GeomFromText('LINESTRING(0 0, 1 1)', 4326))
            """,
            (stop_id,),
        )

    def next_migration(network, transit, results, folder, matrices):
        assert transit.execute("PRAGMA foreign_keys").fetchone() == (1,)
        assert transit.execute("PRAGMA defer_foreign_keys").fetchone() == (0,)
        assert transit.execute("SELECT stop_id FROM links WHERE link_id=1").fetchone() == (stop_id,)

    monkeypatch.setattr(migration_manager, "CURRENT_SCHEMA_VERSION", 2)
    monkeypatch.setitem(migration_manager._MIGRATIONS, 2, next_migration)
    Project.upgrade(legacy_example)
    assert _version(path) == 2


@pytest.mark.parametrize("database", [_PROJECT_DB, "public_transport.sqlite"])
def test_upgrade_restores_attribute_documentation_constraint(legacy_example, database):
    path = legacy_example / database
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("DROP TABLE attributes_documentation")
        conn.execute("""
            CREATE TABLE attributes_documentation (
                name_table VARCHAR NOT NULL, attribute VARCHAR NOT NULL, description VARCHAR
            )
        """)
        conn.execute("INSERT INTO attributes_documentation VALUES ('links', 'other_attributes', 'Custom description')")

    Project.upgrade(legacy_example)

    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("""
            SELECT description FROM attributes_documentation WHERE name_table='links' AND attribute='other_attributes'
        """).fetchall() == [("Custom description",)]
        assert conn.execute("SELECT name FROM pragma_index_info('idx_attributes') ORDER BY seqno").fetchall() == [
            ("name_table",),
            ("attribute",),
        ]
        with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
            conn.execute("INSERT INTO attributes_documentation VALUES ('links', 'other_attributes', 'Duplicate')")


@pytest.mark.parametrize("action", ["NO ACTION", "CASCADE"])
def test_upgrade_rejects_foreign_keys_to_removed_catalogue(legacy_example, action):
    path = legacy_example / _PROJECT_DB
    if action == "CASCADE":
        _add_legacy_matrix(legacy_example)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(f"CREATE TABLE demand_notes (name TEXT REFERENCES matrices(name) ON DELETE {action})")
        if action == "CASCADE":
            conn.execute("INSERT INTO demand_notes VALUES ('demand')")

    with pytest.raises(ValueError, match="foreign keys referencing matrices.*demand_notes"):
        Project.upgrade(legacy_example)

    assert _version(path) == 0
    if action == "CASCADE":
        with closing(sqlite3.connect(path)) as conn:
            assert conn.execute("SELECT * FROM demand_notes").fetchall() == [("demand",)]


def test_upgrade_recovers_stop_fare_zone_from_legacy_key(legacy_example):
    transit = legacy_example / "public_transport.sqlite"
    with closing(connect_spatialite(transit)) as conn, conn:
        stop_id, agency_id = conn.execute("SELECT stop_id, agency_id FROM stops LIMIT 1").fetchone()
        conn.execute("INSERT INTO fare_zones (fare_zone_id, transit_zone, agency_id) VALUES (1, '07', ?)", (agency_id,))
        conn.execute(
            "UPDATE stops SET fare_zone_id=1, transit_zone='', transit_fare_zone=NULL WHERE stop_id=?", (stop_id,)
        )

    Project.upgrade(legacy_example)

    with closing(sqlite3.connect(transit)) as conn:
        assert conn.execute("SELECT transit_fare_zone FROM stops WHERE stop_id=?", (stop_id,)).fetchone() == ("07",)


@pytest.mark.parametrize(
    "customisation",
    [
        "ALTER TABLE stops ADD COLUMN custom_stop TEXT",
        "CREATE INDEX custom_stop ON stops(name)",
        "CREATE TRIGGER custom_stop AFTER INSERT ON stops BEGIN SELECT 1; END",
        "CREATE TABLE custom_stop (stop_id TEXT REFERENCES stops(stop_id) ON DELETE CASCADE)",
    ],
)
def test_upgrade_rejects_unexpected_transit_objects(legacy_example, customisation):
    transit = legacy_example / "public_transport.sqlite"
    with closing(sqlite3.connect(transit)) as conn, conn:
        conn.execute(customisation)

    with pytest.raises(ValueError, match="custom_stop"):
        Project.upgrade(legacy_example)

    with closing(sqlite3.connect(transit)) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert conn.execute("SELECT 1 FROM stops LIMIT 1").fetchone()
        assert conn.execute("PRAGMA user_version").fetchone() == (0,)


@pytest.mark.parametrize(
    ("version", "advice"),
    [(0, "Project.upgrade(project_path)"), (2, "Install a newer version of AequilibraE")],
)
def test_open_warns_and_logs_schema_mismatch_without_refusing_to_open(legacy_example, caplog, version, advice):
    db = legacy_example / _PROJECT_DB
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute(f"PRAGMA user_version = {version}")

    with pytest.warns(UserWarning, match="Schema version mismatch") as warnings:
        project = Project.open(legacy_example)
    assert any(advice in str(warning.message) for warning in warnings)
    with project:
        assert project.project_base_path == legacy_example
        with pytest.raises(RuntimeError, match="Cannot create results_database.sqlite") as exc:
            _ = project.results
        assert advice in str(exc.value)
    assert not (legacy_example / "results_database.sqlite").exists()
    assert any(record.levelno == logging.CRITICAL and advice in record.message for record in caplog.records)
    assert _version(db) == version


def test_no_transit_database_creation_in_outdated_scenario(legacy_example):
    scenario = _add_scenario(legacy_example)
    with Project.open(legacy_example) as project:
        project.use_scenario("future")
        with pytest.raises(RuntimeError, match="Cannot create public_transport.sqlite.*Project.upgrade"):
            project.scenario.create_transit_database()

    assert not (scenario / "public_transport.sqlite").exists()
    Project.upgrade(legacy_example)
    assert _version(scenario / _PROJECT_DB) == 1
