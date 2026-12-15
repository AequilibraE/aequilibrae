"""Upgrade the 1.7.2 and 2.0 release-candidate schemas to project schema 1."""

import sqlite3
import uuid
from pathlib import Path

import openmatrix as omx

from aequilibrae.project.project_creation import run_queries_from_sql_file
from aequilibrae.project.schema_version import PROJECT_DATABASE, TRANSIT_DATABASE
from aequilibrae.utils.db_utils import add_column, escape_identifier, has_table

# Keep only the definitions needed by this migration here. Later changes to the
# schema for fresh projects must not affect upgrades through schema 1.
_SQL = Path(__file__).parent

# Some bundled examples lack the final release-candidate (RC) migration.
# Accept these exact histories, not arbitrary gaps in the old migration log.
_NETWORK_172 = (
    (0, "initial_migration"),
    (1, "add_cols_to_results"),
    (2, "add_scenario_table"),
    (3, "add_periods_table"),
    (4, "protect_link_end_nodes"),
    (5, "fix_default_period_delete_trigger"),
)
_NETWORK_EXAMPLE = _NETWORK_172 + (
    (6, "add_about_table"),
    (7, "add_zones_table"),
    (8, "add_other_attributes"),
    (9, "add_turn_restrictions"),
    (10, "refresh_network_triggers"),
)
_NETWORK_RC = _NETWORK_EXAMPLE + ((11, "move_results_table_to_results_database"),)

_TRANSIT_172 = (
    (0, "initial_migration"),
    (1, "allow_duplicate_nodes"),
    (2, "support_saving_multiple_transit_periods"),
    (3, "align_taz_id_and_node_id"),
    (4, "move_results_to_project"),
)
_TRANSIT_EXAMPLE = _TRANSIT_172 + (
    (5, "repair_foreign_keys"),
    (6, "normalise_route_link_stop_ids"),
)
# The transit migrations skipped ID 7.
_TRANSIT_RC = _TRANSIT_EXAMPLE + ((8, "fare_rule_zones_as_text"),)

_SUPPORTED_HISTORIES = {
    PROJECT_DATABASE: (_NETWORK_172, _NETWORK_EXAMPLE, _NETWORK_RC),
    TRANSIT_DATABASE: (_TRANSIT_172, _TRANSIT_EXAMPLE, _TRANSIT_RC),
}


def migrate(
    network: sqlite3.Connection,
    transit: sqlite3.Connection | None,
    results: sqlite3.Connection | None,
    folder: Path,
    backed_up_matrices: set[Path],
) -> None:
    """Migrate one scenario inside the caller's transactions and update its OMX metadata."""
    check_history(network, PROJECT_DATABASE)
    if transit is not None:
        check_history(transit, TRANSIT_DATABASE)

    _ensure_attribute_documentation(network)
    add_about(network)
    add_zones(network)
    add_other_attributes(network)
    _rebuild_road_links(network)
    add_turn_restrictions(network)
    refresh_network_triggers(network)

    if transit is not None:
        _ensure_attribute_documentation(transit)
        # Resolve fare rules before removing the integer keys they may reference.
        convert_fare_rule_zones(transit)
        repair_transit_references(transit)
        remove_legacy_transit_results(transit)
        _drop_legacy_table(transit, "migrations")

    move_results(network, results)
    _migrate_matrix_metadata(network, folder, backed_up_matrices)

    _drop_legacy_table(network, "migrations")


def check_history(conn: sqlite3.Connection, database: str) -> None:
    rows = []
    if has_table(conn, "migrations"):
        rows = conn.execute("SELECT id, name, status FROM migrations ORDER BY id").fetchall()

    history = tuple((number, name) for number, name, _ in rows)
    # New 1.x databases recorded migrations already included in their schema as SKIPPED.
    complete = all(status in {"APPLIED", "SKIPPED"} for _, _, status in rows)

    if not complete or history not in _SUPPORTED_HISTORIES[database]:
        raise ValueError(f"{database} needs a complete AequilibraE 1.7.2 or 2.0 release-candidate migration history")


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    # Include generated columns: silently discarding one during a rebuild loses its definition.
    return {name for (name,) in conn.execute("SELECT name FROM pragma_table_xinfo(?)", (table,))}


def _ensure_attribute_documentation(conn: sqlite3.Connection) -> None:
    """Restore the shared network and transit schema for legacy attribute descriptions."""
    # Older projects can have a complete migration history but lack the table's UNIQUE constraint.
    constraints = conn.execute("SELECT name FROM pragma_index_list('attributes_documentation') WHERE origin = 'u'")
    for (index,) in constraints:
        columns = conn.execute("SELECT name FROM pragma_index_info(?) ORDER BY seqno", (index,)).fetchall()
        if columns == [("name_table",), ("attribute",)]:
            # The constraint and the named index are separate in schema 1.
            run_queries_from_sql_file(conn, _SQL / "attributes_documentation.sql")
            return

    duplicates = conn.execute("""
        SELECT name_table, attribute FROM attributes_documentation
        GROUP BY name_table, attribute HAVING count(*) > 1 LIMIT 10
    """).fetchall()
    if duplicates:
        raise ValueError(f"Resolve duplicate entries in attributes_documentation before upgrading: {duplicates}")

    _rebuild_table(conn, "attributes_documentation")


def add_about(conn: sqlite3.Connection) -> None:
    if not has_table(conn, "about"):
        run_queries_from_sql_file(conn, _SQL / "network/about.sql")
        conn.execute("UPDATE about SET infovalue=? WHERE infoname='project_id'", (uuid.uuid4().hex,))
        conn.execute("UPDATE about SET infovalue='right' WHERE infoname='driving_side'")


def add_zones(conn: sqlite3.Connection) -> None:
    if not has_table(conn, "zones"):
        run_queries_from_sql_file(conn, _SQL / "network/zones.sql")


def add_other_attributes(conn: sqlite3.Connection) -> None:
    new_columns = {
        "links": {"fixed_cost_ab": "NUMERIC", "fixed_cost_ba": "NUMERIC", "other_attributes": "TEXT"},
        "nodes": {"other_attributes": "TEXT"},
    }

    for table, definitions in new_columns.items():
        existing = _columns(conn, table)

        for name, declared_type in definitions.items():
            if name not in existing:
                add_column(conn, table, name, declared_type)

    # The release candidates already have some of these attributes. Keep any
    # descriptions that project authors have supplied.
    documentation = (
        ("links", "fixed_cost_*", "Directional fixed costs (if any). Tolls, for example"),
        ("links", "other_attributes", "Other attributes of the link. Preferably in json format"),
        ("nodes", "other_attributes", "Other attributes of the node. Preferably in json format"),
    )
    conn.executemany(
        """
        INSERT INTO attributes_documentation (name_table, attribute, description)
        VALUES (?, ?, ?)
        ON CONFLICT (name_table, attribute) DO NOTHING
        """,
        documentation,
    )


def _rebuild_road_links(conn: sqlite3.Connection) -> None:
    """Relax the endpoint checks without running network editing triggers on existing links."""
    columns = conn.execute("""
        SELECT name, type, "notnull", dflt_value, pk, hidden FROM pragma_table_xinfo('links') ORDER BY cid
    """).fetchall()
    foreign_keys = conn.execute("""
        SELECT "from", "table", "to", on_update, on_delete FROM pragma_foreign_key_list('links')
    """).fetchall()
    if any(key != ("link_type", "link_types", "link_type", "RESTRICT", "RESTRICT") for key in foreign_keys):
        raise ValueError(f"Cannot preserve custom foreign keys on links: {foreign_keys}")

    unique_constraints = conn.execute("""
        SELECT il.name FROM pragma_index_list('links') AS il, pragma_index_xinfo(il.name) AS ix
        WHERE il.origin = 'u' AND ix."key"
        GROUP BY il.name
        HAVING count(*) != 1 OR min(ix.name) != 'link_id' OR min(ix.coll) != 'BINARY'
    """).fetchall()
    if unique_constraints:
        raise ValueError(f"Cannot preserve custom unique constraints on links: {unique_constraints}")

    # Save user-defined indexes and triggers as well as the legacy network objects.
    # SpatiaLite reinstalls its own triggers when the geometry and spatial index are created.
    objects = conn.execute("""
        SELECT type, name, sql FROM sqlite_schema
        WHERE tbl_name = 'links' AND type IN ('index', 'trigger') AND sql IS NOT NULL
        ORDER BY rowid
    """).fetchall()
    conn.execute("CREATE TEMP TABLE legacy_links AS SELECT * FROM main.links")
    _drop_legacy_table(conn, "links")
    run_queries_from_sql_file(conn, _SQL / "network/links.sql")

    standard_columns = _columns(conn, "links")
    for name, data_type, required, default, primary_key, hidden in columns:
        if hidden or (primary_key and name != "ogc_fid"):
            raise ValueError(f"Cannot preserve custom column {name!r} on links")
        if name not in standard_columns:
            if required or default is not None:
                raise ValueError(f"Cannot preserve custom constraints on links column {name!r}")

            # Field Editor columns have only a name and declared type.
            declared_type = escape_identifier(data_type) if data_type else ""
            add_column(conn, "links", escape_identifier(name), declared_type)

    _restore_rows(conn, "links")
    spatial_objects = _indexes_and_triggers(conn, "links")
    for kind, name, sql in objects:
        if (kind, name) not in spatial_objects:
            conn.execute(sql)


def add_turn_restrictions(conn: sqlite3.Connection) -> None:
    """Add turn restrictions support and the allow_uturns setting."""
    conn.execute("INSERT OR IGNORE INTO about (infoname, infovalue) VALUES ('allow_uturns', '0')")
    if not has_table(conn, "turn_restrictions"):
        run_queries_from_sql_file(conn, _SQL / "network/turn_restrictions.sql")


def refresh_network_triggers(conn: sqlite3.Connection) -> None:
    """Refresh network triggers, preserving existing data, tables and indexes."""
    # Replace only the network editing triggers changed since 1.7.2.
    # The scenario triggers do not change in this migration.
    network_sql = _SQL / "network"
    run_queries_from_sql_file(conn, network_sql / "drop_triggers.sql")
    run_queries_from_sql_file(conn, network_sql / "link_type_table_triggers.sql")
    run_queries_from_sql_file(conn, network_sql / "modes_table_triggers.sql")
    run_queries_from_sql_file(conn, network_sql / "turn_restrictions_triggers.sql")
    run_queries_from_sql_file(conn, network_sql / "network_triggers.sql")


_SPATIAL_TABLES = {"stops", "links", "pattern_mapping"}
_LEGACY_FARE_ZONE_COLUMNS = frozenset({"fare_zone_id", "transit_zone"})

# The 1.7.2 Coquimbo transit database still has road network objects on links.
# They are not part of the transit schema and must not be reinstalled.
_LEGACY_LINK_OBJECTS = {
    ("index", "links_a_node_idx"),
    ("index", "links_b_node_idx"),
    ("index", "links_link_type"),
    ("trigger", "link_type_on_links_update"),
    ("trigger", "link_type_on_links_insert"),
    ("trigger", "link_type_on_nodes_table_update_links_link_type"),
    ("trigger", "link_type_on_nodes_table_update_links_a_node"),
    ("trigger", "link_type_on_nodes_table_update_links_b_node"),
    ("trigger", "links_direction_update"),
    ("trigger", "links_direction_insert"),
    ("trigger", "enforces_link_length_update"),
}


def convert_fare_rule_zones(conn: sqlite3.Connection) -> None:
    zone_columns = ("origin", "destination", "contains")
    expressions = {column: f"CAST({column} AS TEXT)" for column in zone_columns}

    # Where the legacy fare rules used integer surrogate keys, recover the GTFS codes before dropping them.
    # A numeric-looking code is not itself evidence of a foreign key.
    if "fare_zone_id" in _columns(conn, "fare_zones"):
        references = conn.execute("""
            SELECT "from" FROM pragma_foreign_key_list('fare_rules') WHERE "table" = 'fare_zones'
        """)
        for (column,) in references:
            if column in zone_columns:
                lookup = _fare_zone_lookup_sql(conn, "fare_rules", column)
                expressions[column] = f"CAST({lookup} AS TEXT)"

    _rebuild_table(conn, "fare_rules", expressions=expressions)


def repair_transit_references(conn: sqlite3.Connection) -> None:
    """Rebuild child tables before their parents, keeping foreign keys enabled."""
    rebuild_stops = bool(_LEGACY_FARE_ZONE_COLUMNS & _columns(conn, "stops"))
    legacy_stop_reference = conn.execute("""
        SELECT 1 FROM pragma_foreign_key_list('links')
        WHERE "from" = 'stop_id' AND "table" = 'stops' AND "to" = 'stop'
    """).fetchone()

    # links.stop_id uses ON DELETE RESTRICT, so keep its rows outside the table
    # while replacing stops. The route_links references are already deferred until
    # commit and the replacement stops retain their original stop IDs.
    if rebuild_stops or legacy_stop_reference:
        conn.execute("CREATE TEMP TABLE legacy_links AS SELECT * FROM main.links")
        _recreate_empty_table(conn, "links")

        if rebuild_stops:
            _rebuild_stops(conn)

        # Resolve external GTFS codes before the new foreign key checks the inserted links.
        _normalise_stop_ids(conn, "legacy_links", "stop_id", empty_as_null=True)
        _restore_rows(conn, "links")
    else:
        _normalise_stop_ids(conn, "links", "stop_id", empty_as_null=True)

    # Neither fare_rules nor stops now references the old fare_zone_id.
    if _LEGACY_FARE_ZONE_COLUMNS & _columns(conn, "fare_zones"):
        _rebuild_table(
            conn,
            "fare_zones",
            expressions={"transit_fare_zone": _fare_zone_code_sql(conn, "fare_zones")},
            remove=_LEGACY_FARE_ZONE_COLUMNS,
        )

    # The old pattern_mapping.link reference targeted a non-existent route_links.link column.
    legacy_link_reference = conn.execute("""
        SELECT 1 FROM pragma_foreign_key_list('pattern_mapping') WHERE "table" = 'route_links'
    """).fetchone()
    if legacy_link_reference:
        _rebuild_table(conn, "pattern_mapping")

    for column in ("from_stop", "to_stop"):
        _normalise_stop_ids(conn, "route_links", column)


def _rebuild_stops(conn: sqlite3.Connection) -> None:
    code = _fare_zone_code_sql(conn, "stops")

    if "fare_zone_id" in _columns(conn, "stops"):
        # Prefer the recorded code, but recover it from the zone if the stop only
        # has a surrogate key. Never guess when the two sources disagree.
        lookup = _fare_zone_lookup_sql(conn, "stops", "fare_zone_id")
        conflict = conn.execute(f"SELECT 1 FROM stops WHERE nullif({code}, '') != {lookup} LIMIT 1").fetchone()
        if conflict:
            raise ValueError("Conflicting transit fare zone codes in stops")

        code = f"coalesce(nullif({code}, ''), {lookup}, {code})"

    _rebuild_table(conn, "stops", expressions={"transit_fare_zone": code}, remove=_LEGACY_FARE_ZONE_COLUMNS)


def _fare_zone_code_sql(conn: sqlite3.Connection, table: str) -> str:
    """Return the SQL expression for the text code in a legacy stops or fare_zones row."""
    fields = _columns(conn, table)
    if "transit_fare_zone" in fields and "transit_zone" in fields:
        conflict = conn.execute(f"""
            SELECT 1 FROM {table}
            WHERE nullif(transit_fare_zone, '') != nullif(transit_zone, '') LIMIT 1
        """).fetchone()
        if conflict:
            raise ValueError(f"Conflicting transit fare zone codes in {table}")
        return "coalesce(nullif(transit_fare_zone, ''), transit_zone)"

    if "transit_zone" in fields:
        return "transit_zone"
    if "transit_fare_zone" in fields:
        return "transit_fare_zone"
    raise ValueError(f"Missing transit fare zone codes in {table}")


def _fare_zone_lookup_sql(conn: sqlite3.Connection, table: str, column: str) -> str:
    """Build and validate the lookup before removing fare_zones.fare_zone_id."""
    code = _fare_zone_code_sql(conn, "fare_zones")
    key = f"{table}.{column}"
    lookup = f"(SELECT {code} FROM fare_zones WHERE fare_zones.fare_zone_id = {key})"

    unresolved = conn.execute(f"""
        SELECT {key} FROM {table}
        WHERE {key} IS NOT NULL AND {lookup} IS NULL
        LIMIT 1
    """).fetchone()
    if unresolved:
        raise ValueError(f"Cannot resolve {table}.{column} fare zone {unresolved[0]!r}")

    return lookup


def _normalise_stop_ids(conn: sqlite3.Connection, table: str, column: str, *, empty_as_null: bool = False) -> None:
    """Replace legacy external GTFS stop codes with internal ``stop_id`` values."""
    field = escape_identifier(column)
    reference = f"CAST({table}.{field} AS TEXT)"

    if empty_as_null:
        conn.execute(f"UPDATE {table} SET {field}=NULL WHERE {field}=''")

    # An existing internal ID takes precedence. An external code is safe to
    # translate only when exactly one stop uses it across all agencies.
    conn.execute(f"""
        UPDATE {table}
        SET {field} = (SELECT stop_id FROM stops WHERE stop = {reference})
        WHERE {field} IS NOT NULL
          AND NOT EXISTS (SELECT 1 FROM stops WHERE stop_id = {reference})
          AND (SELECT count(*) FROM stops WHERE stop = {reference}) = 1
    """)

    unresolved = conn.execute(f"""
        SELECT DISTINCT {field} FROM {table}
        WHERE {field} IS NOT NULL
          AND NOT EXISTS (SELECT 1 FROM stops WHERE stop_id = {reference})
        LIMIT 10
    """).fetchall()
    if unresolved:
        raise ValueError(f"Cannot normalise {table}.{column}: no unique matching stop for {unresolved}")


def remove_legacy_transit_results(conn: sqlite3.Connection) -> None:
    if not has_table(conn, "results"):
        return

    if conn.execute("SELECT 1 FROM results LIMIT 1").fetchone():
        raise ValueError("Move legacy result metadata out of the transit database with AequilibraE 1.7.2 first")

    _drop_legacy_table(conn, "results")


def _rebuild_table(
    conn: sqlite3.Connection,
    table: str,
    *,
    expressions: dict[str, str] | None = None,
    remove: frozenset[str] = frozenset(),
) -> None:
    """Retain rows while replacing a legacy table inside the upgrade transaction."""
    retained_columns = _columns(conn, table) - remove
    fields = {name: escape_identifier(name) for name in sorted(retained_columns)}
    if expressions:
        fields.update(expressions)

    projection = ", ".join(f"{value} AS {escape_identifier(name)}" for name, value in fields.items())
    legacy = escape_identifier(f"legacy_{table}")
    conn.execute(f"CREATE TEMP TABLE {legacy} AS SELECT {projection} FROM main.{escape_identifier(table)}")

    _recreate_empty_table(conn, table)
    _restore_rows(conn, table)


def _drop_legacy_table(conn: sqlite3.Connection, table: str, *, rebuilding: bool = False) -> None:
    """Reject incoming foreign keys unless the table will be restored without changing dependent rows."""
    # SQLite treats DROP TABLE as a DELETE. A custom cascading action could silently
    # change dependent rows and still pass the final foreign-key check.
    references = conn.execute(
        """
        SELECT child.name, fk."from", fk.on_delete
        FROM sqlite_schema AS child, pragma_foreign_key_list(child.name) AS fk
        WHERE child.type = 'table' AND fk."table" = :table COLLATE NOCASE
          AND (NOT :rebuilding OR fk.on_delete NOT IN ('NO ACTION', 'RESTRICT'))
        """,
        {"table": table, "rebuilding": rebuilding},
    ).fetchall()
    if references:
        raise ValueError(f"Remove foreign keys referencing {table} before upgrading: {references}")

    # SQLite cannot alter foreign keys in place. Stops, links and pattern_mapping
    # have registered geometries, so let SpatiaLite remove their metadata and R-trees
    # with DropTable and recreate them with AddGeometryColumn and CreateSpatialIndex.
    if table in _SPATIAL_TABLES:
        dropped = conn.execute("SELECT DropTable(NULL, ?)", (table,)).fetchone()
        if dropped != (1,):
            raise sqlite3.OperationalError(f"SpatiaLite could not drop {table} for rebuilding")
    else:
        conn.execute(f"DROP TABLE {escape_identifier(table)}")


def _recreate_empty_table(conn: sqlite3.Connection, table: str) -> None:
    """Recreate the schema only. The caller restores rows once their parent tables are ready."""
    original_objects = _indexes_and_triggers(conn, table)
    if table == "links":
        original_objects -= _LEGACY_LINK_OBJECTS

    _drop_legacy_table(conn, table, rebuilding=True)
    # The migration's links definition leaves existing attribute documentation untouched.
    directory = _SQL if table == "attributes_documentation" else _SQL / "transit"
    run_queries_from_sql_file(conn, directory / f"{table}.sql")

    # Compare against what SpatiaLite actually created, not its internal trigger names.
    unexpected = original_objects - _indexes_and_triggers(conn, table)
    if unexpected:
        raise ValueError(f"Remove custom indexes or triggers on {table} before upgrading: {sorted(unexpected)}")


def _indexes_and_triggers(conn: sqlite3.Connection, table: str) -> set[tuple[str, str]]:
    objects = conn.execute(
        "SELECT type, name FROM sqlite_schema WHERE tbl_name=? AND type IN ('trigger', 'index')",
        (table,),
    )
    return set(objects)


def _restore_rows(conn: sqlite3.Connection, table: str) -> None:
    # Source and destination column order may differ, particularly for geometry:
    # SpatiaLite appends it after the ordinary columns when recreating the table.
    legacy = f"legacy_{table}"
    fields = _columns(conn, legacy)
    unknown = fields - _columns(conn, table)
    if unknown:
        raise ValueError(f"Cannot preserve custom columns on {table}: {sorted(unknown)}")

    columns = ", ".join(map(escape_identifier, sorted(fields)))
    source = f"temp.{escape_identifier(legacy)}"
    conn.execute(f"INSERT INTO {escape_identifier(table)} ({columns}) SELECT {columns} FROM {source}")
    conn.execute(f"DROP TABLE {source}")

    if table in _SPATIAL_TABLES:
        valid = conn.execute("SELECT CheckSpatialIndex(?, 'geometry')", (table,)).fetchone()
        if valid != (1,):
            raise sqlite3.IntegrityError(f"Invalid spatial index on rebuilt table {table}")


_RESULT_COLUMNS = (
    "table_name",
    "procedure",
    "procedure_id",
    "procedure_report",
    "timestamp",
    "description",
    "year",
    "scenario",
    "reference_table",
)


def move_results(network: sqlite3.Connection, results: sqlite3.Connection | None) -> None:
    """Move the catalogue, not the result tables: those already live in the results database."""
    has_catalogue = has_table(network, "results")
    has_rows = has_catalogue and network.execute("SELECT 1 FROM results LIMIT 1").fetchone() is not None

    if has_rows and results is None:
        raise FileNotFoundError("The project has saved result metadata but results_database.sqlite is missing")

    if results is not None:
        if not has_table(results, "results"):
            run_queries_from_sql_file(results, _SQL / "results/results.sql")
        elif has_rows and results.execute("SELECT 1 FROM results LIMIT 1").fetchone():
            raise ValueError("Result metadata exists in both the project and results databases")

        if has_rows and _columns(network, "results") != set(_RESULT_COLUMNS):
            raise ValueError("Unexpected columns in the legacy result catalogue")

        # Check before copying rows so we can name missing tables instead of
        # raising the SQLite insert trigger's generic error. An RC project may
        # already have a populated catalogue in the results database.
        catalogue = network if has_rows else results
        table_names = {name for (name,) in results.execute("SELECT name FROM sqlite_schema WHERE type = 'table'")}
        missing_tables = [
            name for (name,) in catalogue.execute("SELECT table_name FROM results") if name not in table_names
        ]
        if missing_tables:
            raise ValueError(f"Result metadata references missing tables: {missing_tables}")

        run_queries_from_sql_file(results, _SQL / "results/results_triggers.sql")
        if has_rows:
            _copy_result_metadata(network, results)

    if has_catalogue:
        _drop_legacy_table(network, "results")


def _copy_result_metadata(network: sqlite3.Connection, results: sqlite3.Connection) -> None:
    columns = ", ".join(_RESULT_COLUMNS)
    placeholders = ", ".join("?" for _ in _RESULT_COLUMNS)
    rows = network.execute(f"SELECT {columns} FROM results")
    results.executemany(f"INSERT INTO results ({columns}) VALUES ({placeholders})", rows)


_MATRIX_COLUMNS = ("procedure", "procedure_id", "timestamp", "description")


def _migrate_matrix_metadata(conn: sqlite3.Connection, folder: Path, backed_up_matrices: set[Path]) -> None:
    """Check the legacy catalogue and write missing metadata to the original OMX files."""
    if not has_table(conn, "matrices"):
        return

    catalogue_columns = {"name", "file_name", "cores", *_MATRIX_COLUMNS}
    custom = _columns(conn, "matrices") - catalogue_columns
    if custom and conn.execute("SELECT 1 FROM matrices LIMIT 1").fetchone():
        raise ValueError(f"Cannot preserve custom matrix catalogue columns: {sorted(custom)}")

    catalogue = conn.cursor()
    catalogue.row_factory = sqlite3.Row

    updates = []
    for row in catalogue.execute("SELECT * FROM matrices"):
        filename = _validate_matrix_filename(row["file_name"])
        path = folder / "matrices" / filename
        if not path.is_file():
            raise FileNotFoundError(f"Matrix catalogue entry {row['name']!r} references a missing matrix file: {path}")
        if path not in backed_up_matrices:
            raise FileNotFoundError(f"Cannot migrate metadata for a matrix that has not been backed up: {path}")

        metadata = {key: row[key] for key in _MATRIX_COLUMNS if row[key] is not None}
        if metadata and (missing := _missing_matrix_metadata(path, metadata)):
            updates.append((path, missing))

    _drop_legacy_table(conn, "matrices")
    for path, missing in updates:
        with omx.open_file(path, mode="r+") as matrix:
            matrix.attrs.update(missing)


def _validate_matrix_filename(filename: str) -> Path:
    if not isinstance(filename, str) or not filename or any(character in filename for character in ":\x00"):
        raise ValueError(f"Invalid matrix filename in the legacy catalogue: {filename!r}")

    path = Path(filename)
    if filename != path.name or "\\" in filename or filename == "..":
        raise ValueError(f"Matrix filename must name a file directly in the matrices folder: {filename!r}")
    if path.suffix.lower() == ".aem":
        raise ValueError(f"Convert the legacy AEM matrix {filename!r} to OMX before upgrading")

    return path


def _missing_matrix_metadata(path: Path, metadata: dict[str, str]) -> dict[str, str]:
    missing = {}
    with omx.open_file(path, mode="r") as matrix:
        for key, value in metadata.items():
            if key not in matrix.attrs:
                missing[key] = value
            elif matrix.attrs[key] != value:
                raise ValueError(f"Matrix {path} already has a different value for {key!r}")

    return missing
