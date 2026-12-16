import json
import logging
import math
import uuid
from typing import Any

import pandas as pd

from aequilibrae.project.project_table import _CREATE_INDEX_SQL, NonSpatialProjectTable
from aequilibrae.utils.db_utils import NestedTransactionManager, df_sqlite_types, escape_identifier

logger = logging.getLogger(__name__)


class Results(NonSpatialProjectTable):
    """Result metadata table."""

    name = "results"
    key = "table_name"
    record_name = "ResultRecord"
    defaults = {"procedure": "", "procedure_id": "", "procedure_report": "null"}

    def __init__(
        self,
        results_connection: NestedTransactionManager,
    ) -> None:
        """Create the result table.

        :Arguments:
            **results_connection** (:obj:`NestedTransactionManager`): Manager for
            result metadata and data tables in the results database.
        """
        super().__init__(results_connection)

    @property
    def fields(self):
        """Result metadata field editing is not supported yet."""
        raise NotImplementedError("Result metadata field editing is not supported yet")

    def create(
        self,
        table_name: str,
        data: pd.DataFrame,
        *,
        index: bool = True,
        procedure: str | None = None,
        procedure_id: str | None = None,
        procedure_report: dict[str, Any] | None = None,
        timestamp: str | None = None,
        description: str | None = None,
        scenario: str | None = None,
        year: str | None = None,
        reference_table: str = "links",
        dtype: dict[str, str] | None = None,
    ) -> Any:
        """
        Create one table and its metadata record.

        If the requested name is taken, the table is kept under a randomised
        name and a warning is logged.

        :Arguments:
            **table_name** (:obj:`str`): Requested SQLite table name.

            **data** (:obj:`pandas.DataFrame`): Result values to persist.

            **index** (:obj:`bool`, *Optional*): Include the index of the DataFrame in the table, creates a SQLite index
              if enabled.

            **procedure** (:obj:`str`, *Optional*): Producing procedure name.

            **procedure_id** (:obj:`str`, *Optional*): Producing procedure ID.

            **procedure_report** (:obj:`dict`, *Optional*): JSON-serialisable
            procedure report.

            **timestamp** (:obj:`str`, *Optional*): Result timestamp.

            **description** (:obj:`str`, *Optional*): Human-readable description.

            **scenario** (:obj:`str`, *Optional*): Scenario label.

            **year** (:obj:`str`, *Optional*): Model-year label.

            **reference_table** (:obj:`str`): Referenced project table.

            **dtype** (:obj:`dict`, *Optional*): SQLite type overrides by column.

        :Returns:
            **result record** (:obj:`Any`): Generated frozen metadata record.
        """
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame")

        requested_table = escape_identifier(table_name)
        staged_name = f"{table_name}_{uuid.uuid4().hex}"
        staged_table = escape_identifier(staged_name)

        frame, index_names = format_dataframe(data, include_index=index)
        column_types = df_sqlite_types(frame, dtype or {})
        escaped_columns = {column: escape_identifier(column) for column in column_types}

        # Match the row values to the order of the SQL columns.
        frame = frame[list(column_types)]

        definitions = ", ".join(f"{escaped_columns[column]} {sql_type}" for column, sql_type in column_types.items())
        insert_columns = ", ".join(escaped_columns.values())
        placeholders = ", ".join("?" for _ in column_types)
        insert_sql = f"INSERT INTO {staged_table} ({insert_columns}) VALUES ({placeholders})"

        with self._connection.transaction() as conn:
            conn.execute(f"CREATE TABLE {staged_table} ({definitions})")
            conn.executemany(insert_sql, frame.itertuples(index=False, name=None))

            if index:
                index_columns = ", ".join(escape_identifier(col) for col in index_names)
                index_name = escape_identifier(f"aeq_{staged_name}_idx")
                conn.execute(_CREATE_INDEX_SQL.format(index=index_name, table=staged_table, columns=index_columns))

            # Check after acquiring SQLite's write lock. Schema identifiers are case-insensitive.
            name_conflict = conn.execute(
                """
                SELECT 1 FROM sqlite_master
                WHERE name = ? COLLATE NOCASE AND type IN ('table', 'view', 'index')
                UNION ALL
                SELECT 1 FROM results
                WHERE table_name = ? COLLATE NOCASE
                LIMIT 1
                """,
                (table_name, table_name),
            ).fetchone()

            if name_conflict is None:
                conn.execute(f"ALTER TABLE {staged_table} RENAME TO {requested_table}")
                saved_name = table_name
            else:
                saved_name = staged_name

            self.insert(
                table_name=saved_name,
                procedure=procedure,
                procedure_id=procedure_id,
                procedure_report=json.dumps(_non_finite_to_none(procedure_report), allow_nan=False),
                timestamp=timestamp,
                description=description,
                scenario=scenario,
                year=year,
                reference_table=reference_table,
            )
            record = self.get(saved_name)

        if name_conflict is not None:
            logger.warning("Result name %r already exists! Saved new result as %r", table_name, saved_name)

        return record

    def get_results(self, table_name: str) -> pd.DataFrame:
        """Read a result table into a DataFrame.

        :Arguments:
            **table_name** (:obj:`str`): Registered table name.

        :Returns:
            **results** (:obj:`pandas.DataFrame`): Stored result values.
        """
        record = self.get(table_name)
        return pd.read_sql_query(f"SELECT * FROM {escape_identifier(record.table_name)}", self._connection._connection)

    def delete_result(self, table_name: str) -> None:
        """Delete result metadata and its table.

        :Arguments:
            **table_name** (:obj:`str`): Registered result name to delete.
        """
        table = escape_identifier(table_name)
        tombstone = f"__aeq_deleted_{uuid.uuid4().hex}"
        move = self.table_exists(table_name)

        if move:
            with self._connection.transaction() as conn:
                conn.execute(f"ALTER TABLE {table} RENAME TO {tombstone}")

        try:
            super().delete(table_name)
        except BaseException as primary:
            if move:
                try:
                    with self._connection.transaction() as conn:
                        conn.execute(f"ALTER TABLE {tombstone} RENAME TO {table}")
                except BaseException as cleanup:
                    primary.add_note(f"result table is stranded as {tombstone!r}: {cleanup!r}")
            raise

        if move:
            with self._connection.transaction() as conn:
                conn.execute(f"DROP TABLE {tombstone}")

    def clear_database(self) -> None:
        """Remove metadata for absent tables."""
        with self._connection.transaction() as conn:
            names = [row[0] for row in conn.execute("SELECT table_name FROM results").fetchall()]
            missing = [(name,) for name in names if not self.table_exists(name)]

            if missing:
                conn.executemany("DELETE FROM results WHERE table_name=?", missing)

        self._invalidate()

    def update_database(self) -> None:
        """Register existing, unrecorded tables."""
        result_tables = {
            row[0]
            for row in self._connection._connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' AND name != 'results'"
            ).fetchall()
        }
        records = {row[0] for row in self._connection._connection.execute("SELECT table_name FROM results").fetchall()}
        for table_name in sorted(result_tables - records):
            self.insert(table_name=table_name)

    def sync(self) -> None:
        """Remove metadata for absent tables, and register unrecorded tables."""
        self.clear_database()
        self.update_database()

    def list(self) -> pd.DataFrame:
        return pd.read_sql_query("SELECT * FROM results", self._connection._connection)

    def table_exists(self, table_name: str) -> bool:
        return (
            self._connection._connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table_name,)
            ).fetchone()
            is not None
        )


def format_dataframe(data: pd.DataFrame, include_index: bool) -> tuple[pd.DataFrame, list[str]]:
    if any(not isinstance(column, str) for column in data.columns):
        raise ValueError("result columns must all be strings")
    elif not data.columns.is_unique:
        raise ValueError("result columns must be unique")

    names = []
    used = set(data.columns)

    if not include_index:
        return data, names

    for level, name in enumerate(data.index.names):
        label = name if name is not None else f"index_level_{level}"

        if not isinstance(label, str):
            raise ValueError("result index names must be strings")
        elif label in used or label in names:
            raise ValueError(f"result index label {label!r} collides with another data column")

        names.append(label)

    frame = data.copy(deep=False)
    frame.index = frame.index.set_names(names)

    return frame.reset_index(), names


def _non_finite_to_none(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _non_finite_to_none(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_non_finite_to_none(item) for item in value]
    return value
