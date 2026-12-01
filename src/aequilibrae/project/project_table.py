"""Table objects backed by a scenario's persistent SQLite connection."""

from abc import ABC, abstractmethod
from collections.abc import Container, Iterator, Mapping
from dataclasses import fields as dataclass_fields
from dataclasses import make_dataclass
from functools import lru_cache
from sqlite3 import Connection
from typing import Any

import geopandas as gpd
import pandas as pd
import shapely.wkb
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

from aequilibrae.project.field_editor import FieldEditor
from aequilibrae.utils.db_utils import NestedTransactionManager, escape_identifier

_TABLE_INFO_SQL = 'PRAGMA table_info("{table}")'
_SCHEMA_VERSION_SQL = "PRAGMA schema_version"
_SELECT_SQL = 'SELECT {columns} FROM "{table}"'
_SELECT_ONE_SQL = 'SELECT {columns} FROM "{table}" WHERE "{key}"=? LIMIT 1'
_COUNT_SQL = 'SELECT COUNT(*) FROM "{table}"'
_CONTAINS_SQL = 'SELECT 1 FROM "{table}" WHERE "{key}"=? LIMIT 1'
_DELETE_SQL = 'DELETE FROM "{table}" WHERE "{key}"=?'
_MAX_KEY_SQL = 'SELECT MAX("{key}") FROM "{table}"'
_CHANGE_KEY_SQL = 'UPDATE "{table}" SET "{key}"=? WHERE "{key}"=?'
_EXTENT_SQL = 'SELECT ST_AsBinary(GetLayerExtent("{table}"))'
_INSERT_SQL = 'INSERT INTO "{table}" ({columns}) VALUES ({placeholders})'
_UPDATE_SQL = 'UPDATE "{table}" SET {assignments} WHERE "{key}"=?'
_NON_EXISTANT_ID_SQL = (
    "WITH _temp_subset(id) AS (VALUES {{values}}) "  # double braces so we can format twice
    "SELECT _temp_subset.id FROM _temp_subset "
    'WHERE _temp_subset.id NOT IN (SELECT "{key}" FROM "{table}")'
)
_CREATE_INDEX_SQL = "CREATE INDEX IF NOT EXISTS {index} ON {table} ({columns})"
_VALUE_PLACEHOLDER = "?"
_GEOMETRY_COLUMN = 'ST_AsBinary("geometry") AS "geometry"'
_ASSIGNMENT = '"{column}"={placeholder}'
_GEOMETRY_PLACEHOLDER = "GeomFromWKB(?, {srid})"
_MULTI_GEOMETRY_PLACEHOLDER = "ST_Multi(GeomFromWKB(?, {srid}))"


_SQLITE_TYPE_HINTS = (
    ("INT", int),
    ("CHAR", str),
    ("CLOB", str),
    ("TEXT", str),
    ("BLOB", bytes),
    ("REAL", float),
    ("FLOA", float),  # Not typo see https://www.sqlite.org/datatype3.html
    ("DOUB", float),  # Not typo
    ("BOOL", bool),
    ("DATE", str),
    ("TIME", str),
    ("NUMERIC", float),
    ("DECIMAL", float),
)

MISSING = object()


def _python_type(column: str, declared_type: str, nullable: bool) -> type[Any]:
    """Return a best-effort Python annotation for one SQLite column."""
    if column == "geometry":
        hint: type[Any] = BaseGeometry
    else:
        hint = next((hint for token, hint in _SQLITE_TYPE_HINTS if token in declared_type.upper()), Any)
    return hint | None if nullable and hint is not Any else hint


def _record_type_from_schema(table: str, record_name: str, schema: list[tuple]) -> type[Any]:
    """Build a frozen record type from the table's current schema."""
    record_fields = []
    for _, column, declared_type, required, _, primary_key in schema:
        if column.lower() == "ogc_fid":
            continue
        record_fields.append((column, _python_type(column, declared_type, not required and not primary_key)))

    if not record_fields:
        raise RuntimeError(f"tried to guess a record type for '{table}' but didn't find a table")
    return make_dataclass(record_name, record_fields, frozen=True)


@lru_cache
def _format_insert(table: str, columns: tuple[str, ...], geometry_placeholder: str | None) -> str:
    """Format one INSERT shape, shared by every table instance."""
    names = ",".join(escape_identifier(column) for column in columns)
    placeholders = ",".join(
        geometry_placeholder if column == "geometry" and geometry_placeholder else _VALUE_PLACEHOLDER
        for column in columns
    )
    return _INSERT_SQL.format(table=table, columns=names, placeholders=placeholders)


@lru_cache
def _format_update(table: str, key: str, columns: tuple[str, ...], geometry_placeholder: str | None) -> str:
    """Format one UPDATE shape, shared by every table instance."""
    assignments = []
    for column in columns:
        placeholder = geometry_placeholder if column == "geometry" and geometry_placeholder else _VALUE_PLACEHOLDER
        assignments.append(_ASSIGNMENT.format(column=column, placeholder=placeholder))
    return _UPDATE_SQL.format(table=table, assignments=",".join(assignments), key=key)


class ProjectTable(ABC):
    """
    Common implementation for a database table.

    Subclasses declare the table name, key, and generated-record name. During
    construction, ``record_type`` is created as a frozen dataclass matching the
    SQLite schema, including user-added fields. Children must inherit from
    either :class:`NonSpatialProjectTable` or :class:`SpatialProjectTable`.

    Bulk operations create a new transaction. Single inserts or updates use a
    no-op transaction if one is already open, otherwise they create one.

    ``name`` is the table's logical name, used for field metadata and messages.
    Records are read from and written to ``_source``, which defaults to ``name``
    but can be an editable view (see :class:`~aequilibrae.project.network.links.Links`).
    """

    name: str = ""
    key: str = ""
    record_name: str = ""
    defaults: Mapping[str, Any] = {}
    _geometry_placeholder: str | None = None
    has_numeric_key = False

    def __init__(self, connection: NestedTransactionManager) -> None:
        """Configure the table and pre-format its SQL statements.

        :Arguments:
            **connection** (:obj:`NestedTransactionManager`): Manager owning the
            persistent connection used by this table.
        """
        if not isinstance(connection, NestedTransactionManager):
            raise TypeError("ProjectTable requires a NestedTransactionManager manager")
        if not self.name or not self.key or not self.record_name:
            raise TypeError(f"{self.__class__.__name__} must define a table name, key, and record name")
        for key, value in self.defaults.items():
            if value is None:
                raise ValueError(f"default value of None found for {key=}")

        self._connection = connection
        self._configure_source()

    def _configure_source(self) -> None:
        """Resolve where records live and pre-format the SQL statements reading and writing them."""
        self._source = self._resolve_source()
        sql = "SELECT type FROM sqlite_master WHERE name=?"
        kind = self._connection._connection.execute(sql, [self._source]).fetchone()
        # SQLite reports no changed rows for writes on views, so their keys are checked before writing
        self._source_is_view = kind is not None and kind[0] == "view"
        self._record_schema_version = -1
        self._uncommitted_record_schema: list[tuple] | None = None
        self._table_info_sql = _TABLE_INFO_SQL.format(table=self._source)
        self._count_sql = _COUNT_SQL.format(table=self._source)
        self._contains_sql = _CONTAINS_SQL.format(table=self._source, key=self.key)
        self._delete_sql = _DELETE_SQL.format(table=self._source, key=self.key)
        self._max_key_sql = _MAX_KEY_SQL.format(table=self._source, key=self.key)
        self._change_key_sql = _CHANGE_KEY_SQL.format(table=self._source, key=self.key)
        self._non_existant_id_sql = _NON_EXISTANT_ID_SQL.format(table=self._source, key=self.key)

        self._refresh_record_type()

    def _resolve_source(self) -> str:
        """Return the table or view records are read from and written to."""
        return self.name

    def _fields_table(self) -> str:
        """Return the table new fields are added to."""
        return self._source

    def _after_fields_added(self, conn) -> None:
        """Hook run in the field editor's transaction, after new columns are added."""
        return None

    def _refresh_record_type(self) -> None:
        """Refresh the generated record type after a schema change."""
        conn = self._connection._connection
        schema_version = conn.execute(_SCHEMA_VERSION_SQL).fetchone()[0]
        same_version = schema_version == self._record_schema_version

        # SQLite can reuse a schema version after rolling back a transaction or savepoint.
        # If we built the cached record type in a transaction, verify the schema itself.
        if same_version and self._uncommitted_record_schema is None:
            return

        schema = conn.execute(self._table_info_sql).fetchall()
        if same_version and schema == self._uncommitted_record_schema:
            if not conn.in_transaction:
                self._uncommitted_record_schema = None
            return

        record_type = _record_type_from_schema(self._source, self.record_name, schema)
        record_fields = tuple(field.name for field in dataclass_fields(record_type))
        select_columns = ",".join(self._select_column(column) for column in record_fields)

        self._record_type = record_type
        self._record_fields = record_fields
        self._select_all_sql = _SELECT_SQL.format(table=self._source, columns=select_columns)
        self._select_one_sql = _SELECT_ONE_SQL.format(table=self._source, key=self.key, columns=select_columns)
        self._record_schema_version = schema_version
        self._uncommitted_record_schema = schema if conn.in_transaction else None

    @property
    def record_type(self) -> type[Any]:
        """Return the record type for the current schema."""
        self._refresh_record_type()
        return self._record_type

    @property
    def columns(self) -> tuple[str, ...]:
        """Return the current writable table columns, including user fields."""
        rows = self._connection._connection.execute(self._table_info_sql).fetchall()
        return tuple(row[1] for row in rows if row[1].lower() != "ogc_fid")

    @property
    def fields(self) -> FieldEditor:
        """Return the metadata editor for this table's fields."""
        return FieldEditor(self)

    @property
    def data(self) -> pd.DataFrame:
        """Return all table data."""
        self._refresh_record_type()
        return pd.read_sql(self._select_all_sql, self._connection._connection)

    def get(self, key: Any, column: str | None = None, default: Any = MISSING) -> Any:
        """Return one record identified by ``key``.

        :Arguments:
            **key** (:obj:`Any`): Value of the table's identifying column.

            **column**

            **default** (:obj:`Any`): Return value if no record matches the key.

        :Returns:
            **record** (:obj:`Any`): Record for the row.
        """
        if column is None:
            self._refresh_record_type()
            row = self._connection._connection.execute(self._select_one_sql, [key]).fetchone()
        else:
            # Keep this as an unquoted expression so SQLite rejects unknown column names.
            row = self._connection._connection.execute(
                _SELECT_ONE_SQL.format(table=self._source, key=self.key, columns=column),
                [key],
            ).fetchone()

        if row is None:
            if default is MISSING:
                raise self._missing_record(key)
            else:
                return default
        elif column is not None:
            return self._record_value(column=column, value=row[0])
        else:
            return self._build_record(row)

    def __iter__(self) -> Iterator[Any]:
        """Iterate over all records."""
        self._refresh_record_type()
        rows = self._connection._connection.execute(self._select_all_sql).fetchall()
        return iter(self._build_record(row) for row in rows)

    def __len__(self) -> int:
        """Return the number of rows in the table."""
        return self._connection._connection.execute(self._count_sql).fetchone()[0]

    def __contains__(self, key: Any) -> bool:
        """Return whether a row with ``key`` exists."""
        return self._connection._connection.execute(self._contains_sql, [key]).fetchone() is not None

    def insert(self, **values: Any) -> Any:
        """Insert one record and return its explicit or generated key.

        :Arguments:
            **values** (:obj:`Any`): Column values for the new record. Omitted
            columns are left to SQLite defaults.

        :Returns:
            **key** (:obj:`Any`): Explicit or generated record key.
        """
        self._validate_insert_columns(values)
        row = self._prepare_insert(values)
        key = row.pop(self.key, None)
        sql = self._insert_statement((*row, self.key))
        parameters = [self._database_value(value) for value in row.values()]
        parameters.append(self._database_value(key))

        with self._connection as conn:
            if key is None:
                key = self._next_key(conn)
                parameters[-1] = key
            conn.execute(sql, parameters)

        self._invalidate()
        return key

    def update(self, key: Any = MISSING, **values: Any) -> None:
        """Update the supplied fields of one record.

        :Arguments:
            **key** (:obj:`Any`): Key of the record to update.

            **values** (:obj:`Any`): Column values to write.
        """
        if key is MISSING and (key := values.get(self.key, MISSING)) is MISSING:
            raise ValueError(f"table key ({self.key}) argument not provided")

        sql = self._update_statement(tuple(values))
        parameters = [self._database_value(value) for value in values.values()]
        parameters.append(key)

        with self._connection as conn:
            self._execute_for_key(conn, sql, parameters, key)

        self._invalidate()

    def delete(self, key: Any = MISSING, **kw_key) -> None:
        """Delete one record identified by ``key``.

        :Arguments:
            **key** (:obj:`Any`): Key of the record to delete.
        """
        if (len(kw_key) > 1) or (key is not MISSING and len(kw_key)):
            raise ValueError(f"too many arguments provided for key ({self.key}), only one is accepted")

        if key is MISSING and (key := kw_key.get(self.key, MISSING)) is MISSING:
            raise ValueError(f"table key ({self.key}) argument not provided")

        with self._connection as conn:
            self._execute_for_key(conn, self._delete_sql, [key], key)

        self._invalidate()

    def _execute_for_key(self, conn, sql: str, parameters: list[Any], key: Any) -> None:
        """Run a write on one keyed record, raising if the record does not exist."""
        if self._source_is_view:
            if conn.execute(self._contains_sql, [key]).fetchone() is None:
                raise self._missing_record(key)
            conn.execute(sql, parameters)
        elif conn.execute(sql, parameters).rowcount == 0:
            raise self._missing_record(key)

    def insert_from(self, frame: pd.DataFrame) -> list[Any]:
        """Atomically insert records identified by a DataFrame key column.

        If the key column is not provided, use sequential keys starting from the next numeric key.

        :Arguments:
            **frame** (:obj:`pandas.DataFrame`): Key and value columns to write.

        :Returns:
            **inserted rows keys** (:obj:`list[Any]`): The keys of the insert rows, explicit or generated.
        """
        generate_key = self.key not in frame.columns
        if generate_key and not self.has_numeric_key:
            raise ValueError("for non-numeric key tables, the key must be provided")

        self._validate_insert_columns(frame.columns)
        if self.defaults:
            missing_defaults = {column: value for column, value in self.defaults.items() if column not in frame}
            frame = frame.assign(**missing_defaults).fillna(self.defaults)

        # The key goes last so generated keys can be appended after preparing the other values.
        value_columns = tuple(column for column in frame.columns if column != self.key)
        columns = (*value_columns, self.key)
        rows = self._prepare_rows(frame, value_columns if generate_key else columns)
        sql = self._insert_statement(columns)

        generated_keys = None
        with self._connection.transaction() as conn:
            if generate_key:
                next_key = self._next_key(conn)
                generated_keys = range(next_key, next_key + len(rows))
                conn.executemany(sql, ((*row, key) for row, key in zip(rows, generated_keys, strict=True)))
            else:
                conn.executemany(sql, rows)

        self._invalidate()
        return list(generated_keys) if generated_keys is not None else frame[self.key].to_list()

    def update_from(self, frame: pd.DataFrame, allow_missing: bool = False) -> int:
        """
        Atomically update records identified by a DataFrame key column.

        Keys which do not match existing entries will raise a ValueError unless ``allow_missing`` is True.
        Table defaults are not applied to the supplied values.

        :Arguments:
            **frame** (:obj:`pandas.DataFrame`): Key and value columns to write.

            **allow_missing** (:obj:`bool`, *Optional*): Allow missing keys.

        :Returns:
            **updated rows** (:obj:`int`): Number of submitted rows.
        """
        keys_to_check = None if allow_missing else frame[self.key].to_list()
        if self.key not in frame.columns:
            raise ValueError(f"table key ({self.key}) not found in dataframe columns ({frame.columns})")

        # Bind the key for the WHERE clause, not the SET clause.
        columns = tuple(column for column in frame.columns if column != self.key)
        rows = self._prepare_rows(frame, (*columns, self.key))
        sql = self._update_statement(columns)

        with self._connection.transaction() as conn:
            if keys_to_check is not None:
                missing_rows = self.find_missing(keys_to_check, fetch_limit=10 + 1)
                if missing_rows:
                    raise ValueError(
                        f"update contained keys which do not exist: {_truncate_list_to_str(missing_rows, limit=10)}"
                    )

            conn.executemany(sql, rows)

        self._invalidate()
        return len(rows)

    def delete_from(self, keys: list[Any], allow_missing: bool = False) -> int:
        """
        Atomically delete records identified by a list of keys.

        Keys which do not match existing entries will raise a ValueError unless ``allow_missing`` is True.

        :Arguments:
            **frame** (:obj:`list[Any]`): Keys to delete.

            **allow_missing** (:obj:`bool`, *Optional*): Allow missing keys.

        :Returns:
            **deleted rows** (:obj:`int`): Number of submitted rows.
        """
        rows = [(key,) for key in keys]
        with self._connection.transaction() as conn:
            if not allow_missing:
                missing_rows = self.find_missing(keys, fetch_limit=10 + 1)
                if missing_rows:
                    raise ValueError(
                        f"delete contained keys which do not exist: {_truncate_list_to_str(missing_rows, limit=10)}"
                    )

            conn.executemany(self._delete_sql, rows)

        self._invalidate()
        return len(keys)

    def _build_record(self, row: tuple[Any, ...]) -> Any:
        """Convert one SQLite row into the table's record type."""
        values = []
        for column, value in zip(self._record_fields, row, strict=True):
            values.append(self._record_value(column, value))
        return self._record_type(*values)

    def _validate_insert_columns(self, columns: Container[str]) -> None:
        """Validate the supplied insert columns before applying defaults."""
        return None

    def _prepare_insert(self, values: Mapping[str, Any]) -> dict[str, Any]:
        """Layer supplied values over defaults."""
        row = dict(self.defaults)
        row.update((column, value) for column, value in values.items() if value is not None)
        return row

    def _prepare_rows(self, frame: pd.DataFrame, value_columns: tuple[str, ...]) -> list[tuple[Any, ...]]:
        """Convert DataFrame records into SQLite parameter rows."""
        if not value_columns:
            # itertuples would yield nothing for rows that only need a generated key.
            return [()] * len(frame)

        return list(frame[list(value_columns)].itertuples(index=False, name=None))

    def _insert_statement(self, columns: tuple[str, ...]) -> str:
        """Return the INSERT statement for a column shape."""
        return _format_insert(self._source, columns, self._geometry_placeholder)

    def _update_statement(self, columns: tuple[str, ...]) -> str:
        """Return the UPDATE statement for a column shape."""
        return _format_update(self._source, self.key, columns, self._geometry_placeholder)

    def _next_key(self, conn: Connection) -> Any:
        """Return the next numeric key available in the table."""
        current = conn.execute(self._max_key_sql).fetchone()[0]
        return 1 if current is None else current + 1

    def _change_key(self, key: Any, new_key: Any) -> None:
        """Change a record key for tables exposing a renumber operation."""
        with self._connection as conn:
            self._execute_for_key(conn, self._change_key_sql, [new_key, key], key)
        self._invalidate()

    def find_missing(self, keys: list[Any], fetch_limit: int = -1) -> list[Any]:
        """
        Find which keys are not used. Returns a subset of unused keys.

        :Arguments:
            **keys** (:obj:`list[Any]`): Keys to check usage of.

            **fetch_limit** (:obj:`int`, *Optional*): Limit returned keys to this number. Defaults to all.

        :Returns:
            **missing keys** (:obj:`list[Any]`): Return a subset of the input **keys** which are not used.
        """
        if not keys:
            return []

        values = ",".join("(?)" for _ in keys)
        sql = self._non_existant_id_sql.format(values=values)
        cursor = self._connection._connection.execute(sql, keys)

        if fetch_limit >= 0:
            missing_rows = cursor.fetchmany(size=fetch_limit)
        else:
            missing_rows = cursor.fetchall()

        return [row[0] for row in missing_rows]

    def _missing_record(self, key: Any) -> ValueError:
        """Build the consistent error used when a record does not exist."""
        return ValueError(f"{self.name} has no record with {self.key}={key!r}")

    def _invalidate(self) -> None:
        """Non-fallible hook for invalidating derived in-memory state."""
        return None

    def _select_column(self, column: str) -> str:
        """Format a record field for a SELECT list."""
        # Qualify the column so SQLite cannot treat an unknown double-quoted identifier as a string literal.
        # https://sqlite.org/quirks.html#double_quoted_string_literals_are_accepted
        return f"{escape_identifier(self._source)}.{escape_identifier(column)}"

    @abstractmethod
    def _record_value(self, column: str, value: Any) -> Any:
        """Convert one SQLite value into its record representation."""

    @abstractmethod
    def _database_value(self, value: Any) -> Any:
        """Convert one Python value into its SQLite representation."""

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} table={self.name!r}>"


class NonSpatialProjectTable(ProjectTable):
    """Base class for project tables without a geometry column."""

    def _record_value(self, column: str, value: Any) -> Any:
        return value

    def _database_value(self, value: Any) -> Any:
        return value


class SpatialProjectTable(ProjectTable):
    """Base class for project tables with a SpatiaLite geometry column."""

    multi_part = False
    srid = 4326

    def __init__(self, connection: NestedTransactionManager) -> None:
        srid = int(self.srid)
        template = _MULTI_GEOMETRY_PLACEHOLDER if self.multi_part else _GEOMETRY_PLACEHOLDER
        self._geometry_placeholder = template.format(srid=srid)
        super().__init__(connection)
        self._extent_sql = _EXTENT_SQL.format(table=self.name)

    def extent(self) -> Polygon:
        """Return the bounding polygon for the table's geometry layer."""
        data = self._connection._connection.execute(self._extent_sql).fetchone()[0]
        return shapely.wkb.loads(data)

    @property
    def data(self) -> gpd.GeoDataFrame:
        """Return all table data."""
        self._refresh_record_type()
        return gpd.GeoDataFrame.from_postgis(
            self._select_all_sql, self._connection._connection, geom_col="geometry", crs=self.srid
        )

    def _select_column(self, column: str) -> str:
        if column == "geometry":
            return _GEOMETRY_COLUMN
        return super()._select_column(column)

    def _record_value(self, column: str, value: Any) -> Any:
        if column == "geometry" and value is not None:
            return shapely.from_wkb(value)
        return value

    def _database_value(self, value: Any) -> Any:
        return value.wkb if isinstance(value, BaseGeometry) else value

    def _prepare_rows(self, frame: pd.DataFrame, value_columns: tuple[str, ...]) -> list[tuple[Any, ...]]:
        """Convert bulk geometry values to WKB for SQLite bindings."""
        if "geometry" in value_columns:
            frame = frame.to_wkb()
        return super()._prepare_rows(frame, value_columns)


def _truncate_list_to_str(list: list[Any], limit: int):
    sample = list[:limit]
    sample_text = str(sample)
    if len(list) >= limit:
        sample_text = sample_text[:-1] + ", ...]"

    return sample_text
