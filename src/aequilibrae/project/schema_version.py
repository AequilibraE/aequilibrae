from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from aequilibrae.utils.db_utils import ConnectionClosure

CURRENT_SCHEMA_VERSION = 1
PROJECT_DATABASE = "project_database.sqlite"
TRANSIT_DATABASE = "public_transport.sqlite"
RESULTS_DATABASE = "results_database.sqlite"
DATABASE_NAMES = (PROJECT_DATABASE, TRANSIT_DATABASE, RESULTS_DATABASE)


def check_schema_versions(
    folder: Path, connections: ConnectionClosure, logger: logging.Logger, *, creating: str | None = None
) -> None:
    """Log and warn how to resolve a schema mismatch, or refuse to create a database with a different version.

    :param creating: Name of the database about to be created, if any.
    :raises RuntimeError: If creating a database would mix schema versions in the scenario.
    """
    managers = [(PROJECT_DATABASE, connections.db_connection)]
    if connections.has_transit_connection:
        managers.append((TRANSIT_DATABASE, connections.transit_connection))
    if connections.has_results_connection:
        managers.append((RESULTS_DATABASE, connections.results_connection))

    for name, manager in managers:
        with manager as conn:
            version = conn.execute("PRAGMA user_version").fetchone()[0]

        if version == CURRENT_SCHEMA_VERSION:
            continue

        if version < CURRENT_SCHEMA_VERSION:
            advice = "Close the project and run Project.upgrade(project_path) on the root project folder."
        else:
            advice = "Install a newer version of AequilibraE that supports this schema."

        message = (
            f"Schema version mismatch in {folder / name}: database uses version {version}, "
            f"but this AequilibraE package expects {CURRENT_SCHEMA_VERSION}. {advice}"
        )
        if creating is not None:
            raise RuntimeError(
                f"Cannot create {creating}. All databases in a scenario must use the same schema version. {message}"
            )
        logger.critical(message)
        warnings.warn(message, UserWarning, stacklevel=2)
