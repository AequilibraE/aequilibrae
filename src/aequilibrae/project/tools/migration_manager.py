import logging
import shutil
import sqlite3
from contextlib import ExitStack, closing
from dataclasses import dataclass
from datetime import datetime
from os import PathLike, walk
from pathlib import Path
from stat import S_ISREG
from tempfile import mkdtemp
from typing import NoReturn

from aequilibrae.project.database_specification.project_migrations import v0001
from aequilibrae.project.schema_version import (
    CURRENT_SCHEMA_VERSION,
    DATABASE_NAMES,
    PROJECT_DATABASE,
    RESULTS_DATABASE,
    TRANSIT_DATABASE,
)
from aequilibrae.utils.db_utils import NestedTransactionManager, has_table

logger = logging.getLogger(__name__)

# Each step upgrades all the databases of a scenario from version N - 1 to N.
_MIGRATIONS = {1: v0001.migrate}


@dataclass(frozen=True)
class _ScenarioDatabases:
    initial_version: int
    connections: dict[str, sqlite3.Connection]


class MigrationManager:
    """Find and apply project-wide migrations without opening a Project."""

    def upgrade(self, project_path: PathLike | str) -> Path | None:
        """Apply all applicable migrations to the root project and its registered scenarios.

        The project must be closed in all processes. Back up the databases and
        matrix files, then migrate the originals and validate before committing.

        :param project_path: Path to the root project folder.
        :returns: The backup folder, or None if the project is already up to date.
        """
        root = Path(project_path).resolve()
        if not (root / PROJECT_DATABASE).is_file():
            raise FileNotFoundError(f"Project database does not exist in {root}")

        # Serialise upgrades of the same project. This is not a lock for normal project sessions.
        lock = root / ".aequilibrae-upgrade.lock"
        try:
            lock.mkdir()
        except FileExistsError as error:
            raise RuntimeError(f"An upgrade is running or was interrupted: {lock}") from error

        try:
            return self._upgrade(root)
        finally:
            lock.rmdir()

    def _upgrade(self, root: Path) -> Path | None:
        with ExitStack() as transactions:
            # Keep the same SQLite locks across discovery, backup, validation and migration.
            root_scenario = _open_scenario(root, Path("."), transactions)
            scenarios = {Path("."): root_scenario}
            for folder in _scenario_folders(root, root_scenario.connections[PROJECT_DATABASE]):
                scenarios[folder] = _open_scenario(root, folder, transactions)

            if all(scenario.initial_version == CURRENT_SCHEMA_VERSION for scenario in scenarios.values()):
                return None

            timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            backup = Path(mkdtemp(prefix=f".aequilibrae-backup-{timestamp}-", dir=root))
            logger.info("Backing up project files to %s", backup)
            backed_up_matrices = _backup_project(root, backup, scenarios)

            # SQLite cannot roll back OMX writes or coordinate commits across separate connections.
            try:
                for folder, scenario in scenarios.items():
                    _upgrade_scenario(root / folder, scenario, backed_up_matrices)

                # Wait for every scenario to pass validation before committing SQLite changes.
                transactions.close()
            except BaseException as error:
                message = f"Could not finish the upgrade. Restore the databases and matrix files from {backup}."
                logger.critical(message)
                error.add_note(message)
                raise

        logger.info("Completed project upgrade. Backups are in %s.", backup)
        return backup


def _scenario_folders(root: Path, conn: sqlite3.Connection) -> list[Path]:
    if not has_table(conn, "scenarios"):
        raise ValueError(f"{root} is not a root project folder or has not been upgraded to AequilibraE 1.7.2")

    names = conn.execute("SELECT scenario_name FROM scenarios WHERE scenario_name != 'root'").fetchall()
    if not names:
        return []

    # Only accept direct children found on disk. Never interpret a catalogue value as a path.
    directory = _project_file(root, Path("scenarios"))
    children = {entry.name: entry for entry in directory.iterdir()}
    folders = []
    for (name,) in names:
        if name not in children:
            raise FileNotFoundError(f"No scenario folder named {name!r} in {directory}")
        folder = children[name].relative_to(root)
        if not _project_file(root, folder).is_dir():
            raise NotADirectoryError(children[name])
        folders.append(folder)
    return folders


def _open_scenario(root: Path, folder: Path, transactions: ExitStack) -> _ScenarioDatabases:
    connections = {}
    versions = {}

    for name in DATABASE_NAMES:
        path = _project_file(root, folder / name)
        if not path.exists():
            if name == PROJECT_DATABASE:
                raise FileNotFoundError(f"Project database does not exist in {path.parent}")
            continue

        manager = NestedTransactionManager(path, spatial=name != RESULTS_DATABASE, open_close=True, exclusive=True)
        try:
            conn = transactions.enter_context(manager)
        except sqlite3.OperationalError as error:
            code = getattr(error, "sqlite_errorcode", 0) & 0xFF
            if code not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                raise
            raise sqlite3.OperationalError(f"Could not acquire exclusive access to {path}: {error}") from error
        connections[name] = conn
        versions[name] = conn.execute("PRAGMA user_version").fetchone()[0]

    version = _validate_scenario_schema(root / folder, versions)
    return _ScenarioDatabases(version, connections)


def _validate_scenario_schema(folder: Path, versions: dict[str, int]) -> int:
    if any(version > CURRENT_SCHEMA_VERSION for version in versions.values()):
        raise ValueError(f"{folder} requires a newer version of AequilibraE: {versions}")

    if len(set(versions.values())) != 1:
        raise ValueError(
            f"Database schema versions do not match in {folder}: {versions}. "
            "A previous migration may have been interrupted. Check the root project folder for an "
            ".aequilibrae-backup-* folder and restore the databases and matrix files from that backup before retrying."
        )

    version = versions[PROJECT_DATABASE]
    required_steps = range(version + 1, CURRENT_SCHEMA_VERSION + 1)
    if version < 0 or any(step not in _MIGRATIONS for step in required_steps):
        raise ValueError(f"No upgrade path from schema version {version} in {folder}")

    return version


def _project_file(root: Path, relative: Path) -> Path:
    # Do not follow aliases when backing up or migrating project files.
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Expected a path within the project: {relative}")

    # A regular file inside a symlinked scenario or matrices directory can still
    # point outside the project or cause the same file to be migrated twice.
    path = root / relative
    for entry in (path, *path.parents):
        if entry == root:
            break
        if entry.is_symlink():
            raise ValueError(f"Cannot upgrade a symbolic link: {entry}")
    return path


def _backup_project(root: Path, backup: Path, scenarios: dict[Path, _ScenarioDatabases]) -> set[Path]:
    backed_up_matrices = set()
    for folder, scenario in scenarios.items():
        destination = backup / folder
        destination.mkdir(parents=True, exist_ok=True)

        for name, conn in scenario.connections.items():
            with closing(sqlite3.connect(destination / name)) as snapshot:
                conn.backup(snapshot)
                # Make each backup usable on its own, even if the source uses a WAL.
                snapshot.execute("PRAGMA journal_mode = DELETE")
            shutil.copystat(root / folder / name, destination / name)

        matrices = _project_file(root, folder / "matrices")
        # A scenario may have no matrices directory, but traversal errors must abort the backup.
        try:
            matrices.stat()
        except FileNotFoundError:
            continue

        for directory, subdirectories, files in walk(matrices, onerror=_raise_walk_error):
            directory_path = Path(directory)
            for name in subdirectories + files:
                source = _project_file(root, (directory_path / name).relative_to(root))
                if not S_ISREG(source.stat().st_mode):
                    continue

                backup_file = destination / "matrices" / source.relative_to(matrices)
                backup_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, backup_file)
                backed_up_matrices.add(source)

    return backed_up_matrices


def _raise_walk_error(error: OSError) -> NoReturn:
    logger.error("Could not traverse the matrices directory during backup: %s", error)
    raise error


def _upgrade_scenario(folder: Path, scenario: _ScenarioDatabases, backed_up_matrices: set[Path]) -> None:
    """Apply each version in order, including its OMX writes, before starting the next."""
    connections = scenario.connections

    for target in range(scenario.initial_version + 1, CURRENT_SCHEMA_VERSION + 1):
        logger.info("Upgrading %s to project schema %s", folder, target)
        migrate = _MIGRATIONS[target]
        try:
            migrate(
                connections[PROJECT_DATABASE],
                connections.get(TRANSIT_DATABASE),
                connections.get(RESULTS_DATABASE),
                folder,
                backed_up_matrices,
            )
            _validate_and_stamp(connections, target)
        except Exception as error:
            error.add_note(f"While upgrading {folder} to project schema {target}")
            raise


def _validate_and_stamp(connections: dict[str, sqlite3.Connection], version: int) -> None:
    for name, conn in connections.items():
        result = conn.execute("PRAGMA integrity_check").fetchone()
        if result != ("ok",):
            raise sqlite3.IntegrityError(f"Integrity check failed for {name}: {result}")

        if violation := conn.execute("PRAGMA foreign_key_check").fetchone():
            raise sqlite3.IntegrityError(f"Foreign-key check failed for {name}: {violation}")

        conn.execute(f"PRAGMA user_version = {version}")
