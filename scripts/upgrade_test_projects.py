"""Upgrade all AequilibraE projects stored in test and reference data."""

import logging
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

from aequilibrae import Project
from aequilibrae.project.project_creation import _remove_triggers
from aequilibrae.project.schema_version import PROJECT_DATABASE
from aequilibrae.utils import basic_config
from aequilibrae.utils.db_utils import commit_and_close

ROOT_PATH = Path(__file__).resolve().parent.parent
PROJECT_DATA_PATHS = (ROOT_PATH / "tests" / "data", ROOT_PATH / "src" / "aequilibrae" / "reference_files")
RUN_FILE = ROOT_PATH / "src" / "aequilibrae" / "reference_files" / "demo.__init__.py"


def _find_projects(directory: Path) -> tuple[list[Path], list[Path]]:
    """Find root projects and archives without descending into scenarios or upgrade backups."""
    projects = []
    archives = []
    for folder, subfolders, files in os.walk(directory):
        path = Path(folder)
        subfolders[:] = [name for name in subfolders if not name.startswith(".aequilibrae-backup-")]
        if PROJECT_DATABASE in files:
            projects.append(path)
            if "scenarios" in subfolders:
                subfolders.remove("scenarios")
        archives.extend(path / name for name in files if name.endswith(".zip"))

    return sorted(projects), sorted(archives)


def upgrade_project(project_path: Path) -> None:
    """Upgrade one closed project and its registered scenarios."""
    print(f"Upgrading {project_path}")
    Project.upgrade(project_path)

    run_module = project_path / "run"
    run_module.mkdir(exist_ok=True)
    shutil.copy2(RUN_FILE, run_module / "__init__.py")

    if project_path.stem == "no_triggers_project":
        with commit_and_close(project_path / PROJECT_DATABASE, spatial=True) as conn:
            _remove_triggers(conn, "network")
        print("Removed triggers from no_triggers_project")


def upgrade_archive(archive_path: Path) -> None:
    """Upgrade projects in an archive and replace it with the upgraded archive."""
    with tempfile.TemporaryDirectory() as temporary_directory:
        temporary_path = Path(temporary_directory)
        with zipfile.ZipFile(archive_path) as archive:
            members = archive.infolist()
            if not any(Path(member.filename).name == PROJECT_DATABASE for member in members):
                return
            comment = archive.comment
            archive.extractall(temporary_path)

        print(f"Upgrading projects in {archive_path}")
        run_modules = []
        projects, _ = _find_projects(temporary_path)
        for project_path in projects:
            upgrade_project(project_path)
            run_modules.append((project_path / "run" / "__init__.py").relative_to(temporary_path))

        with tempfile.NamedTemporaryFile(dir=archive_path.parent, delete=False) as temporary_archive:
            temporary_archive_path = Path(temporary_archive.name)

        try:
            with zipfile.ZipFile(temporary_archive_path, "w") as upgraded_archive:
                upgraded_archive.comment = comment
                for member in members:
                    upgraded_archive.write(
                        temporary_path / member.filename,
                        arcname=member.filename,
                        compress_type=member.compress_type,
                    )
                # Preserve the original member list, except for newly installed run modules.
                original_names = {member.filename for member in members}
                for run_module in run_modules:
                    if run_module.as_posix() not in original_names:
                        upgraded_archive.write(temporary_path / run_module, arcname=run_module.as_posix())
            temporary_archive_path.replace(archive_path)
        finally:
            temporary_archive_path.unlink(missing_ok=True)


def main() -> None:
    """Upgrade every unpacked or archived project in the configured data directories."""
    basic_config(level=logging.DEBUG)
    for data_path in PROJECT_DATA_PATHS:
        projects, archives = _find_projects(data_path)
        for project_path in projects:
            upgrade_project(project_path)

        for archive_path in archives:
            upgrade_archive(archive_path)


if __name__ == "__main__":
    main()
