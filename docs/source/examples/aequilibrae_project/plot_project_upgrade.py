"""
.. _upgrade_project_db_example:

Upgrade project database
========================

In this example, we show how to upgrade a project database to the latest version.
This is useful when you need to use the latest AequilibraE's database schemas or formats.
To run this script outside the source checkout, place the
:download:`legacy Coquimbo project <../../../../tests/aequilibrae/project/data/coquimbo_schema_v0.zip>`
next to the script.
"""

# %%
# .. admonition:: References
#
#    * :ref:`database_migration`

# %%
# .. seealso::
#     Functions used in this example:
#
#     * :func:`aequilibrae.Project.upgrade`

# %%

# Imports
from pathlib import Path
from sys import argv
from tempfile import mkdtemp
from zipfile import ZipFile

from aequilibrae import Project

# %%
# Extract the legacy Coquimbo project without opening it.
# Sphinx-Gallery sets argv[0] to the example path when it runs the script.
example_folder = Path(argv[0]).resolve().parent
legacy_archive = example_folder / "coquimbo_schema_v0.zip"
if not legacy_archive.is_file():
    legacy_archive = example_folder / "../../../../tests/aequilibrae/project/data" / legacy_archive.name

project_path = Path(mkdtemp())
with ZipFile(legacy_archive) as archive:
    archive.extractall(project_path)

# %%
# Upgrade all databases in the root project and its registered scenarios.
# AequilibraE backs up the databases and matrix files before migrating the originals.
backup_path = Project.upgrade(project_path)
print(f"Upgrade backup: {backup_path}")

# %%
# Open the upgraded project and list its scenarios.
with Project.open(project_path) as project:
    print(project.list_scenarios())
