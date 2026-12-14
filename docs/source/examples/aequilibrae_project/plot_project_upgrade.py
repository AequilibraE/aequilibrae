"""
.. _upgrade_project_db_example:

Upgrade project database
========================

In this example, we show how to upgrade a project database to the latest version.
This is useful when you need to use the latest AequilibraE's database schemas or formats.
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
from tempfile import mkdtemp
from zipfile import ZipFile

from aequilibrae import Project
from aequilibrae.reference_files import spatialite_database

# %%
# Extract the bundled Sioux Falls project without opening it.
project_path = Path(mkdtemp())
with ZipFile(Path(spatialite_database).with_name("sioux_falls.zip")) as archive:
    archive.extractall(project_path)

# %%
# Upgrade all databases in the root project and its registered scenarios.
# AequilibraE backs up the databases and matrix files before migrating the originals.
backup_path = Project.upgrade(project_path)

# %%
# Open the upgraded project and list its scenarios.
with Project.open(project_path) as project:
    print(project.list_scenarios())
