# %% [raw]
# ---
# title: "Upgrade project database"
# description: "Upgrade a project database to the latest schema version."
# categories: [Project]
# ---

# %% [markdown]
# In this example, we show how to upgrade a project database to the latest version.
# This is useful when you need to use the latest AequilibraE's database schemas or formats.

# %% [markdown]
# ::: {.ae-related title="References"}
# * [Database upgrades](../../../technical/database-upgrades.qmd)
# :::

# %% [markdown]
# ::: {.ae-related title="Used in this example"}
# - [Project.upgrade](`aequilibrae.Project.upgrade`)
# :::

# %%
# Imports
from uuid import uuid4
from tempfile import gettempdir
from os.path import join

from aequilibrae.project import MigrationManager
from aequilibrae.examples import create_example
from aequilibrae.utils.spatialite_utils import connect_spatialite

# %%
# We create an empty project on an arbitrary folder
fldr = join(gettempdir(), uuid4().hex)

# Let's use Sioux Falls project
project = create_example(fldr)

# %% [markdown]
# To upgrade all database migrations in a single transaction, we can use:

# %%
# project.upgrade()

# %% [markdown]
# However, it is possible to upgrade only the project database.

# %%
project.upgrade(ignore_transit=True, ignore_results=True)

# %% [markdown]
# Finally, we close the project

# %%
project.close()
