# %% [raw]
# ---
# title: "Project connections"
# description: "Use the project's database connections to query the project, results and transit databases."
# categories: [Project]
# ---

# %% [markdown]
# In this example, we show how to use AequilibraE's database connections within a project.

# %% [markdown]
# ::: {.ae-related title="References"}
# * [The AequilibraE project](../../../technical/project-structure.qmd)
# :::

# %% [markdown]
# ::: {.ae-related title="Used in this example"}
# - [Project.db_connection](`aequilibrae.Project.db_connection`)
# - [Project.results_connection](`aequilibrae.Project.results_connection`)
# - [Project.transit_connection](`aequilibrae.Project.transit_connection`)
# :::

# %%
# Imports
from uuid import uuid4
from tempfile import gettempdir
from pathlib import Path

import geopandas as gpd
import pandas as pd

from aequilibrae.examples import create_example

# %%
# We create the example project inside our temp folder.
fldr = Path(gettempdir()) / uuid4().hex
project = create_example(fldr, "sioux_falls")

# %% [markdown]
# All AequilibraE projects present three types of connections in the form of properties:
#
#    * Spatial connection to the project database
#    * General connection to the results database
#    * Spatial connection to the transit database

# %% [markdown]
# Each connection can be easily accessed as follows:

# %%
with project.db_connection as conn:
    modes = pd.read_sql("SELECT * FROM modes", conn)

# %%
modes

# %% [markdown]
# As the project database connection is spatial, it can also be used to query spatial data directly.

# %%
with project.db_connection as conn:
    nodes = gpd.read_postgis("SELECT zone_id, ST_AsBinary(geometry) geom FROM zones;", con=conn, geom_col="geom", crs=4326)

# %%
nodes.head()

# %% [markdown]
# For accessing both results and transit databases, the procedure is the same.
#
# When you're done, don't forget to close the project.

# %%
project.close()
