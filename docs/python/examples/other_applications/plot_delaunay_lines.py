# %% [raw]
# ---
# title: "Creating Delaunay lines"
# description: "Create Delaunay lines in Python for the Sioux Falls model."
# categories: [Other applications]
# ---

# %% [markdown]
# In this example, we show how to create AequilibraE's famous Delaunay Lines, but in Python.
#
# For more on this topic, see its [first publication](https://xl-optim.com/delaunay/).
#
# We use the Sioux Falls example once again.

# %% [markdown]
# ::: {.ae-related title="Used in this example"}
# - `aequilibrae.utils.create_delaunay_network.DelaunayAnalysis`
# :::

# %%
# Imports
import pandas as pd
from uuid import uuid4
from os.path import join
import sqlite3
from tempfile import gettempdir
from geopandas import read_postgis

from aequilibrae.examples import create_example
from aequilibrae.utils.create_delaunay_network import DelaunayAnalysis

# %%
# We create an empty project on an arbitrary folder
fldr = join(gettempdir(), uuid4().hex)

project = create_example(fldr)

# %% [markdown]
# Get the Delaunay Lines generation class

# %%
da = DelaunayAnalysis(project)

# Let's create the triangulation based on the zones, but we could create based on the network (centroids) too
da.create_network("zones")

# %% [markdown]
# Now we get the matrix we want and create the Delaunay Lines

# %%
demand = project.matrices.get_matrix("demand.omx", subset=["matrix"])

# %% [markdown]
# And we will call it 'delaunay_test'./ It will also be saved in the results_database.sqlite

# %%
da.assign_matrix(demand, "delaunay_test")

# %% [markdown]
# we retrieve the results

# %%
results = project.results.get_results("delaunay_test").set_index("link_id")

# %% [markdown]
# Now we get the matrix we want and create the Delaunay Lines

# %%
with project.db_connection as conn:
    links = read_postgis(
        "Select link_id, st_asBinary(geometry) geometry from delaunay_network", 
        conn, 
        geom_col="geometry", 
        crs=4326
    )
    links.set_index("link_id", inplace=True)

df = links.join(results)

max_vol = df.matrix_tot.max()

df.plot(linewidth=4 * df["matrix_tot"] / max_vol, color="blue")

# %% [markdown]
# Close the project

# %%
project.close()
