# %% [raw]
# ---
# title: "Run module"
# description: "Use AequilibraE's run module with the Sioux Falls model."
# categories: [Run module]
# ---

# %% [markdown]
# In this example we demonstrate how to use AequilibraE's run module using Sioux Falls example.

# %% [markdown]
# ::: {.ae-related title="References"}
# * [Run module](../../../technical/run-module.qmd)
# * [Run parameters](../../../technical/parameter-file.qmd)
# :::

# %% [markdown]
# ::: {.ae-related title="Used in this example"}
# - `project.run`
# :::

# %%
# Imports
from os.path import join
from tempfile import gettempdir
from uuid import uuid4

from aequilibrae.examples import create_example

# %%
# Let's create the Sioux Falls example in an arbitrary folder.
folder = join(gettempdir(), uuid4().hex)

project = create_example(folder)

# %% [markdown]
# First, let's check the matrix information using `matrix_summary()`. This method
# provides us useful information such as the matrix total, minimum and maximum values
# in the array, and the number of non-empty pairs in the matrix.
#
# Notice that the matrix summary is presented for each matrix core.

# %%
project.run["matrix_summary"]()

# %% [markdown]
# If our matrices folder is empty, instead of a nested dictionary of data,
# AequilibraE run would return an empty dictionary.

# %% [markdown]
# Let's create a graph for mode `car`.

# %%
mode = "c"

# %%
network = project.road.build_network()
graph = network.build_graph(mode=mode, cost="distance", skimming=["distance"], block_centroid_flows=False)

# %% [markdown]
# The network mapping describes the source topology.  Building with
# compact=True can reduce the routing counts without changing the source
# mapping.

# %%
{
    "network_num_links": network.mapping.link_count,
    "network_num_nodes": network.mapping.node_count,
    "num_zones": graph.num_zones,
    "graph_num_links": graph.num_links,
    "graph_num_nodes": graph.num_nodes,
}

# %% [markdown]
# Let's add a `create_delaunay` function to our `run/__init__.py` file.
#
# This function replicates the example in which we [create Delaunay lines](../other_applications/delaunay_lines.ipynb).

# %%
func_string = """
def create_delaunay(project, source: str, name: str, matrix_core: str, result_name: str, overwrite: bool=False):\n
\tfrom aequilibrae.utils.create_delaunay_network import DelaunayAnalysis\n
\tmatrix = project.matrices\n
\tmat = matrix.get_matrix(name, subset=[matrix_core])\n
\tda = DelaunayAnalysis(project)\n
\tda.create_network(source, overwrite)\n
\tda.assign_matrix(mat, result_name)\n
"""

# %%
with open(join(folder, "run", "__init__.py"), "a") as file:
    file.write("\n")
    file.write(func_string)

# %% [markdown]
# Now we add new parameters to our model

# %%
p = project.project_parameters
p.parameters["run"]["create_delaunay"] = {}
p.parameters["run"]["create_delaunay"]["source"] = "zones"
p.parameters["run"]["create_delaunay"]["name"] = "demand.omx"
p.parameters["run"]["create_delaunay"]["matrix_core"] = "matrix"
p.parameters["run"]["create_delaunay"]["result_name"] = "my_run_module_example"
p.write_back()

# %% [markdown]
# And we run the function

# %%
project.run["create_delaunay"]()

# %% [markdown]
# ::: {.callout-note}
# To run the `create_delaunay` function we created above without argument
# values, we must insert the values as a project parameter. Adding an unused
# parameter to the `parameters.yml` file will raise an execution error.
# :::

# %% [markdown]
# Creating Delaunay lines also creates a `results_database.sqlite` that contains the
# result of the all-or-nothing algorithm that generated the output. We can check
# the existing results in the results_database using the `results_summary` method.

# %%
project.run["results_summary"]()

# %% [markdown]
# Let's check what our Delaunay lines look like!

# %%
import geopandas as gpd

# %% [markdown]
# Let's retrieve the results

# %%
results = project.results.get_results("my_run_module_example").set_index("link_id")

# %%
with project.db_connection as conn:
    links = gpd.read_postgis(
        "SELECT link_id, st_asBinary(geometry) geometry FROM delaunay_network", conn, geom_col="geometry", crs=4326
    )
links.set_index("link_id", inplace=True)

# %%
df = links.join(results)
max_vol = df.matrix_tot.max()

# %% [markdown]
# And finally plot the data

# %%
df.plot(linewidth=5 * df["matrix_tot"] / max_vol, color="blue")

# %%
project.close()

# %% [markdown]
# Pipeline image credits to
# [Data-pipeline icons created by Vectors Tank - Flaticon](https://www.flaticon.com/free-icons/data-pipeline)
