# %% [raw]
# ---
# title: "Public transport assignment with optimal strategies"
# description: "Run a Spiess and Florian optimal-strategies transit assignment for Coquimbo."
# categories: [Public transport]
# ---

# %% [markdown]
# In this example, perform a Spiess & Florian assignment. [Click here](https://doi.org/10.1016/0191-2615(89)90034-9)
# to check out the paper.
#
# We use data from Coquimbo, a city in La Serena Metropolitan Area in Chile.

# %% [markdown]
# ::: {.ae-related title="References"}
# * [Public transport](../../../technical/public-transport.qmd)
# :::

# %% [markdown]
# ::: {.ae-related title="Used in this example"}
# - [Project.transit](`aequilibrae.Project.transit`)
# - `project.transit.create_graph()`
# - [](`~aequilibrae.transit.TransitClass`)
# - [](`~aequilibrae.transit.TransitAssignment`)
# - [](`~aequilibrae.matrix.AequilibraeMatrix`)
# :::

# %%
# Imports for example construction
from uuid import uuid4
from os.path import join
from tempfile import gettempdir

from aequilibrae.examples import create_example

# %% [markdown]
# Let's create an empty project on an arbitrary folder.

# %%
fldr = join(gettempdir(), uuid4().hex)

project = create_example(fldr, "coquimbo")

# %% [markdown]
# Let's access our project's transit gateway.

# %%
data = project.transit

# %% [markdown]
# ## Graph building
# Let's build the transit network. We'll disable `outer_stop_transfers` and `walking_edges`
# because Coquimbo doesn't have any parent stations.
#
# For the OD connections we'll use the `overlapping_regions` method and create some accurate line geometry later.
# Creating the graph should only take a moment. By default zoning information is pulled from the project network.
# If you have your own zoning information add it using `graph.add_zones(zones)` then `graph.create_graph()`.

# %%
graph = data.create_graph(with_outer_stop_transfers=False, with_walking_edges=False, blocking_centroid_flows=False, connector_method="overlapping_regions")

# We drop geometry here for the sake of display.
graph.vertices.drop(columns="geometry")

# %%
graph.edges

# %% [markdown]
# The graphs are also stored in the `project.transit.graphs` dictionary. They are keyed by the 'period_id' they
# were created for. A graph for a different 'period_id' can be created by providing `period_id=` in the
# `project.transit.create_graph` call. You can view previously created periods with the `Periods` object.

# %%
periods = project.tables.periods
periods.data

# %% [markdown]
# ## Connector project matching

# %% [markdown]
# Now we'll create the line strings for the access connectors, this step is optional but provides more accurate distance
# estimations and better looking geometry.
#
# Because Coquimbo doesn't have many walking edges we'll match onto the `"c"` graph.

# %%
graph.create_line_geometry(method="connector project match", graph="c")

# %% [markdown]
# ## Saving and reloading
# Lets save all graphs to the 'public_transport.sqlite' database.

# %%
data.save_graphs()

# %% [markdown]
# We can reload the saved graphs with `data.load`.
# This will create new `TransitGraphBuilder`'s based on the 'period_id' of the saved graphs.
# The graph configuration is stored in the 'transit_graph_config' table in 'project_database.sqlite'
# as serialised JSON.

# %%
data.load()

# %% [markdown]
# We can also remove the previously saved graphs.

# %%
# data.remove_graphs()

# %% [markdown]
# Links and nodes are stored in a similar manner to the 'project_database.sqlite' database.
#
# ## Reading back into AequilibraE
# You can retrieve a reloaded graph via its 'period_id'.

# %%
period_id = periods.default_period.period_id

# %%
graph_db = data.graphs[period_id]
graph_db.vertices.drop(columns="geometry")

# %%
graph_db.edges

# %% [markdown]
# ## Converting to a AequilibraE graph object
# To perform an assignment we need to convert the graph builder into a graph.

# %%
transit_graph = graph.to_transit_graph()

# %% [markdown]
# ## Mock demand matrix
# We'll create a mock demand matrix with demand 1 for every zone.
# We'll also need to convert from `zone_id`'s to `node_id`'s.

# %%
import numpy as np
from aequilibrae.matrix import AequilibraeMatrix

# %%
zones_in_the_model = len(transit_graph.centroids)

mat = AequilibraeMatrix(index=transit_graph.centroids, index_name="zones")
mat["pt"] = np.full((zones_in_the_model, zones_in_the_model), 1.0)

# %% [markdown]
# ## Hyperpath generation/assignment
# We'll create a `TransitAssignment` object as well as a `TransitClass`

# %%
from aequilibrae.transit import TransitAssignment, TransitClass

# %% [markdown]
# Create the assignment class

# %%
assigclass = TransitClass(name="pt", graph=transit_graph, matrix=mat)

assig = TransitAssignment(project=project)

assig.add_class(assigclass)

# We need to tell AequilbraE where to find the appropriate fields we want to use,  
# as well as the assignment algorithm to use.
assig.set_time_field("trav_time")
assig.set_frequency_field("freq")

assig.set_algorithm("os")

# %% [markdown]
# Each transit class requires exactly one demand matrix. Use mat.subset(["pt"]) if the input contains more.

# %% [markdown]
# Let's perform the assignment for the transit classes added

# %%
assig.execute()

# %% [markdown]
# View the results

# %%
assig.results()

# %% [markdown]
# ## Saving results
# We'll be saving the results to another sqlite db called 'results_database.sqlite'.
# The 'results' table with 'project_database.sqlite' contains some metadata about each table in
# 'results_database.sqlite'.

# %%
assig.save_results(table_name='hyperpath example')

# %% [markdown]
# Wrapping up

# %%
project.close()
