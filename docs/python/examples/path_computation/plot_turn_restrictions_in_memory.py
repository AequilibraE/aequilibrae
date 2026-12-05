# %% [raw]
# ---
# title: "Path computation with in-memory turn restrictions"
# description: "Build a graph with turn restrictions from a network already in memory and compare paths."
# categories: [Path computation]
# ---

# %% [markdown]
# In this example, we show how to build a new graph with turn restrictions from a network already loaded in memory.
#
# We use the Coquimbo example and compare paths before and after prohibiting one specific turn.

# %% [markdown]
# ::: {.ae-related title="Used in this example"}
# - [Network.build_graph](`aequilibrae.routing.Network.build_graph`)
# - [Graph.compute_path](`aequilibrae.routing.Graph.compute_path`)
# :::

# %% [markdown]
# Imports

# %%
from os.path import join
from tempfile import gettempdir
from uuid import uuid4

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aequilibrae.examples import create_example

# %% [markdown]
# We create the example project inside our temp folder

# %%
fldr = join(gettempdir(), uuid4().hex)
project = create_example(fldr, "coquimbo")

# %% [markdown]
# Load the network snapshot and get the car graph.

# %%
network = project.road.build_network()
graph = network.build_graph(mode="c", cost="distance", block_centroid_flows=False)

# %% [markdown]
# We choose origin/destination.

# %%
origin = 32343
destination = 22041

# %% [markdown]
# Path without turn restrictions.

# %%
res_before = graph.compute_path(origin, destination)

# %% [markdown]
# Build prohibited turns from node triples sampled along the baseline path.

# %%
path_nodes = [int(x) for x in res_before.path_nodes]
triples = [(path_nodes[i], path_nodes[i + 1], path_nodes[i + 2]) for i in range(max(0, len(path_nodes) - 2))]
turn_restrictions = pd.DataFrame(
    {
        "from_node": [t[0] for t in triples[:4]],
        "via_node": [t[1] for t in triples[:4]],
        "to_node": [t[2] for t in triples[:4]],
        "penalty": [np.nan, np.nan, np.nan, np.nan],
    }
)

# %% [markdown]
# Build a new graph with turn restrictions in memory, with node-based U-turns globally prohibited
# (i.e. transitions that return to the previous node).

# %%
graph = network.build_graph(
    mode="c", cost="distance", turn_restrictions=turn_restrictions,
    allow_uturns=False, block_centroid_flows=False,
)

# %% [markdown]
# Path with the custom turn prohibition.

# %%
res_after = graph.compute_path(origin, destination)

# %% [markdown]
# Plot both paths.

# %%
links = project.tables.links.data.set_index("link_id")
link_ids_before, directions_before = res_before.get_network_links()
link_ids_after, directions_after = res_after.get_network_links()
links_before = links.loc[link_ids_before]
links_after = links.loc[link_ids_after]

# %%
m = links_before.explore(color="blue", style_kwds={'weight':5})
m = links_after.explore(m=m, color="red", style_kwds={'weight':5})

#%
m

# %% [markdown]
# Close the project

# %%
project.close()
