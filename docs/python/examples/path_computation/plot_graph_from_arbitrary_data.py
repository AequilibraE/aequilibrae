# %% [raw]
# ---
# title: "Graph from arbitrary data"
# description: "Create a Graph from an arbitrary network, using the Sioux Falls data."
# categories: [Path computation]
# ---

# %% [markdown]
# In this example, we demonstrate how to create an AequilibraE Graph from an arbitrary network.
#
# The example uses
# [Sioux Falls data](https://github.com/bstabler/TransportationNetworks/tree/master/SiouxFalls)
# from TNTP.

# %% [markdown]
# ::: {.ae-related title="Used in this example"}
# - [](`~aequilibrae.routing.Graph`)
# :::

# %%
# Imports
import numpy as np
import pandas as pd

from aequilibrae.routing import Network

# %% [markdown]
# We start by adding the path to load our arbitrary network.

# %%
net_file = "https://raw.githubusercontent.com/bstabler/TransportationNetworks/master/SiouxFalls/SiouxFalls_net.tntp"

# %% [markdown]
# Let's read our data! We'll be using Sioux Falls transportation network data, but without
# geometric information. The data will be stored in a Pandas DataFrame containing information
# about initial and final nodes, link distances, travel times, etc.

# %%
net = pd.read_csv(net_file, skiprows=8, sep="\t", lineterminator="\n", usecols=np.arange(1, 11))

# %% [markdown]
# The Network requires four fields: link_id, a_node, b_node, and direction.
#
# We need to manipulate the data to add the missing fields (link_id and direction) and
# rename the node columns accordingly.

# %%
net.insert(0, "link_id", np.arange(1, net.shape[0] + 1))
net = net.assign(direction=1)
net.rename(columns={"init_node": "a_node", "term_node": "b_node"}, inplace=True)

# %% [markdown]
# Now we can take a look in our network file

# %%
net.head()

# %% [markdown]
# Create the source network, then build a graph with costs and skim fields.
# All Sioux Falls nodes are centroids, so routes must be able to pass through them.

# %%
network = Network(net, centroids=np.arange(1, 25))
graph = network.build_graph(
    "c", cost="length", skimming=["length", "free_flow_time"], block_centroid_flows=False,
)

# %% [markdown]
# Two of AequilibraE's new features consist in directly computing path or skims.
#
# Let's compute the path between nodes 1 and 17...

# %%
res = graph.compute_path(1, 17)

# %% [markdown]
# ... and print the corresponding nodes...

# %%
print(res.path_nodes)

# %% [markdown]
# ... and the physical path link IDs and directions.
# `res.path` contains local graph-link indices instead.

# %%
print(res.get_network_links())

# %% [markdown]
# `graph.compute_path()` returns a `PathResults` object.
# Its `milepost` array contains the cumulative path costs.

# %% [markdown]
# `graph.compute_skims()` runs `NetworkSkimming` and returns the skimmer.

# %%
skm = graph.compute_skims()

# %% [markdown]
# Let's get the values for 'free_flow_time' matrix.

# %%
skims = skm.results.skims
skims["free_flow_time"]

# %% [markdown]
# Now we're all set!

# %% [markdown]
# Graph image credits to
# [Behance-network icons created by Sumitsaengtong - Flaticon](https://www.flaticon.com/free-icons/behance-network)
