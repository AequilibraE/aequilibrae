# %% [raw]
# ---
# title: "Network simplifier"
# description: "Merge short links into longer ones and turn links into nodes, then save the changes."
# categories: [Network]
# ---

# %% [markdown]
# In this example we use Nauru network to show how one can simplify the network,
# merging short links into longer ones or turning links into nodes, and saving
# these changes into the project.
#
# We use Folium to visualize the resulting network.

# %% [markdown]
# ::: {.ae-related title="Used in this example"}
# - [](`~aequilibrae.project.NetworkSimplifier`)
# :::

# %%
# Imports
from os.path import join
from tempfile import gettempdir
from uuid import uuid4

import branca
import folium

from aequilibrae.project import NetworkSimplifier
from aequilibrae.examples import create_example

# %% [markdown]
# Let's use the Nauru example project for display

# %%
fldr = join(gettempdir(), uuid4().hex)

project = create_example(fldr, "nauru")

# %% [markdown]
# To simplify the network, we need to create a compact graph, which requires centroids.
# As Nauru doesn't have any centroids, we use an arbitrary node as a graph-only centroid.

# %%
network = project.road.build_network()
centroids = network.centroids
if centroids is None:
    centroids = network.mapping.node_ids[:1]

# %%
# Let's analyse the mode car or 'c' in our model
mode = "c"

# %%
# Let's set the graph for computation
graph = network.build_graph(
    mode, "distance", centroids=centroids, skimming=["distance"], compact=True, block_centroid_flows=False
)

# %%
# No centroid changes need reverting: the graph-only centroid was not written to the project.

# %% [markdown]
# We check the number of links and nodes our project has initially.

# %%
links_before = project.tables.links.data
nodes_before = project.tables.nodes.data

print("This project initially has {} links and {} nodes".format(links_before.shape[0], nodes_before.shape[0]))

# %% [markdown]
# Let's call the `NetworkSimplifier` class. Any changes made to the database using this class
# are permanent. Make sure you have a backup if necessary.

# %%
net = NetworkSimplifier(project)

# %% [markdown]
# When we choose to simplify the network, we pass a graph object to the function,
# and the output of this operation is

# %%
net.simplify(graph)

# %% [markdown]
# Let's plot the previous and actual networks!

# %%
links_after = net.tables.links.data
nodes_after = net.tables.nodes.data

# %%
fig = branca.element.Figure()

subplot1 = fig.add_subplot(1, 2, 1)
subplot2 = fig.add_subplot(1, 2, 2)

map1 = folium.Map(location=[-0.508371, 166.931142], zoom_start=17)
map1 = links_before.explore(m=map1, color="black", style_kwds={"weight": 2}, name="links_before")
map1 = nodes_before.explore(m=map1, color="red", style_kwds={"radius": 3, "fillOpacity": 1.0}, name="nodes_before")
folium.LayerControl().add_to(map1)

map2 = folium.Map(location=[-0.508371, 166.931142], zoom_start=17)
map2 = links_after.explore(m=map2, color="black", style_kwds={"weight": 2}, name="links_after")
map2 = nodes_after.explore(m=map2, color="blue", style_kwds={"radius": 3, "fillOpacity": 1.0}, name="nodes_after")
folium.LayerControl().add_to(map2)

subplot1.add_child(map1)
subplot2.add_child(map2)

fig

# %% [markdown]
# Differently we can simplify the network by collapsing links into nodes.
# Notice that this operation modifies the network in the neighborhood.

# %%
net.collapse_links_into_nodes([903])

# %% [markdown]
# Let's plot the network once again and check the modifications!

# %%
links_after = net.tables.links.data
nodes_after = net.tables.nodes.data

# %%
fig = branca.element.Figure()

subplot1 = fig.add_subplot(1, 2, 1)
subplot2 = fig.add_subplot(1, 2, 2)

map1 = folium.Map(location=[-0.509363, 166.928563], zoom_start=18)
map1 = links_before.explore(m=map1, color="black", style_kwds={"weight": 2}, name="links_before")
map1 = nodes_before.explore(m=map1, color="red", style_kwds={"radius": 3, "fillOpacity": 1.0}, name="nodes_before")
folium.LayerControl().add_to(map1)

map2 = folium.Map(location=[-0.509363, 166.928563], zoom_start=18)
map2 = links_after.explore(m=map2, color="black", style_kwds={"weight": 2}, name="links_after")
map2 = nodes_after.explore(m=map2, color="blue", style_kwds={"radius": 3, "fillOpacity": 1.0}, name="nodes_after")
folium.LayerControl().add_to(map2)

subplot1.add_child(map1)
subplot2.add_child(map2)

fig

# %%
project.close()
