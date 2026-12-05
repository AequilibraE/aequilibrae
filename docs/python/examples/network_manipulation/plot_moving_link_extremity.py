# %% [raw]
# ---
# title: "Editing network geometry: links"
# description: "Move a link extremity and see what happens to the network."
# categories: [Network]
# ---

# %% [markdown]
# In this example, we move a link extremity from one point to another
# and see what happens to the network.

# %% [markdown]
# ::: {.ae-related title="References"}
# * [Modifications on the links layer](../../../technical/network-consistency.qmd)
# :::

# %% [markdown]
# ::: {.ae-related title="Used in this example"}
# - `project.network.links`
# :::

# %%
# Imports
from uuid import uuid4
from tempfile import gettempdir
from os.path import join
from aequilibrae.examples import create_example
from shapely.geometry import LineString, Point
import matplotlib.pyplot as plt

# %%
# We create the example project inside our temp folder
fldr = join(gettempdir(), uuid4().hex)

project = create_example(fldr)

# %%
all_nodes = project.tables.nodes
links = project.tables.links

# %% [markdown]
# Let's move node one from the upper left corner of the image above, a bit to the left and to the bottom

# %%
# We edit the link that goes from node 1 to node 2
link = links.get(1)
node = all_nodes.get(1)
new_extremity = Point(node.geometry.x + 0.02, node.geometry.y - 0.02)
links.update(1, geometry=LineString([node.geometry, new_extremity]))

# and the link that goes from node 2 to node 1
link = links.get(3)
node2 = all_nodes.get(2)
links.update(3, geometry=LineString([new_extremity, node2.geometry]))

# %% [markdown]
# Because each link is unidirectional, you can no longer go from node 1 to node 2, obviously.
#
# We do NOT recommend this, though.... It is very slow for real networks.

# %%
link_ids = links.data["link_id"].values.tolist()
for lid in link_ids:
    geo = links.get(lid).geometry
    plt.plot(*geo.xy, color="blue")

node_ids = all_nodes.data["node_id"].values.tolist()
for nid in node_ids:
    geo = all_nodes.get(nid).geometry
    plt.plot(*geo.xy, "o", color="black")

plt.show()

# %% [markdown]
# Now look at the network and how it used to be.

# %%
project.close()
