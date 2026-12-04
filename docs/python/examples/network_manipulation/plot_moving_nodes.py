# %% [raw]
# ---
# title: "Editing network geometry: nodes"
# description: "Move a node and see what happens to its links."
# categories: [Network]
# ---

# %% [markdown]
# In this example, we show how to mode a node in the network and look into
# what happens to the links.

# %% [markdown]
# ::: {.ae-related title="References"}
# * [Modifications on the nodes layer](../../../technical/network-consistency.qmd)
# :::

# %% [markdown]
# ::: {.ae-related title="Used in this example"}
# - `project.network.nodes`
# :::

# %%
# Imports
from uuid import uuid4
from tempfile import gettempdir
from os.path import join
from aequilibrae.examples import create_example
from shapely.geometry import Point
import matplotlib.pyplot as plt

# %%
# We create the example project inside our temp folder.
fldr = join(gettempdir(), uuid4().hex)

project = create_example(fldr)

# %% [markdown]
# Let's move node one from the upper left corner of the image above, a bit to the left and to the bottom.

# %%
# We also add the node we want to move.
all_nodes = project.tables.nodes
links = project.tables.links
node = all_nodes.get(1)
new_geo = Point(node.geometry.x + 0.02, node.geometry.y - 0.02)
all_nodes.update(node.node_id, geometry=new_geo)
node = all_nodes.get(node.node_id)

# %% [markdown]
# If you want to show the path in Python.
#
# We do NOT recommend this, though.... It is very slow for real networks.

# %% [markdown]
# Let's access our links data using a context manager instead of directly accessing the DataFrame.

# %%
with project.db_connection as conn:
    link_ids = conn.execute("Select link_id from links;").fetchall()

for lid in link_ids:
    geo = links.get(lid[0]).geometry
    plt.plot(*geo.xy, color="blue")

plt.plot(*node.geometry.xy, "o", color="black")

plt.show()

# %% [markdown]
# Did you notice the links are matching the node?
# Look at the original network and see how it used to look like.

# %%
project.close()
