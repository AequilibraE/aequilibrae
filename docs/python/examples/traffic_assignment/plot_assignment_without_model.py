# %% [raw]
# ---
# title: "Traffic assignment without an AequilibraE model"
# description: "Run a traffic assignment from plain network and demand files, without a project."
# categories: [Traffic assignment]
# ---

# %% [markdown]
# In this example, we show how to perform Traffic Assignment in AequilibraE without a model.
#
# We are using [Sioux Falls data](https://github.com/bstabler/TransportationNetworks/tree/master/SiouxFalls), from TNTP.

# %% [markdown]
# ::: {.ae-related title="References"}
# * [Traffic assignment](../../../technical/traffic-assignment.qmd)
# :::

# %% [markdown]
# ::: {.ae-related title="Used in this example"}
# - [](`~aequilibrae.routing.Graph`)
# - [](`~aequilibrae.traffic.TrafficClass`)
# - [](`~aequilibrae.traffic.TrafficAssignment`)
# - [](`~aequilibrae.matrix.AequilibraeMatrix`)
# :::

# %%
# Imports
from aequilibrae.traffic.vdf import bpr
import os
import pandas as pd
import numpy as np
from uuid import uuid4
from tempfile import gettempdir

from aequilibrae.matrix import AequilibraeMatrix
from aequilibrae.routing import Network
from aequilibrae.traffic import TrafficAssignment
from aequilibrae.traffic import TrafficClass

# %% [markdown]
# We load the example file from the GMNS GitHub repository

# %%
net_file = "https://raw.githubusercontent.com/bstabler/TransportationNetworks/master/SiouxFalls/SiouxFalls_net.tntp"

demand_file = "https://raw.githubusercontent.com/bstabler/TransportationNetworks/master/SiouxFalls/CSV-data/SiouxFalls_od.csv"

geometry_file = "https://raw.githubusercontent.com/bstabler/TransportationNetworks/master/SiouxFalls/SiouxFalls_node.tntp"

# %% [markdown]
# Let's use a temporary folder to store our data

# %%
folder = os.path.join(gettempdir(), uuid4().hex)

# %% [markdown]
# First we load our demand file. This file has three columns: O, D, and Ton.
# O and D stand for origin and destination, respectively, and Ton is the demand of each
# OD pair.

# %%
dem = pd.read_csv(demand_file)
zones = int(max(dem.O.max(), dem.D.max()))
index = np.arange(zones) + 1

# %% [markdown]
# Since our OD-matrix is in a different shape than we expect (for Sioux Falls, that
# would be a 24x24 matrix), we must create our matrix.

# %%
mtx = np.zeros(shape=(zones, zones))
for element in dem.to_records(index=False):
    mtx[element[0]-1][element[1]-1] = element[2]

# %% [markdown]
# Now let's create an in-memory AequilibraE matrix with our data.

# %%
aem = AequilibraeMatrix(index=index, index_name="zones")
aem["matrix"] = mtx

# %% [markdown]
# Let's import information about our network. As we're loading data in TNTP format,
# we should do these manipulations.

# %%
net = pd.read_csv(net_file, skiprows=2, sep="\t", lineterminator=";", header=None)

net.columns = ["newline", "a_node", "b_node", "capacity", "length", "free_flow_time", "b", "power", "speed", "toll", "link_type", "terminator"]

net.drop(columns=["newline", "terminator"], index=[76], inplace=True)

# %%
network = net[['a_node', 'b_node', "capacity", 'free_flow_time', "b", "power"]]
network = network.assign(direction=1)
network["link_id"] = network.index + 1
network = network.astype({"a_node":"int64", "b_node": "int64"})

# %% [markdown]
# Now we'll import the geometry (as lon/lat) for our network. For Haversine `A*` path finding,
# pass these coordinates explicitly to the search and scale estimator. Euclidean `A*` requires
# coordinates projected to a suitable local CRS instead. Geometry can otherwise be skipped.

# %%
geom = pd.read_csv(geometry_file, skiprows=1, sep="\t", lineterminator=";", header=None)
geom.columns = ["newline", "lon", "lat", "terminator"]
geom.drop(columns=["newline", "terminator"], index=[24], inplace=True)
geom["node_id"] = geom.index + 1
geom = geom.astype({"node_id": "int64", "lon": "float64", "lat": "float64"}).set_index("node_id")

# %% [markdown]
# Create the network snapshot from the link table.
# See [Graphs](../../../technical/graphs.qmd) for more information about graphs.

# %%
network = Network(network.assign(modes="c"), centroids=index, lonlat=geom)

# %% [markdown]
# The named matrix is ready to use in the assignment.

# %% [markdown]
# Let's perform our assignment. Feel free to try different algorithms,
# as well as change the maximum number of iterations and the gap

# %%
assigclass = TrafficClass(
    name="car", mode="c", cost="free_flow_time", demand=aem, skimming=["free_flow_time"],
    graph_options={"block_centroid_flows": False},
)

assig = TrafficAssignment(
    network=network,
    classes=[assigclass],
    vdf=bpr,
    name_mapping={"alpha": "b", "beta": "power"},
    time_field="free_flow_time",
    capacity_field="capacity",
    algorithm="fw",
)
assig.execute(max_iterations=100, rgap=1e-6)

# %% [markdown]
# Now let's take a look at the Assignment results

# %%
assig.results()

# %% [markdown]
# And at the Assignment report

# %%
assig.report()
