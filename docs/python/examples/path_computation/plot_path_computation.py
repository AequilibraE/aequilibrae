# %% [raw]
# ---
# title: "Path computation"
# description: "Compute paths through the Coquimbo network."
# categories: [Path computation]
# ---

# %% [markdown]
# In this example, we show how to perform path computation for Coquimbo, a city in La Serena Metropolitan Area in Chile.

# %% [markdown]
# ::: {.ae-related title="Used in this example"}
# - [](`~aequilibrae.routing.Graph`)
# - [](`~aequilibrae.routing.PathResults`)
# :::

# %% [markdown]
# Imports

# %%
from os.path import join
from tempfile import gettempdir
from uuid import uuid4

import geopandas as gpd

from aequilibrae.routing import estimate_heuristic_scale
from aequilibrae.examples import create_example
from aequilibrae.utils import basic_config

# %% [markdown]
# We create the example project inside our temp folder

# %%
fldr = join(gettempdir(), uuid4().hex)

project = create_example(fldr, "coquimbo")

# %%
# We'll also apply a basic logging configuration.

basic_config()

# %% [markdown]
# ## Path computation

# %% [markdown]
# Load the network snapshot
# We get warnings that several fields in the project are filled with `NaN`s.

# %%
network = project.road.build_network()
# This is true, but we won't use those fields.

# %% [markdown]
# We build the graph for cars, minimise distance, and skim time and distance.

# %%
graph = network.build_graph(mode="c", cost="distance", skimming=["travel_time", "distance"])

# %% [markdown]
# we'll also see what modes are available.

# %%
network.modes

# %% [markdown]
# Let's create a path results object from the graph and compute a path from
# node 32343 (near the airport) to 22041 (near Fort Lambert, overlooking Coquimbo Bay).

# %%
res = graph.compute_path(32343, 22041)

# %% [markdown]
# Computing paths directly from the graph is more straightforward, though we could
# alternatively use the `PathResults` class to achieve the same result.
#
# from aequilibrae.routing import PathResults
# res = PathResults(graph, 32343, 22041)
#
# `graph.compute_path` has already performed this setup above.

# %% [markdown]
# We can get the sequence of nodes we traverse

# %%
res.path_nodes

# %% [markdown]
# We can get the physical link IDs and directions we traverse.
# `res.path` contains local graph-link indices instead.

# %%
res.get_network_links()

# %% [markdown]
# We can get the mileposts for our sequence of nodes

# %%
res.milepost

# %% [markdown]
# Additionally, you can also provide `early_exit=True` or `a_star=True` to `compute_path` to adjust its
# path-finding behaviour.
#
# Providing `early_exit=True` allows you to quit the path-finding procedure once it discovers the destination. This
# setup works better for topographically close origin-destination pairs.  However, exiting early may cause subsequent
# calls to `update_trace` to recompute the tree in cases where it typically wouldn't.

# %%
res = graph.compute_path(32343, 22041, early_exit=True)

# %% [markdown]
# To guide the search towards the destination, provide `a_star=True` to use `A*` with a heuristic. `update_trace`
# reuses finalised paths, or searches again if needed, retaining the algorithm, heuristic, scale and heap.  Note that
# a_star takes precedence over early_exit. Euclidean distance needs node coordinates projected to a suitable local CRS
# and a scale parameter to transform it into a cost value.

# %%
lonlat = network.lonlat
points = gpd.GeoSeries(gpd.points_from_xy(lonlat.lon, lonlat.lat), index=lonlat.index, crs=4326)
points = points.to_crs(points.estimate_utm_crs())
coordinates = points.get_coordinates()

scale = estimate_heuristic_scale(graph, coordinates)
res = graph.compute_path(32343, 22041, a_star=True, coordinates=coordinates, heuristic_scale=scale)

# %% [markdown]
# If you are using `a_star`, it is possible to use different heuristics to compute the path.
# By default, a Euclidean heuristic is used, and we can view the available heuristics via:

# %%
res.get_heuristics()

# %% [markdown]
# To use geographic distance without projecting the coordinates, choose "haversine". Pass the network's
# longitude/latitude data explicitly to both the scale estimator and the search.

# %%
scale = estimate_heuristic_scale(graph, lonlat, heuristic="haversine")
res = graph.compute_path(
    32343, 22041, a_star=True, heuristic="haversine", coordinates=lonlat, heuristic_scale=scale
)

# %% [markdown]
# Suppose you want to adjust the path to the University of La Serena instead of Fort Lambert.  It is possible to adjust
# the existing path computation for this alteration. The following code allows both `early_exit` and `A*` settings to
# persist when calling `update_trace`. If you’d like to adjust them for subsequent path re-computations, call
# `compute_path` with the desired settings. Notice that this procedure is much faster when you have large networks and
# the search for the previous destination happened to include the new destination.

# %%
res.update_trace(73131)

res.path_nodes

# %% [markdown]
# If you want to show the path in Python.
#
# We do NOT recommend this, though... It is very slow for real networks.

# %%
links = project.tables.links.data.set_index("link_id")
link_ids, directions = res.get_network_links()
links = links.loc[link_ids]

# %%
links.explore(color="blue", style_kwds={"weight": 5})

# %%
project.close()
