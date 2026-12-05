# %% [raw]
# ---
# title: "Route choice with sub-area analysis"
# description: "Run a sub-area analysis with route choice assignment."
# categories: [Route choice]
# ---

# %% [markdown]
# In this example, we show how to perform sub-area analysis using route choice assignment,
# for a city in La Serena Metropolitan Area in Chile.
#
# ::: {.ae-related title="References"}
# * [Route choice](../../../technical/route-choice.qmd)
# :::
#
# ::: {.ae-related title="Used in this example"}
# - [](`~aequilibrae.routing.Graph`)
# - [](`~aequilibrae.route_choice.RouteChoice`)
# - [](`~aequilibrae.route_choice.SubAreaAnalysis`)
# - [](`~aequilibrae.matrix.AequilibraeMatrix`)
# :::

# %%
# Imports
import itertools
from os.path import join
from tempfile import gettempdir
from uuid import uuid4

import folium
import numpy as np
import pandas as pd

from aequilibrae.examples import create_example
from aequilibrae.utils import basic_config

# %%
# We create the example project inside our temp folder
fldr = join(gettempdir(), uuid4().hex)

project = create_example(fldr, "coquimbo")

# %%
# We'll also apply a basic logging configuration.

basic_config()

# %% [markdown]
# ## Model parameters
# We'll set the parameters for our route choice model. These are the parameters that will be
# used to calculate the utility of each path. In our example, the utility is equal to
# $distance * theta$, and the path overlap factor (PSL) is equal to $beta$.

# %%
theta = 0.011  # Distance factor

beta = 1.1  # PSL parameter

# %% [markdown]
# Let's build all graphs

# %%
network = project.road.build_network()
# We get warnings that several fields in the project are filled with NaNs.
# This is true, but we won't use those fields.

# %% [markdown]
# We grab the graph for cars

# %%
network.modes

# %% [markdown]
# Let's say that utility is just a function of distance.
# So we build our *utility* field as the $distance * theta$.

# %%
network.links["utility"] = network.links.distance * theta

# %% [markdown]
# Prepare a compact graph for the project centroids.

# %%
graph = network.build_graph(mode="c", cost="utility", compact=True)

# %% [markdown]
# ## Mock demand matrix
#
# We'll create a mock demand matrix with demand `10` for every zone and prepare it for computation.

# %%
from aequilibrae.matrix import AequilibraeMatrix, from_df

mat = AequilibraeMatrix(index=graph.centroids, index_name="zones")
mat["demand"] = np.full((graph.num_zones, graph.num_zones), 10.0)

# %% [markdown]
# ## Sub-area preparation
#
# We need to define some polygon for out sub-area analysis, here we'll use a section of zones and
# create out polygon as the union of their geometry. It's best to choose a polygon that avoids
# any unnecessary intersections with links as the resource requirements of this approach grow
# quadratically with the number of links cut.

# %%
zones_of_interest = [29, 30, 31, 32, 33, 34, 37, 38, 39, 40, 49, 50, 51, 52, 57, 58, 59, 60]
zones = project.tables.zones.data.set_index("zone_id")
zones = zones.loc[zones_of_interest]
zones.head()

# %% [markdown]
# ## Sub-area analysis
#
# From here there are two main paths to conduct a sub-area analysis, manual or automated.
# AequilibraE ships with a small class that handle most of the details regarding the implementation
# and extract of the relevant data. It also exposes all the tools necessary to conduct this analysis
# yourself if you need fine grained control.

# %% [markdown]
# ## Automated sub-area analysis
#
# We first construct out `SubAreaAnalysis` object from the graph, zones, and matrix we previously constructed, then
# configure the route choice assignment and execute it. From there the `post_process` method is able to use the route
# choice assignment results to construct the desired demand matrix as a DataFrame. If we were interested in the original
# origin and destination IDs for each entry we could use `subarea.post_process(keep_original_ods=True)` instead. This
# will attach the true ODs from the select link OD matrix as part of the index. However, this will create a
# significantly larger, but more flexible matrix.

# %%
from aequilibrae.route_choice import SubAreaAnalysis

subarea = SubAreaAnalysis(graph, zones, mat, project=project)
subarea.rc.set_choice_set_generation("lp", max_routes=3, penalty=1.02, store_results=False)
subarea.rc.execute(perform_assignment=True)
demand = subarea.post_process()
demand

# %% [markdown]
# We'll re-prepare our graph but with our new "external" ODs.

# %%
new_centroids = np.unique(demand.reset_index()[["origin id", "destination id"]].to_numpy().reshape(-1))
graph = network.build_graph(mode="c", cost="utility", centroids=new_centroids, compact=True)
new_centroids

# %% [markdown]
# We can then perform an assignment using our new demand matrix on the limited graph

# %%
from aequilibrae.route_choice import RouteChoice

demand_matrix = from_df(
    demand.reset_index(),
    row="origin id",
    col="destination id",
    subset=list(demand.columns),
    index=new_centroids,
    index_name="zones",
    sparse=True,
)

rc = RouteChoice(graph)
rc.set_demand(demand_matrix)
rc.set_choice_set_generation("lp", max_routes=3, penalty=1.02, store_results=False, seed=123)
rc.execute(perform_assignment=True)

# %% [markdown]
# Let's take the union of the zones GeoDataFrame as a polygon

# %%
poly = zones.union_all()
poly

# %% [markdown]
# And prepare the sub-area to plot.

# %%
subarea_zone = folium.Polygon(
    locations=[(x[1], x[0]) for x in poly.boundary.coords],
    fill_color="blue",
    fill_opacity=0.1,
    fill=True,
    weight=1,
)

# %% [markdown]
# We create a function to plot out link loads data more easily

# %%
def plot_results(link_loads):
    link_loads = link_loads[link_loads["demand_tot"] > 0]
    max_load = link_loads["demand_tot"].max()
    links = project.tables.links.data
    loaded_links = links.merge(link_loads, on="link_id", how="inner")
    factor = 10 / max_load

    return loaded_links.explore(
        color="red",
        style_kwds={
            "style_function": lambda x: {
                "weight": x["properties"]["demand_tot"] * factor,
            }
        },
    )

# %% [markdown]
# And plot our data!

# %%
map = plot_results(rc.get_load_results())
subarea_zone.add_to(map)
map

# %% [markdown]
# ## Sub-area further preparation
#
# It's useful later on to know which links from the network cross our polygon.

# %%
links = project.tables.links.data
inner_links = links[links.crosses(poly.boundary)].sort_index()
inner_links.head()

# %% [markdown]
# As well as which nodes are interior.

# %%
nodes = project.tables.nodes.data.set_index("node_id")
inside_nodes = nodes.sjoin(zones, how="inner").sort_index()
inside_nodes.head()

# %% [markdown]
# Let's filter those network links to links retained by the graph, including links inside contracted chains,
# and create a `link_id`, `direction` multi-index.

# %%
mapping = graph.mapping
source = mapping.network
retained = mapping.network_link_to_graph >= 0
g = pd.DataFrame(
    {
        "link_id": source.link_ids[retained],
        "direction": source.directions[retained],
        "a_node": source.node_ids[source.link_tails[retained]],
        "b_node": source.node_ids[source.link_heads[retained]],
    }
)
g = g.loc[g.link_id.isin(inner_links.link_id)].set_index(["link_id", "direction"])
g.head()

# %% [markdown]
# Here we'll quickly visualise what our sub-area is looking like.
# We'll plot the polygon from our zoning system and the links that it cuts.

# %%
map = inner_links.explore(color="red", style_kwds={"weight": 4})
subarea_zone.add_to(map)
map

# %% [markdown]
# ## Manual sub-area analysis
#
# Here we'll construct and use the Route Choice class to generate our route sets,
#
# In order to perform out analysis we need to know what OD pairs have flow that enters and/or exists
# our polygon. To do so we perform a select link analysis on all links and pairs of links that cross
# the boundary. We create them as tuples of tuples to make represent the select link AND sets.

# %%
entering = g.loc[~g.a_node.isin(inside_nodes.index) & g.b_node.isin(inside_nodes.index)].index
exiting = g.loc[g.a_node.isin(inside_nodes.index) & ~g.b_node.isin(inside_nodes.index)].index
edge_pairs = {pair: (pair,) for pair in itertools.product(entering, exiting)}
single_edges = {x: ((x,),) for x in g.index}
f"Created: {len(edge_pairs)} edge pairs from {len(single_edges)} edges"

# %% [markdown]
# Let's prepare our graph once again

# %%
graph = network.build_graph(mode="c", cost="utility", compact=True, block_centroid_flows=False)

# %% [markdown]
# Graph construction has already prepared the compressed-link to network-link
# mapping. We need to supply a Graph and an AequilibraeMatrix or
# AequilibraeSparseMatrix via the `set_demand` method, if demand is not
# provided link loading cannot be performed.

# %%
rc = RouteChoice(graph)
rc.set_demand(mat)

# %% [markdown]
# Here we add the union of edges as select link sets.

# %%
rc.set_select_links(single_edges | edge_pairs)

# %% [markdown]
# For the sake of demonstration we limit out demand matrix to a few OD
# pairs.

# %%
ods_pairs_of_interest = [
    (4, 39),
    (92, 37),
    (31, 58),
    (4, 19),
    (39, 34),
]
ods_pairs_of_interest = ods_pairs_of_interest + [(x[1], x[0]) for x in ods_pairs_of_interest]

# Construct a sparse Aeq matrix for our sub-selection
demand = pd.DataFrame(
    {name: [mat.mat[name, o, d] for o, d in ods_pairs_of_interest] for name in mat},
    index=pd.MultiIndex.from_tuples(ods_pairs_of_interest, names=["origin id", "destination id"]),
).sort_index()
demand_matrix = from_df(demand.reset_index(), "origin id", "destination id", index=mat.index, sparse=True)

rc = RouteChoice(graph)
rc.set_demand(demand_matrix)
rc.set_select_links(single_edges | edge_pairs)
rc.demand

# %% [markdown]
# Perform the assignment

# %%
rc.set_choice_set_generation("lp", max_routes=3, penalty=1.02, store_results=False, seed=123)
rc.execute(perform_assignment=True)

# %% [markdown]
# We can visualise the current links loads

# %%
map = plot_results(rc.get_load_results())
subarea_zone.add_to(map)
map

# %% [markdown]
# We'll pull out just OD matrix results as well we need it for the
# post-processing, we'll also use the returned SciPy CSR arrays directly.

# %%
sl_od = rc.get_select_link_od_matrix_results()
od_index = demand_matrix.index
edge_totals = {k: sl_od[k]["demand"] for k in single_edges}
edge_pair_values = {k: sl_od[k]["demand"] for k in edge_pairs}

# %% [markdown]
# For the post processing, we are interested in the demand of OD pairs that enter or exit the
# sub-area, or do both. For the single enters and exists we can extract that information from
# the single link select link results. We also need to map the links that cross the boundary to
# the origin/destination node and the node that appears on the outside of the sub-area.

# %%
from collections import defaultdict

entered = defaultdict(float)
exited = defaultdict(float)
for (link_id, dir), v in edge_totals.items():
    link = g.loc[link_id, dir]
    for (o, d), load in v.todok().items():
        o = od_index[o]
        d = od_index[d]

        o_inside = o in inside_nodes.index
        d_inside = d in inside_nodes.index

        if o_inside and not d_inside:
            exited[o, link.b_node] += load
        elif not o_inside and d_inside:
            entered[link.a_node, d] += load
        elif not o_inside and not d_inside:
            pass

# %% [markdown]
# Here he have the load that entered the sub-area

# %%
entered

# %% [markdown]
# and the load that exited the sub-area

# %%
exited

# %% [markdown]
# To find the load that both entered and exited we can look at the edge pair select link results.

# %%
through = defaultdict(float)
for (l1, l2), v in edge_pair_values.items():
    link1 = g.loc[l1]
    link2 = g.loc[l2]

    for (o, d), load in v.todok().items():
        o = od_index[o]
        d = od_index[d]
        o_inside = o in inside_nodes.index
        d_inside = d in inside_nodes.index

        if not o_inside and not d_inside:
            through[link1.a_node, link2.b_node] += load

through

# %% [markdown]
# With these results we can construct a new demand matrix. Usually this would be now transplanted
# onto another network, however for demonstration purposes we'll reuse the same network.

# %%
manual_od_pairs = list(entered.keys()) + list(exited.keys()) + list(through.keys())
manual_od_pairs = np.asarray(manual_od_pairs, dtype=np.uint64)
demand = pd.DataFrame(
    list(entered.values()) + list(exited.values()) + list(through.values()),
    index=pd.MultiIndex.from_arrays(
        [manual_od_pairs[:, 0], manual_od_pairs[:, 1]], names=["origin id", "destination id"]
    ),
    columns=["demand"],
).sort_index()
demand.index = demand.index.set_levels([level.astype(np.int64) for level in demand.index.levels])
demand.head()

# %% [markdown]
# We'll re-prepare our graph but with our new "external" ODs.

# %%
new_centroids = np.unique(demand.reset_index()[["origin id", "destination id"]].to_numpy(dtype=np.int64).reshape(-1))
graph = network.build_graph(mode="c", cost="utility", centroids=new_centroids, compact=True)
new_centroids

# %% [markdown]
# Re-perform our assignment

# %%
rc = RouteChoice(graph)
rc.set_demand(from_df(demand.reset_index(), "origin id", "destination id", index=new_centroids, sparse=True))
rc.set_choice_set_generation("lp", max_routes=3, penalty=1.02, store_results=False, seed=123)
rc.execute(perform_assignment=True)

# %% [markdown]
# And plot the link loads for easy viewing

# %%
map = plot_results(rc.get_load_results())
subarea_zone.add_to(map)
map

# %%
project.close()
