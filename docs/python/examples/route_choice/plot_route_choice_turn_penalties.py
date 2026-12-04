# %% [raw]
# ---
# title: "Route choice with turn penalties"
# description: "See how route choice handles turn penalties in choice set generation and path-size logit."
# categories: [Route choice]
# ---

# %% [markdown]
# In this example, we show how route choice accounts for turn penalties during
# choice set generation and path-size logit calculations.

# %% [markdown]
# ::: {.ae-related title="References"}
# * [Route choice](../../../technical/route-choice.qmd)
# * [Turn restrictions](../../../technical/turn-restrictions.qmd)
# :::

# %% [markdown]
# ::: {.ae-related title="Used in this example"}
# - [](`~aequilibrae.routing.Network`)
# - [](`~aequilibrae.route_choice.RouteChoice`)
# :::

# %% [markdown]
# Imports

# %%
import numpy as np
import pandas as pd

from aequilibrae.routing import Network
from aequilibrae.route_choice import RouteChoice

# %% [markdown]
# Create a small network with two routes from node 10 to node 40.

# %%
links = pd.DataFrame(
    {
        "link_id": [71, 12, 55, 24],
        "a_node": [10, 20, 10, 30],
        "b_node": [20, 40, 30, 40],
        "direction": [1, 1, 1, 1],
        "time": [1.0, 1.0, 2.0, 2.0],
    }
)

# %% [markdown]
# Add a five-unit turn penalty to the direct route before building the graph.

# %%
turns = pd.DataFrame(
    {
        "from_node": [10],
        "via_node": [20],
        "to_node": [40],
        "penalty": [5.0],
    }
)
network = Network(links, centroids=np.array([10, 20, 30, 40]), turn_restrictions=turns)
graph = network.build_graph("c", cost="time", compact=True, block_centroid_flows=False)

# %% [markdown]
# Generate the route choice set. The direct route has a cost of 2 plus the
# turn penalty, so the alternative route with a cost of 4 is more likely.

# %%
rc = RouteChoice(graph)
rc.set_choice_set_generation("bfsle", max_routes=2, max_depth=5)
rc.execute_single(10, 40, demand=1.0)

route_choice_results = rc.get_results()
print(route_choice_results)

# %% [markdown]
# We can also recalculate path-size logit results for routes imported from
# another source. Route link IDs use a positive sign for the AB direction and
# a negative sign for the BA direction.

# %%
imported_routes = pd.DataFrame(
    {
        "origin id": [10, 10],
        "destination id": [40, 40],
        "route set": [[71, 12], [55, 24]],
        "route directions": [[1, 1], [1, 1]],
    }
)

# %% [markdown]
# `recompute_psl` validates origin and destination endpoints, link
# connectivity and turn restrictions before calculating costs, overlap and
# probabilities.

# %%
imported_results = rc.recompute_psl(imported_routes)
print(imported_results)
