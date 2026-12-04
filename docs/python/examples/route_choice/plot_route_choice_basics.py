# %% [raw]
# ---
# title: "Route choice"
# description: "Generate route choice sets with BFSLE and link penalisation."
# categories: [Route choice]
# ---

# %% [markdown]
# In this example, we show how to perform route choice set generation using BFSLE and Link penalisation, for a city in La
# Serena Metropolitan Area in Chile.

# %% [markdown]
# ::: {.ae-related title="References"}
# * [Route choice](../../../technical/route-choice.qmd)
# :::

# %% [markdown]
# ::: {.ae-related title="Used in this example"}
# - [](`~aequilibrae.routing.Graph`)
# - [](`~aequilibrae.route_choice.RouteChoice`)
# - [](`~aequilibrae.matrix.AequilibraeMatrix`)
# :::

# %%
# Imports
from uuid import uuid4
from tempfile import gettempdir
from os.path import join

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

# %%
import numpy as np

# %% [markdown]
# We'll set the parameters for our route choice model. These are the parameters that will be used to calculate the
# utility of each path. In our example, the utility is equal to $distance * theta$,
# and the path overlap factor (PSL) is equal to $beta$.

# %%
# Distance factor
theta = 0.00011

# PSL parameter
beta = 1.1

# %% [markdown]
# Let's select a set of nodes of interest

# %%
nodes_of_interest = (71645, 74089, 77011, 79385)

# %% [markdown]
# Let's load the source network snapshot

# %%
network = project.road.build_network()
# Several fields in the project are filled with NaNs.
# This is true, but we won't use those fields.

# %% [markdown]
# We also see what modes are available

# %%
network.modes

# %% [markdown]
# Add the utility field to the source network before graph preparation.

# %%
network.links["utility"] = network.links.distance * theta
graph = network.build_graph(
    mode="c", cost="utility", centroids=np.array(nodes_of_interest), compact=True
)

# %% [markdown]
# ## Mock demand matrix
# We'll create a mock demand matrix with demand 1 for every zone and prepare it for computation.

# %%
from aequilibrae.matrix import AequilibraeMatrix

mat = AequilibraeMatrix(index=graph.centroids, index_name="zones")
mat["demand"] = np.full((graph.num_zones, graph.num_zones), 10.0)
mat["5x demand"] = np.full((graph.num_zones, graph.num_zones), 50.0)

# %% [markdown]
# ## Create plot function
# Before dive into the Route Choice class, let's define a function to plot assignment results.

# %%
import folium

# %%
def plot_results(link_loads):

    link_loads = link_loads[link_loads["demand_tot"] > 0]
    max_load = link_loads["demand_tot"].max()
    links = project.tables.links.data
    loaded_links = links.merge(link_loads, on="link_id", how="inner")

    loads_lyr = folium.FeatureGroup("link_loads")

    # Maximum thickness we would like is probably a 10, so let's make sure we don't go over that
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
# ## Route choice class
# Here we'll construct and use the Route Choice class to generate our route sets

# %%
from aequilibrae.route_choice import RouteChoice

# %% [markdown]
# Graph construction has already prepared the compressed-link to network-link mapping.
# RouteChoice reuses that mapping and snapshots the routing costs.

# %%
rc = RouteChoice(graph)

# Let's check the default parameters for the Route Choice class
print(rc.default_parameters)

# %% [markdown]
# Let's add the demand. If it's not provided, link loading cannot be performed.

# %%
rc.set_demand(mat)

# %% [markdown]
# It is highly recommended to set either `max_routes` or `max_depth` to prevent runaway results.

# %%
rc.set_choice_set_generation("bfsle", max_routes=5)

# %% [markdown]
# We can now perform a computation for single OD pair if we'd like. Here we do one between the first and last centroid
# as well as an assignment.

# %%
results = rc.execute_single(77011, 74089, demand=1.0)
print(results[0])

# %% [markdown]
# Because we asked it to also perform an assignment we can access the various results from that.

# %%
res = rc.get_results()
res.head()

# %%
plot_results(rc.get_load_results())

# %% [markdown]
# ## Batch operations
# To perform a batch operation we need to prepare the object first. We can either provide a list of tuple of the OD
# pairs we'd like to use, or we can provided a 1D list and the generation will be run on all permutations.

# %%
rc.prepare()

# %% [markdown]
# Now we can perform a batch computation with an assignment

# %%
rc.execute(perform_assignment=True)
res = rc.get_results()
res.head()

# %% [markdown]
# Since we provided a matrix initially we can also perform link loading based on our assignment results.

# %%
rc.get_load_results()

# %% [markdown]
# We can plot these as well

# %%
plot_results(rc.get_load_results())

# %% [markdown]
# ## Select link analysis
# We can also enable select link analysis by providing the links and the directions that we are interested in. Here we
# set the select link to trigger when (7369, 1) and (20983, 1) is utilised in "sl1" and "sl2" when (7369, 1) is
# utilised.

# %%
rc.set_select_links({"sl1": [[(7369, 1), (20983, 1)]], "sl2": [[(7369, 1)]]})
rc.execute(perform_assignment=True)

# %% [markdown]
# We can get then the results in a Pandas DataFrame for both the network.

# %%
sl = rc.get_select_link_loading_results()
sl

# %% [markdown]
# We can also access the OD matrices for this link loading. These labelled matrices contain SciPy CSR arrays
# for ease of use. They're stored in a dictionary keyed by select link set name, with demand fields
# inside each matrix.

# %%
rc.get_select_link_od_matrix_results()

# %%
od_matrix = rc.get_select_link_od_matrix_results()["sl1"]["demand"]
od_matrix.toarray()

# %%
project.close()
