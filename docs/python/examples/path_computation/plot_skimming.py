# %% [raw]
# ---
# title: "Network skimming"
# description: "Compute travel-time and distance skims for the Coquimbo network."
# categories: [Path computation]
# ---

# %% [markdown]
# In this example, we show how to perform network skimming for Coquimbo, a city in La Serena Metropolitan Area in Chile.

# %% [markdown]
# ::: {.ae-related title="Used in this example"}
# - [](`~aequilibrae.routing.Graph`)
# - [](`~aequilibrae.routing.NetworkSkimming`)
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
# ## Network skimming

# %%
import numpy as np

# %% [markdown]
# Load the network snapshot

# %%
network = project.road.build_network()
# Several fields in the project are filled with ``NaN``s.
# This is true, but we won't use those fields.

# %% [markdown]
# we also see what modes are available

# %%
network.modes

# let's say we want to minimise the distance
# And will skim distance while we are at it, other fields like ``free_flow_time`` or ``travel_time`` 
# can be added here as well

# But let's say we only want a skim matrix for nodes 28-40, and 49-90 (inclusive),
# these happen to be a selection of western centroids.
centroids = np.array(list(range(28, 41)) + list(range(49, 91)))
graph = network.build_graph(mode="c", cost="distance", skimming=["distance"], centroids=centroids, compact=True)

# %% [markdown]
# And run the skimming

# %%
skm = graph.compute_skims()

# %% [markdown]
# Building network skims directly from the graph is more straightforward, though
# we could alternatively use the class `NetworkSkimming` to achieve the same result.

# %%
# from aequilibrae.routing import NetworkSkimming

# skm = NetworkSkimming(graph)
# skm.execute()

# %% [markdown]
# The result is an AequilibraeMatrix object

# %%
skims = skm.results.skims

# Which we can manipulate directly in memory, if we wish
skims.imat["distance", :3, :3]

# %% [markdown]
# Or access each matrix, lets just look at the first 3x3

# %%
skims["distance"][:3, :3]

# %% [markdown]
# We can save it to the project if we want

# %%
project.matrices.save_matrix(
    "base_skims.omx",
    skims,
    procedure="Network skimming",
    procedure_id=skm.procedure_id,
    timestamp=skm.procedure_date,
)

# %% [markdown]
# We can also open this skim file to write something to its description

# %%
matrices = project.matrices
with matrices.get_matrix("base_skims.omx", mode="r+") as matrix:
    matrix.metadata["description"] = "minimised distance while also skimming distance for just a few nodes"

# %%
project.close()
