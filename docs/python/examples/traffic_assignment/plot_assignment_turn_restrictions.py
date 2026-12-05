# %% [raw]
# ---
# title: "Traffic assignment with turn penalty and prohibition"
# description: "Run a static traffic assignment for Sioux Falls with a turn penalty and a turn prohibition."
# categories: [Traffic assignment]
# ---

# %% [markdown]
# In this example, we run static traffic assignment for Sioux Falls in two scenarios:
#
# 1. Base case (no custom turn restrictions)
# 2. Custom turn controls with:
#
#    - a turn penalty from link 7 to link 36
#    - a turn prohibition from link 24 to link 19
#
# All turn directions are 1 and node-based U-turn transitions are allowed.

# %% [markdown]
# ::: {.ae-related title="References"}
# * [Traffic assignment](../../../technical/traffic-assignment.qmd)
# :::

# %% [markdown]
# ::: {.ae-related title="Used in this example"}
# - [Network.build_graph](`aequilibrae.routing.Network.build_graph`)
# - [](`~aequilibrae.traffic.TrafficClass`)
# - [](`~aequilibrae.traffic.TrafficAssignment`)
# :::

# %% [markdown]
# Imports

# %%
from dataclasses import replace
from os.path import join
from tempfile import gettempdir
from uuid import uuid4

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aequilibrae.traffic import TrafficAssignment
from aequilibrae.traffic import TrafficClass
from aequilibrae.traffic.vdf import bpr
from aequilibrae.examples import create_example


def run_assignment(network, matrix):
    """Runs a single-class traffic assignment and returns link flow results."""
    traffic_class = TrafficClass(
        name="car",
        mode="c",
        cost="free_flow_time",
        demand=matrix,
        graph_options={"block_centroid_flows": False},
    )
    assignment = TrafficAssignment(
        network=network,
        classes=[traffic_class],
        time_field="free_flow_time",
        capacity_field="capacity",
        vdf=bpr,
        name_mapping={"alpha": "b", "beta": "power"},
        algorithm="bfw",
    )
    assignment.execute(max_iterations=100, rgap=1e-2)

    return assignment.results()

# %% [markdown]
# We create the Sioux Falls example project inside our temp folder.

# %%
fldr = join(gettempdir(), uuid4().hex)
project = create_example(fldr, "sioux_falls")

# %% [markdown]
# Load the network and demand matrix.

# %%
network = replace(project.road.build_network(), allow_uturns=True)

matrix = project.matrices.get_matrix("demand.omx", subset=["matrix"])

# %% [markdown]
# Base assignment.

# %%
base_flows = run_assignment(network, matrix)

# %% [markdown]
# Apply turn controls in memory as node triples equivalent to:
#
# - a turn penalty from link 7 to link 36 (dir=1)
# - a turn prohibition from link 24 to link 19 (dir=1)

# %%
links = project.tables.links.data.set_index("link_id")
turn_restrictions = pd.DataFrame(
    {
        "from_node": [int(links.loc[7, "a_node"]), int(links.loc[24, "a_node"])],
        "via_node": [int(links.loc[7, "b_node"]), int(links.loc[24, "b_node"])],
        "to_node": [int(links.loc[36, "b_node"]), int(links.loc[19, "b_node"])],
        "penalty": [5.0, np.nan],  # 5.0 minutes penalty, and one prohibited turn
    }
)
# Network configuration is fixed so we will create a validated replacement with the new turns.
network = replace(network, turn_restrictions=turn_restrictions)

# %% [markdown]
# Assignment with custom turn controls.

# %%
restricted_flows = run_assignment(network, matrix)

# %% [markdown]
# Plot flows for both cases and the difference.

# %%
links = project.tables.links.data.set_index("link_id")

plot_df = (
    links[["geometry"]]
    .join(base_flows[["matrix_tot"]].rename(columns={"matrix_tot": "base_flow"}))
    .join(restricted_flows[["matrix_tot"]].rename(columns={"matrix_tot": "restricted_flow"}))
)
plot_df["difference"] = plot_df["restricted_flow"] - plot_df["base_flow"]

max_base = max(plot_df["base_flow"].max(), 1e-9)
max_restricted = max(plot_df["restricted_flow"].max(), 1e-9)
max_diff = max(np.abs(plot_df["difference"]).max(), 1e-9)

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

plot_df.plot(
    ax=axes[0],
    linewidth=4 * plot_df["base_flow"] / max_base,
    color="tab:blue",
)
axes[0].set_title("Base assignment flow")
axes[0].set_axis_off()

plot_df.plot(
    ax=axes[1],
    linewidth=4 * plot_df["restricted_flow"] / max_restricted,
    color="tab:green",
)
axes[1].set_title("With turn penalty/prohibition")
axes[1].set_axis_off()

plot_df.plot(
    ax=axes[2],
    linewidth=3 * np.abs(plot_df["difference"]) / max_diff,
    color="lightgray",
)

plot_df.loc[plot_df["difference"] >= 0].plot(
    ax=axes[2],
    linewidth=3 * np.abs(plot_df.loc[plot_df["difference"] >= 0, "difference"]) / max_diff,
    color="tab:red",
)

plot_df.loc[plot_df["difference"] < 0].plot(
    ax=axes[2],
    linewidth=3 * np.abs(plot_df.loc[plot_df["difference"] < 0, "difference"]) / max_diff,
    color="tab:purple",
)

axes[2].set_title("Flow difference (restricted - base)")
axes[2].set_axis_off()

plt.tight_layout()

# %% [markdown]
# Close the project.

# %%
project.close()
