# %% [raw]
# ---
# title: "Create a zone system based on hex bins"
# description: "Create hex bin zones for an area, with centroid connectors and a generator zone."
# categories: [Other applications]
# ---

# %% [markdown]
# In this example, we show how to create hex bin zones covering an arbitrary area.
#
# We also add centroid connectors and a special generator zone to our network to make
# it a pretty complete example.
#
# We use the Nauru example to create roughly 100 zones covering the whole modeling
# area as delimited by the entire network.
#
# You are obviously welcome to create whatever zone system you would like, as long as
# you have the geometries for them. In that case, you can just skip the hex bin computation
# part of this notebook.

# %% [markdown]
# ::: {.ae-related title="References"}
# * [Accessing project zones](../../../technical/project-components.qmd)
# :::

# %% [markdown]
# ::: {.ae-related title="Used in this example"}
# - `project.network.zones`
# - `project.network.nodes`
# :::

# %%
# Imports
from uuid import uuid4
from tempfile import gettempdir
from os.path import join
from math import sqrt
from shapely.geometry import Point
import shapely.wkb

from aequilibrae.examples import create_example, list_examples
from aequilibrae.utils.aeq_signal import simple_progress, SIGNAL
s = SIGNAL(object)

# %% [markdown]
# Let's print the list of examples that ship with AequilibraE

# %%
print(list_examples())

# %%
# We create an empty project on an arbitrary folder
fldr = join(gettempdir(), uuid4().hex)

# Let's use the Nauru example project for display
project = create_example(fldr, "nauru")

# %% [markdown]
# We said we wanted 100 zones

# %%
zones = 100

# %% [markdown]
# ## Hex bins using Spatialite

# %% [markdown]
# Spatialite requires a few things to compute hex bins.
# One of them is the area you want to cover.

# %%
network = project.tables

# %% [markdown]
# So we use the convenient network method `convex_hull()` (it may take some time for very large networks)

# %%
geo = network.convex_hull()

# %% [markdown]
# The second thing is the side of the hex bin, which we can compute from its area.
# The approximate area of the desired hex bin is

# %%
zone_area = geo.area / zones

# %% [markdown]
# Since the area of the hexagon is $\frac{3\sqrt{3}}{2} * side^{2}$
# the side is equal to $\sqrt{\frac{2\sqrt{3} * area}{9}}$

# %%
zone_side = sqrt(2 * sqrt(3) * zone_area / 9)

# %% [markdown]
# Now we can run an SQL query to compute the hexagonal grid.
# There are many ways to create hex bins (including with a GUI on QGIS), but we find that
# using SpatiaLite is a pretty neat solution,
# for which we will use the entire network bounding box to make sure we cover everything.

# %%
extent = network.extent()

# %%
b = extent.bounds
sql = "select st_asbinary(HexagonalGrid(GeomFromWKB(?), ?, 0, GeomFromWKB(?)))"
with project.db_connection as conn:
    grid = conn.execute(sql, [extent.wkb, zone_side, Point(b[2], b[3]).wkb]).fetchone()[0]
    grid = shapely.wkb.loads(grid)

# %% [markdown]
# Since we used the bounding box, we have way more zones than we wanted, so we clean them
# by only keeping those that intersect the network convex hull.

# %%
grid = [p for p in grid.geoms if p.intersects(geo)]

# %% [markdown]
# Let's re-number all nodes with IDs smaller than 300 to something bigger as to free space to our
# centroids to go from 1 to N.

# %%
nodes = network.nodes
for i in range(1, 301):
    nodes.renumber(i, i + 1300)

# %%
# Now we can add them to the model and add centroids to them while we are at it.
zone_table = project.tables.zones
for i, zone_geo in enumerate(simple_progress(grid, s, "Add zone centroids")):
    zone_id = i + 1
    zone_table.insert(zone_id=zone_id, geometry=zone_geo)
    # Omitting the point adds the centroid at the geometric center of the zone.
    zone_table.add_centroid(zone_id)

# %% [markdown]
# ## Centroid connectors
# Let's connect our zone centroids to the network.

# %%
for zone in zone_table:
    # We will connect for walk, with 1 connector per zone
    nodes.connect_mode(zone.zone_id, mode_id="w", connectors=1, area=zone.geometry)

    # And for cars, for cars with 2 connectors per zone
    # We also specify the link types we accept to connect to (can be used to avoid connection to ramps or freeways)
    nodes.connect_mode(zone.zone_id, mode_id="c", link_types="ytrusP", connectors=2, area=zone.geometry)

    # This takes a few minutes to compute, so we will break after processing the first 10 zones
    if zone.zone_id >= 10:
        break

# %% [markdown]
# ## Special generator zones
#
# Let's add a special generator zone by adding a centroid at the airport terminal.

# %% [markdown]
# Let's use some silly number for its ID, like 10,000, just so we can easily differentiate it

# %%
airport = Point(166.91749582, -0.54472590)
nodes.new_centroid(10000, airport)

# %% [markdown]
# When connecting a centroid not associated with a zone, we need to tell AequilibraE what is the initial area around
# the centroid that needs to be considered when looking for candidate nodes.

# %%
nodes.connect_mode(10000, mode_id="c", link_types="ytrusP", connectors=1, area=airport.buffer(0.01))

# %%
project.close()
