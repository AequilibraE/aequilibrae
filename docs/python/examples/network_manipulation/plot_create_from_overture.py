# %% [raw]
# ---
# title: "Create project from Overture Maps (or OpenStreetMap)"
# description: "Create a project and populate it with a network from Overture Maps or OpenStreetMap."
# categories: [Network]
# ---

# %% [markdown]
# In this example we show how to create an empty project and populate it with a
# network. Overture Maps is the recommended default source; importing from
# OpenStreetMap is also supported and is shown as commented-out code that you can
# switch to.
#
# Install the optional dependencies first:
#
# ```bash
# pip install aequilibrae[create]
# ```

# %% [markdown]
# ::: {.ae-related title="References"}
# * [Importing from Overture Maps](../../../technical/network-import.qmd)
# * [Importing from OpenStreetMap](../../../technical/network-import.qmd)
# :::

# %% [markdown]
# ::: {.ae-related title="Used in this example"}
# - `project.tables.importer.overture()` through [Project.tables](`aequilibrae.Project.tables`)
# - `project.tables.importer.osm()` through [Project.tables](`aequilibrae.Project.tables`)
# :::

# %%
from os.path import join
from tempfile import gettempdir
from uuid import uuid4

from shapely.geometry import box

from aequilibrae import Project

# %% [markdown]
# Create an empty project on an arbitrary folder.

# %%
fldr = join(gettempdir(), uuid4().hex)

project = Project.create(fldr)

# %% [markdown]
# Both Overture and OSM imports require an EPSG:4326 polygon.

# %%
model_area = box(-112.185, 36.59, -112.179, 36.60)

# %% [markdown]
# Import from Overture Maps (the recommended default). The importer always uses
# the latest release advertised by Overture's STAC catalog and records that
# release in the project's `about` table.

# %%
project.tables.importer.overture(model_area=model_area, modes=("car", "walk"), simplify=False)

# %% [markdown]
# To import from OpenStreetMap instead, comment out the Overture call above and
# uncomment the block below. OSM data is fetched from an Overpass endpoint; for
# large areas you should point at your own/regional Overpass server and increase
# the request timeout (the "sleep"/wait budget for Overpass) to avoid throttling.
# Both are set on the project parameters before importing:
#
# ```python
# params = project.project_parameters
# params.parameters["osm"]["overpass_endpoint"] = "https://overpass-api.de/api"  # your own/regional server
# params.parameters["osm"]["timeout"] = 180  # seconds to wait for Overpass before giving up
# params.write_back()
#
# project.tables.importer.osm(model_area=model_area, modes=("car", "walk"), simplify=False)
# # or import a whole place by name:
# # project.tables.importer.osm(place_name="Nauru")
# # or import from a local extract:
# # project.tables.importer.osm(pbf_path="path/to/extract.osm.pbf")
# ```

# %%
links = project.tables.links.data
links.explore(color="blue", style_kwds={"weight": 2}, tooltip="link_type")

# %%
project.close()
