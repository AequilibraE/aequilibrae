# AequilibraE

[![PyPI version](https://img.shields.io/pypi/v/aequilibrae?color=2F5FE8&labelColor=16191D)](https://pypi.org/project/aequilibrae/)
[![Downloads](https://img.shields.io/pypi/dm/aequilibrae.svg?maxAge=2592000)](https://pypi.org/project/aequilibrae/)
[![Documentation](https://github.com/AequilibraE/aequilibrae/actions/workflows/documentation.yml/badge.svg)](https://github.com/AequilibraE/aequilibrae/actions/workflows/documentation.yml)
[![Unit tests](https://github.com/AequilibraE/aequilibrae/actions/workflows/unit_tests.yml/badge.svg)](https://github.com/AequilibraE/aequilibrae/actions/workflows/unit_tests.yml)
[![Code coverage](https://github.com/AequilibraE/aequilibrae/actions/workflows/test_linux_with_coverage.yml/badge.svg)](https://github.com/AequilibraE/aequilibrae/actions/workflows/test_linux_with_coverage.yml)
[![Packaging](https://github.com/AequilibraE/aequilibrae/actions/workflows/build_wheels.yml/badge.svg)](https://github.com/AequilibraE/aequilibrae/actions/workflows/build_wheels.yml)

<img align="right" width="320" src="https://www.aequilibrae.com/latest/assets/illustrations/flow-map-graphite.svg" alt="Illustrative flow map of a transport network, with thicker, lighter lines for higher volumes.">

AequilibraE is a fully featured, open-source Python library for transportation
modelling and the first comprehensive package of its kind for the Python
ecosystem. It is a product of [Outer Loop Consulting](https://www.outerloop.io)
and is released under an extremely permissive and business-friendly
[licence](https://github.com/AequilibraE/aequilibrae/blob/develop/LICENSE.TXT).

[Documentation](https://www.aequilibrae.com/latest/python/index.html) ·
[Installation guide](https://www.aequilibrae.com/latest/python/installation.html) ·
[Examples](https://www.aequilibrae.com/latest/python/examples/index.html) ·
[API reference](https://www.aequilibrae.com/latest/python/api/index.html) ·
[Developer guide](https://www.aequilibrae.com/latest/python/development/index.html)

## Using AequilibraE in your Python workflows

As general-purpose modelling software, AequilibraE imposes very little
underlying structure on models built upon it. You can use its core algorithms
without an AequilibraE project by building simple in-memory objects from
pandas DataFrames and NumPy arrays. This flexibility makes it particularly
useful where transport is one component of a larger planning or analytical
modelling pipeline.

For example, in an existing Python script or notebook, you can
[build a network in memory](https://www.aequilibrae.com/latest/python/examples/path_computation/graph_from_arbitrary_data.html),
calculate travel times between zones and pass the resulting NumPy array to
your own accessibility model.

You can also use AequilibraE as a modelling platform by keeping your networks,
demand matrices, scenarios and results in one project. To see how a proposed
road would affect traffic volumes, clone the base scenario, add the road and
rerun traffic assignment. You can then compare the two scenarios without
changing the base model.

AequilibraE uses open data formats everywhere. It stores tabular results in
SQLite databases and matrices in OpenMatrix (OMX) files.

AequilibraE's network is stored in SQLite/SpatiaLite, a widely supported open
format. Its editing capabilities are built into the data layer through a
series of spatial database triggers. This allows you to edit the network in
any GIS package supporting SpatiaLite, through a dedicated Python API or
directly from an SQL console while maintaining geographical consistency
between links and nodes, as well as data integrity and consistency with other
model tables.

## Modelling capabilities

AequilibraE provides full support for OMX matrices and makes its outputs,
particularly skim matrices, readily available for other modelling activities.
You can work with dense and sparse matrices in memory or in OMX files.
Trip distribution procedures include gravity models and iterative proportional
fitting (IPF).

AequilibraE includes multi-class user-equilibrium assignment with full support
for class-specific networks, value of time and generalised cost functions.
It offers a range of equilibration algorithms, including the method of
successive averages (MSA), the traditional Frank-Wolfe and the state-of-the-art
bi-conjugate Frank-Wolfe.
You can apply mode-specific turn restrictions and penalties in path finding,
skimming, traffic assignment and route choice.

AequilibraE's support for public transport includes a GTFS importer that can
map-match routes to the model network and an optimised version of the
traditional optimal strategies transit assignment algorithm. The data model
also provides full support for implementing other schedule-based assignments.

You can expect state-of-the-art computational performance and full
multithreading from all key algorithms in AequilibraE, from cache-optimised IPF
to path computation based on sophisticated data structures and cascading network
loading. These features ensure that AequilibraE performs on a par with the best
commercial packages currently available on the market.

## Installation

AequilibraE supports Python 3.11 to 3.14. We recommend **Python 3.12 or 3.13**.
Download Python from [python.org](https://www.python.org/downloads/) or install
it with [uv](https://docs.astral.sh/uv/guides/install-python/).

The [installation guide](https://www.aequilibrae.com/latest/python/installation.html)
covers SpatiaLite, platform-specific settings and hardware requirements.

**Upgrading from 1.x?** Back up your entire project and apply all migrations in
AequilibraE 1.7.2 before upgrading. Follow the [2.0 migration guide](https://www.aequilibrae.com/latest/python/migration-2.html)
and test the upgrade on a copy.

### Set up your operating system

You need SpatiaLite to work with AequilibraE projects. If you plan to
contribute to the library, follow the instructions for your operating system,
then skip to **Development**.

**Windows**

Use 64-bit Python from python.org or uv. Avoid the Microsoft Store version
because it cannot load SQLite extensions. AequilibraE downloads SpatiaLite
automatically if needed.

**macOS**

On macOS, pip builds AequilibraE from source, so you need a compiler that
supports OpenMP. Use [Homebrew](https://brew.sh/) to install LLVM and
SpatiaLite, then set the following environment variables in your shell:

```sh
brew install llvm libspatialite
export CC="$(brew --prefix llvm)/bin/clang"
export CXX="$(brew --prefix llvm)/bin/clang++"
export AEQ_SPATIALITE_DIR="$(brew --prefix)/lib"
```

**Linux**

Use your distribution's package manager to install the SpatiaLite extension
for SQLite. On Ubuntu or Debian, run:

```sh
sudo apt update
sudo apt install python3-venv libsqlite3-mod-spatialite libspatialite-dev
```

### Install the Python package

Create a virtual environment in your working directory using one of these commands:

|Python installation              |Command                       |
|---------------------------------|------------------------------|
|uv on any platform               |`uv venv --python 3.13 --seed`|
|Python from python.org on Windows|`py -m venv .venv`            |
|Python on macOS or Linux         |`python3 -m venv .venv`       |

The `--seed` option tells uv to include pip in the virtual environment.
Activate the environment with `.\.venv\Scripts\Activate.ps1` in PowerShell
or `source .venv/bin/activate` on macOS and Linux.

Install AequilibraE from PyPI in the active environment:

```sh
python -m pip install aequilibrae
```

To build networks from OpenStreetMap or Overture Maps, run
`python -m pip install "aequilibrae[create]"` instead.

### Try the Sioux Falls example

This example copies the bundled Sioux Falls project into a new `sioux_falls`
folder and lists its matrices. Run it from a directory where that folder
doesn't already exist.

```python
from aequilibrae.examples import create_example

with create_example("sioux_falls") as project:
    print(project.matrices.list())
```

Look for `demand.omx` in the output. See the
[Sioux Falls walkthrough](https://www.aequilibrae.com/latest/python/installation.html#open-the-sioux-falls-example)
for more detail, or use the demand matrix to
[run a traffic assignment](https://www.aequilibrae.com/latest/python/examples/traffic_assignment/forecasting.html).

## Development

AequilibraE's testing includes all major operating systems (Windows, Linux and
macOS) and all supported versions of Python. AequilibraE is also supported on
ARM-based cloud computing nodes, which can make cloud deployments substantially
less expensive.

Follow the operating system setup above, then install [Git](https://git-scm.com/downloads)
and [uv](https://docs.astral.sh/uv/getting-started/installation/). To build
AequilibraE from source, you also need a C++17 compiler with OpenMP support:

- **Windows:** Install [Build Tools for Visual Studio](https://learn.microsoft.com/en-us/cpp/build/building-on-the-command-line#download-and-install-the-tools)
  with the **Desktop development with C++** workload.
- **macOS:** Use the Homebrew LLVM compiler and shell settings above.
- **Linux:** Install GCC and G++. On Ubuntu or Debian, run `sudo apt install build-essential`.

Clone the repository and create a separate development environment:

```sh
git clone https://github.com/AequilibraE/aequilibrae.git
cd aequilibrae
uv venv --python 3.13
```

Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or
`source .venv/bin/activate` on macOS and Linux. From the repository root,
install the dependencies and let Spin build and test AequilibraE:

```sh
uv pip install -r pyproject.toml --extra create --group dev
spin build
spin test
```

Use `spin python` to work with the local build. See [Using Spin](https://www.aequilibrae.com/latest/python/development/index.html#using-spin)
for the test, lint and doctest commands.

## QGIS extras

Some common tools for transportation modelling are inherently visual and make
more sense within a GIS platform. The [QAequilibraE plugin](https://plugins.qgis.org/plugins/qaequilibrae/)
uses AequilibraE as a Python library and provides a graphical interface for
most AequilibraE procedures in QGIS.

These QGIS extras include a wide range of visualisation tools, such as flow
maps, desire lines, Delaunay lines, scenario comparison and matrix visualisation.
QAequilibraE is currently available in English, French and Portuguese. The team
continues to add more languages, another substantial point of difference from
commercial packages.

The plugin has its own development and release schedule, so new Python features
may appear in QGIS later. See the [QGIS documentation](https://www.aequilibrae.com/latest/qgis/index.html)
and the plugin's [GitHub repository](https://github.com/AequilibraE/qaequilibrae).
