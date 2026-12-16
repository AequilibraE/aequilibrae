"""Shared test infrastructure for TNTP validation tests."""

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest as pytest
from scipy.stats import linregress

from aequilibrae.matrix import AequilibraeMatrix, from_file
from aequilibrae.routing import Network
from aequilibrae.traffic import AssignmentResults, TrafficAssignment, TrafficClass
from aequilibrae.traffic.vdf import bpr

# pytest .\tests\aequilibrae\benchmarks\* -- benchmark

# python plot_benchmarks.py [--convergence] [--compare-flow] [--reports-dir PATH] [--x-axis {time,iterations}]

# $env:TNTP_ROOT="C:\Users\jake\src\aequilibrae\TransportationNetworks"

"""
The path to the repo "TransportationNetworks" must be set using the environment variable TNTP_ROOT.
Found at https://github.com/bstabler/TransportationNetworks

The output directory where the csv results files will be placed also needs to be set
using the environment variable BENCHMARK_REPORTS_DIR

e.g.
export TNTP_ROOT="../../TransportationNetworks"
export BENCHMARK_REPORTS_DIR="./tests/aequilibrae/benchmarks/_convergence_reports"

To run these tests, the argument --benchmark-only needs to be specified:
pytest ./tests/aequilibrae/benchmarks/* --benchmark-only

So these tests are skipped with:
pytest .

Use BENCHMARK_ITERATIONS and BENCHMARK_CORES to limit the work for a short run.

"""


METHODS = ["msa", "frank-wolfe", "cfw", "bfw"]
ITERATIONS = 1000
if "BENCHMARK_ITERATIONS" in os.environ:
    ITERATIONS = int(os.environ["BENCHMARK_ITERATIONS"])
    assert ITERATIONS > 0, "BENCHMARK_ITERATIONS must be above 0"
CORES = int(os.environ["BENCHMARK_CORES"]) if "BENCHMARK_CORES" in os.environ else None
RGAP_TARGET = 1e-15

R2_MINIMUM = 0.95
INTERCEPT_MINIMUM = 1e3

# HEAPS = ["4ary"]
HEAPS = AssignmentResults.get_heaps()


@pytest.fixture(scope="module")
def tntp_root():
    root = os.environ.get("TNTP_ROOT")
    if not root:
        raise RuntimeError("TNTP_ROOT env var must be set to run TNTP benchmark tests")
    return Path(root)


@pytest.fixture(scope="module")
def tntp_matrix(model_folder, model_stub):
    mat = load_tntp_matrix(model_folder, model_stub)
    yield mat


@pytest.fixture(scope="module")
def tntp_block_centroid_flows(model_folder, model_stub):
    header = parse_tntp_header(model_folder, model_stub)
    return header.get("FIRST THRU NODE", 2) > 1


@pytest.fixture(scope="module")
def tntp_network(model_folder, model_stub, tntp_matrix):
    return load_tntp_network(model_folder, model_stub, tntp_matrix.index)


@pytest.fixture(scope="module")
def tntp_reference(model_folder, model_stub):
    return load_known_results(model_folder, model_stub)


def parse_tntp_header(folder: Path, model_stub: str) -> dict:
    result = {}
    with open(folder / f"{model_stub}_net.tntp") as fh:
        for line in fh:
            line = line.strip()
            if line.startswith("<") and ">" in line:
                key, _, val = line[1:].partition(">")
                try:
                    result[key.strip()] = int(val.strip())
                except ValueError:
                    pass
            elif line.startswith("~"):
                break
    return result


def load_tntp_matrix(folder: Path, model_stub: str) -> AequilibraeMatrix:
    omx_name = folder / f"{model_stub}_trips.omx"
    if omx_name.exists():
        return from_file(omx_name)

    matfile = str(folder / f"{model_stub}_trips.tntp")
    with open(matfile, "r") as fh:
        all_rows = fh.read()
    blocks = all_rows.split("Origin")[1:]
    matrix = {}
    for k in range(len(blocks)):
        orig = blocks[k].split("\n")
        dests = orig[1:]
        orig = int(orig[0])
        destinations = {}
        for line in dests:
            split_line = line.split(";")
            pairs = [pair.split(":") for pair in split_line]
            for pair in pairs:
                if len(pair) != 2:
                    break
                destinations[int(pair[0])] = float(pair[1])  # strip whitespace
        matrix[orig] = destinations
    zones = max(matrix.keys())
    index = np.arange(zones) + 1
    mat_data = np.zeros((zones, zones))
    for i in range(zones):
        for j in range(zones):
            mat_data[i, j] = matrix[i + 1].get(j + 1, 0)

    mat = AequilibraeMatrix(index=index)
    mat["matrix"] = mat_data
    mat.save_as_omx(omx_name)
    return mat


def load_tntp_network(folder: Path, model_stub: str, centroids: np.ndarray) -> Network:
    net = pd.read_csv(folder / f"{model_stub}_net.tntp", skiprows=7, sep="\t")
    cols = [
        "init_node",
        "term_node",
        "free_flow_time",
        "capacity",
        "b",
        "power",
        "length",
    ]
    if "toll" in net.columns:
        cols.append("toll")
    network = net[cols].copy()
    new_cols = [
        "a_node",
        "b_node",
        "free_flow_time",
        "capacity",
        "b",
        "power",
        "length",
    ]
    if "toll" in net.columns:
        new_cols.append("toll")
    network.columns = new_cols
    network = network.assign(direction=1)
    network["link_id"] = network.index + 1
    network["free_flow_time"] = network["free_flow_time"].astype(np.float64)

    network.loc[network["power"] < 1, "power"] = 1
    network.loc[network["free_flow_time"] == 0, "free_flow_time"] = 0.01
    return Network(network, centroids=centroids)


def load_known_results(folder: Path, model_stub: str) -> pd.DataFrame:
    path = folder / f"{model_stub}_flow.tntp"
    with open(path) as fh:
        first_line = fh.readline().strip()
    skiprows = 8 if first_line.startswith("<") else 0
    df = pd.read_csv(path, skiprows=skiprows, sep=r"\s+", engine="python")
    df = df.loc[:, ~df.columns.str.strip().isin([";", ""])]
    df.columns = [c.strip() for c in df.columns]
    col_map = {}
    for c in df.columns:
        cl = c.lower()
        if cl in ("tail", "from"):
            col_map[c] = "a_node"
        elif cl in ("head", "to"):
            col_map[c] = "b_node"
        elif cl in ("volume",):
            col_map[c] = "TNTP Solution"
        elif cl in ("cost",):
            col_map[c] = "cost"
    df = df.rename(columns=col_map)
    return df[["a_node", "b_node", "TNTP Solution"]].dropna()


def assert_flow_regression(
    aeq_flows: np.ndarray,
    tntp_flows: np.ndarray,
    *,
    r2_limit: float = R2_MINIMUM,
    int_limit: float = INTERCEPT_MINIMUM,
):
    """Assert R² >= r2_limit and |intercept| <= int_limit."""
    aeq_flows = np.asarray(aeq_flows, dtype=np.float64)
    tntp_flows = np.asarray(tntp_flows, dtype=np.float64)
    reg = linregress(tntp_flows, aeq_flows)
    r2 = reg.rvalue**2
    assert r2 >= r2_limit, f"R²={r2:.6f} below threshold {r2_limit}"
    assert abs(reg.intercept) <= int_limit, f"intercept={reg.intercept:.4f} exceeds {int_limit}"


def save_convergence_report(trials: list[pd.DataFrame], model_name: str, algorithm: str, heap: str):
    """Save multi-trial convergence reports as a single CSV."""
    reports_dir = os.environ.get("BENCHMARK_REPORTS_DIR")
    if not reports_dir:
        raise RuntimeError("BENCHMARK_REPORTS_DIR env var must be set to write benchmark reports")
    benchmark_reports_dir = Path(reports_dir)
    benchmark_reports_dir.mkdir(parents=True, exist_ok=True)
    model_dir = benchmark_reports_dir / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    for i, report in enumerate(trials):
        out = report.copy()
        out["trial"] = i
        parts.append(out)
    combined = pd.concat(parts, ignore_index=True)
    combined["model"] = model_name
    combined["algorithm"] = algorithm
    combined["heap"] = heap
    combined.to_csv(model_dir / f"{model_name}_{heap}_{algorithm}.csv", index=False)


def save_flow_results_with_nodes(results_with_nodes: pd.DataFrame, model_name: str, algorithm: str, heap: str):
    """Save flow results."""
    reports_dir = os.environ.get("BENCHMARK_REPORTS_DIR")
    if not reports_dir:
        raise RuntimeError("BENCHMARK_REPORTS_DIR env var must be set to write benchmark reports")
    benchmark_reports_dir = Path(reports_dir)
    benchmark_reports_dir.mkdir(parents=True, exist_ok=True)
    model_dir = benchmark_reports_dir / model_name
    model_dir.mkdir(parents=True, exist_ok=True)

    results_with_nodes.to_parquet(model_dir / f"{model_name}_{heap}_{algorithm}_results_with_nodes.parquet")


def make_assignment(
    network: Network,
    matrix: AequilibraeMatrix,
    algorithm: str,
    *,
    block_centroid_flows: bool,
    heap: str = "4ary",
    select_links: dict[str, list[tuple[int, int]]] | None = None,
) -> TrafficAssignment:
    """Configure a clean TrafficAssignment per trial."""
    tc = TrafficClass(
        name="car",
        mode="c",
        cost="free_flow_time",
        demand=matrix,
        heap=heap,
        fixed_cost_field="toll" if "toll" in network.links else None,
        graph_options={"block_centroid_flows": block_centroid_flows},
        select_link_sets=select_links or {},
    )
    return TrafficAssignment(
        network=network,
        classes=[tc],
        vdf=bpr,
        algorithm=algorithm,
        time_field="free_flow_time",
        capacity_field="capacity",
        name_mapping={"alpha": "b", "beta": "power"},
    )


def run_validation(
    benchmark,
    network: Network,
    matrix,
    reference,
    stub,
    algorithm,
    *,
    block_centroid_flows: bool,
    heap: str = "4ary",
    known_pass=None,
    select_links: dict[str, list[tuple[int, int]]] | None = None,
):
    """Configure, run, bench and validate.

    known_pass: optional dict mapping algorithm -> {"r2": float, "intercept": float}
    with the best thresholds known to pass for that algorithm at full convergence.
    If the globally set R2_MINIMUM / INTERCEPT_MINIMUM are weaker, a warning is emitted
    and the looser (known) threshold is used for the assertion.
    """
    r2_limit = R2_MINIMUM
    int_limit = INTERCEPT_MINIMUM

    if known_pass and algorithm in known_pass:
        kp = known_pass[algorithm]
        kp_r2 = kp["r2"]
        kp_int = kp["intercept"]

        if R2_MINIMUM < kp_r2:
            warnings.warn(
                f"{stub}/{algorithm}: R² threshold {R2_MINIMUM} is weaker than "
                f"known passing {kp_r2}; using {R2_MINIMUM}",
                stacklevel=2,
            )
        else:
            r2_limit = min(R2_MINIMUM, kp_r2)

        if INTERCEPT_MINIMUM > kp_int:
            warnings.warn(
                f"{stub}/{algorithm}: intercept threshold {INTERCEPT_MINIMUM} is looser than "
                f"known passing {kp_int}; using {INTERCEPT_MINIMUM}",
                stacklevel=2,
            )
        else:
            int_limit = max(INTERCEPT_MINIMUM, kp_int)

    trials: list[pd.DataFrame] = []

    def _benchmarked():
        assig = make_assignment(
            network, matrix, algorithm, block_centroid_flows=block_centroid_flows, heap=heap, select_links=select_links
        )
        assig.execute(max_iterations=ITERATIONS, rgap=RGAP_TARGET, cores=CORES)
        trials.append(assig.report())
        return assig

    assig: TrafficAssignment = benchmark(_benchmarked)
    assert isinstance(assig, TrafficAssignment)

    link_lookup = network.links[["link_id", "a_node", "b_node"]].set_index("link_id")
    results_with_nodes = (
        assig.results()[["PCE_AB"]].join(link_lookup).merge(reference, on=["a_node", "b_node"], how="right")
    )
    assert len(results_with_nodes) > 0, "No matching links between assignment results and TNTP reference"

    report_stub = f"{stub}_select_link_{len(select_links)}" if select_links else stub
    save_flow_results_with_nodes(results_with_nodes, report_stub, algorithm, heap)

    save_convergence_report(trials, report_stub, algorithm, heap)

    assert_flow_regression(
        results_with_nodes["PCE_AB"].values,
        results_with_nodes["TNTP Solution"].values,
        r2_limit=r2_limit,
        int_limit=int_limit,
    )
