"""Path files: assignment overhead, file size and select-link query time, checked against in-assignment select link.

python benchmarking/path_files_benchmark.py chicago --tntp ../TransportationNetworks --iterations 100
python benchmarking/path_files_benchmark.py arkansas --model D:/arkansas_model --iterations 50
"""

import copy
import os
import sys
import tempfile
import time
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))
sys.path.append(str(Path(__file__).resolve().parent))

from aequilibrae.traffic import PathFiles, TrafficAssignment  # noqa: E402
from aequilibrae.traffic import path_files as path_files_module  # noqa: E402

SET_COUNTS = (1, 4, 16)


def chicago(tntp):
    from tests.aequilibrae.benchmarks.conftest import (
        load_tntp_matrix,
        load_tntp_network,
        make_assignment,
        parse_tntp_header,
    )

    folder = Path(tntp) / "chicago-regional"
    matrix = load_tntp_matrix(folder, "ChicagoRegional")
    network = load_tntp_network(folder, "ChicagoRegional", matrix.index)
    block = parse_tntp_header(folder, "ChicagoRegional").get("FIRST THRU NODE", 2) > 1
    return make_assignment(network, matrix, "bfw", block_centroid_flows=block)


def arkansas(model):
    """The 2010 AM car network, read straight from the database: 2.0 cannot open this project's schema."""
    import sqlite3

    import pandas as pd

    from aequilibrae.matrix import from_dict, from_file
    from aequilibrae.routing import Network
    from aequilibrae.traffic import TrafficClass
    from aequilibrae.traffic.vdf import bpr

    model = Path(model)
    with sqlite3.connect(f"file:{model / 'project_database.sqlite'}?mode=ro", uri=True) as conn:
        columns = [c[1] for c in conn.execute("pragma table_info(links)") if c[1] not in ("ogc_fid", "geometry")]
        links = pd.read_sql(f"select {','.join(columns)} from links", conn).fillna(value=np.nan)
        centroids = pd.read_sql("select node_id from nodes where is_centroid=1 order by node_id", conn).node_id
    centroids = centroids[~centroids.isin([4701, 4702, 4703])].to_numpy()
    excluded = (
        links.exclusionset.isin(["PassengerOnly", "HOV2", "HOV3"])
        | (links.builtyear > 2010)
        | (links.removedyear < 2010)
        | (links.mode_code < 10)
        | (links.mode_code > 11)
    )
    links = links.loc[~excluded].copy()
    for field, value in {"alpha": 0.15, "beta": 4.0, "hov1tollcost": 0}.items():
        for column in (field, field + "_ab", field + "_ba"):
            if column in links:
                links[column] = links[column].fillna(value)
    for field, value in {"am_assncap_10": 1.0, "tt_am_10": 0.001}.items():
        for column in (field, field + "_ab", field + "_ba"):
            if column in links:
                links.loc[links.a_node == links.b_node, column] = value

    network = Network(links, modes=["c"], centroids=centroids)
    raw = from_file(model / "matrices" / "AM.omx")
    demand = from_dict({name: raw[name].astype(np.float64) for name in raw}, raw.index)
    del raw
    car = TrafficClass(name="car", mode="c", cost="tt_am_10", demand=demand, vot=0.2, fixed_cost_field="hov1tollcost")
    return TrafficAssignment(
        network=network,
        classes=[car],
        vdf=bpr,
        time_field="tt_am_10",
        capacity_field="am_assncap_10",
        name_mapping={"alpha": "alpha", "beta": "beta"},
        algorithm="bfw",
    )


def busy_links(assignment, count, seed=902):
    """Directed links among the busiest tenth, as (link_id, direction)."""
    state = assignment._class_states[0]
    mapping = state.graph.mapping
    flows = np.asarray(state.results.compact_link_loads).sum(axis=1)
    busy = np.flatnonzero(flows > np.quantile(flows, 0.9))
    picked = np.random.default_rng(seed).choice(busy, count, replace=False)
    first = mapping.expansion_links[mapping.expansion_offsets[picked]]
    return [(int(mapping.network.link_ids[x]), int(mapping.network.directions[x])) for x in first]


def timed(label, function, *args, **kwargs):
    start = time.perf_counter()
    result = function(*args, **kwargs)
    print(f"{label:52s} {time.perf_counter() - start:9.2f} s", flush=True)
    return result


def main():
    parser = ArgumentParser()
    parser.add_argument("model", choices=["chicago", "arkansas"])
    parser.add_argument("--tntp", default="../TransportationNetworks")
    parser.add_argument("--model-path", dest="model_path", default="D:/arkansas_model")
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--cores", type=int, default=os.cpu_count())
    parser.add_argument("--reference-sets", dest="reference_sets", type=int, choices=SET_COUNTS, default=16)
    args = parser.parse_args()

    assignment = chicago(args.tntp) if args.model == "chicago" else arkansas(args.model_path)
    run = {"max_iterations": args.iterations, "rgap": 1e-12, "cores": args.cores, "log_specification": False}
    folder = Path(tempfile.mkdtemp(prefix="path_files_"))

    finish = path_files_module.PathFileWriter.finish

    def timed_finish(self, weights):
        timed("  of which merging iterations into the file", finish, self, weights)

    path_files_module.PathFileWriter.finish = timed_finish

    timed(f"BFW {args.iterations} iterations, no path files", assignment.execute, **run)
    timed(f"BFW {args.iterations} iterations, with path files", assignment.execute, path_files=folder, **run)
    links = busy_links(assignment, max(SET_COUNTS))
    weights = assignment.assignment.aon_weights
    file = next(folder.glob("*.npz"))
    print(f"iterations with non-zero weight: {int((weights > 0).sum())} of {weights.size}")
    print(f"path file size: {file.stat().st_size / 2**20:.1f} MB")

    files = timed("open path file with its demand", PathFiles, file, assignment.classes[0].demand)
    state = assignment._class_states[0]
    print(
        f"zones {files.arrays['base'].shape[0]}, compact nodes {files.arrays['base'].shape[1]}, "
        f"compact links {state.graph.mapping.link_count}, exceptions {files.arrays['exception_states'].size}"
    )
    answers = {}
    for count in SET_COUNTS:
        sets = {f"set_{i}": [link] for i, link in enumerate(links[:count])}
        answers[count] = timed(f"select link from path files, {count} set(s)", files.select_link, sets)

    sets = {f"set_{i}": [link] for i, link in enumerate(links[: args.reference_sets])}
    reference = copy.copy(assignment)
    reference.classes = (replace(assignment.classes[0], select_link_sets=sets),)
    timed(f"BFW {args.iterations} iterations, {len(sets)} sets in-assignment", reference.execute, **run)

    results = reference._class_states[0].results
    loads, od = answers[args.reference_sets]
    zone = {z: i for i, z in enumerate(files.arrays["zones"])}
    load_error = od_error = 0.0
    for name in sets:
        for field_index, field in enumerate(files.fields):
            projected = results.state.mapping.project_loads(np.asarray(results.select_link_loading[name]))
            expected = projected[:, field_index]
            scale = max(np.abs(expected).max(), 1e-12)
            load_error = max(load_error, np.abs(loads[f"{name}_{field}"].to_numpy() - expected).max() / scale)
            expected_od = results.select_link_od.matrices[name][field].toarray()
            actual_od = np.zeros_like(expected_od)
            rows = od[name]
            actual_od[rows.origin.map(zone), rows.destination.map(zone)] = rows[field]
            od_error = max(od_error, np.abs(actual_od - expected_od).max() / max(np.abs(expected_od).max(), 1e-12))
    print(f"max relative difference to in-assignment select link: loads {load_error:.1e}, OD {od_error:.1e}")


if __name__ == "__main__":
    main()
