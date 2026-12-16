"""Path files: assignment overhead, storage per class and iteration, and select-link query time, checked against
select link run during the assignment.

Each scenario runs in a fresh process, so its peak memory is its own:

- plain: the assignment without path files.
- files: the assignment with path files. The path file is also written after every iteration, untimed, to
  measure storage by class as the run goes on. Then select link from the final files, repeated.
- reference: the assignment with select link on, compared with the files' answers.

python benchmarking/path_files_benchmark.py chicago --tntp ../TransportationNetworks --iterations 100 --repeats 3
python benchmarking/path_files_benchmark.py arkansas --model-path D:/arkansas_model --iterations 50 --reference-sets 4
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import numpy as np
import psutil

sys.path.append(str(Path(__file__).resolve().parent.parent))
sys.path.append(str(Path(__file__).resolve().parent))

from aequilibrae.traffic import PathFiles, TrafficAssignment  # noqa: E402
from aequilibrae.traffic.assignment_context import AssignmentInputs  # noqa: E402
from aequilibrae.traffic.linear_approximation import LinearApproximation  # noqa: E402
from aequilibrae.traffic.path_files import PathFileWriter  # noqa: E402

SET_COUNTS = (1, 4, 16)
QUERY_REPEATS = 5
EXCEPTIONS = ("exception_offsets", "exception_states", "exception_ranks", "exception_bits")
MB = 2**20


def chicago(args):
    from tests.aequilibrae.benchmarks.conftest import (
        load_tntp_matrix,
        load_tntp_network,
        make_assignment,
        parse_tntp_header,
    )

    folder = Path(args.tntp) / "chicago-regional"
    matrix = load_tntp_matrix(folder, "ChicagoRegional")
    network = load_tntp_network(folder, "ChicagoRegional", matrix.index)
    block = parse_tntp_header(folder, "ChicagoRegional").get("FIRST THRU NODE", 2) > 1
    return make_assignment(network, matrix, "bfw", block_centroid_flows=block)


def arkansas(args):
    """2010 AM: cars (16 purpose cores) and trucks (2 cores).

    2.0 cannot open this project's schema, so links and centroids are read straight from the database, read-only.
    """
    import sqlite3

    import pandas as pd

    from aequilibrae.matrix import from_dict, from_file
    from aequilibrae.routing import Network
    from aequilibrae.traffic import TrafficClass
    from aequilibrae.traffic.vdf import bpr

    model = Path(args.model_path)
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
    for field, value in {"alpha": 0.15, "beta": 4.0, "hov1tollcost": 0, "httollcost": 0}.items():
        for column in (field, field + "_ab", field + "_ba"):
            if column in links:
                links[column] = links[column].fillna(value)
    for field, value in {"am_assncap_10": 1.0, "tt_am_10": 0.001}.items():
        for column in (field, field + "_ab", field + "_ba"):
            if column in links:
                links.loc[links.a_node == links.b_node, column] = value

    network = Network(links, modes=["c", "T"], centroids=centroids)
    raw = from_file(model / "matrices" / "AM.omx")
    trucks = ["COMMTRK", "HTRK"]
    cars = [name for name in raw if name not in trucks + ["AUTO"]]  # AUTO is the sum of the car purposes

    def matrix(names):
        return from_dict({name: raw[name].astype(np.float64) for name in names}, raw.index)

    car = TrafficClass(
        name="car", mode="c", cost="tt_am_10", demand=matrix(cars), vot=0.2, fixed_cost_field="hov1tollcost"
    )
    truck = TrafficClass(
        name="truck",
        mode="T",
        cost="tt_am_10",
        demand=matrix(trucks),
        pce=2.0,
        vot=0.4,
        fixed_cost_field="httollcost",
    )
    return TrafficAssignment(
        network=network,
        classes=[car, truck],
        vdf=bpr,
        time_field="tt_am_10",
        capacity_field="am_assncap_10",
        name_mapping={"alpha": "alpha", "beta": "beta"},
        algorithm="bfw",
    )


class TimedDriver:
    """Time each AoN of one class; everything else goes to the driver."""

    def __init__(self, driver, times):
        self._driver = driver
        self._times = times

    def run(self, out):
        start = time.perf_counter()
        result = self._driver.run(out)
        self._times.append(time.perf_counter() - start)
        return result

    def __getattr__(self, name):
        return getattr(self._driver, name)


def instrument(snapshot_folder=None):
    """Record AoN times per class, iteration ends and file writes; optionally snapshot storage after each iteration."""
    record = {"aon": [], "iteration_ends": [], "saves": [], "storage": [], "untimed": 0.0}

    init = AssignmentInputs.__init__

    def timed_init(self, *args, **kwargs):
        init(self, *args, **kwargs)
        record["aon"].append([])
        self.driver = TimedDriver(self.driver, record["aon"][-1])

    save = PathFileWriter.save

    def timed_save(self, weights, path=None):
        start = time.perf_counter()
        save(self, weights, path)
        if path is None:
            record["saves"].append(time.perf_counter() - start)

    report = LinearApproximation._append_convergence_report

    def timed_report(self, terminal=False):
        report(self, terminal)
        record["iteration_ends"].append(time.perf_counter() - record["untimed"])
        if snapshot_folder is None or terminal or self.path_writer is None:
            return
        start = time.perf_counter()
        weights = self._weights["result"][1 : self.iter + 1]
        path = snapshot_folder / "paths.zip"
        self.path_writer.save(weights, path)
        for name, (prepared_class, inputs) in self.path_writer.classes.items():
            trees = inputs.driver.trees
            zones = len(prepared_class.configuration.demand.index)
            # The archive keeps a base byte per zone and state, and per exception a state, a rank and its bits.
            memory = zones * inputs.routing.node_count + trees.exceptions * (5 + 8 * -(-trees.iterations // 64))
            row = {"class": name, "iteration": self.iter, "live": int((weights > 0).sum())}
            row.update(exception_count=trees.exceptions, memory=memory, **file_sizes(path, name))
            record["storage"].append(row)
        record["untimed"] += time.perf_counter() - start

    AssignmentInputs.__init__ = timed_init
    PathFileWriter.save = timed_save
    LinearApproximation._append_convergence_report = timed_report
    return record


def file_sizes(path, name):
    """Bytes of one class in a path file: base trees, exceptions, everything else, and the total."""
    with zipfile.ZipFile(path) as archive:
        sizes = {
            Path(item.filename).stem: item.compress_size
            for item in archive.infolist()
            if item.filename.startswith(f"{name}/")
        }
    total = sum(sizes.values())
    base = sizes.pop("base")
    exceptions = sum(sizes.pop(key) for key in EXCEPTIONS)
    return {"base": base, "exceptions": exceptions, "other": sum(sizes.values()), "total": total}


def busy_links(assignment, count, seed=902):
    """Directed links among the first class's busiest tenth, as (link_id, direction)."""
    state = assignment._class_states[0]
    mapping = state.graph.mapping
    flows = np.asarray(state.results.compact_link_loads).sum(axis=1)
    busy = np.flatnonzero(flows > np.quantile(flows, 0.9))
    picked = np.random.default_rng(seed).choice(busy, count, replace=False)
    first = mapping.expansion_links[mapping.expansion_offsets[picked]]
    return [(int(mapping.network.link_ids[x]), int(mapping.network.directions[x])) for x in first]


def run_scenario(args, output):
    assignment = chicago(args) if args.model == "chicago" else arkansas(args)
    run = {"max_iterations": args.iterations, "rgap": 1e-12, "cores": args.cores, "log_specification": False}
    paths = output / f"paths_{args.repeat}.zip"
    snapshots = Path(tempfile.mkdtemp(prefix="snapshots_", dir=output)) if args.scenario == "files" else None
    record = instrument(snapshots)
    process = psutil.Process()
    result = {"scenario": args.scenario, "repeat": args.repeat, "memory_before": process.memory_info().rss}
    result["cpu_load_before"] = psutil.cpu_percent(interval=3)

    if args.scenario == "reference":
        links = json.loads((output / "links.json").read_text())[: args.reference_sets]
        sets = {f"set_{i}": [tuple(link)] for i, link in enumerate(links)}
        assignment.classes = tuple(replace(c, select_link_sets=sets) for c in assignment.classes)

    start = time.perf_counter()
    assignment.execute(path_files=paths if args.scenario == "files" else None, **run)
    result["seconds"] = time.perf_counter() - start - record["untimed"]
    memory = process.memory_info()
    result["peak_memory"] = getattr(memory, "peak_wset", memory.rss)
    result["iteration_seconds"] = np.diff([start, *record["iteration_ends"]]).tolist()
    result["aon"] = [times for times in record["aon"] if times]
    result.update(saves=record["saves"], storage=record["storage"])
    states = assignment._class_states
    result["classes"] = [state._id for state in states]
    result["live"] = int((assignment.assignment.aon_weights > 0).sum())
    result["shape"] = {
        state._id: {"zones": len(state.configuration.demand.index), "links": state.graph.mapping.link_count}
        for state in states
    }

    if args.scenario == "files":
        shutil.rmtree(snapshots)
        if args.repeat == 0:
            (output / "links.json").write_text(json.dumps(busy_links(assignment, max(SET_COUNTS))))
        result["final"] = {state._id: file_sizes(paths, state._id) for state in states}
        result["file"] = paths.stat().st_size
        result["queries"] = queries(states, paths, json.loads((output / "links.json").read_text()))
        if args.repeat:
            paths.unlink()
    if args.scenario == "reference":
        result["differences"] = differences(states, output / "paths_0.zip", sets)
    (output / f"{args.scenario}_{args.repeat}.json").write_text(json.dumps(result))


def queries(states, path, links):
    """Open each class with its demand, then select link for 1, 4 and 16 sets, repeated."""
    result = {}
    for state in states:
        start = time.perf_counter()
        files = PathFiles(path, state._id, state.configuration.demand)
        timing = {"open": time.perf_counter() - start, "states": files.arrays["base"].shape[1]}
        for count in SET_COUNTS:
            sets = {f"set_{i}": [tuple(link)] for i, link in enumerate(links[:count])}
            seconds = []
            for _ in range(QUERY_REPEATS):
                start = time.perf_counter()
                files.select_link(sets)
                seconds.append(time.perf_counter() - start)
            timing[str(count)] = seconds
        result[state._id] = timing
    return result


def differences(states, path, sets):
    """Largest relative difference per class between in-assignment select link and the path file's answer."""
    result = {}
    for state in states:
        files = PathFiles(path, state._id, state.configuration.demand)
        loads, od = files.select_link(sets)
        zone = {z: i for i, z in enumerate(files.arrays["zones"])}
        results = state.results
        load_error = od_error = 0.0
        for name in sets:
            projected = results.state.mapping.project_loads(np.asarray(results.select_link_loading[name]))
            for field_index, field in enumerate(files.fields):
                expected = projected[:, field_index]
                scale = max(np.abs(expected).max(), 1e-12)
                load_error = max(load_error, np.abs(loads[f"{name}_{field}"].to_numpy() - expected).max() / scale)
                expected_od = results.select_link_od.matrices[name][field].toarray()
                actual_od = np.zeros_like(expected_od)
                rows = od[name]
                actual_od[rows.origin.map(zone), rows.destination.map(zone)] = rows[field]
                scale = max(np.abs(expected_od).max(), 1e-12)
                od_error = max(od_error, np.abs(actual_od - expected_od).max() / scale)
        result[state._id] = {"loads": load_error, "od": od_error}
    return result


def summary(args, output):
    runs = {p.stem: json.loads(p.read_text()) for p in sorted(output.glob("*_*.json"))}
    plain = [r for r in runs.values() if r["scenario"] == "plain"]
    files = [r for r in runs.values() if r["scenario"] == "files"]
    reference = runs.get("reference_0")
    first = files[0]
    classes = first["classes"]
    shape = ", ".join(f"{c} {s['zones']} zones and {s['links']} compact links" for c, s in first["shape"].items())
    lines = [
        f"# Path files on {args.model}: BFW, {args.iterations} iterations, {args.cores} threads",
        "",
        f"{shape}. Runs: {len(plain)} without path files, {len(files)} with, each in its own process.",
        "",
        "CPU load before each run (%): " + ", ".join(f"{n} {r['cpu_load_before']:.0f}" for n, r in runs.items()),
        "",
        "## Assignment",
        "",
        "| | total s (median, min-max) | iteration s (median) | "
        + " | ".join(f"AoN {c} s (median)" for c in classes)
        + " | peak memory GB |",
        "|---|---|---|" + "---|" * len(classes) + "---|",
    ]

    def row(label, group):
        totals = [r["seconds"] for r in group]
        iterations = np.concatenate([r["iteration_seconds"] for r in group])
        aon = [np.median(np.concatenate([r["aon"][i] for r in group])) for i in range(len(classes))]
        peak = max(r["peak_memory"] for r in group) / 2**30
        return (
            f"| {label} | {np.median(totals):.1f} ({min(totals):.1f}-{max(totals):.1f}) | "
            f"{np.median(iterations):.3f} | " + " | ".join(f"{a:.3f}" for a in aon) + f" | {peak:.1f} |"
        )

    lines.append(row("no path files", plain))
    lines.append(row("path files", files))
    if reference:
        lines.append(row(f"select link during assignment, {args.reference_sets} sets", [reference]))
    saves = [seconds for r in files for seconds in r["saves"]]
    lines += [
        "",
        f"Writing the path file after the run (median s): {np.median(saves):.2f}",
        "",
        "## Storage by class (final file)",
        "",
        f"One file for all classes: {first['file'] / MB:.1f} MB. "
        f"{first['live']} of {args.iterations} iterations have non-zero weight and are kept.",
        "",
        "| class | base trees MB | exceptions MB | other MB | total MB | KB per kept iteration |",
        "|---|---|---|---|---|---|",
    ]
    for c in classes:
        size = first["final"][c]
        lines.append(
            f"| {c} | {size['base'] / MB:.1f} | {size['exceptions'] / MB:.1f} | {size['other'] / MB:.1f} | "
            f"{size['total'] / MB:.1f} | {size['total'] / 1024 / first['live']:.0f} |"
        )

    storage = first["storage"]
    keys = ("iteration", "class", "live", "exception_count", "memory", "base", "exceptions", "other", "total")
    csv = [",".join(keys)] + [",".join(str(s[k]) for k in keys) for s in storage]
    (output / "storage_by_iteration.csv").write_text("\n".join(csv))
    step = max(1, args.iterations // 10)
    last = max(s["iteration"] for s in storage)
    shown = sorted({s["iteration"] for s in storage if s["iteration"] % step == 0 or s["iteration"] <= 2} | {last})
    lines += [
        "",
        "## Storage by iteration",
        "",
        "Each class's share of the file if the run stopped after each iteration, and the merged trees held in memory "
        "meanwhile.",
        "",
        "| after iteration | kept iterations | "
        + " | ".join(f"{c} in file MB | {c} exceptions (k) | {c} in memory MB" for c in classes)
        + " |",
        "|---|---|" + "---|---|---|" * len(classes),
    ]
    for iteration in shown:
        by_class = {s["class"]: s for s in storage if s["iteration"] == iteration}
        cells = [
            f"{by_class[c]['total'] / MB:.1f} | {by_class[c]['exception_count'] / 1e3:.0f} | "
            f"{by_class[c]['memory'] / MB:.0f}"
            for c in classes
        ]
        lines.append(f"| {iteration} | {by_class[classes[0]]['live']} | " + " | ".join(cells) + " |")

    lines += [
        "",
        f"## Select link from path files (median of {QUERY_REPEATS} x {len(files)} runs, minimum in brackets)",
        "",
        "| class | open with demand s | " + " | ".join(f"{n} set(s) s" for n in SET_COUNTS) + " |",
        "|---|---|" + "---|" * len(SET_COUNTS),
    ]
    for c in classes:
        timing = [r["queries"][c] for r in files]
        cells = []
        for n in SET_COUNTS:
            seconds = np.concatenate([t[str(n)] for t in timing])
            cells.append(f"{np.median(seconds):.2f} ({seconds.min():.2f})")
        lines.append(f"| {c} | {np.median([t['open'] for t in timing]):.2f} | " + " | ".join(cells) + " |")

    if reference:
        lines += ["", f"## Agreement with select link during the assignment ({args.reference_sets} sets)", ""]
        for c, error in reference["differences"].items():
            lines.append(f"- {c}: largest relative difference, loads {error['loads']:.1e}, OD {error['od']:.1e}")

    text = "\n".join(lines)
    (output / "summary.md").write_text(text)
    print(text)


def main():
    parser = ArgumentParser()
    parser.add_argument("model", choices=["chicago", "arkansas"])
    parser.add_argument("--tntp", default="../TransportationNetworks")
    parser.add_argument("--model-path", dest="model_path", default="D:/arkansas_model")
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--cores", type=int, default=os.cpu_count())
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--reference-sets", dest="reference_sets", type=int, choices=SET_COUNTS, default=16)
    parser.add_argument("--output", default=None)
    parser.add_argument("--scenario", choices=["plain", "files", "reference"])
    parser.add_argument("--repeat", type=int, default=0)
    args = parser.parse_args()
    output = Path(args.output or tempfile.mkdtemp(prefix=f"path_files_{args.model}_"))
    output.mkdir(parents=True, exist_ok=True)

    if args.scenario:
        run_scenario(args, output)
        return

    command = [sys.executable, __file__, *sys.argv[1:], "--output", str(output)]
    plan = [(s, r) for r in range(args.repeats) for s in ("files", "plain")] + [("reference", 0)]
    for scenario, repeat in plan:
        print(f"{time.strftime('%H:%M:%S')} {scenario} {repeat}", flush=True)
        subprocess.run([*command, "--scenario", scenario, "--repeat", str(repeat)], check=True)
    summary(args, output)
    print(f"\nResults in {output}")


if __name__ == "__main__":
    main()
