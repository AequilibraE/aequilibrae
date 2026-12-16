"""Select link from path files must match select link run during the assignment."""

import numpy as np
import pytest

from aequilibrae.traffic import PathFiles, TrafficAssignment, TrafficClass
from aequilibrae.traffic.vdf import bpr

SETS = {"sl_9_or_6": [(9, 1), (6, 1)], "just_3": [(3, 1)], "both_ways_20": [(20, 0)]}


@pytest.mark.parametrize("algorithm", ["msa", "frank-wolfe", "cfw", "bfw"])
def test_select_link_from_path_files(sioux_falls_single_class, tmp_path, algorithm):
    project = sioux_falls_single_class
    network = project.road.build_network()
    matrix = project.matrices.get_matrix("demand.omx", subset=["matrix"])

    def run(select_link_sets, path_files=None):
        traffic = TrafficClass(
            name="car",
            mode="c",
            cost="free_flow_time",
            demand=matrix,
            graph_options={"block_centroid_flows": False},
            select_link_sets=select_link_sets,
        )
        assignment = TrafficAssignment(
            network=network,
            classes=[traffic],
            vdf=bpr,
            time_field="free_flow_time",
            capacity_field="capacity",
            algorithm=algorithm,
            name_mapping={"alpha": "b", "beta": "power"},
        )
        assignment.execute(max_iterations=30, rgap=1e-10, cores=2, path_files=path_files)
        return assignment.class_results["car"]

    run({}, tmp_path / "paths.zip")
    reference = run(SETS)
    loads, od = PathFiles(tmp_path / "paths.zip", "car", matrix).select_link(SETS)

    zone = {z: i for i, z in enumerate(matrix.index)}
    for name in SETS:
        expected = reference.state.mapping.project_loads(np.asarray(reference.select_link_loading[name]))[:, 0]
        np.testing.assert_allclose(loads[f"{name}_matrix"], expected, rtol=1e-9, atol=1e-9)

        expected_od = reference.select_link_od.matrices[name]["matrix"].toarray()
        actual_od = np.zeros_like(expected_od)
        rows = od[name]
        actual_od[rows.origin.map(zone), rows.destination.map(zone)] = rows["matrix"]
        np.testing.assert_allclose(actual_od, expected_od, rtol=1e-9, atol=1e-9)
