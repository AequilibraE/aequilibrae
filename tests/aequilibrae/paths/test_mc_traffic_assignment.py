import pytest

from aequilibrae.traffic import TrafficAssignment, TrafficClass
from aequilibrae.traffic.vdf import bpr


@pytest.fixture(scope="function")
def assignment_setup(sioux_falls_example):
    classes = []
    for name, mode, core, pce in (
        ("car", "c", "car", 1.0),
        ("truck", "T", "trucks", 2.5),
        ("motorcycle", "M", "motorcycle", 0.2),
    ):
        matrix = sioux_falls_example.matrices.get_matrix("demand_mc.omx", subset=[core])
        classes.append(
            TrafficClass(
                name=name,
                mode=mode,
                cost="free_flow_time",
                demand=matrix,
                pce=pce,
                skimming=["free_flow_time", "distance"],
                graph_options={"block_centroid_flows": False},
            )
        )
    yield TrafficAssignment(
        network=sioux_falls_example.road.build_network(),
        classes=classes,
        time_field="free_flow_time",
        capacity_field="capacity",
        vdf=bpr,
        name_mapping={"alpha": "b", "beta": "power"},
        algorithm="bfw",
        project=sioux_falls_example,
    )


def test_execute_and_save_results(assignment_setup):
    assignment = assignment_setup
    assignment.execute(max_iterations=20, cores=1)
    assert set(assignment.class_results) == {"car", "truck", "motorcycle"}

    project = assignment.project
    requested_table = "save_to_database"
    skim_base_name = "my_skims"

    original_result = assignment.save_results(requested_table)
    original_skims = assignment.save_skims(skim_base_name, which_ones="all")

    repeat_result = assignment.save_results(requested_table)
    repeat_skims = assignment.save_skims(skim_base_name, which_ones="all")

    assert original_result.table_name == requested_table
    assert repeat_result.table_name != requested_table
    assert project.results.table_exists(original_result.table_name)
    assert project.results.table_exists(repeat_result.table_name)

    assert set(original_skims) == {"my_skims_car.omx", "my_skims_truck.omx", "my_skims_motorcycle.omx"}
    assert len(repeat_skims) == len(original_skims)
    assert len(set(repeat_skims)) == len(repeat_skims)
    assert set(repeat_skims).isdisjoint(original_skims)

    for file_name in original_skims + repeat_skims:
        assert project.matrices.file_exists(file_name)
