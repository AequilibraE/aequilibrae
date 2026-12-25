"""Tests of the transit graph and assignment built from small synthetic feeds."""

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import box

from aequilibrae.matrix import AequilibraeMatrix
from aequilibrae.transit import TransitAssignment, TransitClass
from aequilibrae.transit.transit_graph_builder import TransitGraphBuilder

from .synthetic_gtfs import add_stop, add_trip, add_trips, base_tables, hms, import_feed

LAT, LON, STEP = -29.95, -71.33, 0.02
HOUR = 3600


def line_feed(stops="ABCD") -> dict:
    """Return a feed with its stops about 2 km apart, from west to east."""
    tables = base_tables()
    for i, stop in enumerate(stops):
        add_stop(tables, stop, LAT, LON + i * STEP)
    return tables


def stop_zones(zone_ids) -> gpd.GeoDataFrame:
    """Return a square zone around each stop of ``line_feed``, from west to east."""
    half = STEP / 2
    squares = [box(LON + i * STEP - half, LAT - half, LON + i * STEP + half, LAT + half) for i in range(len(zone_ids))]
    return gpd.GeoDataFrame({"zone_id": list(zone_ids)}, geometry=squares, crs="EPSG:4326")


def build_graph(project, zones, start=6 * HOUR, end=10 * HOUR, **kwargs) -> TransitGraphBuilder:
    project.tables.periods.new_period(2, start, end, "test")
    builder = TransitGraphBuilder(project, 2, with_walking_edges=False, **kwargs)
    builder.add_zones(zones)
    builder.create_graph()
    return builder


def line_headways(builder) -> dict[str, float]:
    """Return the headway in seconds of each route, from the frequency of its boarding edges."""
    boarding = builder.edges[builder.edges.link_type == "boarding"]
    routes = boarding.line_id.str.rsplit("_", n=1).str[0]
    frequencies = boarding.freq.groupby(routes)
    assert (frequencies.nunique() == 1).all()
    return (1 / frequencies.first()).to_dict()


def assignment(graph, matrix) -> TransitAssignment:
    assig = TransitAssignment()
    assig.add_class(TransitClass(name="pt", graph=graph, matrix=matrix))
    assig.set_time_field("trav_time")
    assig.set_frequency_field("freq")
    assig.set_algorithm("os")
    return assig


def test_headway_where_frequency_windows_meet(empty_project, tmp_path):
    """Test that the short gap between the last trip of a window and the first of the next is not the headway."""
    tables = line_feed()
    # Both windows run every 7199 s, so trips leave at 06:00:00, 07:59:59, 09:59:58 and then at 10:00:00
    windows = {"early": (6 * HOUR, 10 * HOUR), "late": (10 * HOUR, 14 * HOUR)}
    tables["frequencies.txt"] = []
    for trip, (start, end) in windows.items():
        # Vehicles arrive 15 s before leaving, so the trip at 10:00:00 has an event before the end of the period
        times = [start + 600 * i for i in range(4)]
        add_trip(tables, "R", trip, [(stop, t - 15, t) for stop, t in zip("ABCD", times, strict=True)])
        row = {"trip_id": trip, "start_time": hms(start), "end_time": hms(end), "headway_secs": 7199}
        tables["frequencies.txt"].append(row)
    import_feed(empty_project, tables, tmp_path / "feed.zip")

    builder = build_graph(empty_project, stop_zones([1, 2, 3, 4]))
    assert line_headways(builder) == {"R": pytest.approx(4 * HOUR / 3)}


@pytest.mark.parametrize(
    "departures, headway",
    [
        pytest.param([6 * HOUR + 600 * i for i in range(24)], 600, id="regular"),
        pytest.param([6 * HOUR, 6 * HOUR + 60, 8 * HOUR, 9 * HOUR], HOUR, id="irregular"),
        pytest.param([7 * HOUR, 7 * HOUR, 9 * HOUR, 9 * HOUR], 2 * HOUR, id="simultaneous departures"),
        pytest.param([8 * HOUR], 4 * HOUR, id="single trip"),
        pytest.param([6 * HOUR - 600, 7 * HOUR, 8 * HOUR, 10 * HOUR], 2 * HOUR, id="departures outside the period"),
        pytest.param([6 * HOUR - 600], 4 * HOUR, id="only a trip under way when the period starts"),
    ],
)
def test_headway_is_the_period_over_its_departures(empty_project, tmp_path, departures, headway):
    tables = line_feed()
    add_trips(tables, "R", list("ABCD"), [10, 10, 10], departures)
    import_feed(empty_project, tables, tmp_path / "feed.zip")

    builder = build_graph(empty_project, stop_zones([1, 2, 3, 4]))
    assert line_headways(builder) == {"R": pytest.approx(headway)}


def test_headway_when_a_trip_overtakes_another(empty_project, tmp_path):
    """Test that arrivals out of departure order do not make a frequency infinite."""
    tables = line_feed()
    add_trips(tables, "R", list("ABCD"), [30, 30, 30], [6 * HOUR])
    add_trip(tables, "R", "fast", [(s, t, t) for s, t in zip("ABCD", range(22200, 23000, 200), strict=True)])
    import_feed(empty_project, tables, tmp_path / "feed.zip")

    builder = build_graph(empty_project, stop_zones([1, 2, 3, 4]))
    assert line_headways(builder) == {"R": pytest.approx(2 * HOUR)}


def test_headways_of_patterns_do_not_mix(empty_project, tmp_path):
    """Test the schedule of issue #915, where a pattern got a negative headway from the pattern before it."""
    tables = line_feed()
    # Only the first stop of the late pattern falls within the period
    add_trips(tables, "late", list("AB"), [20], [3000, 3300])
    add_trips(tables, "R", list("CD"), [100 / 60], [600, 1200])
    import_feed(empty_project, tables, tmp_path / "feed.zip")

    builder = build_graph(empty_project, stop_zones([1, 2, 3, 4]), start=0, end=HOUR)
    assert line_headways(builder) == {"late": pytest.approx(HOUR / 2), "R": pytest.approx(HOUR / 2)}


def check_demand_is_loaded_at_its_zones(builder, origin_zone, destination_zone):
    """Assign demand from the first stop of a line to its third, and check the loads and the skims."""
    graph = builder.to_transit_graph()
    graph.set_skimming_fields(["boardings", "on_board_trav_time"])
    matrix = AequilibraeMatrix(index=graph.centroids, index_name="zones")
    matrix["pt"] = np.zeros((4, 4))
    origin, destination = (np.flatnonzero(matrix.index == zone)[0] for zone in (origin_zone, destination_zone))
    matrix["pt"][origin, destination] = 100.0
    assig = assignment(graph, matrix)
    assig.execute()

    loads = builder.edges.set_index("link_id").join(assig.results())
    on_board = loads[loads.link_type == "on-board"].set_index("line_seg_idx").pt_volume.sort_index()
    np.testing.assert_allclose(on_board, [100, 100, 0], atol=1e-6)

    skims = assig.get_skim_results()["pt"]
    assert skims["boardings"][origin, destination] == pytest.approx(1)
    assert skims["on_board_trav_time"][origin, destination] == pytest.approx(30 * 60)


@pytest.mark.parametrize("zone_ids", [[1, 2, 3, 4], [4, 3, 2, 1], [30, 7, 12, 5]], ids=str)
@pytest.mark.parametrize("blocking", [False, True], ids=["open centroids", "blocked centroids"])
def test_zones_in_any_order(empty_project, tmp_path, zone_ids, blocking):
    """Test that demand, skims and edge geometries follow the zone IDs, before and after saving the graph."""
    tables = line_feed()
    add_trips(tables, "R", list("ABCD"), [10, 20, 30], [6 * HOUR + 600 * i for i in range(24)])
    import_feed(empty_project, tables, tmp_path / "feed.zip")
    builder = build_graph(empty_project, stop_zones(zone_ids), blocking_centroid_flows=blocking)
    check_demand_is_loaded_at_its_zones(builder, zone_ids[0], zone_ids[2])

    builder.save()
    saved = TransitGraphBuilder.from_db(empty_project, 2)
    check_demand_is_loaded_at_its_zones(saved, zone_ids[0], zone_ids[2])
    points = saved.vertices.set_index("node_id").geometry.map(shapely.from_wkb)
    for edge in saved.edges.itertuples():
        ends = shapely.from_wkb(edge.geometry).coords
        assert list(ends) == [points[edge.a_node].coords[0], points[edge.b_node].coords[0]]


@pytest.mark.parametrize("set_first", [True, False], ids=["before adding the class", "after adding the class"])
def test_assignment_skimming_fields_are_computed(empty_project, tmp_path, set_first):
    """Test that the fields set on the assignment, which the documentation describes, are skimmed."""
    tables = line_feed()
    add_trips(tables, "R", list("ABCD"), [10, 20, 30], [6 * HOUR + 600 * i for i in range(24)])
    import_feed(empty_project, tables, tmp_path / "feed.zip")
    graph = build_graph(empty_project, stop_zones([1, 2, 3, 4])).to_transit_graph()
    matrix = AequilibraeMatrix(index=graph.centroids, index_name="zones")
    matrix["pt"] = np.ones((4, 4))

    transit_class = TransitClass(name="pt", graph=graph, matrix=matrix)
    assig = TransitAssignment()
    if set_first:
        assig.set_skimming_fields(["boardings"])
    assig.add_class(transit_class)
    if not set_first:
        assig.set_skimming_fields(["boardings"])
    assig.set_algorithm("os")
    assig.execute()
    assert list(assig.get_skim_results()["pt"]) == ["boardings"]
    assert assig.get_skim_results()["pt"]["boardings"][0, 3] == pytest.approx(1)

    assig.set_skimming_fields()
    assig.execute()
    assert assig.get_skim_results()["pt"] is None


def test_skimming_fields_of_the_graph_are_kept(empty_project, tmp_path):
    """Test that fields set on the graph are skimmed when none are set on the assignment."""
    tables = line_feed()
    add_trips(tables, "R", list("ABCD"), [10, 20, 30], [7 * HOUR])
    import_feed(empty_project, tables, tmp_path / "feed.zip")
    graph = build_graph(empty_project, stop_zones([1, 2, 3, 4])).to_transit_graph()
    graph.set_skimming_fields(["boardings"])
    matrix = AequilibraeMatrix(index=graph.centroids, index_name="zones")
    matrix["pt"] = np.ones((4, 4))

    assig = assignment(graph, matrix)
    assig.execute()
    assert list(assig.get_skim_results()["pt"]) == ["boardings"]

    # A field that does not exist leaves the graph with the fields it had
    failing = assignment(graph, matrix)
    failing.set_skimming_fields(["not_a_field"])
    with pytest.raises(KeyError, match="not_a_field"):
        failing.execute()
    assert graph.skimming_fields == graph.config["skimming_fields"] == ["boardings"]
