import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely import LineString, Point

from aequilibrae.transit.functions.breaking_links_for_stop_access import split_links_at_stops
from aequilibrae.transit.lib_gtfs import GTFSRouteSystemBuilder
from aequilibrae.transit.route_map_matcher import RouteMapMatcher

from .synthetic_gtfs import add_stop, add_trip, base_tables, import_feed


@pytest.fixture
def map_matcher():
    points = [Point(-71.30, -29.90), Point(-71.29, -29.90), Point(-71.28, -29.90)]
    links = gpd.GeoDataFrame(
        {
            "link_id": [1, 2],
            "a_node": [10, 20],
            "b_node": [20, 30],
            "direction": [1, 1],
            "modes": ["c", "c"],
            "distance": [100.0, 200.0],
            "speed_ab": [10.0, 20.0],
            "speed_ba": [5.0, 10.0],
            "time_ab": [10.0, 10.0],
            "time_ba": [20.0, 20.0],
            "is_connector": [0, 0],
        },
        geometry=[LineString(points[:2]), LineString(points[1:])],
        crs=4326,
    )
    nodes = gpd.GeoDataFrame({"node_id": [10, 20, 30]}, geometry=points, crs=4326)
    stops = gpd.GeoDataFrame({"stop_id": ["first", "last"]}, geometry=[points[0], points[-1]], crs=4326)
    return RouteMapMatcher(links, nodes, stops)


@pytest.fixture
def broken_links(map_matcher):
    connectors = gpd.GeoDataFrame(
        {
            "link_id": [3, 4],
            "a_node": map_matcher.stops.stop_id.to_numpy(),
            "b_node": [10, 30],
            "direction": [0, 0],
            "modes": [None, None],
            "distance": [1.0, 1.0],
            "speed_ab": [1.0, 1.0],
            "speed_ba": [1.0, 1.0],
            "time_ab": [1.0, 1.0],
            "time_ba": [1.0, 1.0],
            "is_connector": [1, 1],
        },
        geometry=[LineString([point, point]) for point in map_matcher.stops.geometry],
        crs=map_matcher.links.crs,
    )
    return gpd.GeoDataFrame(pd.concat([map_matcher.links, connectors], ignore_index=True))


@pytest.mark.parametrize("direction", [-1, 1])
def test_reverse_graph_reverses_one_way_links(map_matcher, broken_links, direction):
    broken_links.loc[broken_links.is_connector == 0, "direction"] = direction
    map_matcher._RouteMapMatcher__graph_from_broken_net(broken_links)
    origin, destination = map(int, map_matcher.stops.stop_id)
    if direction == -1:
        origin, destination = destination, origin

    forward = map_matcher.graph.compute_path(origin, destination)
    reverse = map_matcher.reverse_graph.compute_path(destination, origin)
    assert forward.path is not None
    assert reverse.path is not None
    forward_links, forward_directions = forward.get_network_links()
    reverse_links, reverse_directions = reverse.get_network_links()
    np.testing.assert_array_equal(reverse_links, forward_links[::-1])
    np.testing.assert_array_equal(reverse_directions, forward_directions[::-1])
    np.testing.assert_array_equal(reverse.path_nodes, forward.path_nodes[::-1])
    assert reverse.milepost[-1] == pytest.approx(forward.milepost[-1])
    assert map_matcher.graph.compute_path(destination, origin).path is None
    assert map_matcher.reverse_graph.compute_path(origin, destination).path is None


def test_reverse_graph_preserves_directional_costs(map_matcher, broken_links):
    broken_links["direction"] = 0
    map_matcher._RouteMapMatcher__graph_from_broken_net(broken_links)
    origin, destination = map(int, map_matcher.stops.stop_id)
    for graph, start, end, time in (
        (map_matcher.graph, origin, destination, 22.0),
        (map_matcher.reverse_graph, destination, origin, 22.0),
        (map_matcher.graph, destination, origin, 42.0),
        (map_matcher.reverse_graph, origin, destination, 42.0),
    ):
        result = graph.compute_path(start, end)
        assert result.path is not None
        end_index = np.flatnonzero(result.node_ids == end)[0]
        assert result.skims.matrices["time"][0, end_index] == pytest.approx(time)
        assert result.milepost[-1] == pytest.approx(302.0)

    attributes = ["direction", "speed_ab", "speed_ba", "time_ab", "time_ba"]
    pd.testing.assert_frame_equal(map_matcher._reverse_network.links[attributes], broken_links[attributes])


@pytest.mark.parametrize("mode", ["b", "t", None], ids=["bus", "rail", "no_modes"])
def test_graphs_retain_prefiltered_links_and_source_metadata(map_matcher, broken_links, mode):
    if mode is None:
        broken_links = broken_links.drop(columns="modes")
    else:
        broken_links.loc[broken_links.is_connector == 0, "modes"] = mode
    original = broken_links.copy(deep=True)
    map_matcher._RouteMapMatcher__graph_from_broken_net(broken_links)
    origin, destination = map(int, map_matcher.stops.stop_id)

    for graph, start, end in (
        (map_matcher.graph, origin, destination),
        (map_matcher.reverse_graph, destination, origin),
    ):
        assert set(graph.mapping.network.link_ids) == set(original.link_id)
        result = graph.compute_path(start, end)
        assert result.path is not None
        link_ids, _ = result.get_network_links()
        assert set(link_ids) == set(original.link_id)

    pd.testing.assert_frame_equal(broken_links, original)
    pd.testing.assert_frame_equal(map_matcher._network_links, original)
    assert "modes" not in map_matcher._routing_network.links
    assert "modes" not in map_matcher._reverse_network.links


@pytest.mark.parametrize("direction", [-1, 1])
def test_map_match_reports_original_road_links(map_matcher, broken_links, direction):
    broken_links["link_id"] = [71, 12, 55, 24]
    broken_links["original_id"] = [1, 2, np.nan, np.nan]
    broken_links.loc[broken_links.is_connector == 0, "direction"] = direction
    map_matcher._RouteMapMatcher__graph_from_broken_net(broken_links)
    stops = map_matcher.stops[["real_stop_id", "geometry"]].rename(columns={"real_stop_id": "stop_id"})
    if direction == -1:
        stops = stops.iloc[::-1]

    matched = map_matcher.map_match_route(stops)
    assert matched.link_id.tolist() == ([1, 2] if direction == 1 else [2, 1])
    assert matched.dir.tolist() == [direction, direction]
    assert not map_matcher.assemble_shape(matched).is_empty
    assert map_matcher.map_match_route(stops.iloc[::-1]).empty


@pytest.fixture(scope="function")
def route_system_builder(build_gtfs_project):
    gtfs_file = build_gtfs_project.project.project_base_path / "gtfs_coquimbo.zip"
    yield GTFSRouteSystemBuilder(
        project=build_gtfs_project.project, agency_identifier="LISERCO, LISANCO, LINCOSUR", file_path=gtfs_file
    )


def test_break_links_with_stops(route_system_builder):
    route_system_builder.load_date("2016-04-13")

    s = [[i, x.geo] for i, x in enumerate(route_system_builder.select_stops.values())]
    df = pd.DataFrame(s, columns=["stop_id", "geometry"])

    stops = gpd.GeoDataFrame(df, geometry="geometry", crs="EPSG:4326").to_crs(3857)
    links = route_system_builder.project.tables.links.data.to_crs(3857)

    broken_links, new_nodes = split_links_at_stops(stops, links, tolerance=20)

    assert broken_links.geometry.length.sum() == pytest.approx(
        links.geometry.to_crs(broken_links.crs).length.sum(), abs=0.001
    )
    assert broken_links.shape[0] >= links.shape[0] + stops.shape[0]
    assert new_nodes.shape[0] >= stops.shape[0]


def match(nodes, links, stops, shape=None):
    """Match stops to links, given as (a_node, b_node, direction), with coordinates in metres."""
    crs = "EPSG:32719"
    origin = np.array([300_000, 6_700_000])
    points = {node: Point(origin + xy) for node, xy in nodes.items()}
    a_node, b_node, direction = zip(*links, strict=True)
    geometry = [LineString([points[a], points[b]]) for a, b, _ in links]
    link_gdf = gpd.GeoDataFrame(
        {
            "link_id": np.arange(len(links)) + 1,
            "a_node": a_node,
            "b_node": b_node,
            "direction": direction,
            "distance": [line.length for line in geometry],
            "modes": "t",
            "speed_ab": 30.0,
            "speed_ba": 30.0,
        },
        geometry=geometry,
        crs=crs,
    )
    node_gdf = gpd.GeoDataFrame({"node_id": list(points)}, geometry=list(points.values()), crs=crs)
    stop_gdf = gpd.GeoDataFrame(
        {"stop_id": np.arange(len(stops))}, geometry=[Point(origin + s) for s in stops], crs=crs
    )
    matcher = RouteMapMatcher(link_gdf, node_gdf, stop_gdf)
    matcher.initialize_graph()
    route_shape = None if shape is None else LineString(origin + np.array(shape))
    return matcher.map_match_route(stop_gdf.to_crs(matcher.crs), route_shape).link_id.tolist()


ROAD = {1: (0, 0), 2: (500, 0), 3: (1000, 0), 5: (500, 200)}
STREETS = [(1, 2, 0), (2, 3, 0), (2, 5, 0)]
STOPS = [(10, 10), (500, 220), (990, 10)]


def test_intermediate_stop_uses_a_node_with_a_through_path():
    assert match(ROAD | {4: (480, 200)}, [*STREETS, (4, 5, 1)], STOPS) == [1, 3, 3, 2]


def test_access_nodes_do_not_lead_into_a_dead_end():
    links = [(1, 2, 0), (2, 3, 0), (2, 5, 1)]
    assert match(ROAD, links, [(10, 10), (505, 30), (990, 10)]) == [1, 2]


def test_stop_away_from_the_network_is_skipped():
    assert match(ROAD, STREETS, [*STOPS, (1200, 400)]) == [1, 3, 3, 2]


@pytest.mark.parametrize(
    "branch, position",
    [([], 0), ([], 1), ([], 3), ([(2, 7, 1)], 1), ([(2, 7, -1)], 1)],
    ids=["isolated_first", "isolated_middle", "isolated_last", "no_way_out", "no_way_in"],
)
def test_stop_that_cannot_be_passed_through_is_skipped(branch, position):
    nodes = ROAD | {6: (0, 900), 7: (500, 900)}
    stops = [*STOPS[:position], (10, 900), *STOPS[position:]]
    assert match(nodes, [*STREETS, (6, 7, 0), *branch], stops) == [1, 3, 3, 2]


def test_no_stop_near_the_network():
    assert match(ROAD, STREETS, [(10, 500), (990, 500)]) == []


def test_stops_at_existing_nodes():
    assert match(ROAD, STREETS, [ROAD[1], ROAD[3]]) == [1, 2]


def test_route_shape_is_followed():
    nodes = {1: (0, 0), 2: (500, 0), 3: (1000, 0), 4: (500, 400)}
    links = [(1, 2, 0), (2, 3, 0), (1, 4, 0), (4, 3, 0)]
    shape = [nodes[1], nodes[4], nodes[3]]
    assert match(nodes, links, [(0, 0), (1000, 0)], shape) == [3, 4]


def test_nearest_road_is_preferred():
    nodes = {1: (0, 0), 2: (0, 40), 3: (1000, 0), 4: (1000, 40)}
    links = [(1, 3, 0), (2, 4, 0)]
    assert match(nodes, links, [(100, 5), (500, 5), (900, 5)]) == [1]
    assert match(nodes, links, [(100, 35), (500, 35), (900, 35)]) == [2]


def test_every_pattern_is_matched_on_load(empty_project, tmp_path):
    longitudes = [-43.200, -43.195, -43.190, -43.185]
    with empty_project.transaction():
        for start, end in zip(longitudes[:-1], longitudes[1:], strict=True):
            empty_project.tables.links.insert(
                geometry=LineString([(start, -22.9), (end, -22.9)]),
                modes="ct",
                link_type="default",
                direction=0,
                speed_ab=30,
                speed_ba=30,
            )
    tables = base_tables()
    for stop, lon in {"A": -43.1986, "B": -43.1936, "C": -43.1926, "D": -43.1876}.items():
        add_stop(tables, stop, -22.90005, lon)
    add_trip(tables, "R1", "T1", [("A", 28800, 28800), ("B", 29100, 29100)])
    add_trip(tables, "R2", "T2", [("C", 28800, 28800), ("D", 29100, 29100)])

    gtfs = import_feed(empty_project, tables, tmp_path / "feed.zip", set_allow_map_match=True)

    links = [pattern.pattern_mapping.link_id.tolist() for pattern in gtfs.select_patterns.values()]
    assert links == [[1, 2], [2, 3]]
