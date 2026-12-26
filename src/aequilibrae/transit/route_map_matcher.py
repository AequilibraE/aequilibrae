import logging
from typing import Optional, Union

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import LineString
from shapely.geometry.multilinestring import MultiLineString
from shapely.ops import linemerge

from aequilibrae.routing.network import Network
from aequilibrae.transit.functions.breaking_links_for_stop_access import split_links_at_stops
from aequilibrae.utils.geo_utils import metre_crs_for_gdf
from aequilibrae.utils.interface.worker_thread import WorkerThread

DEAD_END_RUN = 40
MAX_LEAP = 3  # A route moves on by up to this many stops, passing over those that no path goes through
SKIP_COST = 1e7  # Cost of each stop passed over, above that of any path

logger = logging.getLogger(__name__)


class RouteMapMatcher(WorkerThread):
    def __init__(
        self,
        link_gdf: gpd.GeoDataFrame,
        nodes_gdf: gpd.GeoDataFrame,
        stops_gdf: gpd.GeoDataFrame,
        distance_to_project: float = 50,
    ):
        super().__init__(None)

        utm_zone: str = metre_crs_for_gdf(link_gdf)

        self.links: gpd.GeoDataFrame = self.__rename_geo(link_gdf).to_crs(utm_zone)
        stops_gdf: gpd.GeoDataFrame = (
            self.__rename_geo(stops_gdf).to_crs(utm_zone).rename(columns={"stop_id": "real_stop_id"})
        )
        self.stops: gpd.GeoDataFrame = gpd.GeoDataFrame(
            stops_gdf.assign(stop_id=np.arange(stops_gdf.shape[0]) + nodes_gdf.node_id.max() + 1)
        )
        self.nodes: gpd.GeoDataFrame = self.__rename_geo(nodes_gdf).to_crs(utm_zone)

        self.dist_thresh: int | float = distance_to_project
        self.node_corresp = []
        self.__all_links = {}

        self.graph = None
        self.reverse_graph = None
        self._network_links = None
        self.crs: str = utm_zone

        self.stop_ids: gpd.GeoDataFrame = self.stops[["stop_id", "real_stop_id"]]

    def initialize_graph(self):
        """Build the graph for links for a certain mode while splitting the closest links at stops' projection

        :Arguments:
            **mode_id** (:obj:`int`): Mode ID for which we will build the graph for

            **distance_to_project** (:obj:`float`, *Optional*): Radius search for links to break at the stops.
            Defaults to 50m
        """
        logger.debug("Called build_graph_with_broken_stops")
        if not self.links.shape[0]:
            return

        self.__build_graph_from_scratch()

    def map_match_route(
        self, route_stops: gpd.GeoDataFrame, route_shape: Optional[LineString] = None, pattern_id: Optional[str] = None
    ) -> pd.DataFrame:
        # `pattern_id` is accepted for API compatibility and reserved for future use (e.g., logging/filtering).
        _ = pattern_id

        path_directions, path_links = self._build_full_path_on_broken_links(route_stops, route_shape)
        return self._build_path_df(path_directions, path_links)

    def __build_graph_from_scratch(self):
        logger.debug("Creating map-matching graph")

        broken_links, new_nodes = split_links_at_stops(self.stops, self.links, self.dist_thresh)

        # To build connectors, let's get all nodes together
        # and connect stops to them within the threshold distance
        nodes: pd.DataFrame = pd.concat([self.nodes[["node_id", "geometry"]], new_nodes], ignore_index=True)

        stops = self.stops[["stop_id", "geometry"]]
        buffered_points = stops.copy()
        buffered_points["orig_geometry"] = buffered_points.geometry
        buffered_points = buffered_points.set_geometry(buffered_points.geometry.buffer(self.dist_thresh))
        joined = gpd.sjoin(buffered_points, nodes, how="inner", predicate="intersects")

        geos = joined[["node_id"]].merge(nodes[["node_id", "geometry"]], on="node_id", how="left")[["geometry"]]
        connector_geo = joined.reset_index(drop=True).orig_geometry.shortest_line(geos.reset_index(drop=True).geometry)

        df = joined[["stop_id", "node_id"]].rename(columns={"stop_id": "a_node", "node_id": "b_node"})
        connectors: gpd.GeoDataFrame = gpd.GeoDataFrame(df, geometry=connector_geo).set_crs(
            self.links.crs, inplace=False
        )

        min_speed = max(min(self.links.speed_ab.min(), self.links.speed_ba.min()), 1.0)
        connectors: pd.DataFrame = connectors.assign(
            direction=0,
            link_id=0,
            is_connector=1,
            speed_ab=min_speed,
            speed_ba=min_speed,
            distance=connectors.geometry.length,
        )

        net_data: pd.DataFrame = pd.concat([broken_links.assign(is_connector=0), connectors], ignore_index=True)
        net_data["link_id"] = np.arange(1, net_data.shape[0] + 1)

        # Guarantees a non-zero distance
        net_data.loc[net_data.geometry.length == 0, "distance"] = 0.001
        net_data["time_ab"] = net_data["distance"] / net_data.speed_ab
        net_data["time_ba"] = net_data["distance"] / net_data.speed_ba

        net_gdf = gpd.GeoDataFrame(net_data, geometry="geometry", crs=self.links.crs)
        self.__graph_from_broken_net(net_gdf)

    def __graph_from_broken_net(self, net_data: pd.DataFrame):
        self._network_links = net_data.copy()
        # Links are already filtered for the transit mode; connectors have no mode.
        routing_links = net_data.drop(columns="modes", errors="ignore")
        centroids = np.array(self.stops.stop_id.values)
        all_nodes = np.unique(np.hstack([net_data.a_node.to_numpy(), net_data.b_node.to_numpy()]))
        centroids = centroids[np.isin(centroids, all_nodes)]
        self.available_stops = self.stop_ids["real_stop_id"][self.stop_ids.stop_id.isin(centroids)].to_numpy()
        centroids = centroids if centroids.size else None
        network = Network(routing_links, centroids=centroids)
        self._routing_network = network
        self.graph = network.build_graph("map_match", cost="distance", skimming=["distance", "time"], compact=False)
        # Swap endpoints only, preserving the original directional attributes on each reversed arc.
        reverse_links = routing_links.copy()
        reverse_links["a_node"], reverse_links["b_node"] = routing_links.b_node, routing_links.a_node
        self._reverse_network = Network(reverse_links, centroids=centroids)
        self.reverse_graph = self._reverse_network.build_graph(
            "map_match", cost="distance", skimming=["distance", "time"], compact=False
        )

    def _build_full_path_on_broken_links(
        self, route_stops: gpd.GeoDataFrame, route_shape: Optional[LineString] = None
    ) -> tuple[list[int], list[int]]:
        # It assumes that both the graph, stops AND route shape are in the same CRS

        # Stops without a road within reach are skipped
        reachable = route_stops[route_stops.stop_id.isin(self.available_stops)]
        if reachable.shape[0] <= 1:
            return [], []

        # If the route shape is not defined, we build it from the stops as a sequence of line segments
        if route_shape is None:
            route_shape = LineString(route_stops.geometry.tolist())

        # We discount the likely links for this route to favor them in the map-matching
        network = self._routing_network
        costs = network.field_values("distance").copy()
        costs[np.isin(network.link_ids, self.__graph_discount(route_shape))] *= 0.1

        # Dynamic programming finds the access nodes with the least total cost for the whole route. The search from each
        # stop leaves through connectors that cost as much as the best path so far to their access nodes.
        links = self._network_links.set_index("link_id")
        connectors = links[links.is_connector == 1]
        forward = np.flatnonzero(network.directions == 1)
        position = pd.Series(forward, index=network.link_ids[forward])
        stop_ids = self.stop_ids.set_index("real_stop_id").stop_id.loc[reachable.stop_id].tolist()
        access = [connectors[connectors.a_node == stop] for stop in stop_ids]

        # Cost, previous stop and access node, and links and directions from there, by stop and access node
        best = [{} for _ in access]
        for i, links in enumerate(access[:MAX_LEAP]):
            for node, distance in zip(links.b_node, links["distance"], strict=True):
                best[i][node] = (distance + SKIP_COST * i, None, [], [])

        for i, stop in enumerate(stop_ids):
            costs[position.loc[access[i].index]] = [best[i].get(node, (np.inf,))[0] for node in access[i].b_node]
            self.graph.set_costs(costs)
            result = self.graph.compute_path(stop, stop, early_exit=True)
            for j in range(i + 1, min(i + 1 + MAX_LEAP, len(stop_ids))):
                for node, distance in zip(access[j].b_node, access[j]["distance"], strict=True):
                    result.update_trace(node)
                    if result.path is None:
                        continue
                    cost = result.milepost[-1] + distance + SKIP_COST * (j - i - 1)
                    if cost < best[j].get(node, (np.inf,))[0]:
                        link_ids, directions = result.get_network_links()
                        best[j][node] = (cost, (i, result.path_nodes[1]), link_ids[1:], directions[1:])

        ends = {
            (i, node): state[0] - SKIP_COST * i
            for i in range(max(0, len(best) - MAX_LEAP), len(best))
            for node, state in best[i].items()
        }
        at = min(ends, key=ends.get, default=None)
        path_links, path_directions = [], []
        while at is not None:
            i, node = at
            _, at, link_ids, directions = best[i][node]
            path_links[:0] = link_ids
            path_directions[:0] = directions

        return path_directions, path_links

    def _build_path_df(self, path_directions: list[int], path_links: list[int]) -> pd.DataFrame:
        """Builds a cleaned DataFrame of link IDs and directions from raw path data.

        Performs post-processing to:
        - Filter out short back-and-forth movements

        Args:
            path_directions: List of link traversal directions
            path_links: List of broken-network road link IDs, with stop connectors already removed

        Returns:
            DataFrame with columns ['link_id', 'dir']
        """

        if not path_links:
            return pd.DataFrame({"link_id": [], "dir": []})

        corresp = pd.DataFrame(self._network_links[["link_id", "original_id", "distance"]])

        # Stop connectors were already removed while collecting the path legs.
        result = pd.DataFrame(
            {
                "link_id": path_links,
                "direction": path_directions,
                "sequence": np.arange(len(path_links)),
            }
        )

        # Map internal link IDs to original network IDs
        df = result.merge(corresp, on="link_id", how="left")
        df = df.sort_values(by=["sequence"])

        # Remove consecutive links with same original_id and direction
        # (these are internal graph subdivisions of the same physical link)
        df = df[
            (df.original_id.shift(-1, fill_value=-1) != df.original_id)
            | (df.direction.shift(-1, fill_value=-1) != df.direction)
        ]

        # Filter out isolated short segments (likely noise or dead-end detours)
        # Keep a link if it differs from both neighbors OR if it's long enough
        crit_differs_prev = df.original_id.shift(1, fill_value=-1) != df.original_id
        crit_differs_next = df.original_id.shift(-1, fill_value=-1) != df.original_id
        df = df[(crit_differs_prev & crit_differs_next) | (df.distance > DEAD_END_RUN)]

        # Prepare final output with direction based on link sign
        df = df.sort_values(by=["sequence"])
        df = df[["original_id", "direction"]]
        df = df.reset_index(drop=True)

        # Eliminate back-and-forth patterns on the same link
        # e.g., [A, B, A] -> [A] when all three have the same absolute link_id
        has_issues = True
        while has_issues:
            has_issues = False
            for i in range(0, df.shape[0] - 2):
                # Check if three consecutive rows are all the same link
                if df.loc[i : i + 2, "original_id"].unique().shape[0] == 1:
                    df = df.drop(index=[i, i + 1])
                    df.index = pd.RangeIndex(df.shape[0])
                    has_issues = True
                    break

        df = df.dropna(subset=["original_id"])
        df["original_id"] = df["original_id"].astype(int)

        return df.rename(columns={"original_id": "link_id", "direction": "dir"})

    def __graph_discount(self, route_shape: LineString) -> list:
        """
        Finds network links within a buffer of the route shape.

        These links are candidates for cost discounting during map-matching.

        Args:
            route_shape: LineString geometry of the route
            geolinks: GeoDataFrame of network links with 'link_id' column

        Returns:
            List of link_ids that intersect the buffered route shape
        """
        geolinks = self._network_links[["link_id", "geometry"]]

        # Create a 20-meter buffer around the route shape
        buff = gpd.GeoSeries(route_shape, crs=geolinks.crs).buffer(20)
        gdf = gpd.GeoDataFrame(geometry=buff)

        # Find all links that intersect this buffer
        return gdf.sjoin(geolinks, how="inner", predicate="contains").link_id.tolist()

    def assemble_shape(self, df: pd.DataFrame, enforce_single_parts: bool = True) -> Union[LineString, MultiLineString]:
        """Assembles a LineString shape from the matched path links.

        Args:
            df: pd.DataFrame with 'link_id' and 'dir' columns from map_match_route()

        Returns:
            LineString: The assembled route shape
        """
        if df.empty:
            return LineString()
        df_ = (
            self.links[["link_id", "geometry"]]
            .merge(df.assign(sequence=np.arange(df.shape[0])), on="link_id", how="inner")
            .sort_values("sequence")
        )
        df_ = df_.reset_index(drop=True)
        # dir < 0 means BA direction (reverse), dir >= 0 means AB direction (forward)
        shapes = [rec.geometry.reverse() if rec["dir"] < 0 else rec.geometry for _, rec in df_.iterrows()]

        shape = linemerge(shapes)
        if isinstance(shape, LineString) or not enforce_single_parts:
            return shape

        # If linemerge returned MultiLineString, we need to connect the parts to force it to be a single LineString
        coords = list(shapes[0].coords)
        for geom in shapes[1:]:
            seg = list(geom.coords)
            if np.allclose(coords[-1], seg[0]):
                seg = seg[1:]
            elif np.allclose(coords[-1], seg[-1]):
                seg = list(reversed(seg))
                seg = seg[1:]
            coords.extend(seg)
        return LineString(coords)

    @staticmethod
    def __rename_geo(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        if gdf.active_geometry_name != "geometry":
            return gdf.rename_geometry("geometry", inplace=False)
        return gdf
