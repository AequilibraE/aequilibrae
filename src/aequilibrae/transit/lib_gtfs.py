import logging
from copy import deepcopy
from typing import TYPE_CHECKING

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
from pyproj import Transformer
from shapely.geometry import MultiLineString, Point

if TYPE_CHECKING:
    from aequilibrae.project.project import Project
from aequilibrae.transit.constants import PATTERN_ID_MULTIPLIER, Constants
from aequilibrae.transit.functions.get_srid import get_srid
from aequilibrae.transit.gtfs_loader import GTFSReader
from aequilibrae.transit.route_map_matcher import RouteMapMatcher
from aequilibrae.transit.route_types import base_route_type, lookup_by_route_type
from aequilibrae.transit.transit_elements.link import Link
from aequilibrae.transit.transit_elements.mode_correspondence import mode_corresp
from aequilibrae.transit.transit_elements.pattern import Pattern
from aequilibrae.utils.aeq_signal import SIGNAL, simple_progress
from aequilibrae.utils.geo_utils import metre_crs_for_gdf
from aequilibrae.utils.interface.worker_thread import WorkerThread

logger = logging.getLogger(__name__)


class GTFSRouteSystemBuilder(WorkerThread):
    signal = SIGNAL(object)

    """Container for GTFS feeds providing data retrieval for the importer"""

    def __init__(
        self, project: "Project", agency_identifier, file_path, day="", description="", capacities=None, pces=None
    ) -> None:
        """Instantiates a transit class for the network

        :Arguments:

            **project** (:obj:`Project`): Supply the project into which this GTFS will be imported

            **agency_identifier** (:obj:`str`): ID for the agency this feed refers to (e.g. 'CTA')

            **file_path** (:obj:`str`): Full path to the GTFS feed
                (e.g. 'D:/project/my_gtfs_feed.zip')

            **day** (:obj:`str`, *Optional*): Service data contained in this field to be imported
                (e.g. '2019-10-04')

            **description** (:obj:`str`, *Optional*): Description for this feed
                (e.g. 'CTA19 fixed by John after coffee')
        """
        WorkerThread.__init__(self, None)

        self.project = project
        self.archive_dir = None  # type: str
        self.day = day
        with self.project.transit_connection as conn:
            self.gtfs_data = GTFSReader(conn)
        self.srid = get_srid()
        self.mm_transformer: Transformer
        self.trip_by_service = {}
        self.patterns = {}
        self.map_matchers: dict[str, RouteMapMatcher] = {}
        self.sridproj = pyproj.Proj(f"epsg:{self.srid}")
        self.gtfs_data.agency.agency = agency_identifier
        self.gtfs_data.agency.description = description
        self.__default_capacities = {} if capacities is None else capacities
        self.__default_pces = {} if pces is None else pces
        self.__do_execute_map_matching = False
        self.__target_date__ = None
        self.__outside_zones = 0
        self.__has_taz = len(self.project.tables.zones) > 0

        if file_path is not None:
            logger.info(f"Creating GTFS feed object for {file_path}")
            self.gtfs_data.set_feed_path(file_path)
            self.gtfs_data._set_capacities(self.__default_capacities)
            self.gtfs_data._set_pces(self.__default_pces)

        self.select_routes = {}
        self.select_trips = []
        self.select_stops = {}
        self.select_patterns = {}
        self.select_links = {}

        links = self.project.tables.links.data
        self.geo_links = gpd.GeoDataFrame(links, geometry=links.geometry, crs="EPSG:4326")

    def set_capacities(self, capacities: dict):
        """Sets default capacities for modes/vehicles.

        :Arguments:
            **capacities** (:obj:`dict`): Dictionary with GTFS types as keys, each with a list
            of 3 items for values for capacities: seated and total i.e. -> "{0: [150, 300],...}"
        """
        self.gtfs_data._set_capacities(capacities)

    def set_pces(self, pces: dict):
        """Sets default passenger car equivalent (PCE) factor for each GTFS mode.

        :Arguments:
            **pces** (:obj:`dict`): Dictionary with GTFS types as keys and the corresponding PCE
            value i.e. -> "{0: 2.0,...}"
        """
        self.gtfs_data._set_pces(pces)

    def set_maximum_speeds(self, max_speeds: pd.DataFrame):
        """Sets the maximum speeds to be enforced at segments.

        :Arguments:
            **max_speeds** (:obj:`pd.DataFrame`): Requires 4 fields: mode, min_distance, max_distance, speed.
            Distances are in metres and speeds in metres per second.
            Modes not covered in the data will not be touched and distance brackets not covered will receive
            the maximum speed, with a warning
        """
        # Grouping by a scalar (rather than a single-element list) keeps the dict keys scalar mode ids,
        # which is what GTFSReader looks them up by
        dict_speeds = dict(iter(max_speeds.groupby("mode")))
        self.gtfs_data._set_maximum_speeds(dict_speeds)

    def dates_available(self) -> list:
        """Returns a list of all dates available for this feed.

        :Returns:
            **feed dates** (:obj:`list`): list of all dates available for this feed
        """
        return deepcopy(self.gtfs_data.feed_dates)

    def set_allow_map_match(self, allow=True):
        """Changes behavior for finding transit-link shapes. Defaults to ``True``.

        :Arguments:
              **allow** (:obj:`bool` *Optional*): If ``True``, allows uses map-matching in search of precise
              transit_link shapes. If ``False``, sets transit_link shapes equal to straight lines between
              stops. In the presence of GTFS raw shapes it has no effect.
        """

        self.__do_execute_map_matching = allow

    def map_match(self, route_types=(3,)) -> None:
        """Performs map-matching for all routes of one or more types.

        Defaults to map-matching Bus routes (type 3) only, including extended bus types such as 700.

        For a reference of route types, see the inputs for
        `route_type here <https://gtfs.org/documentation/schedule/reference/#routestxt>`_.

        :Arguments:
            **route_types** (:obj:`List[int]` or :obj:`Tuple[int]`): Default is ``(3,)``, for bus only
        """
        if not isinstance(route_types, list) and not isinstance(route_types, tuple):
            raise TypeError("Route_types must be list or tuple")

        if any(not isinstance(item, int) for item in route_types):
            raise TypeError("All route types must be integers")

        if any(lookup_by_route_type(mode_corresp, e) is None for e in route_types):
            missing_route_types = [e for e in route_types if lookup_by_route_type(mode_corresp, e) is None]
            logger.warning(
                f"Skipping the following route_types as they have no corresponding road mode: {missing_route_types}"
            )
            route_types = [e for e in route_types if lookup_by_route_type(mode_corresp, e) is not None]

            if not route_types:
                logger.warning("No valid route_types remain after filtering")
                return

        for pat in simple_progress(self.select_patterns.values(), self.signal, "Map-matching patterns"):  # type:Pattern
            if pat.route_type in route_types or base_route_type(pat.route_type) in route_types:
                pat.map_match()

    def set_agency_identifier(self, agency_id: str) -> None:
        """Adds agency ID to this GTFS for use on import.

        :Arguments:
            **agency_id** (:obj:`str`): ID for the agency this feed refers to (e.g. 'CTA')
        """
        self.gtfs_data.agency.agency = agency_id

    def set_feed(self, feed_path: str) -> None:
        """Sets GTFS feed source to be used.

        :Arguments:
            **file_path** (:obj:`str`): Full path to the GTFS feed (e.g. 'D:/project/my_gtfs_feed.zip')
        """
        self.gtfs_data.set_feed_path(feed_path)
        self.gtfs_data.agency.feed_date = self.gtfs_data.feed_date

    def set_description(self, description: str) -> None:
        """Adds description to be added to the imported layers metadata

        :Arguments:
            **description** (:obj:`str`): Description for this feed
                (e.g. 'CTA2019 fixed by John Doe after strong coffee')
        """
        self.description = description

    def set_date(self, service_date: str) -> None:
        """Sets the date for import without doing any of data processing, which is left for the importer"""
        self.__target_date__ = service_date

    def load_date(self, service_date: str) -> None:
        """Loads the transit services available for *service_date*

        :Arguments:
            **service_date** (:obj:`str`): Service data contained in this field to be imported (e.g. '2019-10-04')
        """
        if self.srid is None:
            raise ValueError("We cannot load data without an SRID")
        if service_date == self.day:
            return
        if service_date not in self.gtfs_data.feed_dates:
            raise ValueError("The date chosen is not available in this GTFS feed")
        self.day = service_date

        self.gtfs_data.load_data(service_date)

        logger.info("  Building data structures")

        self.__build_data()

        self.gtfs_data.agency.service_date = self.day

    def doWork(self):
        """Alias for execute_import"""
        self.execute_import()

    def execute_import(self):
        logger.debug("Starting execute_import")

        if self.__target_date__ is not None:
            self.load_date(self.__target_date__)
        if not self.select_routes:
            logger.warning(f"Nothing to import for {self.gtfs_data.agency.agency} on {self.day}")
            return

        logger.info(f"  Importing feed for agency {self.gtfs_data.agency.agency} on {self.day}")

        self.save_to_disk()

    def save_to_disk(self):
        """Saves all transit elements built in memory to disk"""

        with self.project.transit_connection as conn:
            self.gtfs_data.agency.save_to_database(conn)

            for stop in simple_progress(self.select_stops.values(), self.signal, "Saving stops (Step: 10/12)"):
                if self.__has_taz:
                    closest_zone = self.project.tables.zones.get_closest_zone(stop.geo)
                    if stop.geo.within(self.project.tables.zones.get(closest_zone).geometry):
                        stop.taz = closest_zone
                stop.save_to_database(conn, commit=False)

            for pattern in simple_progress(self.select_patterns.values(), self.signal, "Saving patterns (Step: 10/12)"):
                pattern.save_to_database(conn, commit=False)

            for trip in simple_progress(self.select_trips, self.signal, "Saving trips (Step: 11/12)"):
                trip.save_to_database(conn, commit=False)

            for link in simple_progress(self.select_links.values(), self.signal, "Saving links (Step: 11/12)"):
                link.save_to_database(conn, commit=False)

            # Rules for routes without service on this day would refer to routes that are not saved
            rules = [r for r in self.gtfs_data.fare_rules if r.route is None or r.route in self.select_routes]
            zone_ids = {zone for rule in rules for zone in [rule.origin, rule.destination, rule.contains]}
            zone_ids |= {stop.zone for stop in self.select_stops.values()}

            zones = [[x, self.gtfs_data.agency.agency_id] for x in sorted(zone_ids - {None})]
            if zones:
                sql = "Insert into fare_zones (transit_fare_zone, agency_id) values(?, ?);"
                conn.executemany(sql, zones)

            for fare in self.gtfs_data.fare_attributes.values():
                fare.save_to_database(conn)

            for fare_rule in rules:
                fare_rule.save_to_database(conn)

        self.__outside_zones = None in [x.taz for x in self.select_stops.values()]
        if self.__outside_zones:
            msg = "    Some stops are outside the zoning system. Check the result on a map and see the log for info"
            logger.warning(msg)

    def __build_data(self):
        logger.debug("Starting __build_data")
        self.__get_routes_by_date()

        self.select_stops.clear()
        self.select_links.clear()
        self.select_patterns.clear()
        self.select_trips.clear()
        self.map_matchers.clear()

        trips_by_route = {route: self._get_trips_by_date_and_route(route, self.day) for route in self.select_routes}
        for route_id, trips in trips_by_route.items():
            for trip in trips:
                for stop_id in trip.stops:
                    if stop_id not in self.select_stops:
                        stop = self.gtfs_data.stops[stop_id]
                        stop.route_type = self.select_routes[route_id].route_type
                        self.select_stops[stop_id] = stop

        if self.__do_execute_map_matching:
            self.builds_map_matchers()

        msg = f"Loading data for {self.day} (Step: 9/12) - "
        c = Constants()
        for route_id, route in simple_progress(self.select_routes.items(), self.signal, msg):
            new_trips = trips_by_route[route_id]

            all_pats = [trip.pattern_hash for trip in new_trips]
            cntr = route.route_id + PATTERN_ID_MULTIPLIER
            for pat_hash in sorted(set(all_pats)):
                c.pattern_lookup[pat_hash] = cntr

                cntr += ((all_pats.count(pat_hash) // 100) + 1) * PATTERN_ID_MULTIPLIER

            self.select_trips.extend(new_trips)

            patterns = []
            for trip in new_trips:
                trip.pattern_id = c.pattern_lookup[trip.pattern_hash]
                trip.get_trip_id()
                logger.debug(f"Trip ID generated is {trip.trip_id} for pattern {trip.pattern_id}")
                if trip.pattern_id in self.select_patterns:
                    continue

                pat = self.__build_new_pattern(route, route_id, trip)
                patterns.append(pat)

            route.shape = self.__build_route_shape(patterns)
            route.pattern_id = trip.pattern_id

        # The stations of the stops served, which their parent_station refers to
        parents = {stop.parent_station for stop in self.select_stops.values()}
        stations = {stop.stop_id: stop for stop in self.gtfs_data.stops.values() if stop.stop in parents}
        self.select_stops = stations | self.select_stops

    def __build_new_pattern(self, route, route_id, trip) -> Pattern:
        logger.debug(f"New Pattern ID {trip.pattern_id} for route ID {route_id}")
        p = Pattern(route.route_id, self)
        p.pattern_id = trip.pattern_id
        p.route = trip.route
        p.route_type = int(route.route_type)
        p.raw_shape = trip.shape
        p._stop_based_shape = trip._stop_based_shape
        p.agency_id = route.agency_id
        p.shortname = route.route_short_name
        p.longname = route.route_long_name
        p.description = route.route_desc
        p.pce = route.pce
        p.seated_capacity = route.seated_capacity
        p.total_capacity = route.total_capacity
        for stop_id in self.gtfs_data.stop_times[trip.trip].stop_id.values:
            p.stops.append(self.gtfs_data.stops[stop_id])
        if self.__do_execute_map_matching:
            p.map_match()
        self.select_patterns[trip.pattern_id] = p

        p.links.clear()
        stops = self.gtfs_data.stops
        prev_end = stops[trip.stops[0]].geo
        pgeo = p.best_shape()
        shape_position = 0
        for i in range(1, len(trip.stops)):
            link = Link(self.srid)
            link.pattern_id = trip.pattern_id
            link.seq = i - 1
            link.get_link_id()
            fstop, tstop = link.from_stop, link.to_stop = trip.stops[i - 1], trip.stops[i]
            shape_position = link.build_geo(stops[fstop].geo, stops[tstop].geo, pgeo, prev_end, shape_position)
            prev_end = Point(list(link.geo.coords)[-1])
            link.type = int(route.route_type)
            p.links.append(link.transit_link)
            self.select_links[(link.pattern_id, link.seq)] = link

        return p

    def __build_route_shape(self, patterns) -> MultiLineString:
        shapes = [p.best_shape() for p in patterns if p.best_shape() is not None]
        return MultiLineString(shapes)

    def __error_logging(self, titles, values):
        for i, j in zip(titles, values, strict=True):
            logger.error(f"- {i}: {j}")

    def __warning_logging(self, titles, values):
        for i, j in zip(titles, values, strict=True):
            logger.warning(f"- {i}: {j}")

    def __fail(self, msg: str) -> None:
        logger.error(msg)
        raise Exception(msg)

    def __get_routes_by_date(self):
        logger.debug("Starting __get_routes_by_date")

        routes = {}
        for route_id, route in self.gtfs_data.routes.items():
            if route_id not in self.gtfs_data.trips:
                continue
            for value in self.gtfs_data.trips[route_id].values():
                for trip in value:
                    service = trip.service_id
                    if service not in self.gtfs_data.services.keys():
                        continue
                    if self.day in self.gtfs_data.services[service].dates:
                        routes[route_id] = route
                        break
        if not routes:
            logger.warning("NO ROUTES OPERATING FOR THIS DATE")

        for _route_id, route in routes.items():
            route.agency = self.gtfs_data.agency.agency

        self.select_routes = routes

    def _get_trips_by_date_and_route(self, route_id: int, service_date: str) -> list:
        trips = [
            trip
            for element in self.gtfs_data.trips[route_id]
            for trip in self.gtfs_data.trips[route_id][element]
            if service_date in self.gtfs_data.services[trip.service_id].dates
        ]
        return sorted(trips)

    def _get_stops_by_date(self, service_date: str) -> dict:
        self.load_date(service_date)
        return self.gtfs_data.stops

    def _get_shapes_by_date(self, service_date: str) -> dict:
        self.load_date(service_date)

        return self.gtfs_data.shapes

    def _get_fare_attributes_by_date(self, service_date: str) -> dict:
        self.load_date(service_date)
        return self.gtfs_data.fare_attributes

    def builds_map_matchers(self):
        """Build the graph for links for a certain mode while splitting the closest links at stops' projection

        :Arguments:
            **mode_id** (:obj:`int`): Mode ID for which we will build the graph for
        """

        all_link_gdf = self.project.tables.links.data
        all_nodes_gdf = self.project.tables.nodes.data

        utm_zone = metre_crs_for_gdf(all_link_gdf)
        self.mm_transformer = Transformer.from_crs(self.srid, utm_zone, always_xy=True)
        self.mm_transform_rev = Transformer.from_crs(utm_zone, self.srid, always_xy=True)

        stop_data = []
        for stop in self.select_stops.values():
            road_mode = lookup_by_route_type(mode_corresp, stop.route_type)
            if road_mode is None:
                continue
            stop_data.append([stop.stop_id, road_mode, stop.geo])
        df = pd.DataFrame(stop_data, columns=["stop_id", "mode_type", "geometry"])
        all_stops_gdf = gpd.GeoDataFrame(df[["stop_id", "mode_type"]], geometry=df.geometry).set_crs(self.srid)

        for pt_mode in set(mode_corresp.values()):
            if pt_mode in self.map_matchers:
                continue
            link_gdf = all_link_gdf[all_link_gdf.modes.str.contains(pt_mode)]
            filtered_nodes = np.hstack([link_gdf.a_node.values, link_gdf.b_node.values])
            nodes_gdf = all_nodes_gdf[all_nodes_gdf.node_id.isin(filtered_nodes)]
            stops_gdf = all_stops_gdf[all_stops_gdf.mode_type == pt_mode]

            if link_gdf.shape[0] == 0 or nodes_gdf.shape[0] == 0 or stops_gdf.shape[0] == 0:
                continue
            rmm = RouteMapMatcher(link_gdf, nodes_gdf, stops_gdf)  # type: ignore
            rmm.initialize_graph()
            self.map_matchers[pt_mode] = rmm
