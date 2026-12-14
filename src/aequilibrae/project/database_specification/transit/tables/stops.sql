--@ The *stops* table holds information on the stops where vehicles
--@ pick up or drop off riders. This table information comes from
--@ the GTFS file *stops.txt*. You can find more information about
--@ `the stops table here <https://gtfs.org/documentation/schedule/reference/#stopstxt>`_.
--@ 
--@ **stop_id** is an unique identifier for a stop
--@ 
--@ **stop** identifies a stop, station, or station entrance
--@ 
--@ **agency_id** identifies the agency for the specified route
--@ 
--@ **link** identifies the *link_id* in the links table that corresponds to the
--@ pattern matching
--@ 
--@ **dir** indicates the direction of travel for a trip
--@ 
--@ **name** identifies the name of a stop
--@ 
--@ **parent_station** defines hierarchy between different locations
--@ defined in *stops.txt*.
--@ 
--@ **description** provides useful description of the stop location
--@ 
--@ **street** identifies the address of a stop
--@ 
--@ **zone_id** identifies the model zone for a stop
--@ 
--@ **transit_fare_zone** identifies the transit fare zone for a stop
--@ 
--@ **route_type** indicates the type of transportation used on a route

CREATE TABLE IF NOT EXISTS stops (
    stop_id           TEXT    CONSTRAINT stops_pk PRIMARY KEY,
    stop              TEXT    CONSTRAINT stops_stop_required NOT NULL,
    agency_id         INTEGER CONSTRAINT stops_agency_id_required NOT NULL,
    link              INTEGER,
    dir               INTEGER,
    name              TEXT,
    parent_station    TEXT,
    description       TEXT,
    street            TEXT,
    zone_id           INTEGER,
    transit_fare_zone TEXT,
    route_type        INTEGER CONSTRAINT stops_route_type_required NOT NULL DEFAULT -1,
    CONSTRAINT stops_agency_fk FOREIGN KEY (agency_id) REFERENCES agencies(agency_id)
);

--#
create INDEX IF NOT EXISTS stops_stop_id ON stops (stop_id);

--#
select AddGeometryColumn( 'stops', 'geometry', 4326, 'POINT', 'XY', 1);

--#
select CreateSpatialIndex( 'stops' , 'geometry' );
