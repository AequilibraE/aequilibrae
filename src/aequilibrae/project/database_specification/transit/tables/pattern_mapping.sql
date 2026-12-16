--@ The *pattern_mapping* table holds information on the stop pattern 
--@ for each route.
--@ 
--@ **pattern_id** is an unique pattern for the route
--@ 
--@ **seq** identifies the sequence of the stops for a trip
--@
--@ **link** identifies the *link_id* in the links table that corresponds to the
--@ pattern matching
--@ 
--@ **dir** indicates the direction of travel for a trip

CREATE TABLE IF NOT EXISTS pattern_mapping (
    pattern_id INTEGER CONSTRAINT pattern_mapping_pattern_id_required NOT NULL,
    seq        INTEGER CONSTRAINT pattern_mapping_seq_required NOT NULL,
    link       INTEGER CONSTRAINT pattern_mapping_link_required NOT NULL,
    dir        INTEGER CONSTRAINT pattern_mapping_dir_required NOT NULL,
    CONSTRAINT pattern_mapping_pk PRIMARY KEY (pattern_id, "seq"),
    CONSTRAINT pattern_mapping_pattern_fk FOREIGN KEY (pattern_id) REFERENCES routes(pattern_id)
        DEFERRABLE INITIALLY DEFERRED
);

--#
SELECT AddGeometryColumn( 'pattern_mapping', 'geometry', 4326, 'LINESTRING', 'XY');

--#
SELECT CreateSpatialIndex( 'pattern_mapping' , 'geometry' );
