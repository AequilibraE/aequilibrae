-- The road link triggers set the endpoints after insertion, so accept NULL
-- as well as integer node IDs. Keep existing indexes, triggers and attribute
-- documentation separately when rebuilding the table.
CREATE TABLE links (
    ogc_fid          INTEGER PRIMARY KEY,
    link_id          INTEGER NOT NULL UNIQUE,
    a_node           INTEGER,
    b_node           INTEGER,
    direction        INTEGER NOT NULL DEFAULT 0,
    distance         NUMERIC,
    modes            TEXT NOT NULL,
    link_type        TEXT REFERENCES link_types(link_type) ON UPDATE RESTRICT ON DELETE RESTRICT,
    name             TEXT,
    fixed_cost_ab    NUMERIC,
    fixed_cost_ba    NUMERIC,
    speed_ab         NUMERIC,
    speed_ba         NUMERIC,
    travel_time_ab   NUMERIC,
    travel_time_ba   NUMERIC,
    capacity_ab      NUMERIC,
    capacity_ba      NUMERIC,
    other_attributes TEXT,
    CONSTRAINT links_integer_id CHECK (TYPEOF(link_id) == 'integer'),
    CONSTRAINT links_positive_id CHECK (link_id > 0),
    CONSTRAINT links_integer_a_node CHECK (TYPEOF(a_node) IN ('integer', 'null')),
    CONSTRAINT links_integer_b_node CHECK (TYPEOF(b_node) IN ('integer', 'null')),
    CONSTRAINT links_integer_direction CHECK (TYPEOF(direction) == 'integer'),
    CONSTRAINT links_nonempty_modes CHECK (LENGTH(modes) > 0),
    CONSTRAINT links_valid_direction CHECK (direction IN (-1, 0, 1))
);

--#
SELECT AddGeometryColumn('links', 'geometry', 4326, 'LINESTRING', 'XY', 1);
--#
SELECT CreateSpatialIndex('links', 'geometry');
