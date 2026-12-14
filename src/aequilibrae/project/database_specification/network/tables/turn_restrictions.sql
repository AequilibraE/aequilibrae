--@ The *turn_restrictions* table holds information about turn restrictions and penalties
--@ for the network.
--@
--@ The **restriction_id** field is the unique identifier for the turn restriction
--@
--@ The **from_node** field is the node at the start of the incoming movement leg.
--@
--@ The **via_node** field is the node where the turn occurs.
--@
--@ The **to_node** field is the node at the end of the outgoing movement leg.
--@
--@ The **geometry** field is a LINESTRING built from three points representing
--@ the turn movement sequence (incoming leg, via node, outgoing leg).
--@
--@ The **penalty** field is the turn penalty in the same time unit as the graph cost field.
--@ NULL indicates a prohibited turn. Positive infinity is also accepted at the API
--@ layer and is normalised to NULL before storage. Negative values are not allowed.
--@
--@ The **modes** field is a concatenation of mode IDs for which this restriction applies.


CREATE TABLE IF NOT EXISTS turn_restrictions (
    restriction_id INTEGER CONSTRAINT turn_restrictions_pk PRIMARY KEY AUTOINCREMENT
                           CONSTRAINT turn_restrictions_id_required NOT NULL,
    from_node      INTEGER CONSTRAINT turn_restrictions_from_node_required NOT NULL,
    via_node       INTEGER CONSTRAINT turn_restrictions_via_node_required NOT NULL,
    to_node        INTEGER CONSTRAINT turn_restrictions_to_node_required NOT NULL,
    penalty        REAL,
    modes          TEXT    CONSTRAINT turn_restrictions_modes_required NOT NULL,
    CONSTRAINT turn_restrictions_from_node_fk FOREIGN KEY (from_node) REFERENCES nodes(node_id) ON UPDATE CASCADE,
    CONSTRAINT turn_restrictions_via_node_fk FOREIGN KEY (via_node) REFERENCES nodes(node_id) ON UPDATE CASCADE,
    CONSTRAINT turn_restrictions_to_node_fk FOREIGN KEY (to_node) REFERENCES nodes(node_id) ON UPDATE CASCADE,
    CONSTRAINT turn_restrictions_distinct_from_via CHECK (from_node != via_node),
    CONSTRAINT turn_restrictions_distinct_via_to CHECK (via_node != to_node),
    CONSTRAINT turn_restrictions_nonnegative_penalty CHECK (penalty IS NULL OR penalty >= 0),
    CONSTRAINT turn_restrictions_nonempty_modes CHECK (LENGTH(modes) > 0),
    CONSTRAINT turn_restrictions_unique_movement UNIQUE (from_node, via_node, to_node, modes)
);

--#
select AddGeometryColumn( 'turn_restrictions', 'geometry', 4326, 'LINESTRING', 'XY', 0);

--#
SELECT CreateSpatialIndex( 'turn_restrictions' , 'geometry' );

--#
CREATE INDEX IF NOT EXISTS idx_turn_restrictions_from_node ON turn_restrictions(from_node);

--#
CREATE INDEX IF NOT EXISTS idx_turn_restrictions_to_node ON turn_restrictions(to_node);

--#
CREATE INDEX IF NOT EXISTS idx_turn_restrictions_modes ON turn_restrictions(modes);

--#
CREATE INDEX IF NOT EXISTS idx_turn_restrictions_via_node ON turn_restrictions(via_node);
