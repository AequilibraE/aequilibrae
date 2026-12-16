--@ The *fare_zones* table hold information on the transit fare zones and
--@ the transit agencies that operate in it.
--@
--@ **transit_fare_zone** identifies the transit fare zones
--@
--@ **agency_id** identifies the agency/agencies for the specified fare zone

CREATE TABLE IF NOT EXISTS fare_zones (
    transit_fare_zone TEXT    CONSTRAINT fare_zones_transit_fare_zone_required NOT NULL,
    agency_id         INTEGER CONSTRAINT fare_zones_agency_id_required NOT NULL,
    CONSTRAINT fare_zones_agency_fk FOREIGN KEY (agency_id) REFERENCES agencies(agency_id) DEFERRABLE INITIALLY DEFERRED
);
