--@ The *attributes_documentation* table holds information about attributes
--@ in the tables links, link_types, modes, nodes, and zones.
--@
--@ By default, these attributes are all documented, but further
--@ attributes can be added into the table.
--@
--@ The **name_table** field holds the name of the table that has the attribute
--@
--@ The **attribute** field holds the name of the attribute
--@
--@ The **description** field holds the description of the attribute
--@
--@ It is possible to have one attribute with the same name in two
--@ different tables. However, one cannot have two attributes with the
--@ same name within the same table.


CREATE TABLE IF NOT EXISTS attributes_documentation (
    name_table  TEXT CONSTRAINT attributes_documentation_name_table_required NOT NULL,
    attribute   TEXT CONSTRAINT attributes_documentation_attribute_required NOT NULL,
    description TEXT,
    CONSTRAINT attributes_documentation_table_attribute_unique UNIQUE (name_table, attribute)
);

--#
CREATE INDEX IF NOT EXISTS idx_attributes ON attributes_documentation (name_table, attribute);
