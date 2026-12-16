--@ The *about* table holds information about the AequilibraE model
--@ currently developed.
--@
--@ The **infoname** field holds the name of information being added
--@
--@ The **infovalue** field holds the information to add

CREATE TABLE IF NOT EXISTS about (
    infoname  TEXT CONSTRAINT about_infoname_unique UNIQUE CONSTRAINT about_infoname_required NOT NULL,
    infovalue TEXT
);

--#
INSERT INTO about (infoname) VALUES
    ('model_name'),
    ('region'),
    ('description'),
    ('author'),
    ('year'),
    ('scenario_description'),
    ('model_version'),
    ('project_id'),
    ('aequilibrae_version'),
    ('projection'),
    ('driving_side'),
    ('license'),
    ('scenario_name');

--#
INSERT INTO about (infoname, infovalue) VALUES ('allow_uturns', '0');
