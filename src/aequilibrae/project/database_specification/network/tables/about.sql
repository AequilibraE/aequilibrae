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
INSERT INTO 'about' (infoname) VALUES('model_name');

--#
INSERT INTO 'about' (infoname) VALUES('region');

--#
INSERT INTO 'about' (infoname) VALUES('description');

--#
INSERT INTO 'about' (infoname) VALUES('author');

--#
INSERT INTO 'about' (infoname) VALUES('year');

--#
INSERT INTO 'about' (infoname) VALUES('scenario_description');

--#
INSERT INTO 'about' (infoname) VALUES('model_version');

--#
INSERT INTO 'about' (infoname) VALUES('project_id');

--#
INSERT INTO 'about' (infoname) VALUES('aequilibrae_version');

--#
INSERT INTO 'about' (infoname) VALUES('projection');

--#
INSERT INTO 'about' (infoname) VALUES('driving_side');

--#
INSERT INTO 'about' (infoname) VALUES('license');

--#
INSERT INTO 'about' (infoname) VALUES('scenario_name');

--#
INSERT INTO 'about' (infoname, infovalue) VALUES('allow_uturns', '0');

