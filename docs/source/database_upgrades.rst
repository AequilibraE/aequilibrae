:orphan:

.. _database_migration:

Database Upgrades
=================

Occasionally AequilibraE needs to make changes to the database schemas or
provide format upgrades. These changes are delivered through a set of
project-wide migrations shipped with AequilibraE.

Close the project in all processes before upgrading. AequilibraE needs
exclusive SQLite access to the databases during backup and migration. Pass the
root project folder, not an individual scenario folder.

.. code-block:: python

    from aequilibrae import Project

    backup_path = Project.upgrade(project_path)

The upgrade covers the root project and all registered scenarios, including any
transit and results databases.  AequilibraE keeps the schema version in
SQLite's ``PRAGMA user_version`` on each database.  Each migration upgrades all
databases in a scenario to the next schema version.

The 2.0 migration rebuilds some transit tables to correct foreign keys and
fare-zone codes. It also restores the unique constraint on
``attributes_documentation`` in network and transit databases that lack
it. Resolve any duplicate entries for the same table and attribute before
upgrading. If the migration reports unexpected columns, indexes, triggers or
foreign keys, save your customisations separately and remove them before
retrying.

AequilibraE backs up the databases and matrix files for the root project and
all registered scenarios before migrating the originals. ``Project.upgrade()``
returns the backup folder inside the root project, or ``None`` if there is
nothing to upgrade. If the upgrade fails or is interrupted after migration
starts, restore the backed-up files to their original locations before using
the project again.  If an interrupted process leaves an
``.aequilibrae-upgrade.lock`` directory, remove it only after confirming that
no upgrade is still running.

Opening a project with a different schema version emits a user warning and a
critical log message. Using AequilibraE while there is a schema mismatch is not
supported at all, parts of the library may or may not continue to work. If the
project is older, upgrade it before working with it. If the project is newer,
install a version of AequilibraE that supports its schema. Database downgrades
are not supported.
