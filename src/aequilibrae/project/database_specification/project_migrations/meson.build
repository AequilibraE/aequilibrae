thisdir = 'aequilibrae/project/database_specification/project_migrations/v0001'

py.install_sources('v0001/__init__.py', 'v0001/attributes_documentation.sql', subdir: thisdir)

py.install_sources(
  'v0001/network/about.sql',
  'v0001/network/drop_triggers.sql',
  'v0001/network/link_type_table_triggers.sql',
  'v0001/network/links.sql',
  'v0001/network/modes_table_triggers.sql',
  'v0001/network/network_triggers.sql',
  'v0001/network/turn_restrictions.sql',
  'v0001/network/turn_restrictions_triggers.sql',
  'v0001/network/zones.sql',
  subdir: thisdir / 'network',
)

py.install_sources(
  'v0001/transit/fare_rules.sql',
  'v0001/transit/fare_zones.sql',
  'v0001/transit/links.sql',
  'v0001/transit/pattern_mapping.sql',
  'v0001/transit/stops.sql',
  subdir: thisdir / 'transit',
)

py.install_sources(
  'v0001/results/results.sql',
  'v0001/results/results_triggers.sql',
  subdir: thisdir / 'results',
)
