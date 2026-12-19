thisdir = 'aequilibrae/routing/cython'

pyfiles = [
    '__init__.py',
]

exts = [
    'a_star',
    'aon',
    'demand',
    'graph_building',
    'mapping',
    'parallel_numpy',
    'public_transport',
    'route_choice_link_loading_results',
    'route_choice_set',
    'route_choice_set_results',
    'vdf_core',
    'context',
    'search_results',
    'search_query',
    'workspaces',
    'outputs',
    'network_skimming_core',
    'skimming',
    'dijkstra',
    'turns',
    'path_files',
]

py.install_sources(
    pyfiles,
    pure: false,
    subdir: thisdir,
)

foreach ext : exts
    sources = [ext + '.pyx']
    py.extension_module(
        ext,
        sources,
        dependencies: deps,
        install: true,
        subdir: thisdir,
        include_directories: incdir,
    )
endforeach
