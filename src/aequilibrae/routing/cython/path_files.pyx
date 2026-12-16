# cython: language_level=3
"""Select link over saved path-file trees, one pass per origin for all iterations."""

import numpy as np

from cython.parallel cimport prange, threadid
from libc.stdint cimport int64_t, uint8_t, uint32_t, uint64_t
from libcpp.vector cimport vector


def select_link_from_trees(
    const int64_t[::1] tails,
    const int64_t[::1] in_offsets,
    const int64_t[::1] in_links,
    const uint8_t[:, ::1] base,
    const int64_t[::1] exception_offsets,
    const uint32_t[::1] exception_states,
    const uint8_t[::1] exception_ranks,
    const uint64_t[:, ::1] exception_bits,
    const uint64_t[::1] live,
    const double[::1] weights,
    const int64_t[::1] demand_offsets,
    const int64_t[::1] destinations,
    const double[:, ::1] values,
    const uint8_t[:, ::1] members,
    int cores,
):
    """Return the selected OD pairs (set, demand entry, share of its demand) and link loads [sets, links, fields]."""
    cdef CppPathFileTrees trees
    cdef CppPathFileDemand demand
    cdef CppPathFileSelection selection
    cdef vector[CppPathFileWorker] workers
    cdef Py_ssize_t origin, zones = base.shape[0]
    cdef size_t i, worker, size, count = 0, start = 0
    cdef size_t sets = members.shape[0], links = tails.shape[0], fields = values.shape[1]

    trees.state_count = base.shape[1]
    trees.link_count = links
    trees.word_count = live.shape[0]
    trees.tails = &tails[0]
    trees.in_offsets = &in_offsets[0]
    trees.in_links = &in_links[0]
    trees.base = &base[0, 0]
    trees.exception_offsets = &exception_offsets[0]
    if exception_states.shape[0]:
        trees.exception_states = &exception_states[0]
        trees.exception_ranks = &exception_ranks[0]
        trees.exception_bits = &exception_bits[0, 0]
    trees.live = &live[0]
    trees.weights = &weights[0]

    demand.field_count = fields
    demand.entry_count = destinations.shape[0]
    demand.offsets = &demand_offsets[0]
    demand.destinations = &destinations[0]
    demand.values = &values[0, 0]

    selection.set_count = sets
    selection.members = &members[0, 0]

    workers.resize(cores)
    for worker in range(<size_t>cores):
        workers[worker].init(trees, sets, fields)

    with nogil:
        for origin in prange(zones, num_threads=cores, schedule="dynamic"):
            workers[threadid()].run_origin(trees, demand, selection, origin)

    for worker in range(<size_t>cores):
        count += workers[worker].od_shares.size()
    od_sets = np.empty(count, dtype=np.uint32)
    od_entries = np.empty(count, dtype=np.int64)
    od_shares = np.empty(count)
    for worker in range(<size_t>cores):
        size = workers[worker].od_shares.size()
        if size:
            od_sets[start : start + size] = <uint32_t[:size]>workers[worker].od_sets.data()
            od_entries[start : start + size] = <int64_t[:size]>workers[worker].od_entries.data()
            od_shares[start : start + size] = <double[:size]>workers[worker].od_shares.data()
        start += size

    loads = np.zeros((sets, links, fields))
    cdef double[:, :, ::1] loads_view = loads
    cdef double *total = &loads_view[0, 0, 0]
    with nogil:
        for worker in range(<size_t>cores):
            for i in range(sets * links * fields):
                total[i] += workers[worker].loads[i]
    return od_sets, od_entries, od_shares, loads
