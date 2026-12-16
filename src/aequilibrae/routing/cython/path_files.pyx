# cython: language_level=3
"""Path-file trees: merged during assignment, then select link over them, one pass per origin for all iterations."""

import numpy as np

from cython.parallel cimport prange, threadid
from libc.stdint cimport int64_t, uint8_t, uint32_t, uint64_t
from libc.string cimport memcpy
from libcpp.vector cimport vector


cdef class TreeArchive:
    """Every origin's shortest-path trees from all iterations so far, merged by the AoN workers as they search."""

    def __init__(self, size_t zones, size_t states, int cores):
        self.archive.init(zones, states)
        self.cores = cores

    @property
    def iterations(self):
        return self.archive.iteration_count()

    @property
    def exceptions(self):
        return self.archive.exception_count()

    def export(self, iterations):
        """The trees of the given iterations (zero-based), which become bits 0, 1, ...

        Returns the base [zones, states], exception offsets per origin, and exception states, ranks and bits.
        """
        cdef vector[size_t] chosen = [int(i) for i in iterations]
        cdef size_t zones = self.archive.zone_count(), states = self.archive.state_count()
        cdef size_t words = max(1, (chosen.size() + 63) // 64)
        cdef vector[CppOriginTrees] trees
        cdef CppTreeArchive *archive = &self.archive
        cdef Py_ssize_t origin
        cdef size_t count, start

        base = np.empty((zones, states), dtype=np.uint8)
        cdef uint8_t[:, ::1] base_view = base
        trees.resize(zones)
        with nogil:
            for origin in prange(<Py_ssize_t>zones, num_threads=self.cores, schedule="dynamic"):
                archive.export_origin(origin, chosen, &base_view[origin, 0], trees[origin])

        offsets = np.zeros(zones + 1, dtype=np.int64)
        for origin in range(<Py_ssize_t>zones):
            offsets[origin + 1] = offsets[origin] + trees[origin].states.size()
        exception_states = np.empty(offsets[-1], dtype=np.uint32)
        exception_ranks = np.empty(offsets[-1], dtype=np.uint8)
        exception_bits = np.empty((offsets[-1], words), dtype=np.uint64)
        cdef uint32_t[::1] states_view = exception_states
        cdef uint8_t[::1] ranks_view = exception_ranks
        cdef uint64_t[:, ::1] bits_view = exception_bits
        cdef int64_t[::1] offsets_view = offsets
        with nogil:
            for origin in prange(<Py_ssize_t>zones, num_threads=self.cores, schedule="static"):
                count = trees[origin].states.size()
                if count:
                    start = offsets_view[origin]
                    memcpy(&states_view[start], trees[origin].states.data(), count * sizeof(uint32_t))
                    memcpy(&ranks_view[start], trees[origin].ranks.data(), count)
                    memcpy(&bits_view[start, 0], trees[origin].bits.data(), count * words * sizeof(uint64_t))
        return base, offsets, exception_states, exception_ranks, exception_bits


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
