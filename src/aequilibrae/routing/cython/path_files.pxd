from libc.stddef cimport size_t
from libc.stdint cimport int64_t, uint8_t, uint32_t, uint64_t
from libcpp.vector cimport vector

from aequilibrae.routing.cython.search_results cimport CppSearchResults


cdef extern from "path_files.hpp" namespace "aequilibrae::paths::cpp::routing" nogil:
    cdef cppclass CppTreeRecorder "aequilibrae::paths::cpp::routing::TreeRecorder":
        size_t state_count
        const uint8_t *link_ranks
        uint8_t *ranks

    void cpp_record_tree "aequilibrae::paths::cpp::routing::record_tree"[Cost, DemandRow](
        const CppSearchResults[Cost] &results,
        const DemandRow &demand,
        const CppTreeRecorder &recorder,
        size_t origin,
    ) noexcept

    cdef cppclass CppPathFileTrees "aequilibrae::paths::cpp::routing::PathFileTrees":
        size_t state_count, link_count, word_count
        const int64_t *tails
        const int64_t *in_offsets
        const int64_t *in_links
        const uint8_t *base
        const int64_t *exception_offsets
        const uint32_t *exception_states
        const uint8_t *exception_ranks
        const uint64_t *exception_bits
        const uint64_t *live
        const double *weights

    cdef cppclass CppPathFileDemand "aequilibrae::paths::cpp::routing::PathFileDemand":
        size_t field_count, entry_count
        const int64_t *offsets
        const int64_t *destinations
        const double *values

    cdef cppclass CppPathFileSelection "aequilibrae::paths::cpp::routing::PathFileSelection":
        size_t set_count
        const uint8_t *members

    cdef cppclass CppPathFileWorker "aequilibrae::paths::cpp::routing::PathFileWorker":
        vector[double] loads
        vector[uint32_t] od_sets
        vector[int64_t] od_entries
        vector[double] od_shares
        void init(const CppPathFileTrees &trees, size_t set_count, size_t field_count) except +
        void run_origin(
            const CppPathFileTrees &trees,
            const CppPathFileDemand &demand,
            const CppPathFileSelection &selection,
            size_t origin,
        ) noexcept
