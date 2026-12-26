from libc.stddef cimport size_t
from libc.stdint cimport uint64_t
from libcpp cimport bool as cpp_bool
from libcpp.vector cimport vector


cdef extern from "context.hpp" namespace "aequilibrae::paths::cpp::routing" nogil:
    cdef cppclass CppNodeBasedContext "aequilibrae::paths::cpp::routing::NodeBasedContext"[T]:
        CppNodeBasedContext() noexcept
        size_t node_count
        size_t link_count
        const size_t *fs
        const size_t *heads
        const T *costs
        size_t blocked_centroid_count

    cdef cppclass CppTurnBasedContext "aequilibrae::paths::cpp::routing::TurnBasedContext"[T]:
        CppTurnBasedContext() noexcept
        CppNodeBasedContext[T] graph
        const size_t *tails
        const size_t *turn_fs
        const size_t *turn_to_links
        const T *turn_penalties
        const size_t *first_nodes
        const size_t *last_nodes
        cpp_bool allow_uturns
        cpp_bool use_hybrid
        const size_t *state_labels
        const size_t *second_labels
        const size_t *reversal_nodes
        size_t second_label_begin
        size_t hybrid_root

    cdef cppclass CppSkimmingContext "aequilibrae::paths::cpp::routing::SkimmingContext"[T]:
        CppSkimmingContext() noexcept
        size_t link_count
        size_t field_count
        size_t additive_field_count
        const T *const *link_fields
        size_t cost_field_index
        size_t turn_cost_field_index
        size_t cost_field_count
        size_t turn_cost_field_count

        cpp_bool needs_state_sums() noexcept
        cpp_bool has_cost_field() noexcept
        cpp_bool has_turn_cost_field() noexcept

    size_t select_link_word_count(size_t set_count) noexcept

    cdef cppclass CppSelectLinkContext "aequilibrae::paths::cpp::routing::SelectLinkContext":
        CppSelectLinkContext() noexcept
        size_t link_count
        size_t set_count
        const uint64_t *link_masks


cdef class GraphContext:
    cdef const size_t[::1] node_offsets, heads_buffer
    cdef const double[::1] costs_buffer
    cdef readonly size_t blocked_centroid_count
    cdef readonly size_t centroid_count
    cdef readonly cpp_bool block_centroid_flows, allow_uturns
    cpdef update_costs(self, object costs)
    cdef CppNodeBasedContext[double] graph_view(self) noexcept nogil


cdef class NodeBasedContext(GraphContext):
    cdef CppNodeBasedContext[double] view(self) noexcept nogil


cdef class TurnBasedContext(GraphContext):
    cdef const size_t[::1] tails_buffer, turn_offsets, turn_links
    cdef const size_t[::1] first_nodes_buffer, last_nodes_buffer
    cdef const size_t[::1] state_labels_buffer, second_labels_buffer, reversal_nodes_buffer
    cdef double[::1] turn_penalties_buffer
    cdef readonly cpp_bool use_hybrid
    cdef size_t second_label_begin, hybrid_root
    cdef CppTurnBasedContext[double] view(self) noexcept nogil


cdef class SkimmingContext:
    cdef readonly size_t link_count, field_count, additive_field_count
    cdef readonly tuple field_names
    cdef CppSkimmingContext[double] configuration
    cdef tuple field_buffers
    cdef vector[const double *] field_pointers
    cdef CppSkimmingContext[double] view(self) noexcept nogil


cdef class SelectLinkContext:
    cdef readonly size_t link_count, set_count
    cdef readonly tuple set_names
    cdef uint64_t[:, ::1] masks_buffer
    cdef CppSelectLinkContext view(self) noexcept nogil
