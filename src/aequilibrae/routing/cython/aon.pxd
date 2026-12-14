from libc.stddef cimport size_t
from libcpp cimport bool as cpp_bool

from aequilibrae.routing.cython.context cimport CppSkimmingContext, CppSelectLinkContext
from aequilibrae.routing.cython.demand cimport DenseDemandRow, SparseDemandRow
from aequilibrae.routing.cython.outputs cimport CppLoadingOutputs, CppSelectLinkLoadingOutputsView
from aequilibrae.routing.cython.search_query cimport CppSearchQuery
from aequilibrae.routing.cython.search_results cimport CppMutableSearchResults
from aequilibrae.routing.cython.workspaces cimport CppAoNWorkspace


cdef extern from "aon.hpp" namespace "aequilibrae::paths::cpp::routing" nogil:
    cdef cppclass CppAoNOrigin "aequilibrae::paths::cpp::routing::AoNOrigin"[DemandRow]:
        CppAoNOrigin() noexcept

        CppSearchQuery search
        DemandRow loading

    cdef cppclass CppAoNInputs "aequilibrae::paths::cpp::routing::AoNInputs"[T]:
        CppAoNInputs() noexcept

        CppSkimmingContext[T] skimming
        CppSelectLinkContext selection

    cdef cppclass CppAoNWorkerView "aequilibrae::paths::cpp::routing::AoNWorkerView"[T]:
        CppAoNWorkerView() noexcept

        CppMutableSearchResults[T] search
        CppAoNWorkspace[T] workspace
        CppLoadingOutputs[T] loading
        CppSelectLinkLoadingOutputsView[T] selected_loading
        cpp_bool *target_mask

        T turn_cost_total
        T unassigned_demand
        void reset() noexcept

    void cpp_set_sparse_target_mask "aequilibrae::paths::cpp::routing::set_sparse_target_mask"[DemandRow](
        const DemandRow &demand,
        cpp_bool *target_mask,
        cpp_bool value,
    ) noexcept


ctypedef fused AoNOriginView:
    CppAoNOrigin[DenseDemandRow]
    CppAoNOrigin[SparseDemandRow]
