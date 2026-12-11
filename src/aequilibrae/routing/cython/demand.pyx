"""Pack assignment demand and prepare its fixed origins and targets."""

import numpy as np
cimport cython
from libc.stddef cimport size_t
from libcpp cimport bool as cpp_bool

from aequilibrae.matrix.aequilibrae_matrix import AequilibraeMatrix, AequilibraeSparseMatrix
from aequilibrae.matrix.cython.dense_matrix cimport DenseMatrix
from aequilibrae.matrix.cython.sparse_matrix cimport SparseMatrix
from aequilibrae.matrix.cython.matrix_base cimport _MatrixBase
from aequilibrae.utils.cython.array_allocations cimport array


def assignment_demand(matrix, centroids, *, transpose=False):
    """Copy named matrices into fixed, packed dense or sparse demand, optionally transposed."""
    if not isinstance(matrix, (AequilibraeMatrix, AequilibraeSparseMatrix)):
        raise TypeError("Demand must be an AequilibraeMatrix or AequilibraeSparseMatrix")
    if not np.array_equal(matrix.index, centroids):
        raise ValueError("Matrix and graph must have the same centroid order")
    if not matrix or not len(centroids) or matrix.shape != (len(centroids), len(centroids)):
        raise ValueError("Demand must have shape (zones, zones, classes)")

    if isinstance(matrix, AequilibraeSparseMatrix):
        packed = SparseMatrix.from_matrix(matrix, dtype=np.float64, transpose=transpose)
    else:
        packed = DenseMatrix.from_matrix(matrix, dtype=np.float64, transpose=transpose)
    validate_demand(packed, len(centroids))
    return packed


def validate_demand(demand, nodes, *, dtype=np.float64):
    """Check demand dimensions, required dtype and values, and return its shape."""
    if not isinstance(demand, (DenseMatrix, SparseMatrix)):
        raise TypeError("demand must be a DenseMatrix or SparseMatrix")
    if demand.dtype != np.dtype(dtype):
        raise TypeError(f"demand must have dtype {np.dtype(dtype).name}")

    shape = (demand.origin_count, demand.destination_count, demand.field_count)
    if shape[0] != shape[1] or not 1 <= shape[0] <= nodes or shape[2] < 1:
        raise ValueError("demand must have shape (zones, zones, classes), zones <= node_count, classes >= 1")

    values = np.asarray((<_MatrixBase>demand)._values)
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("Demand values must be finite and nonnegative")

    return shape


@cython.boundscheck(False)
@cython.wraparound(False)
cdef size_t _dense_active_origins(
    const cython.floating *data,
    size_t zones,
    size_t dests,
    size_t fields,
    size_t[::1] out,
) noexcept nogil:
    cdef size_t origin, idx, count = 0
    cdef size_t row_stride = dests * fields

    for origin in range(zones):
        for idx in range(origin * row_stride, (origin + 1) * row_stride):
            if data[idx] != 0:
                out[count] = origin
                count += 1
                break
    return count


@cython.boundscheck(False)
@cython.wraparound(False)
cdef void _dense_destination_masks(
    const cython.floating *data,
    size_t zones,
    size_t fields,
    cpp_bool[:, ::1] masks,
    size_t[::1] counts,
) noexcept nogil:
    cdef size_t origin, dest, field, count, offset
    cdef cpp_bool active

    for origin in range(zones):
        count = 0
        offset = origin * zones * fields
        for dest in range(zones):
            active = False
            for field in range(fields):
                if data[offset + dest * fields + field] != 0:
                    active = True
                    break
            masks[origin, dest] = active
            count += active
        counts[origin] = count


def choose_origins(origins, _MatrixBase demand, skimming: bool):
    """Choose origins once; each OD output row must have just one writer."""
    cdef size_t zones = demand.origin_count
    cdef size_t dests = demand.destination_count
    cdef size_t fields = demand.field_count
    cdef size_t count = 0
    cdef size_t[::1] out_view

    if origins is None:
        if skimming:
            return np.arange(zones, dtype=np.uintp)
        if isinstance(demand, SparseMatrix):
            if fields == 0:
                return np.empty(0, dtype=np.uintp)
            row_index = np.asarray((<SparseMatrix>demand).row_index)
            return np.flatnonzero(row_index[1:] > row_index[:-1]).astype(np.uintp)
        out = np.empty(zones, dtype=np.uintp)
        if zones:
            out_view = out
            if demand._float32:
                count = _dense_active_origins(<const float *>demand._data, zones, dests, fields, out_view)
            else:
                count = _dense_active_origins(<const double *>demand._data, zones, dests, fields, out_view)
        return out if count == zones else np.ascontiguousarray(out[:count], dtype=np.uintp)

    indices = np.asarray(origins)
    if indices.ndim != 1 or (indices.size and indices.dtype.kind not in "iu"):
        raise ValueError("origins must be centroid indices")

    indices = np.sort(indices)
    if np.any(indices < 0) or np.any(indices >= zones):
        raise ValueError("origins must be centroid indices")
    if np.any(indices[1:] == indices[:-1]):
        raise ValueError("origins must be unique (workers write disjoint OD rows)")

    return np.asarray(indices, dtype=np.uintp)


def make_destination_masks(_MatrixBase demand, nodes: int, skimming: bool):
    """Prepare fixed targets, sharing one all-centroid mask when skimming."""
    cdef cpp_bool[:, ::1] masks
    cdef size_t[::1] counts_view
    cdef size_t zones = demand.origin_count
    cdef size_t fields = demand.field_count

    if skimming:
        masks = array[cpp_bool]((1, zones), True, True)
        counts = np.array([zones], dtype=np.uintp)
    elif isinstance(demand, SparseMatrix):
        masks = array[cpp_bool]((0, 0), False, False)
        if fields == 0:
            counts = np.zeros(zones, dtype=np.uintp)
        else:
            row_index = np.asarray((<SparseMatrix>demand).row_index)
            counts = np.subtract(row_index[1:], row_index[:-1], dtype=np.uintp)
    else:
        masks = array[cpp_bool]((zones, zones), False, False)
        counts = np.empty(zones, dtype=np.uintp)
        if zones:
            counts_view = counts
            if demand._float32:
                _dense_destination_masks(<const float *>demand._data, zones, fields, masks, counts_view)
            else:
                _dense_destination_masks(<const double *>demand._data, zones, fields, masks, counts_view)

    counts.flags.writeable = False
    return masks, counts
