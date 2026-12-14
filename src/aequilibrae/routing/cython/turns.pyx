# cython: boundscheck=False, wraparound=False, initializedcheck=False
import numpy as np

from libc.math cimport fmod
from libc.stdint cimport int8_t, int64_t, uint8_t


cdef void _bucket(const int64_t[::1] keys, int64_t[::1] fs, int64_t[::1] order) noexcept nogil:
    # Counting sort of positions by key into CSR offsets ``fs``. Negative keys are left out.
    cdef Py_ssize_t i, n = fs.shape[0] - 1

    for i in range(keys.shape[0]):
        if keys[i] >= 0:
            fs[keys[i] + 1] += 1
    for i in range(n):
        fs[i + 1] += fs[i]
    for i in range(keys.shape[0]):
        if keys[i] >= 0:
            order[fs[keys[i]]] = i
            fs[keys[i]] += 1
    for i in range(n, 0, -1):
        fs[i] = fs[i - 1]
    fs[0] = 0


def turn_table(
    const int64_t[::1] tails,
    const int64_t[::1] heads,
    const int64_t[::1] arc_links,
    const int8_t[::1] arc_dirs,
    const int64_t[::1] node_ids,
    const int64_t[::1] turn_from,
    const int64_t[::1] turn_via,
    const int64_t[::1] turn_to,
    const uint8_t[::1] turn_banned,
    const double[::1] arc_headings,
    bint allow_uturns,
):
    cdef:
        Py_ssize_t node, i, j, t, count = 0, node_count = node_ids.shape[0]
        int64_t size = 0, in_arc, out_arc, from_node, to_node, row
        bint allowed, angles = arc_headings.shape[0] > 0
        int64_t[::1] in_fs = np.zeros(node_count + 1, dtype=np.int64)
        int64_t[::1] out_fs = np.zeros(node_count + 1, dtype=np.int64)
        int64_t[::1] turn_fs = np.zeros(node_count + 1, dtype=np.int64)
        int64_t[::1] in_arcs = np.empty(tails.shape[0], dtype=np.int64)
        int64_t[::1] out_arcs = np.empty(tails.shape[0], dtype=np.int64)
        int64_t[::1] turn_rows = np.empty(turn_via.shape[0], dtype=np.int64)
        int64_t[::1] from_link_v, to_link_v, from_node_v, via_node_v, to_node_v
        int8_t[::1] from_dir_v, to_dir_v
        double[::1] angle_v

    with nogil:
        _bucket(heads, in_fs, in_arcs)
        _bucket(tails, out_fs, out_arcs)
        _bucket(turn_via, turn_fs, turn_rows)
        for node in range(node_count):
            size += (in_fs[node + 1] - in_fs[node]) * (out_fs[node + 1] - out_fs[node])

    dtypes = (np.int64, np.int8, np.int64, np.int8, np.int64, np.int64, np.int64, np.float64)
    columns = [np.empty(size if k < 7 or angles else 0, dtype=dtype) for k, dtype in enumerate(dtypes)]
    from_link_v, from_dir_v, to_link_v, to_dir_v, from_node_v, via_node_v, to_node_v, angle_v = columns

    with nogil:
        for node in range(node_count):
            for i in range(in_fs[node], in_fs[node + 1]):
                in_arc = in_arcs[i]
                from_node = tails[in_arc]
                for j in range(out_fs[node], out_fs[node + 1]):
                    out_arc = out_arcs[j]
                    to_node = heads[out_arc]
                    allowed = allow_uturns or from_node != to_node
                    # A ban always wins; an explicit penalty makes a U-turn possible, as in routing.
                    for t in range(turn_fs[node], turn_fs[node + 1]):
                        row = turn_rows[t]
                        if turn_from[row] == from_node and turn_to[row] == to_node:
                            if turn_banned[row]:
                                allowed = False
                                break
                            allowed = True
                    if allowed:
                        from_link_v[count] = arc_links[in_arc]
                        from_dir_v[count] = arc_dirs[in_arc]
                        to_link_v[count] = arc_links[out_arc]
                        to_dir_v[count] = arc_dirs[out_arc]
                        from_node_v[count] = node_ids[from_node]
                        via_node_v[count] = node_ids[node]
                        to_node_v[count] = node_ids[to_node]
                        if angles:
                            # Degrees in [-180, 180), left turns positive.
                            angle_v[count] = fmod(arc_headings[out_arc] - arc_headings[in_arc] + 540.0, 360.0) - 180.0
                        count += 1

    return [column[:count] for column in columns[: 8 if angles else 7]]
