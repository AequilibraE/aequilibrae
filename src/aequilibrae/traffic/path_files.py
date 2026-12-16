"""Path files: every origin's shortest-path trees from all assignment iterations, for select link afterwards.

A tree is one byte per graph state: the position of the state's incoming link among the links entering it,
or 255 where no demand passes. The AoN workers merge each origin's tree, as soon as it is searched, into a base
byte per state plus exceptions that name another incoming link with the iterations (one bit each) that used it.
After the run, iterations whose weight in the result is zero are dropped. Select link then takes one pass per
origin for all iterations, with no shortest-path search.

One file holds every class of an assignment: a zip, stored without zip compression, with ``meta.json`` naming
each class's demand fields and arrays (dtype and shape), and each array compressed with zstd as
``<class>/<array>.zst``. It keeps the trees, iteration weights and link mapping but not the demand, which is
usually most of the data: queries take the assignment's demand matrix, checked against the per-origin totals
saved here.
"""

import json
import os
import zipfile

import numpy as np
import pandas as pd
import pyarrow as pa

from aequilibrae.routing.cython.path_files import select_link_from_trees

CODEC = pa.Codec("zstd", compression_level=3)
FORMAT = 1


class PathFileWriter:
    """Write every class's trees, as its AoN workers merged them during assignment, into one path file."""

    def __init__(self, path):
        self.path = path
        self.classes = {}

    def add(self, prepared_class, inputs):
        self.classes[prepared_class._id] = (prepared_class, inputs)

    def save(self, weights, path=None):
        """Write the trees of the iterations with non-zero weight."""
        live = np.flatnonzero(weights > 0)
        classes = {}
        with zipfile.ZipFile(path or self.path, "w") as archive:
            for name, (prepared_class, inputs) in self.classes.items():
                demand = prepared_class.configuration.demand
                classes[name] = {"fields": list(demand), "arrays": {}}
                for key, array in _class_arrays(prepared_class, inputs, weights, live).items():
                    array = np.ascontiguousarray(array)
                    classes[name]["arrays"][key] = [array.dtype.str, list(array.shape)]
                    archive.writestr(f"{name}/{key}.zst", CODEC.compress(array, asbytes=True))
            archive.writestr("meta.json", json.dumps({"format": FORMAT, "classes": classes}))


def _class_arrays(prepared_class, inputs, weights, live):
    base, offsets, exception_states, exception_ranks, exception_bits = inputs.driver.trees.export(live)
    mapping = prepared_class.graph.mapping
    routing = inputs.routing
    demand = prepared_class.configuration.demand
    return {
        "weights": weights[live],
        "iterations": live + 1,
        "heads": np.asarray(routing.heads, dtype=np.int64),
        "tails": np.repeat(np.arange(routing.node_count), np.diff(np.asarray(routing.fs, dtype=np.int64))),
        "expansion_offsets": np.asarray(mapping.expansion_offsets, dtype=np.int64),
        "expansion_links": np.asarray(mapping.expansion_links, dtype=np.int64),
        "network_link_ids": np.asarray(mapping.network.link_ids, dtype=np.int64),
        "network_directions": np.asarray(mapping.network.directions, dtype=np.int64),
        "zones": np.asarray(demand.index, dtype=np.int64),
        "demand_totals": _demand_totals(demand),
        "base": base,
        "exception_offsets": offsets,
        "exception_states": exception_states,
        "exception_ranks": exception_ranks,
        "exception_bits": exception_bits,
    }


def _dense(core):
    return np.asarray(core.toarray() if hasattr(core, "toarray") else core, dtype=np.float64)


def _demand_totals(matrix):
    """Each origin's total per demand field [zones, fields]."""
    return np.stack([_dense(matrix[name]).sum(axis=1) for name in matrix], axis=1)


def _demand_rows(matrix):
    """Non-zero demand as rows per origin: offsets, destination indices and values [entries, fields]."""
    zones = matrix.shape[0]
    used = np.zeros(zones * zones, dtype=bool)
    for name in matrix:
        used |= _dense(matrix[name]).ravel() != 0
    flat = np.flatnonzero(used)
    values = np.empty((flat.size, len(matrix)))
    for field, name in enumerate(matrix):
        values[:, field] = _dense(matrix[name]).ravel().take(flat)
    offsets = np.searchsorted(flat, np.arange(zones + 1) * zones).astype(np.int64)
    return offsets, flat % zones, values


class PathFiles:
    """One class from a path file, with its demand: select link on any link sets, without the network or another
    assignment.

    .. code-block:: python

        >>> assignment.execute(max_iterations=50, path_files=folder / "paths.zip")  # doctest: +SKIP
        >>> files = PathFiles(folder / "paths.zip", "car", demand)  # doctest: +SKIP
        >>> loads, od = files.select_link({"bridge": [(1234, 1)]})  # doctest: +SKIP
    """

    def __init__(self, path, class_id, demand):
        with zipfile.ZipFile(path) as archive:
            self.meta = json.loads(archive.read("meta.json"))["classes"][class_id]
            arrays = {}
            for name, (dtype, shape) in self.meta["arrays"].items():
                size = int(np.prod(shape)) * np.dtype(dtype).itemsize
                raw = CODEC.decompress(archive.read(f"{class_id}/{name}.zst"), decompressed_size=size, asbytes=True)
                arrays[name] = np.frombuffer(raw, dtype=dtype).reshape(shape)
        self.arrays = arrays
        self.fields = self.meta["fields"]
        if not np.array_equal(np.asarray(demand.index), arrays["zones"]) or list(demand) != self.fields:
            raise ValueError("Demand must have the assignment's zones and fields")
        if not np.allclose(_demand_totals(demand), arrays["demand_totals"]):
            raise ValueError("Demand differs from the assignment's")
        self.rows = _demand_rows(demand)

        heads = arrays["heads"]
        self.in_links = np.argsort(heads, kind="stable").astype(np.int64)
        self.in_offsets = np.searchsorted(heads[self.in_links], np.arange(arrays["base"].shape[1] + 1)).astype(np.int64)
        words = arrays["exception_bits"].shape[1]
        self.weights = np.zeros(words * 64)
        self.weights[: arrays["weights"].size] = arrays["weights"]
        self.live = np.zeros(words, dtype=np.uint64)
        for position in range(arrays["weights"].size):
            self.live[position // 64] |= np.uint64(1) << np.uint64(position % 64)

        counts = np.diff(arrays["expansion_offsets"])
        self.compact_of = np.full(arrays["network_link_ids"].size, -1, dtype=np.int64)
        self.compact_of[arrays["expansion_links"]] = np.repeat(np.arange(counts.size), counts)
        self.network_index = {
            (int(link), int(direction)): i
            for i, (link, direction) in enumerate(
                zip(arrays["network_link_ids"], arrays["network_directions"], strict=True)
            )
        }

    def compact_select_link(self, members, cores=None):
        """Select link for compact-link membership [sets, links].

        Returns the selected OD pairs as set, demand entry and share of its demand, and loads [sets, links, fields].
        """
        a = self.arrays
        return select_link_from_trees(
            a["tails"],
            self.in_offsets,
            self.in_links,
            a["base"],
            a["exception_offsets"],
            a["exception_states"],
            a["exception_ranks"],
            a["exception_bits"],
            self.live,
            self.weights,
            *self.rows,
            np.ascontiguousarray(members, dtype=np.uint8),
            cores or os.cpu_count(),
        )

    def select_link(self, select_link_sets, cores=None):
        """Selected link loads per network link, and selected OD demand per set.

        :Arguments:
            **select_link_sets** (:obj:`dict`): Names to lists of ``(link_id, direction)``, as for
            :class:`TrafficClass`. Direction 0 selects both directions.

        :Returns:
            **loads** (:obj:`pd.DataFrame`): One row per directed link, one column per set and demand field.

            **od** (:obj:`dict`): Set name to a :obj:`pd.DataFrame` of origin, destination and demand fields.
        """
        a = self.arrays
        names = list(select_link_sets)
        members = np.zeros((len(names), a["heads"].size), dtype=np.uint8)
        for row, name in enumerate(names):
            for link, direction in select_link_sets[name]:
                for sign in (1, -1) if direction == 0 else (direction,):
                    network = self.network_index.get((int(link), sign))
                    if network is not None and self.compact_of[network] >= 0:
                        members[row, self.compact_of[network]] = 1

        od_sets, od_entries, od_shares, loads = self.compact_select_link(members, cores)
        present = self.compact_of >= 0
        columns = {"link_id": a["network_link_ids"], "direction": a["network_directions"]}
        for row, name in enumerate(names):
            for field, field_name in enumerate(self.fields):
                column = np.zeros(present.size)
                column[present] = loads[row, self.compact_of[present], field]
                columns[f"{name}_{field_name}"] = column
        frame = pd.DataFrame(columns)

        offsets, destinations, values = self.rows
        tables = {}
        for row, name in enumerate(names):
            entries = od_entries[od_sets == row]
            shares = od_shares[od_sets == row]
            origins = np.searchsorted(offsets, entries, side="right") - 1
            table = pd.DataFrame({"origin": a["zones"][origins], "destination": a["zones"][destinations[entries]]})
            for field, field_name in enumerate(self.fields):
                table[field_name] = shares * values[entries, field]
            tables[name] = table.sort_values(["origin", "destination"], ignore_index=True)
        return frame, tables
