"""Path files: every origin's shortest-path trees from all assignment iterations, for select link afterwards.

A tree is one byte per graph state: the position of the state's incoming link among the links entering it,
or 255 where no demand passes. During the run each iteration's trees are streamed to a temporary file as
compressed changes from the previous iteration. After the run, iterations whose weight in the result is zero
are dropped and each origin's trees are merged into a base byte per state, plus exceptions that name another
incoming link with the iterations (one bit each) that used it. Select link then takes one pass per origin
for all iterations, with no shortest-path search.

The file keeps the trees, iteration weights and link mapping but not the demand, which is usually most of the data:
queries take the assignment's demand matrix, checked against the per-origin totals saved here.
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from aequilibrae.routing.cython.path_files import select_link_from_trees

NO_RANK = 255
BLOCK = 64  # origins per compressed block of the temporary stream
CODEC = pa.Codec("zstd", compression_level=3)
PACKED = ("base", "exception_states", "exception_ranks", "exception_bits")


class PathFileWriter:
    """Stream one class's trees during assignment and merge them into its path file at the end."""

    def __init__(self, folder, prepared_class, inputs):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / f"{prepared_class._id}.npz"
        self.prepared_class = prepared_class
        self.inputs = inputs
        self.stream = open(self.path.with_suffix(".tmp"), "wb")
        self.iterations = []  # (offset, size) of each origin block, per iteration
        self.previous = None

    def add(self, ranks):
        """Append one iteration's trees [zones, states] as changes from the previous iteration."""
        if self.previous is None:
            self.previous = np.full_like(ranks, NO_RANK)
        blocks = []
        for start in range(0, ranks.shape[0], BLOCK):
            delta = np.bitwise_xor(ranks[start : start + BLOCK], self.previous[start : start + BLOCK])
            data = CODEC.compress(delta, asbytes=True)
            blocks.append((self.stream.tell(), len(data)))
            self.stream.write(data)
        self.iterations.append(blocks)
        self.previous[...] = ranks

    def finish(self, weights):
        """Merge the iterations with non-zero weight and write the path file."""
        self.stream.close()
        live = np.flatnonzero(weights > 0)
        position = np.full(len(self.iterations), -1)
        position[live] = np.arange(live.size)
        words = max(1, -(-live.size // 64))
        zones, states = self.previous.shape
        base = np.full((zones, states), NO_RANK, dtype=np.uint8)
        exceptions = []

        with open(self.stream.name, "rb") as stream:
            for block, start in enumerate(range(0, zones, BLOCK)):
                rows = min(BLOCK, zones - start)
                current = np.full((rows, states), NO_RANK, dtype=np.uint8)
                block_base = base[start : start + rows]
                keys, bits_at = [], []
                for iteration, blocks in enumerate(self.iterations):
                    offset, size = blocks[block]
                    stream.seek(offset)
                    delta = CODEC.decompress(stream.read(size), decompressed_size=rows * states, asbytes=True)
                    current ^= np.frombuffer(delta, dtype=np.uint8).reshape(rows, states)
                    if position[iteration] < 0:
                        continue
                    used = current != NO_RANK
                    first = used & (block_base == NO_RANK)
                    block_base[first] = current[first]
                    flat = np.flatnonzero(used & (current != block_base))
                    keys.append(flat * 256 + current.ravel()[flat])
                    bits_at.append(np.full(flat.size, position[iteration]))
                exceptions.append(_merge_exceptions(keys, bits_at, words, start, states))
        os.remove(self.stream.name)

        origins, exception_states, exception_ranks, exception_bits = (
            np.concatenate(x) for x in zip(*exceptions, strict=True)
        )
        mapping = self.prepared_class.graph.mapping
        routing = self.inputs.routing
        heads = np.asarray(routing.heads, dtype=np.int64)
        demand = self.prepared_class.configuration.demand
        arrays = {
            "weights": weights[live],
            "iterations": live + 1,
            "heads": heads,
            "tails": np.repeat(np.arange(routing.node_count), np.diff(np.asarray(routing.fs, dtype=np.int64))),
            "expansion_offsets": np.asarray(mapping.expansion_offsets, dtype=np.int64),
            "expansion_links": np.asarray(mapping.expansion_links, dtype=np.int64),
            "network_link_ids": np.asarray(mapping.network.link_ids, dtype=np.int64),
            "network_directions": np.asarray(mapping.network.directions, dtype=np.int64),
            "zones": np.asarray(demand.index, dtype=np.int64),
            "demand_totals": _demand_totals(demand),
            "base": base,
            "exception_offsets": np.searchsorted(origins, np.arange(zones + 1)).astype(np.int64),
            "exception_states": exception_states.astype(np.uint32),
            "exception_ranks": exception_ranks.astype(np.uint8),
            "exception_bits": exception_bits,
        }
        meta = {"class": self.prepared_class._id, "fields": list(demand), "packed": {}}
        for name in PACKED:
            array = arrays[name]
            meta["packed"][name] = [array.dtype.str, list(array.shape)]
            arrays[name] = np.frombuffer(CODEC.compress(np.ascontiguousarray(array), asbytes=True), dtype=np.uint8)
        np.savez(self.path, meta=json.dumps(meta), **arrays)


def _merge_exceptions(keys, bits_at, words, start, states):
    """Group one block's (state, rank, iteration) records into exceptions with iteration bit masks."""
    keys = np.concatenate(keys) if keys else np.zeros(0, dtype=np.int64)
    bits_at = np.concatenate(bits_at) if bits_at else np.zeros(0, dtype=np.int64)
    order = np.argsort(keys, kind="stable")
    keys, bits_at = keys[order], bits_at[order]
    unique, first = np.unique(keys, return_index=True)
    bits = np.zeros((unique.size, words), dtype=np.uint64)
    if unique.size:
        shifted = np.left_shift(np.uint64(1), (bits_at % 64).astype(np.uint64))
        for word in range(words):
            bits[:, word] = np.bitwise_or.reduceat(np.where(bits_at // 64 == word, shifted, np.uint64(0)), first)
    flat = unique // 256
    return start + flat // states, flat % states, unique % 256, bits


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
    """One class's path file and its demand: select link on any link sets, without the network or another assignment.

    .. code-block:: python

        >>> assignment.execute(max_iterations=50, path_files=folder)  # doctest: +SKIP
        >>> files = PathFiles(folder / "car.npz", demand)  # doctest: +SKIP
        >>> loads, od = files.select_link({"bridge": [(1234, 1)]})  # doctest: +SKIP
    """

    def __init__(self, path, demand):
        with np.load(path) as data:
            self.meta = json.loads(str(data["meta"]))
            arrays = {name: data[name] for name in data.files if name != "meta"}
        for name, (dtype, shape) in self.meta["packed"].items():
            size = int(np.prod(shape)) * np.dtype(dtype).itemsize
            raw = CODEC.decompress(arrays[name], decompressed_size=size, asbytes=True)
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
