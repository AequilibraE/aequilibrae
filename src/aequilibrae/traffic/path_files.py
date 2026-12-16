import json
import os
import zipfile

import numpy as np
import pandas as pd
import pyarrow as pa

from aequilibrae.routing.cython.path_files import select_link_from_trees

CODEC = pa.Codec("zstd", compression_level=3)


def save_path_files(path, classes, inputs, weights):
    live = np.flatnonzero(weights > 0)
    meta = {}
    with zipfile.ZipFile(path, "w") as archive:
        for c in classes:
            base, offsets, exception_states, exception_ranks, exception_bits = inputs[c._id].driver.trees.export(live)
            routing = inputs[c._id].routing
            mapping = c.graph.mapping
            demand = c.configuration.demand
            arrays = {
                "weights": weights[live],
                "heads": np.asarray(routing.heads, dtype=np.int64),
                "tails": np.repeat(np.arange(routing.node_count), np.diff(np.asarray(routing.fs, dtype=np.int64))),
                "expansion_offsets": np.asarray(mapping.expansion_offsets, dtype=np.int64),
                "expansion_links": np.asarray(mapping.expansion_links, dtype=np.int64),
                "network_link_ids": np.asarray(mapping.network.link_ids, dtype=np.int64),
                "network_directions": np.asarray(mapping.network.directions, dtype=np.int64),
                "zones": np.asarray(demand.index, dtype=np.int64),
                "base": base,
                "exception_offsets": offsets,
                "exception_states": exception_states,
                "exception_ranks": exception_ranks,
                "exception_bits": exception_bits,
            }
            meta[c._id] = {"fields": list(demand), "arrays": {k: [a.dtype.str, a.shape] for k, a in arrays.items()}}
            for key, array in arrays.items():
                archive.writestr(f"{c._id}/{key}.zst", CODEC.compress(array, asbytes=True))
        archive.writestr("meta.json", json.dumps(meta))


def _dense(core):
    return np.asarray(core.toarray() if hasattr(core, "toarray") else core, dtype=np.float64)


def _demand_rows(matrix):
    zones = matrix.shape[0]
    used = np.zeros(zones * zones, dtype=bool)
    for name in matrix:
        used |= _dense(matrix[name]).ravel() != 0
    flat = np.flatnonzero(used)
    values = np.empty((flat.size, len(matrix)))
    for field, name in enumerate(matrix):
        values[:, field] = _dense(matrix[name]).ravel().take(flat)
    offsets = np.searchsorted(flat, np.arange(zones + 1) * zones)
    return offsets, flat % zones, values


class PathFiles:
    """Select link on any link sets from one class of a path file and that class's demand.

    .. code-block:: python

        >>> assignment.execute(path_files="paths.zip")  # doctest: +SKIP
        >>> loads, od = PathFiles("paths.zip", "car", demand).select_link({"bridge": [(1234, 1)]})  # doctest: +SKIP
    """

    def __init__(self, path, class_id, demand):
        with zipfile.ZipFile(path) as archive:
            meta = json.loads(archive.read("meta.json"))[class_id]
            self.arrays = a = {}
            for name, (dtype, shape) in meta["arrays"].items():
                size = int(np.prod(shape)) * np.dtype(dtype).itemsize
                raw = CODEC.decompress(archive.read(f"{class_id}/{name}.zst"), decompressed_size=size, asbytes=True)
                a[name] = np.frombuffer(raw, dtype=dtype).reshape(shape)
        self.fields = meta["fields"]
        self.rows = _demand_rows(demand)
        self.in_links = np.argsort(a["heads"], kind="stable")
        self.in_offsets = np.searchsorted(a["heads"][self.in_links], np.arange(a["base"].shape[1] + 1))
        bits = np.arange(a["exception_bits"].shape[1] * 64) < a["weights"].size
        self.live = np.packbits(bits, bitorder="little").view(np.uint64)
        counts = np.diff(a["expansion_offsets"])
        self.compact_of = np.full(a["network_link_ids"].size, -1)
        self.compact_of[a["expansion_links"]] = np.repeat(np.arange(counts.size), counts)
        keys = zip(a["network_link_ids"].tolist(), a["network_directions"].tolist(), strict=True)
        self.network_index = {key: i for i, key in enumerate(keys)}

    def select_link(self, select_link_sets, cores=None):
        """Selected link loads per network link and selected OD demand per set.

        :Arguments:
            **select_link_sets** (:obj:`dict`): Set names to lists of ``(link_id, direction)``. Direction 0 selects
            both directions.

            **cores** (:obj:`int`, `Optional`): Threads to use. Defaults to all.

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
                    network = self.network_index.get((link, sign))
                    if network is not None and self.compact_of[network] >= 0:
                        members[row, self.compact_of[network]] = 1

        od_sets, od_entries, od_shares, loads = select_link_from_trees(
            a["tails"],
            self.in_offsets,
            self.in_links,
            a["base"],
            a["exception_offsets"],
            a["exception_states"],
            a["exception_ranks"],
            a["exception_bits"],
            self.live,
            a["weights"],
            *self.rows,
            members,
            cores or os.cpu_count(),
        )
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
