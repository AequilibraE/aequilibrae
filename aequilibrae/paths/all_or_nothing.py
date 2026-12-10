import threading
from multiprocessing.dummy import Pool as ThreadPool

import numpy as np
from aequilibrae.paths.cython.AoN import one_to_all, assign_link_loads, assign_all_origins

from aequilibrae.utils.aeq_signal import SIGNAL
from aequilibrae.utils.interface.worker_thread import WorkerThread
from .multi_threaded_aon import MultiThreadedAoN

from aequilibrae.paths.results import AssignmentResults
from aequilibrae.paths.graph import Graph
from aequilibrae.matrix.aequilibrae_matrix import AequilibraeMatrix


class allOrNothing(WorkerThread):
    signal = SIGNAL(object)

    def __init__(self, class_name: str, matrix: AequilibraeMatrix, graph: Graph, results: AssignmentResults):
        WorkerThread.__init__(self, None)

        self.class_name = class_name
        self.matrix = matrix
        self.graph = graph
        self.results = results
        self.aux_res = MultiThreadedAoN()
        self.signal.emit(["start", self.matrix.zones, self.class_name])

        if results._graph_id != graph._id:
            raise ValueError("Results object not prepared. Use --> results.prepare(graph)")

        elif matrix.matrix_view is None:
            raise ValueError(
                "Matrix was not prepared for assignment. "
                "Please create a matrix_procedures view with all classes you want to assign"
            )

        elif not np.array_equal(matrix.index, graph.centroids):
            raise ValueError("Matrix and graph do not have compatible sets of centroids.")

    def doWork(self):
        self.execute()

    def execute(self):
        msg = f"All-or-Nothing - Traffic Class: {self.class_name} - Zones: 0/{self.matrix.zones}"
        self.signal.emit(["set_text", msg])
        self.report = []
        self.cumulative = 0
        self.aux_res.prepare(self.graph, self.results)
        self.matrix.matrix_view = self.matrix.matrix_view.reshape(
            (self.graph.num_zones, self.graph.num_zones, self.results.classes["number"])
        )
        mat = self.matrix.matrix_view
        if self.results._selected_links or self.results.save_path_file:
            pool = ThreadPool(self.results.cores)
            all_threads = {"count": 0}
            for orig in self.matrix.index:
                i = int(self.graph.nodes_to_indices[orig])
                if np.nansum(mat[i, :, :]) > 0 or self.results.num_skims > 0:
                    if self.graph.fs[i] == self.graph.fs[i + 1]:
                        self.report.append("Centroid " + str(orig) + " is not connected")
                    else:
                        pool.apply_async(self.func_assig_thread, args=(orig, all_threads))
            pool.close()
            pool.join()
        else:
            self._assign_all_origins(mat)
        val = self.matrix.index.shape[0]
        msg = f"All-or-Nothing - Traffic Class: {self.class_name} - Zones: {val}/{self.matrix.zones}"
        self.signal.emit(["set_text", msg])
        # TODO: Multi-thread this sum
        self.results.compact_link_loads = np.sum(self.aux_res.temp_link_loads, axis=0)
        assign_link_loads(
            self.results.link_loads, self.results.compact_link_loads, self.results.crosswalk, self.results.cores
        )

    def _assign_all_origins(self, mat):
        """Same origins and per-origin work as the thread pool path, in one nogil call."""
        g = self.graph
        index = np.asarray(self.matrix.index)
        rows = g.nodes_to_indices[index].astype(np.int64)
        # in batches of rows: mat[rows] at once would copy the whole demand matrix (~8 MB temporaries at most)
        step = max(1, (1 << 20) // max(1, mat.shape[1] * mat.shape[2]))
        has_demand = np.concatenate(
            [np.nansum(mat[rows[k : k + step]], axis=(1, 2)) > 0 for k in range(0, rows.shape[0], step)]
            or [np.zeros(0, dtype=bool)]
        )
        selected = has_demand | (self.results.num_skims > 0)
        connected = g.fs[rows] != g.fs[rows + 1]
        for orig in index[selected & ~connected]:
            self.report.append("Centroid " + str(orig) + " is not connected")
        origins = np.ascontiguousarray(g.compact_nodes_to_indices[index[selected & connected]], dtype=np.int64)

        aux = self.aux_res
        skims = len(g.skim_fields)
        nodes = g.compact_num_nodes
        destinations = np.zeros((self.results.cores, nodes), dtype=np.uint8)
        if skims > 0:
            graph_skims = g.compact_skims
            final_skims = self.results.skims.matrix_view
        else:
            graph_skims = np.zeros((1, 1))
            final_skims = np.zeros((1, 1, 1))
        assign_all_origins(
            origins,
            mat,
            g.compact_cost,
            g.compact_fs,
            g.compact_graph.id.to_numpy(copy=False),
            g.compact_graph.b_node.to_numpy(copy=False),
            aux.temp_b_nodes,
            aux.predecessors,
            aux.connectors,
            aux.reached_first,
            destinations,
            aux.node_loads,
            aux.temp_link_loads,
            graph_skims,
            aux.temporary_skims,
            final_skims,
            g.num_zones,
            nodes,
            skims,
            bool(g.block_centroid_flows),
            self.results.cores,
        )
        self.cumulative = len(origins)

    def func_assig_thread(self, origin, all_threads):
        thread_id = threading.get_ident()
        th = all_threads.get(thread_id, all_threads["count"])
        if th == all_threads["count"]:
            all_threads[thread_id] = all_threads["count"]
            all_threads["count"] += 1

        x = one_to_all(origin, self.matrix, self.graph, self.results, self.aux_res, th)
        self.cumulative += 1
        if x != origin:
            self.report.append(x)
        if self.cumulative % 10 == 0:
            msg = f"All-or-Nothing - Traffic Class: {self.class_name} - Zones: {self.cumulative}/{self.matrix.zones}"
            self.signal.emit(["set_text", msg])
