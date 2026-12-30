"""Calls walk.cpp: builds the graph of an HNSWIndex, and searches it as flat arrays."""
import ctypes
from pathlib import Path

import numpy as np

LIBRARY = Path(__file__).with_name("walk.so")


class Graph(ctypes.Structure):
    _fields_ = [("vectors", ctypes.c_void_p), ("offsets", ctypes.c_void_p), ("links", ctypes.c_void_p),
                ("nodes", ctypes.c_int64), ("dim", ctypes.c_int64), ("layers", ctypes.c_int64),
                ("entry", ctypes.c_int32)]


def load_library():
    if not LIBRARY.exists():
        raise RuntimeError("the C++ code is not compiled, run: make")
    library = ctypes.CDLL(str(LIBRARY))
    library.vecstore_search.argtypes = [ctypes.POINTER(Graph), ctypes.c_void_p, ctypes.c_int64,
                                        ctypes.c_void_p, ctypes.c_void_p]
    library.vecstore_search.restype = ctypes.c_int64
    library.vecstore_build.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p, ctypes.c_int64,
                                       ctypes.c_int64, ctypes.c_bool, ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p,
                                       ctypes.c_void_p]
    library.vecstore_build.restype = None
    return library


def build_layers(vectors, levels, M, ef_construction, heuristic_select, layer0_full_links):
    """For each layer, node -> neighbors. Node i is on layers 0 to levels[i]."""
    library = load_library()
    nodes, dim = vectors.shape
    levels = np.asarray(levels, dtype=np.int32)
    first_upper = np.cumsum(levels, dtype=np.int64) - levels
    ground = np.zeros((nodes, 2 * M + 2), dtype=np.int32)
    upper = np.zeros((int(levels.sum()), M + 2), dtype=np.int32)
    library.vecstore_build(vectors.ctypes.data, nodes, dim, levels.ctypes.data, M, ef_construction, heuristic_select,
                           layer0_full_links, first_upper.ctypes.data, ground.ctypes.data, upper.ctypes.data)
    # a row is the number of links, then the links
    layers = [{node: row[1 : 1 + row[0]] for node, row in enumerate(ground.tolist())}]
    for layer in range(1, int(levels.max()) + 1):
        members = np.flatnonzero(levels >= layer)
        rows = upper[first_upper[members] + layer - 1].tolist()
        layers.append({node: row[1 : 1 + row[0]] for node, row in zip(members.tolist(), rows)})
    return layers


class PackedGraph:
    def __init__(self, vectors, layers, entry):
        """vectors: one unit-length row per node. layers: for each layer, node -> neighbors."""
        nodes, dim = vectors.shape
        self._search = load_library().vecstore_search
        self._vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        counts = np.array([[len(layer.get(node, ())) for node in range(nodes)] for layer in layers], dtype=np.int64)
        ends = np.cumsum(counts).reshape(counts.shape)
        # every layer starts where the one before it ended
        self._offsets = np.column_stack([ends[:, 0] - counts[:, 0], ends])
        self._links = np.fromiter((n for layer in layers for node in range(nodes) for n in layer.get(node, ())),
                                  dtype=np.int32, count=int(counts.sum()))
        self._graph = Graph(self._vectors.ctypes.data, self._offsets.ctypes.data, self._links.ctypes.data,
                            nodes, dim, len(layers), entry)
        self._nodes = nodes

    def search(self, query, ef):
        """The nodes that the walk finds and their distances, nearest first."""
        ef = min(ef, self._nodes)
        nodes, distances = np.empty(ef, dtype=np.int32), np.empty(ef, dtype=np.float32)
        found = self._search(self._graph, query.ctypes.data, ef, nodes.ctypes.data, distances.ctypes.data)
        return nodes[:found].tolist(), distances[:found].tolist()
