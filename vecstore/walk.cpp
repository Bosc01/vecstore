// HNSWIndex.add and HNSWIndex.search of vecstore/hnsw.py in C++. The walk visits
// the same nodes in the same order, and a build makes the same links. A search
// only reads the arrays it is given, so several threads can search one index at
// the same time.
#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace {

constexpr int64_t CACHE_LINE = 64 / sizeof(float);

struct Graph {
    const float* vectors;    // nodes x dim, unit length
    const int64_t* offsets;  // layers x (nodes + 1), positions in links
    const int32_t* links;    // node n on layer l has links[offsets[l][n] .. offsets[l][n + 1]]
    int64_t nodes, dim, layers;
    int32_t entry;
};

struct Vectors {
    const float* data;
    int64_t dim, nodes;
    const float* operator[](int64_t node) const { return data + node * dim; }
};

struct Item {
    float distance;
    uint32_t order;  // breaks ties the way the Python heaps do
    int32_t node;
};

// both are "less" for a std heap, which keeps its greatest item in front
bool nearest_first(const Item& a, const Item& b) {
    return a.distance != b.distance ? a.distance > b.distance : a.order > b.order;
}
bool furthest_first(const Item& a, const Item& b) {
    return a.distance != b.distance ? a.distance < b.distance : a.order > b.order;
}

float dot(const float* a, const float* b, int64_t dim) {
    // 32 running sums, which the compiler turns into vector instructions
    constexpr int64_t LANES = 32;
    float sums[LANES] = {};
    int64_t i = 0;
    for (; i + LANES <= dim; i += LANES)
        for (int64_t j = 0; j < LANES; ++j) sums[j] += a[i + j] * b[i + j];
    float total = 0;
    for (float sum : sums) total += sum;
    for (; i < dim; ++i) total += a[i] * b[i];
    return total;
}

// Which nodes this walk has seen. A new walk raises the mark, so nothing has to
// be cleared. One per thread, shared by every index that thread searches.
struct Visited {
    std::vector<uint32_t> marks;
    uint32_t mark = 0;

    void start(int64_t nodes) {
        if (int64_t(marks.size()) < nodes) marks.resize(nodes, 0);
        if (++mark == 0) {
            std::fill(marks.begin(), marks.end(), 0);
            mark = 1;
        }
    }
    bool add(int32_t node) {
        if (marks[node] == mark) return false;
        marks[node] = mark;
        return true;
    }
};

float distance_between(const float* a, const float* b, int64_t dim) { return 1.0f - dot(a, b, dim); }

// links(node) gives the begin and end of the links of a node on this layer.
// found starts as the nodes to walk from and ends as the ef nearest, nearest first.
template <class Links>
void search_layer(const Vectors& vectors, const Links& links, const float* query, size_t ef, std::vector<Item>& found) {
    thread_local Visited visited;
    thread_local std::vector<Item> open;
    thread_local std::vector<int32_t> fresh;

    visited.start(vectors.nodes);
    uint32_t order = 0;
    for (Item& start : found) {
        visited.add(start.node);
        start.order = order++;
    }
    open = found;
    std::make_heap(open.begin(), open.end(), nearest_first);
    std::make_heap(found.begin(), found.end(), furthest_first);

    while (!open.empty()) {
        std::pop_heap(open.begin(), open.end(), nearest_first);
        const Item current = open.back();
        open.pop_back();
        if (current.distance > found.front().distance && found.size() >= ef) break;

        fresh.clear();
        const auto [begin, end] = links(current.node);
        for (const int32_t* link = begin; link != end; ++link) {
            const int32_t node = *link;
            if (visited.add(node)) {
                // ask for the whole vector now, so it is in the cache when dot reads it
                for (int64_t j = 0; j < vectors.dim; j += CACHE_LINE) __builtin_prefetch(vectors[node] + j);
                fresh.push_back(node);
            }
        }
        for (const int32_t node : fresh) {
            const float distance = distance_between(vectors[node], query, vectors.dim);
            if (!(distance < found.front().distance) && found.size() >= ef) continue;
            const Item item{distance, order++, node};
            open.push_back(item);
            std::push_heap(open.begin(), open.end(), nearest_first);
            found.push_back(item);
            std::push_heap(found.begin(), found.end(), furthest_first);
            if (found.size() > ef) {
                std::pop_heap(found.begin(), found.end(), furthest_first);
                found.pop_back();
            }
        }
    }
    std::sort_heap(found.begin(), found.end(), furthest_first);
}

// A graph while it is built. Each node has one row of 2M + 2 numbers for layer 0
// and one row of M + 2 for each layer above. A row is the number of links, then
// the links. The extra place holds a link that is about to be pruned.
struct Rows {
    int32_t *ground, *upper;
    const int64_t* first_upper;  // the row of a node's layer 1
    int64_t M;

    int64_t cap(int64_t layer) const { return layer == 0 ? 2 * M : M; }
    int32_t* row(int64_t node, int64_t layer) const {
        if (layer == 0) return ground + node * (2 * M + 2);
        return upper + (first_upper[node] + layer - 1) * (M + 2);
    }
};

// Algorithm 4 of the paper, as in HNSWIndex._select_neighbors. candidates: nearest first.
void select_neighbors(const Vectors& vectors, const std::vector<Item>& candidates, size_t count, bool heuristic,
                      int32_t* row) {
    thread_local std::vector<int32_t> pruned;
    pruned.clear();
    size_t kept = 0;
    int32_t* links = row + 1;
    for (const Item& candidate : candidates) {
        if (kept == count) break;
        const bool keep = !heuristic || candidates.size() <= count ||
                          std::none_of(links, links + kept, [&](int32_t node) {
                              return distance_between(vectors[node], vectors[candidate.node], vectors.dim) < candidate.distance;
                          });
        if (keep)
            links[kept++] = candidate.node;
        else
            pruned.push_back(candidate.node);
    }
    for (size_t i = 0; i < pruned.size() && kept < count; ++i) links[kept++] = pruned[i];
    row[0] = int32_t(kept);
}

}  // namespace

// Writes up to ef nodes and their distances, nearest first. Returns how many.
extern "C" int64_t vecstore_search(const Graph* g, const float* query, int64_t ef, int32_t* nodes, float* distances) {
    thread_local std::vector<Item> found;
    const Vectors vectors{g->vectors, g->dim, g->nodes};
    found.assign(1, {distance_between(vectors[g->entry], query, g->dim), 0, g->entry});
    for (int64_t layer = g->layers - 1; layer >= 0; --layer) {
        const int64_t* offsets = g->offsets + layer * (g->nodes + 1);
        const auto links = [&](int32_t node) { return std::pair(g->links + offsets[node], g->links + offsets[node + 1]); };
        search_layer(vectors, links, query, layer == 0 ? size_t(ef) : 1, found);
    }
    for (size_t i = 0; i < found.size(); ++i) {
        nodes[i] = found[i].node;
        distances[i] = found[i].distance;
    }
    return int64_t(found.size());
}

// Adds every vector in order, node i on layers 0 to levels[i]. The rows have to be zero.
extern "C" void vecstore_build(const float* data, int64_t nodes, int64_t dim, const int32_t* levels, int64_t M,
                               int64_t ef_construction, bool heuristic, bool layer0_full_links,
                               const int64_t* first_upper, int32_t* ground, int32_t* upper) {
    const Vectors vectors{data, dim, nodes};
    const Rows rows{ground, upper, first_upper, M};
    std::vector<Item> found, candidates;
    int32_t entry = 0;
    for (int32_t node = 1; node < nodes; ++node) {
        const float* vector = vectors[node];
        found.assign(1, {distance_between(vectors[entry], vector, dim), 0, entry});
        for (int64_t layer = levels[entry]; layer >= 0; --layer) {
            const auto links = [&](int32_t at) {
                const int32_t* row = rows.row(at, layer);
                return std::pair(row + 1, row + 1 + row[0]);
            };
            if (layer > levels[node]) {
                search_layer(vectors, links, vector, 1, found);
                continue;
            }
            search_layer(vectors, links, vector, size_t(ef_construction), found);
            const int64_t cap = rows.cap(layer);
            int32_t* own = rows.row(node, layer);
            select_neighbors(vectors, found, size_t(layer0_full_links ? cap : M), heuristic, own);
            for (int32_t i = 1; i <= own[0]; ++i) {
                const int32_t neighbor = own[i];
                int32_t* row = rows.row(neighbor, layer);
                row[++row[0]] = node;
                if (row[0] <= cap) continue;
                candidates.clear();
                for (int32_t j = 1; j <= row[0]; ++j)
                    candidates.push_back({distance_between(vectors[row[j]], vectors[neighbor], dim), uint32_t(j), row[j]});
                std::sort(candidates.begin(), candidates.end(), [](const Item& a, const Item& b) {
                    return a.distance != b.distance ? a.distance < b.distance : a.order < b.order;
                });
                select_neighbors(vectors, candidates, size_t(cap), heuristic, row);
            }
        }
        if (levels[node] > levels[entry]) entry = node;
    }
}
