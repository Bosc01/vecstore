// The search walk of vecstore/hnsw.py in C++. It visits the same nodes in the
// same order as HNSWIndex._search_layer. It only reads the arrays it is given,
// so several threads can search one index at the same time.
#include <algorithm>
#include <cstdint>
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

void search_layer(const Graph& g, const float* query, int64_t layer, size_t ef, Item start, std::vector<Item>& found) {
    thread_local Visited visited;
    thread_local std::vector<Item> open;
    thread_local std::vector<int32_t> fresh;
    const int64_t* offsets = g.offsets + layer * (g.nodes + 1);

    visited.start(g.nodes);
    visited.add(start.node);
    start.order = 0;
    open.assign(1, start);
    found.assign(1, start);
    uint32_t order = 1;

    while (!open.empty()) {
        std::pop_heap(open.begin(), open.end(), nearest_first);
        const Item current = open.back();
        open.pop_back();
        if (current.distance > found.front().distance && found.size() >= ef) break;

        fresh.clear();
        for (int64_t i = offsets[current.node]; i < offsets[current.node + 1]; ++i) {
            const int32_t node = g.links[i];
            if (visited.add(node)) {
                // ask for the whole vector now, so it is in the cache when dot reads it
                for (int64_t j = 0; j < g.dim; j += CACHE_LINE) __builtin_prefetch(g.vectors + node * g.dim + j);
                fresh.push_back(node);
            }
        }
        for (const int32_t node : fresh) {
            const float distance = 1.0f - dot(g.vectors + node * g.dim, query, g.dim);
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
}

}  // namespace

// Writes up to ef nodes and their distances, nearest first. Returns how many.
extern "C" int64_t vecstore_search(const Graph* g, const float* query, int64_t ef, int32_t* nodes, float* distances) {
    thread_local std::vector<Item> found;
    Item start{1.0f - dot(g->vectors + g->entry * g->dim, query, g->dim), 0, g->entry};
    for (int64_t layer = g->layers - 1; layer > 0; --layer) {
        search_layer(*g, query, layer, 1, start, found);
        start = found.front();
    }
    search_layer(*g, query, 0, size_t(ef), start, found);
    std::sort_heap(found.begin(), found.end(), furthest_first);
    for (size_t i = 0; i < found.size(); ++i) {
        nodes[i] = found[i].node;
        distances[i] = found[i].distance;
    }
    return int64_t(found.size());
}
