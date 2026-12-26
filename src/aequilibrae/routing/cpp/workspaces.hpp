#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <variant>

#include "outputs.hpp"
#include "pq_4ary_heap.hpp"
#include "pq_pairing_heap.hpp"
#include "pq_std_priority_queue_adapter.hpp"

namespace aequilibrae::paths::cpp::routing {

enum class SearchHeap { FourAry, Pairing, Std };

template <typename T> class SearchHeapStorage {
public:
  SearchHeapStorage(std::size_t state_count, SearchHeap type) {
    switch (type) {
    case SearchHeap::FourAry:
      break; // The variant defaults to this alternative.
    case SearchHeap::Pairing:
      heap.template emplace<cpp::PairingHeap<T>>();
      break;
    case SearchHeap::Std:
      heap.template emplace<cpp::StdPriorityQueueAdapter<T>>();
      break;
    }
    std::visit([state_count](auto &queue) { queue.alloc_heap(state_count); },
               heap);
  }

  template <class F> void visit(F &&fn) {
    std::visit(std::forward<F>(fn), heap);
  }

private:
  std::variant<cpp::FourAryHeap<T>, cpp::PairingHeap<T>,
               cpp::StdPriorityQueueAdapter<T>>
      heap;
};

// What the hybrid turn search knows about the first arrival at a settled node.
// Records are written when their node settles, so they need no clearing between
// searches.
struct ArrivalRecord {
  std::size_t link = 0;
  // Leftover move last seen to reach an unsettled node.
  std::size_t witness = 0;
  // How many more questions to answer without another walk, and how many next.
  std::uint32_t skips_left = 0;
  std::uint32_t next_skips = 0;
};

// Scratch heap and arrival records for Dijkstra.
template <typename T> struct SearchWorkspace {
  SearchHeapStorage<T> *heap = nullptr;
  ArrivalRecord *arrivals = nullptr; // [nodes]
  std::size_t *branches = nullptr;   // [nodes]
};

// Cached estimates survive copied workspace views and repeated searches to the
// same destination. Epochs invalidate the cache without clearing every node.
template <typename T> struct AStarEstimateCache {
  std::size_t destination = 0;
  std::uint64_t identity = 0;
  T scale = 0;
  std::uint32_t epoch = 0;
  bool haversine = false;
};

// A* also needs tentative costs and per-node heuristic estimates.
template <typename T> struct AStarWorkspace {
  SearchWorkspace<T> search;
  T *costs = nullptr;                       // [states]
  T *estimates = nullptr;                   // [nodes]
  std::uint32_t *estimate_epochs = nullptr; // [nodes]
  AStarEstimateCache<T> *estimate_cache = nullptr;
};

// Ordinary and selected loading can reuse this cascade scratch sequentially
// because each operation replaces every state total.
template <typename T> struct LoadingWorkspace {
  std::size_t state_count = 0;
  std::size_t class_count = 0;
  T *state_loads = nullptr; // [states, classes]
};

// Only additive fields need state sums. Direct cost projection needs no
// scratch.
template <typename T> struct SkimmingWorkspace {
  std::size_t state_count = 0;
  std::size_t field_count = 0;
  T *state_skims = nullptr; // [states, additive fields]
};

// Mark path membership for all sets in one walk of the settled states.
// Demand cascades use a separately supplied LoadingWorkspace.
struct SelectLinkWorkspace {
  std::size_t word_count = 0;
  std::uint64_t *path_masks = nullptr; // [states, words]
};

// Group worker scratch for the assignment driver. Each kernel accepts only
// the small workspace it needs; none depends on this aggregate.
template <typename T> struct AoNWorkspace {
  SearchWorkspace<T> search;
  LoadingWorkspace<T> loading;
  SkimmingWorkspace<T> skimming;
  SelectLinkWorkspace select_link;
  SelectLinkODOutputsView<T> selected_od;
};

} // namespace aequilibrae::paths::cpp::routing
