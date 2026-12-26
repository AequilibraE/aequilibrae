#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <limits>
#include <type_traits>

#include "context.hpp"
#include "pq_heap_base.hpp"
#include "search_query.hpp"
#include "search_results.hpp"
#include "workspaces.hpp"

namespace aequilibrae::paths::cpp::routing {

inline bool reached_last_target(const SearchQuery &query, std::size_t node,
                                SearchMetadata &metadata) noexcept {
  if (query.target_mask == nullptr || !query.target_mask[node]) {
    return false;
  }
  ++metadata.reached_target_count;
  return metadata.reached_target_count == query.target_count;
}

// Contexts and queries contain only inputs. The result view writes through to
// its Cython owner's arrays and metadata without changing the view itself.
template <class Queue, typename T>
void dijkstra_with_queue(const NodeBasedContext<T> &context,
                         const SearchQuery &query,
                         const MutableSearchResults<T> &results,
                         Queue &queue) noexcept {
  static_assert(std::is_base_of_v<PriorityQueueBase<Queue, T>, Queue>);
  results.reset();
  auto &metadata = *results.metadata;
  metadata.origin = query.origin;
  metadata.root = query.origin;
  metadata.target_count = query.target_count;
  bool stopped_at_targets = false;

  queue.reset_heap();
  queue.insert(query.origin, 0.0);

  while (!queue.is_empty()) {
    const auto state = queue.extract_min();
    const T cost = queue.element_key(state);
    results.settlement_order[metadata.settled_count++] = state;
    results.distances[state] = cost;
    results.turn_costs[state] = 0.0;
    results.set_terminal(state, state);

    if (reached_last_target(query, state, metadata)) {
      stopped_at_targets = true;
      break;
    }
    // A centroid may be reached, but only the origin may supply outgoing links.
    if (state < context.blocked_centroid_count && state != query.origin) {
      continue;
    }

    for (auto link = context.fs[state]; link < context.fs[state + 1]; ++link) {
      const auto next = context.heads[link];
      const auto next_state = queue.effective_state(next);
      if (next_state == SCANNED) {
        continue;
      }
      const T next_cost = cost + context.costs[link];
      if (!std::isfinite(next_cost)) {
        continue;
      }
      if (next_state == NOT_IN_HEAP) {
        queue.insert(next, next_cost);
      } else if (next_cost < queue.element_key(next)) {
        queue.decrease_key(next, next_cost);
      } else {
        continue;
      }
      results.predecessors[next] = state;
      results.connectors[next] = link;
    }
  }

  // The last target's outgoing links were not explored, even if the heap is
  // empty. Only completing the loop proves the reachable state space exhausted.
  metadata.exhausted = !stopped_at_targets;
  queue.for_each_pending([&](std::size_t state) {
    results.predecessors[state] = invalid_state;
    results.connectors[state] = invalid_state;
  });
}

// Decides whether another arrival at a settled node can still matter.
//
// A node's first arrival takes every move but its U-turn and its explicit
// turns, at a cost no later arrival can beat. A later one is only useful if
// such leftover moves, taken one after another through settled nodes, lead to
// an unsettled node. Settled nodes never gain leftover moves, so useless
// arrivals stay useless.
//
// branches[node] is the closest node up the path with explicit turns left over,
// no_reversal if nothing left over is useful, or any_reversal if unknown.
template <typename T> struct UsefulArrivals {
  const TurnBasedContext<T> &context;
  const MutableSearchResults<T> &results;
  std::size_t *branches;

  std::size_t branch_of(std::size_t node) const noexcept {
    if (node >= any_reversal) {
      return node;
    }
    auto &branch = branches[node];
    if (branch < any_reversal && branches[branch] == no_reversal) {
      branch = no_reversal;
    }
    return branch;
  }

  bool useful_at(std::size_t node) const noexcept {
    return branches[node] != no_reversal && leftovers_useful(node);
  }

  // Answering true is always safe, so long walks are cut short.
  bool leftovers_useful(std::size_t node) const noexcept {
    std::size_t walk[8];
    std::size_t count = 0;
    bool useful = false;
    const auto follow = [&](std::size_t next) {
      const auto branch = branch_of(next);
      if (branch == no_reversal ||
          std::find(walk, walk + count, branch) != walk + count) {
        return;
      }
      if (branch == any_reversal || count == std::size(walk)) {
        useful = true;
      } else {
        walk[count++] = branch;
      }
    };

    follow(node);
    for (std::size_t i = 0; i < count && !useful; ++i) {
      const auto link = results.connectors[results.terminal_states[walk[i]]];
      for (auto turn = context.turn_fs[link];
           turn < context.turn_fs[link + 1] && !useful; ++turn) {
        const auto next = context.turn_to_links[turn];
        const auto head = context.graph.heads[next];
        if (context.turn_penalties[turn] == T{0} ||
            !std::isfinite(context.graph.costs[next])) {
          continue;
        }
        if (results.terminal_states[head] == invalid_state) {
          useful = true;
        } else {
          follow(head);
        }
      }
      follow(context.reversal_nodes[link]);
    }
    for (std::size_t i = 0; i < count && !useful; ++i) {
      branches[walk[i]] = no_reversal;
    }
    return useful;
  }
};

template <typename T> struct Arrival {
  std::size_t predecessor;
  std::size_t link;
  T turn_cost;
};

template <class Queue, typename T>
void set_arrival(const MutableSearchResults<T> &results, Queue &queue,
                 std::size_t label, T cost,
                 const Arrival<T> &arrival) noexcept {
  if (queue.effective_state(label) == NOT_IN_HEAP) {
    queue.insert(label, cost);
  } else {
    queue.decrease_key(label, cost);
  }
  results.predecessors[label] = arrival.predecessor;
  results.connectors[label] = arrival.link;
  results.turn_costs[label] = arrival.turn_cost;
}

template <class Queue, typename T>
void offer_arrival(const MutableSearchResults<T> &results, Queue &queue,
                   std::size_t label, T cost,
                   const Arrival<T> &arrival) noexcept {
  const auto state = queue.effective_state(label);
  if (state == NOT_IN_HEAP ||
      (state == IN_HEAP && cost < queue.element_key(label))) {
    set_arrival(results, queue, label, cost, arrival);
  }
}

// Finds the costs of the full link-state search below with about one label per
// node. The first label of a node keeps its best arrival. The second keeps the
// best from another previous node, for the U-turn that the first cannot take.
template <class Queue, typename T>
void hybrid_dijkstra_with_queue(const TurnBasedContext<T> &context,
                                const SearchQuery &query,
                                const MutableSearchResults<T> &results,
                                std::size_t *branches, Queue &queue) noexcept {
  const auto &graph = context.graph;
  const UsefulArrivals<T> arrivals{context, results, branches};
  const auto seconds = context.second_label_begin;
  const auto root = seconds + graph.node_count;
  results.reset();
  auto &metadata = *results.metadata;
  metadata.origin = query.origin;
  metadata.root = root;
  metadata.target_count = query.target_count;
  bool stopped_at_targets = false;
  results.turn_costs[root] = 0.0;

  const auto clear_label = [&](std::size_t state) {
    results.predecessors[state] = invalid_state;
    results.connectors[state] = invalid_state;
    results.turn_costs[state] = std::numeric_limits<T>::infinity();
  };

  queue.reset_heap();
  queue.insert(root, 0.0);

  while (!queue.is_empty()) {
    const auto state = queue.extract_min();
    const T cost = queue.element_key(state);
    const auto link = results.connectors[state]; // Invalid for the root only.
    const bool second = state >= seconds && state != root;
    const auto node = state < graph.node_count ? state
                      : state == root          ? query.origin
                                               : graph.heads[link];

    const bool reached = results.terminal_states[node] != invalid_state;
    if (reached && !arrivals.useful_at(node)) {
      clear_label(state);
      continue;
    }

    results.settlement_order[metadata.settled_count++] = state;
    results.distances[state] = cost;
    if (!reached) {
      results.set_terminal(node, state);
      if (reached_last_target(query, node, metadata)) {
        stopped_at_targets = true;
        break;
      }
    }
    if (state == root || node < graph.blocked_centroid_count) {
      branches[node] = no_reversal;
      if (state != root) {
        continue;
      }
    }

    const bool explicit_turns = state >= graph.node_count && state < seconds;
    auto turn = explicit_turns ? context.turn_fs[link] : 0;
    const auto turn_end = explicit_turns ? context.turn_fs[link + 1] : 0;
    const auto reversal =
        state == root ? no_reversal : context.reversal_nodes[link];
    if (!reached && state != root) {
      // A second label only settles first when both cost the same.
      branches[node] = second           ? any_reversal
                       : explicit_turns ? node
                                        : arrivals.branch_of(reversal);
    }

    const auto first_previous =
        second ? context.last_nodes[results.connectors[node]] : invalid_state;

    for (auto next = graph.fs[node]; next < graph.fs[node + 1]; ++next) {
      const auto head = graph.heads[next];
      if ((second && context.first_nodes[next] != first_previous) ||
          (results.terminal_states[head] != invalid_state &&
           !arrivals.useful_at(head))) {
        continue;
      }
      while (turn < turn_end && context.turn_to_links[turn] < next) {
        ++turn;
      }
      const bool explicit_turn =
          turn < turn_end && context.turn_to_links[turn] == next;
      if (!explicit_turn && (head == reversal || reversal == any_reversal) &&
          context.first_nodes[next] == context.last_nodes[link]) {
        continue;
      }
      const T penalty = explicit_turn ? context.turn_penalties[turn] : T{0};
      const T next_cost = cost + graph.costs[next] + penalty;
      if (!std::isfinite(next_cost)) {
        continue;
      }

      const Arrival<T> arrival{state, next,
                               results.turn_costs[state] + penalty};
      const auto label = context.state_labels[next];
      const auto label_state = queue.effective_state(label);
      if (label != head || label_state == NOT_IN_HEAP) {
        offer_arrival(results, queue, label, next_cost, arrival);
        continue;
      }

      const auto first_link = results.connectors[label];
      const bool improves =
          label_state == IN_HEAP && next_cost < queue.element_key(label);
      if (context.last_nodes[next] != context.last_nodes[first_link]) {
        // A displaced first arrival replaces the second even at equal cost, or
        // both could come from the same previous node.
        const auto other_label = seconds + head;
        const auto best_link = improves ? next : first_link;
        const auto best_reversal = context.reversal_nodes[best_link];
        if (queue.effective_state(other_label) == IN_HEAP ||
            best_reversal == any_reversal ||
            (best_reversal != no_reversal &&
             arrivals.useful_at(best_reversal))) {
          if (improves) {
            set_arrival<Queue, T>(results, queue, other_label,
                                  queue.element_key(label),
                                  {results.predecessors[label], first_link,
                                   results.turn_costs[label]});
          } else {
            offer_arrival(results, queue, other_label, next_cost, arrival);
          }
        }
      }
      offer_arrival(results, queue, label, next_cost, arrival);
    }
  }

  metadata.exhausted = !stopped_at_targets;
  queue.for_each_pending(clear_label);
}

template <class Queue, typename T>
void dijkstra_with_queue(const TurnBasedContext<T> &context,
                         const SearchQuery &query,
                         const MutableSearchResults<T> &results,
                         Queue &queue) noexcept {
  static_assert(std::is_base_of_v<PriorityQueueBase<Queue, T>, Queue>);
  const auto &graph = context.graph;
  // Link states preserve incoming-link history. One virtual root lets first
  // links leave the origin without paying a turn cost, including edgeless
  // graphs.
  const auto root = graph.link_count;
  results.reset();
  auto &metadata = *results.metadata;
  metadata.origin = query.origin;
  metadata.root = root;
  metadata.target_count = query.target_count;
  bool stopped_at_targets = false;
  results.turn_costs[root] = 0.0;

  queue.reset_heap();
  queue.insert(root, 0.0);

  while (!queue.is_empty()) {
    const auto state = queue.extract_min();
    const T cost = queue.element_key(state);
    const auto node = state == root ? query.origin : graph.heads[state];
    results.settlement_order[metadata.settled_count++] = state;
    results.distances[state] = cost;

    if (results.terminal_states[node] == invalid_state) {
      results.set_terminal(node, state);
      if (reached_last_target(query, node, metadata)) {
        stopped_at_targets = true;
        break;
      }
    }
    if (node < graph.blocked_centroid_count && node != query.origin) {
      continue;
    }

    auto turn = state == root ? 0 : context.turn_fs[state];
    const auto turn_end = state == root ? 0 : context.turn_fs[state + 1];
    for (auto next = graph.fs[node]; next < graph.fs[node + 1]; ++next) {
      const auto next_state = queue.effective_state(next);
      if (next_state == SCANNED) {
        continue;
      }
      // Sorted turn rows can be merged with outgoing links without
      // materializing an expanded graph or looking up a turn in a Python
      // mapping.
      while (turn < turn_end && context.turn_to_links[turn] < next) {
        ++turn;
      }
      const bool explicit_turn =
          turn < turn_end && context.turn_to_links[turn] == next;
      const T penalty = explicit_turn ? context.turn_penalties[turn] : T{0};
      if (state != root && !explicit_turn && !context.allow_uturns &&
          context.first_nodes[next] == context.last_nodes[state]) {
        continue;
      }
      const T next_cost = cost + graph.costs[next] + penalty;
      if (!std::isfinite(next_cost)) {
        continue;
      }
      if (next_state == NOT_IN_HEAP) {
        queue.insert(next, next_cost);
      } else if (next_cost < queue.element_key(next)) {
        queue.decrease_key(next, next_cost);
      } else {
        continue;
      }
      results.predecessors[next] = state;
      results.connectors[next] = next;
      results.turn_costs[next] = results.turn_costs[state] + penalty;
    }
  }

  metadata.exhausted = !stopped_at_targets;
  // Early exit must not expose tentative paths or their turn labels.
  queue.for_each_pending([&](std::size_t state) {
    results.predecessors[state] = invalid_state;
    results.connectors[state] = invalid_state;
    results.turn_costs[state] = std::numeric_limits<T>::infinity();
  });
}

template <class Context, typename T>
void dijkstra(const Context &context, const SearchQuery &query,
              const MutableSearchResults<T> &results,
              const SearchWorkspace<T> &workspace) noexcept {
  workspace.heap->visit([&](auto &queue) {
    if constexpr (std::is_same_v<Context, TurnBasedContext<T>>) {
      if (context.use_hybrid) {
        hybrid_dijkstra_with_queue(context, query, results, workspace.branches,
                                   queue);
        return;
      }
    }
    dijkstra_with_queue(context, query, results, queue);
  });
}

} // namespace aequilibrae::paths::cpp::routing
