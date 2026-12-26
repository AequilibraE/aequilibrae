#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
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
// A node's first arrival takes every move it is free to make, at a cost no later
// arrival can beat. It leaves over only the moves it was refused or charged for:
// the U-turn back and its explicit turns. A later arrival is therefore useful
// only if leftover moves, taken one after another through settled nodes, lead to
// a node that is not settled yet. Settled nodes never gain leftover moves, so an
// arrival that is useless once stays useless and can be dropped.
//
// Without explicit turns the only leftover move leads back to the previous node.
// Such a node points to the closest node up its path that has other leftovers
// (its branch), so chains of U-turns need not be walked.
template <typename T> class UsefulArrivals {
public:
  // No branch: nothing left over leads anywhere new.
  static constexpr std::size_t none = invalid_state;
  // The first arrival is not settled yet, so nothing can be ruled out.
  static constexpr std::size_t unknown = invalid_state - 1;

  UsefulArrivals(const TurnBasedContext<T> &turn_context,
                 const MutableSearchResults<T> &search_results,
                 const SearchWorkspace<T> &workspace) noexcept
      : context(turn_context), results(search_results),
        records(workspace.arrivals), branches(workspace.branches) {}

  bool is_unknown(std::size_t node) const noexcept {
    return branches[node] == unknown;
  }

  void close(std::size_t node) const noexcept { branches[node] = none; }

  void defer(std::size_t node) const noexcept { branches[node] = unknown; }

  // Record the arrival that takes all free moves out of a node.
  void settle(std::size_t node, std::size_t link, std::size_t reversal,
              bool explicit_turns) const noexcept {
    if (!explicit_turns && reversal != context.graph.node_count) {
      const auto branch =
          reversal == invalid_state ? none : current_branch(reversal);
      if (branch != unknown) {
        branches[node] = branch;
        return;
      }
    }
    branches[node] = node;
    records[node] = {link, invalid_state, 0, 1};
  }

  // Whether a further arrival at a settled node can lead anywhere new.
  bool useful_at(std::size_t node) const noexcept {
    if (branches[node] == none) {
      return false;
    }
    const auto branch = current_branch(node);
    return branch != none && (branch == unknown || branch_is_open(branch));
  }

  // Whether turning back after this link can lead anywhere new.
  bool useful_reversal(std::size_t link) const noexcept {
    const auto reversal = context.reversal_nodes[link];
    return reversal != invalid_state &&
           (reversal == context.graph.node_count || useful_at(reversal));
  }

private:
  // Work limits only: any positive values give the same costs.
  static constexpr std::size_t walk_limit = 8;
  static constexpr std::uint32_t skip_growth = 4;
  static constexpr std::uint32_t max_skips = 1u << 20;

  std::size_t current_branch(std::size_t node) const noexcept {
    auto &branch = branches[node];
    if (branch != none && branch != unknown && branches[branch] == none) {
      branch = none;
    }
    return branch;
  }

  // Follow leftover moves from a branch until one reaches an unsettled node.
  // Answering that a branch is open is always safe and only costs extra work, so
  // the walk is short and is repeated ever less often where it does not help.
  bool branch_is_open(std::size_t start) const noexcept {
    const auto &graph = context.graph;
    auto &record = records[start];
    if (record.witness != invalid_state &&
        results.terminal_states[graph.heads[record.witness]] == invalid_state) {
      return true;
    }
    if (record.skips_left > 0) {
      --record.skips_left;
      return true;
    }

    std::size_t walk[walk_limit];
    walk[0] = start;
    std::size_t count = 1;
    bool open = false;
    const auto follow = [&](std::size_t node) {
      const auto branch = current_branch(node);
      if (branch == none ||
          std::find(walk, walk + count, branch) != walk + count) {
        return;
      }
      if (branch == unknown || count == walk_limit) {
        open = true;
      } else {
        walk[count++] = branch;
      }
    };
    const auto take = [&](std::size_t link) {
      const auto head = graph.heads[link];
      if (!std::isfinite(graph.costs[link])) {
        return;
      }
      if (results.terminal_states[head] == invalid_state) {
        record.witness = link;
        open = true;
      } else {
        follow(head);
      }
    };

    for (std::size_t i = 0; i < count && !open; ++i) {
      const auto node = walk[i];
      const auto link = records[node].link;
      for (auto turn = context.turn_fs[link];
           turn < context.turn_fs[link + 1] && !open; ++turn) {
        if (context.turn_penalties[turn] > T{0}) {
          take(context.turn_to_links[turn]);
        }
      }
      const auto reversal = context.reversal_nodes[link];
      if (open || reversal == invalid_state) {
        continue;
      }
      if (reversal != graph.node_count) {
        follow(reversal);
        continue;
      }
      for (auto next = graph.fs[node]; next < graph.fs[node + 1] && !open;
           ++next) {
        if (context.first_nodes[next] == context.last_nodes[link]) {
          take(next);
        }
      }
    }

    if (open) {
      record.skips_left = record.next_skips;
      if (record.next_skips < max_skips) {
        record.next_skips *= skip_growth;
      }
    } else {
      // Nothing was left out, so all of these are closed for good.
      for (std::size_t i = 0; i < count; ++i) {
        branches[walk[i]] = none;
      }
    }
    return open;
  }

  const TurnBasedContext<T> &context;
  const MutableSearchResults<T> &results;
  ArrivalRecord *records;
  std::size_t *branches;
};

template <typename T> struct Arrival {
  std::size_t predecessor;
  std::size_t link;
  T turn_cost;
};

template <typename T>
inline void record_arrival(const MutableSearchResults<T> &results,
                           std::size_t label,
                           const Arrival<T> &arrival) noexcept {
  results.predecessors[label] = arrival.predecessor;
  results.connectors[label] = arrival.link;
  results.turn_costs[label] = arrival.turn_cost;
}

template <class Queue, typename T>
void offer_arrival(const MutableSearchResults<T> &results, Queue &queue,
                   std::size_t label, T cost,
                   const Arrival<T> &arrival) noexcept {
  const auto state = queue.effective_state(label);
  if (state == NOT_IN_HEAP) {
    queue.insert(label, cost);
  } else if (state == IN_HEAP && cost < queue.element_key(label)) {
    queue.decrease_key(label, cost);
  } else {
    return;
  }
  record_arrival(results, label, arrival);
}

// The first label keeps a node's best arrival. The second keeps the best one
// from any other previous node, for the move back that the first cannot take,
// and is only started where that move can lead anywhere new. The first label must
// have been started already.
template <class Queue, typename T>
void offer_paired_arrival(const TurnBasedContext<T> &context,
                          const MutableSearchResults<T> &results, Queue &queue,
                          const UsefulArrivals<T> &arrivals, std::size_t first,
                          std::size_t second, T cost,
                          const Arrival<T> &arrival) noexcept {
  const auto first_state = queue.effective_state(first);
  const auto first_link = results.connectors[first];
  const bool new_previous =
      context.last_nodes[arrival.link] != context.last_nodes[first_link];
  const bool improves_first =
      first_state == IN_HEAP && cost < queue.element_key(first);

  if (new_previous) {
    // A displaced first arrival is the best from another previous node, so it
    // always replaces a pending second label.
    const Arrival<T> other =
        improves_first ? Arrival<T>{results.predecessors[first], first_link,
                                    results.turn_costs[first]}
                       : arrival;
    const T other_cost = improves_first ? queue.element_key(first) : cost;
    if (queue.effective_state(second) == IN_HEAP) {
      if (other_cost < queue.element_key(second)) {
        queue.decrease_key(second, other_cost);
        record_arrival(results, second, other);
      } else if (improves_first) {
        record_arrival(results, second, other);
      }
    } else if (arrivals.useful_reversal(improves_first ? arrival.link
                                                       : first_link)) {
      offer_arrival(results, queue, second, other_cost, other);
    }
  }
  if (improves_first) {
    queue.decrease_key(first, cost);
    record_arrival(results, first, arrival);
  }
}

// Finds the same costs to every node as the full link-state search below, with
// one label for most nodes. Links with explicit turns keep a label of their own.
template <class Queue, typename T>
void hybrid_dijkstra_with_queue(const TurnBasedContext<T> &context,
                                const SearchQuery &query,
                                const MutableSearchResults<T> &results,
                                const SearchWorkspace<T> &workspace,
                                Queue &queue) noexcept {
  const auto &graph = context.graph;
  const UsefulArrivals<T> arrivals(context, results, workspace);
  const auto root = context.hybrid_root;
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
    // Shared first labels are numbered as their nodes.
    const bool shared = state < graph.node_count;
    const auto node = shared          ? state
                      : state == root ? query.origin
                                      : graph.heads[link];
    const bool second_label =
        state >= context.second_label_begin && state != root;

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

    // Only links with a label of their own have explicit turns.
    std::size_t turn = 0, turn_end = 0;
    // Node that the banned U-turn leads to, as in the context.
    std::size_t reversal = invalid_state;
    if (state == root) {
      arrivals.close(node); // The root takes every move.
    } else if (node < graph.blocked_centroid_count || node == query.origin) {
      arrivals.close(node); // No move is left over, or none is possible.
      continue;
    } else {
      reversal = context.reversal_nodes[link];
      if (!shared && !second_label) {
        turn = context.turn_fs[link];
        turn_end = context.turn_fs[link + 1];
      }
      if (!second_label && (!reached || arrivals.is_unknown(node))) {
        arrivals.settle(node, link, reversal, turn < turn_end);
      } else if (!reached) {
        // A second label can settle first when both arrivals cost the same.
        arrivals.defer(node);
      }
    }

    // A second label only adds the first label's move back.
    const auto first_previous =
        second_label
            ? context.last_nodes[results.connectors[context.state_labels[link]]]
            : invalid_state;
    const T turn_cost = results.turn_costs[state];

    for (auto next = graph.fs[node]; next < graph.fs[node + 1]; ++next) {
      if (second_label && context.first_nodes[next] != first_previous) {
        continue;
      }
      const auto head = graph.heads[next];
      if (results.terminal_states[head] != invalid_state &&
          !arrivals.useful_at(head)) {
        continue;
      }

      // Sorted turn rows can be merged with the outgoing links.
      while (turn < turn_end && context.turn_to_links[turn] < next) {
        ++turn;
      }
      const bool explicit_turn =
          turn < turn_end && context.turn_to_links[turn] == next;
      if (!explicit_turn &&
          (reversal == head || reversal == graph.node_count) &&
          context.first_nodes[next] == context.last_nodes[link]) {
        continue;
      }
      const T penalty = explicit_turn ? context.turn_penalties[turn] : T{0};
      const T next_cost = cost + graph.costs[next] + penalty;
      if (!std::isfinite(next_cost)) {
        continue;
      }

      const Arrival<T> arrival{state, next, turn_cost + penalty};
      const auto label = context.state_labels[next];
      const auto second = context.second_labels[next];
      if (second == invalid_state ||
          queue.effective_state(label) == NOT_IN_HEAP) {
        offer_arrival(results, queue, label, next_cost, arrival);
      } else {
        offer_paired_arrival(context, results, queue, arrivals, label, second,
                             next_cost, arrival);
      }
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
        hybrid_dijkstra_with_queue(context, query, results, workspace, queue);
        return;
      }
    }
    dijkstra_with_queue(context, query, results, queue);
  });
}

} // namespace aequilibrae::paths::cpp::routing
