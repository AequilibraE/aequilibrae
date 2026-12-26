#pragma once

#include <cstddef>
#include <cstdint>

namespace aequilibrae::paths::cpp::routing {

template <typename T> struct NodeBasedContext {
  std::size_t node_count = 0;
  std::size_t link_count = 0;
  const std::size_t *fs = nullptr;
  const std::size_t *heads = nullptr;
  const T *costs = nullptr;
  // Nodes in this prefix may start or end a path, but cannot be used through.
  std::size_t blocked_centroid_count = 0;
};

template <typename T> struct TurnBasedContext {
  NodeBasedContext<T> graph;
  const std::size_t *tails = nullptr;
  // Sparse turns grouped by incoming link, sorted by outgoing link.
  const std::size_t *turn_fs = nullptr;
  const std::size_t *turn_to_links = nullptr;
  const T *turn_penalties = nullptr;
  // Adjacent neighbours at each end of a link, including links that have been
  // compressed. Required for banning u-turns
  const std::size_t *first_nodes = nullptr;
  const std::size_t *last_nodes = nullptr;
  bool allow_uturns = true;

  // The remaining fields describe the hybrid search and are unused without it.
  bool use_hybrid = false;
  // Label for arriving by each link. Links with explicit turns keep their own;
  // all others into a node share the node's label, numbered as the node.
  const std::size_t *state_labels = nullptr;
  // With U-turns banned, a second shared label keeps the best arrival from a
  // different previous node (the maximum value where none is needed).
  const std::size_t *second_labels = nullptr;
  // Node that a banned U-turn after each link would return to. The maximum
  // value means there is no such move; node_count means the moves back do not
  // all lead to the link's tail and must be looked up.
  const std::size_t *reversal_nodes = nullptr;
  // Second labels occupy [second_label_begin, hybrid_root).
  std::size_t second_label_begin = 0;
  std::size_t hybrid_root = 0;
};

// Link fields come first, then the optional cost and turn-cost labels.
// The layout is fixed at setup and reused for every origin.
template <typename T> struct SkimmingContext {
  std::size_t link_count = 0;
  std::size_t field_count = 0;
  std::size_t additive_field_count = 0;
  const T *const *link_fields = nullptr; // [additive fields], each [links]

  // Labels follow the additive fields but need no columns in state scratch.
  std::size_t cost_field_index = 0;
  std::size_t turn_cost_field_index = 0;
  std::size_t cost_field_count = 0;      // Zero or one.
  std::size_t turn_cost_field_count = 0; // Zero or one.

  bool needs_state_sums() const noexcept { return additive_field_count > 0; }

  bool has_cost_field() const noexcept { return cost_field_count > 0; }

  bool has_turn_cost_field() const noexcept {
    return turn_cost_field_count > 0;
  }
};

constexpr std::size_t select_link_word_count(std::size_t set_count) noexcept {
  return set_count / 64 + (set_count % 64 != 0);
}

// Masks are fixed at setup and shared across origins and workers.
struct SelectLinkContext {
  std::size_t link_count = 0;
  std::size_t set_count = 0;
  const std::uint64_t *link_masks = nullptr; // [links, words]
};

} // namespace aequilibrae::paths::cpp::routing
