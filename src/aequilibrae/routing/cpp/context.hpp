#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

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

inline constexpr std::size_t no_reversal =
    std::numeric_limits<std::size_t>::max();
inline constexpr std::size_t any_reversal = no_reversal - 1;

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

  // Hybrid search only. Links with explicit turns have a label of their own;
  // others share the label of their head, numbered as the node. Second labels
  // follow in node order, then the root.
  bool use_hybrid = false;
  const std::size_t *state_labels = nullptr;
  std::size_t second_label_begin = 0;
  // Node that a banned U-turn after each link leads to, no_reversal, or
  // any_reversal if it need not lead to the link's tail.
  const std::size_t *reversal_nodes = nullptr;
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
