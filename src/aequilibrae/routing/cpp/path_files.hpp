#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#include "search_results.hpp"

namespace aequilibrae::paths::cpp::routing {

inline constexpr std::uint8_t no_rank = 255;

// A tree is one byte per state: the position of the state's incoming link
// among all links entering it, or no_rank when no demand passes through it.
struct TreeRecorder {
  std::size_t state_count = 0;
  const std::uint8_t *link_ranks = nullptr; // [links]
  std::uint8_t *ranks = nullptr;            // [zones, states]; null when off
};

// Node routing only: a state is a node, and its parent is its link's tail.
template <typename Cost, typename DemandRow>
void record_tree(const SearchResults<Cost> &results, const DemandRow &demand,
                 const TreeRecorder &recorder, std::size_t origin) noexcept {
  auto *row = recorder.ranks + origin * recorder.state_count;
  std::fill_n(row, recorder.state_count, no_rank);
  const auto root = results.metadata->root;

  for (std::size_t entry = 0; entry < demand.entry_count(); ++entry) {
    const auto *values = demand.values(entry);
    if (std::none_of(values, values + demand.field_count,
                     [](auto value) { return value != 0; }))
      continue;
    const auto state = results.terminal_states[demand.destination(entry)];
    if (state != invalid_state && state != root)
      row[state] = recorder.link_ranks[results.connectors[state]];
  }

  // Parents are settled before their children, so a reverse sweep marks every
  // ancestor of a destination with demand.
  for (std::size_t i = results.metadata->settled_count; i-- > 0;) {
    const auto state = results.settlement_order[i];
    if (state == root || row[state] == no_rank)
      continue;
    const auto parent = results.predecessors[state];
    if (parent != root && row[parent] == no_rank)
      row[parent] = recorder.link_ranks[results.connectors[parent]];
  }
}

// One origin's trees from every iteration share a base byte per state. An
// exception lists another incoming link with the iterations that used it; the
// base link covers every other iteration.
struct PathFileTrees {
  std::size_t state_count = 0;
  std::size_t link_count = 0;
  std::size_t word_count = 0;
  const std::int64_t *tails = nullptr;             // [links]
  const std::int64_t *in_offsets = nullptr;        // [states + 1]
  const std::int64_t *in_links = nullptr;          // [links], grouped by head
  const std::uint8_t *base = nullptr;              // [zones, states]
  const std::int64_t *exception_offsets = nullptr; // [zones + 1]
  const std::uint32_t *exception_states = nullptr; // sorted within an origin
  const std::uint8_t *exception_ranks = nullptr;
  const std::uint64_t *exception_bits = nullptr; // [exceptions, words]
  const std::uint64_t *live = nullptr;           // [words]
  const double *weights = nullptr;               // [words * 64]
};

struct PathFileDemand {
  std::size_t field_count = 0;
  std::size_t entry_count = 0;
  const std::int64_t *offsets = nullptr;      // [zones + 1]
  const std::int64_t *destinations = nullptr; // [entries]
  const double *values = nullptr;             // [entries, fields]
};

struct PathFileSelection {
  std::size_t set_count = 0;
  const std::uint8_t *members = nullptr; // [sets, links]
};

inline unsigned lowest_bit(std::uint64_t word) noexcept {
#if defined(_MSC_VER)
  unsigned long index;
  _BitScanForward64(&index, word);
  return static_cast<unsigned>(index);
#else
  return static_cast<unsigned>(__builtin_ctzll(word));
#endif
}

class PathFileWorker {
public:
  std::vector<double> loads; // [sets, links, fields]
  // Selected OD pairs: set, demand entry and the share of its demand.
  std::vector<std::uint32_t> od_sets;
  std::vector<std::int64_t> od_entries;
  std::vector<double> od_shares;

  void init(const PathFileTrees &trees, std::size_t set_count,
            std::size_t field_count) {
    const auto states = trees.state_count;
    words_ = trees.word_count;
    fields_ = field_count;
    links_ = trees.link_count;
    loads.assign(set_count * links_ * fields_, 0.0);
    od_sets.clear();
    od_entries.clear();
    od_shares.clear();
    entry_start_.assign(states, 0);
    entry_end_.assign(states, 0);
    indegree_.assign(states, 0);
    child_offsets_.assign(states + 1, 0);
    touched_.assign(states, 0);
    masks_.assign(states * words_, 0);
    scratch_.assign(words_, 0);
  }

  // Adds this origin's selected OD pairs and loads to this worker's tables.
  void run_origin(const PathFileTrees &trees, const PathFileDemand &demand,
                  const PathFileSelection &selection, std::size_t origin) {
    const auto states = trees.state_count;
    const auto *base = trees.base + origin * states;
    states_.clear();
    for (std::size_t s = 0; s < states; ++s)
      if (base[s] != no_rank)
        states_.push_back(s);
    if (states_.empty())
      return;

    build_entries(trees, base, origin);
    const bool forced = order_states(origin);

    for (std::size_t set = 0; set < selection.set_count; ++set) {
      mark(selection.members + set * links_, origin, forced);
      load(trees, demand, origin, set);
    }
  }

private:
  struct Entry {
    std::int64_t link;
    std::int64_t tail;
  };

  std::size_t words_ = 0, fields_ = 0, links_ = 0;
  std::vector<std::size_t> states_, order_, children_;
  std::vector<std::size_t> entry_start_, entry_end_, child_offsets_;
  std::vector<std::int64_t> indegree_;
  std::vector<std::uint8_t> touched_;
  std::vector<Entry> entries_;
  std::vector<std::uint64_t> entry_bits_, masks_, scratch_;
  std::vector<std::size_t> stack_states_;
  std::vector<std::uint64_t> stack_bits_;

  double weighted(const PathFileTrees &trees,
                  const std::uint64_t *bits) const noexcept {
    double total = 0;
    for (std::size_t w = 0; w < words_; ++w)
      for (auto word = bits[w]; word; word &= word - 1)
        total += trees.weights[w * 64 + lowest_bit(word)];
    return total;
  }

  // Entries of a state are contiguous: its base link, then its exceptions.
  void build_entries(const PathFileTrees &trees, const std::uint8_t *base,
                     std::size_t origin) {
    entries_.clear();
    entry_bits_.clear();
    auto exception = trees.exception_offsets[origin];
    const auto end = trees.exception_offsets[origin + 1];
    for (const auto s : states_) {
      entry_start_[s] = entries_.size();
      const auto first = exception;
      while (exception < end && trees.exception_states[exception] == s)
        ++exception;

      const auto add = [&](std::uint8_t rank) {
        const auto link = trees.in_links[trees.in_offsets[s] + rank];
        entries_.push_back({link, trees.tails[link]});
      };
      add(base[s]);
      const auto base_bits = entry_bits_.size();
      entry_bits_.insert(entry_bits_.end(), trees.live, trees.live + words_);
      for (auto e = first; e < exception; ++e) {
        add(trees.exception_ranks[e]);
        const auto *bits = trees.exception_bits + e * words_;
        for (std::size_t w = 0; w < words_; ++w)
          entry_bits_[base_bits + w] &= ~bits[w];
        entry_bits_.insert(entry_bits_.end(), bits, bits + words_);
      }
      entry_end_[s] = entries_.size();
    }
  }

  // Kahn's order over the union of all iterations' trees. Each single tree is
  // acyclic, but two iterations can point states at each other: then a state
  // is forced in early and the marking pass repeats until it is stable.
  bool order_states(std::size_t origin) {
    for (const auto s : states_) {
      indegree_[s] = static_cast<std::int64_t>(entry_end_[s] - entry_start_[s]);
      for (auto e = entry_start_[s]; e < entry_end_[s]; ++e)
        ++child_offsets_[entries_[e].tail + 1];
    }
    for (std::size_t s = 0; s + 1 < child_offsets_.size(); ++s)
      child_offsets_[s + 1] += child_offsets_[s];
    children_.resize(entries_.size());
    for (const auto s : states_)
      for (auto e = entry_start_[s]; e < entry_end_[s]; ++e)
        children_[child_offsets_[entries_[e].tail]++] = s;
    // Shift back so child_offsets_[t] is again the start of t's children.
    for (std::size_t s = child_offsets_.size() - 1; s > 0; --s)
      child_offsets_[s] = child_offsets_[s - 1];
    child_offsets_[0] = 0;

    bool forced = false;
    order_.clear();
    order_.push_back(origin);
    std::size_t head = 0;
    while (true) {
      while (head < order_.size()) {
        const auto u = order_[head++];
        for (auto c = child_offsets_[u]; c < child_offsets_[u + 1]; ++c) {
          const auto child = children_[c];
          touched_[child] = 1;
          if (--indegree_[child] == 0)
            order_.push_back(child);
        }
      }
      if (order_.size() == states_.size() + 1)
        break;
      // Prefer a state one of whose parents is already ordered.
      auto pick = invalid_state;
      for (const auto s : states_)
        if (indegree_[s] > 0 &&
            (pick == invalid_state || (touched_[s] && !touched_[pick]) ||
             (touched_[s] == touched_[pick] && indegree_[s] < indegree_[pick])))
          pick = s;
      indegree_[pick] = 0;
      order_.push_back(pick);
      forced = true;
    }

    std::fill(child_offsets_.begin(), child_offsets_.end(), 0);
    for (const auto s : states_)
      touched_[s] = 0;
    return forced;
  }

  // Bit k of a state's mask: its path in iteration k uses the selection.
  void mark(const std::uint8_t *members, std::size_t origin, bool forced) {
    std::fill_n(masks_.begin() + origin * words_, words_, 0);
    for (const auto s : states_)
      std::fill_n(masks_.begin() + s * words_, words_, 0);

    bool changed = true;
    while (changed) {
      changed = false;
      for (std::size_t i = 1; i < order_.size(); ++i) {
        const auto s = order_[i];
        std::fill(scratch_.begin(), scratch_.end(), 0);
        for (auto e = entry_start_[s]; e < entry_end_[s]; ++e) {
          const auto selected =
              members[entries_[e].link] ? ~std::uint64_t{0} : std::uint64_t{0};
          const auto *parent = masks_.data() + entries_[e].tail * words_;
          const auto *bits = entry_bits_.data() + e * words_;
          for (std::size_t w = 0; w < words_; ++w)
            scratch_[w] |= (parent[w] | selected) & bits[w];
        }
        auto *mask = masks_.data() + s * words_;
        if (!std::equal(scratch_.begin(), scratch_.end(), mask)) {
          std::copy(scratch_.begin(), scratch_.end(), mask);
          changed = forced;
        }
      }
    }
  }

  // Selected demand of each destination, then its loads along the selected
  // iterations' paths, splitting the iteration bits where paths diverge.
  void load(const PathFileTrees &trees, const PathFileDemand &demand,
            std::size_t origin, std::size_t set) {
    const auto *base = trees.base + origin * trees.state_count;
    for (auto i = demand.offsets[origin]; i < demand.offsets[origin + 1]; ++i) {
      const auto destination = static_cast<std::size_t>(demand.destinations[i]);
      // Unreached destinations have no tree, and their masks are stale.
      if (destination == origin || base[destination] == no_rank)
        continue;
      const auto *mask = masks_.data() + destination * words_;
      const auto share = weighted(trees, mask);
      if (share == 0)
        continue;
      od_sets.push_back(static_cast<std::uint32_t>(set));
      od_entries.push_back(i);
      od_shares.push_back(share);
      const auto *values = demand.values + i * fields_;

      stack_states_.assign(1, destination);
      stack_bits_.assign(mask, mask + words_);
      while (!stack_states_.empty()) {
        const auto s = stack_states_.back();
        stack_states_.pop_back();
        std::copy(stack_bits_.end() - words_, stack_bits_.end(),
                  scratch_.begin());
        stack_bits_.resize(stack_bits_.size() - words_);

        for (auto e = entry_start_[s]; e < entry_end_[s]; ++e) {
          const auto *bits = entry_bits_.data() + e * words_;
          bool any = false;
          const auto top = stack_bits_.size();
          stack_bits_.resize(top + words_);
          for (std::size_t w = 0; w < words_; ++w) {
            stack_bits_[top + w] = scratch_[w] & bits[w];
            any |= stack_bits_[top + w] != 0;
          }
          if (!any) {
            stack_bits_.resize(top);
            continue;
          }
          const auto weight = weighted(trees, stack_bits_.data() + top);
          auto *link_loads =
              loads.data() + (set * links_ + entries_[e].link) * fields_;
          for (std::size_t f = 0; f < fields_; ++f)
            link_loads[f] += weight * values[f];
          if (static_cast<std::size_t>(entries_[e].tail) == origin)
            stack_bits_.resize(top);
          else
            stack_states_.push_back(entries_[e].tail);
        }
      }
    }
  }
};

} // namespace aequilibrae::paths::cpp::routing
