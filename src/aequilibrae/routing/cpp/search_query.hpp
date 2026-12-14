#pragma once

#include <cstddef>

namespace aequilibrae::paths::cpp::routing {

// Borrowed search inputs. A null mask requests a full search. Otherwise the
// caller supplies flags for nodes [0, target_mask_size) and their nonzero
// count.
struct SearchQuery {
  std::size_t node_count = 0;
  std::size_t origin = 0;
  const bool *target_mask = nullptr;
  std::size_t target_mask_size = 0;
  std::size_t target_count = 0;
};

} // namespace aequilibrae::paths::cpp::routing
