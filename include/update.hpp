// SkewSwitch: update record and semantics (see docs/methodology.md, Sec. 2).
#pragma once
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>
namespace sw {
using vid_t = uint32_t;
enum class Op : uint8_t { Delete = 0, Insert = 1 };
// One edge update. Batch order defines operation order (sequence number = index).
struct Update { vid_t src; vid_t dst; Op op; };
using Edge = std::pair<vid_t, vid_t>;
using Batch = std::vector<Update>;
}  // namespace sw
