#pragma once
#include <cstddef>
#include <cstdint>
// These types are for the standalone kernel harness only. The unavailable
// Erdos SDK owns the production definitions and ABI.
#if !HELIOS_WITH_ERDOS
namespace embedding {
using OffsetT = int32_t;
using FIDTsT = uint32_t;
using FIDStatT = int32_t;
using CountT = int32_t;
constexpr OffsetT FILTERED_HVI = -1;
struct EmbedExtraData {
  FIDTsT insert_ts;
  FIDTsT update_ts;
  int32_t is_banned;
};
}
#endif
