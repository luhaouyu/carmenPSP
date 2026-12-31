#pragma once

// carmenPSP Host Intrinsics Engine (API-level interception for statically linked PSP SDK / libc routines).
// Inspired by PS2/Xbox static recompiler SDK interception: replaces hot MIPS byte/word loops (memcpy, memset,
// memmove, memcmp, strlen, strcpy, strcmp) with native host ARM64/x64 SIMD implementations.

#include "mhf/psp/runtime.hpp"

#include <cstdint>

namespace mhf::psp::intrinsics {

void host_memcpy(Runtime &rt, Context &ctx);
void host_memmove(Runtime &rt, Context &ctx);
void host_memset(Runtime &rt, Context &ctx);
void host_memcmp(Runtime &rt, Context &ctx);
void host_strlen(Runtime &rt, Context &ctx);
void host_strcpy(Runtime &rt, Context &ctx);
void host_strcmp(Runtime &rt, Context &ctx);

// Installs native host intrinsics for any matching standard PSP SDK/newlib libc exports or registered addresses.
// Returns the number of guest function addresses intercepted.
std::size_t install_exported_libc_intrinsics(Runtime &rt);

} // namespace mhf::psp::intrinsics
