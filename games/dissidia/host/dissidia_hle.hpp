#pragma once

#include "mhf/psp/runtime.hpp"

#include <span>

namespace dissidia {

std::span<const mhf::psp::HleFunction> extra_hle_functions();

} // namespace dissidia
