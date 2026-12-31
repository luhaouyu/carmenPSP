#pragma once

// Minimal assertion helper shared by the standalone tests (tests/support was absent from the upstream mirror).
#include <cstdio>
#include <cstdlib>

#define MHF_CHECK(expr)                                                                                                \
    do {                                                                                                               \
        if (!(expr)) {                                                                                                 \
            std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #expr);                              \
            std::abort();                                                                                              \
        }                                                                                                              \
    } while (false)

namespace mhf::test {
inline int finish(const char *name) {
    std::printf("%s: ok\n", name);
    return 0;
}
} // namespace mhf::test
