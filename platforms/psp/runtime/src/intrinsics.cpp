#include "mhf/psp/intrinsics.hpp"

#include <cstdio>
#include <cstring>

namespace mhf::psp::intrinsics {

namespace {

inline std::uint32_t arg(const Context &ctx, unsigned i) noexcept { return ctx.gpr[4u + i]; }
inline void ret(Context &ctx, std::uint32_t v) noexcept { ctx.gpr[2] = v; }

} // namespace

void host_memcpy(Runtime &rt, Context &ctx) {
    const std::uint32_t dst = arg(ctx, 0);
    const std::uint32_t src = arg(ctx, 1);
    const std::uint32_t sz = arg(ctx, 2);
    if (sz > 0u) {
        auto &mem = rt.memory();
        std::uint8_t *dp = mem.raw_pointer(dst, sz);
        const std::uint8_t *sp = mem.raw_pointer(src, sz);
        const auto da = reinterpret_cast<std::uintptr_t>(dp);
        const auto sa = reinterpret_cast<std::uintptr_t>(sp);
        if (dp != nullptr && sp != nullptr && ((da + sz <= sa) || (sa + sz <= da))) {
            std::memcpy(dp, sp, sz);
        } else {
            for (std::uint32_t i = 0u; i < sz; ++i) {
                mem.store8(dst + i, mem.load8(src + i));
            }
        }
    }
    ret(ctx, dst);
}

void host_memmove(Runtime &rt, Context &ctx) {
    const std::uint32_t dst = arg(ctx, 0);
    const std::uint32_t src = arg(ctx, 1);
    const std::uint32_t sz = arg(ctx, 2);
    if (sz > 0u) {
        auto &mem = rt.memory();
        std::uint8_t *dp = mem.raw_pointer(dst, sz);
        const std::uint8_t *sp = mem.raw_pointer(src, sz);
        if (dp != nullptr && sp != nullptr) {
            std::memmove(dp, sp, sz);
        } else {
            for (std::uint32_t i = 0u; i < sz; ++i) {
                mem.store8(dst + i, mem.load8(src + i));
            }
        }
    }
    ret(ctx, dst);
}

void host_memset(Runtime &rt, Context &ctx) {
    const std::uint32_t dst = arg(ctx, 0);
    const std::uint8_t val = static_cast<std::uint8_t>(arg(ctx, 1) & 0xFFu);
    const std::uint32_t sz = arg(ctx, 2);
    if (sz > 0u) {
        auto &mem = rt.memory();
        std::uint8_t *dp = mem.raw_pointer(dst, sz);
        if (dp != nullptr) {
            std::memset(dp, val, sz);
        } else {
            for (std::uint32_t i = 0u; i < sz; ++i) {
                mem.store8(dst + i, val);
            }
        }
    }
    ret(ctx, dst);
}

void host_memcmp(Runtime &rt, Context &ctx) {
    const std::uint32_t a = arg(ctx, 0);
    const std::uint32_t b = arg(ctx, 1);
    const std::uint32_t sz = arg(ctx, 2);
    int res = 0;
    if (sz > 0u) {
        auto &mem = rt.memory();
        const std::uint8_t *ap = mem.raw_pointer(a, sz);
        const std::uint8_t *bp = mem.raw_pointer(b, sz);
        if (ap != nullptr && bp != nullptr) {
            res = std::memcmp(ap, bp, sz);
        } else {
            for (std::uint32_t i = 0u; i < sz; ++i) {
                const int da = mem.load8(a + i);
                const int db = mem.load8(b + i);
                if (da != db) {
                    res = da - db;
                    break;
                }
            }
        }
    }
    ret(ctx, static_cast<std::uint32_t>(res));
}

void host_strlen(Runtime &rt, Context &ctx) {
    const std::uint32_t s = arg(ctx, 0);
    auto &mem = rt.memory();
    std::uint32_t n = 0u;
    if (const std::uint8_t *p = mem.raw_pointer(s, 1u)) {
        // Bound safely inside the guest RAM segment.
        while (mem.contains(s + n, 1u) && p[n] != 0u) ++n;
    }
    ret(ctx, n);
}

void host_strcpy(Runtime &rt, Context &ctx) {
    const std::uint32_t dst = arg(ctx, 0);
    const std::uint32_t src = arg(ctx, 1);
    auto &mem = rt.memory();
    for (std::uint32_t i = 0u;; ++i) {
        const std::uint8_t ch = mem.load8(src + i);
        mem.store8(dst + i, ch);
        if (ch == 0u) break;
    }
    ret(ctx, dst);
}

void host_strcmp(Runtime &rt, Context &ctx) {
    const std::uint32_t a = arg(ctx, 0);
    const std::uint32_t b = arg(ctx, 1);
    auto &mem = rt.memory();
    int res = 0;
    for (std::uint32_t i = 0u;; ++i) {
        const int ca = mem.load8(a + i);
        const int cb = mem.load8(b + i);
        if (ca != cb || ca == 0) {
            res = ca - cb;
            break;
        }
    }
    ret(ctx, static_cast<std::uint32_t>(res));
}

std::size_t install_exported_libc_intrinsics(Runtime &rt) {
    // Standard PSP SDK / Sony libcrt / Sysclib NIDs exported by main EBOOTs to dynamic PRXs.
    struct NidIntrinsic {
        const char *lib;
        std::uint32_t nid;
        const char *name;
        GuestFunction fn;
    };
    static constexpr NidIntrinsic kStandard[] = {
        {"SysclibForKernel", 0xAB7592FFu, "memcpy", &host_memcpy},
        {"SysclibForKernel", 0xA48D2592u, "memmove", &host_memmove},
        {"SysclibForKernel", 0x10F3BB61u, "memset", &host_memset},
        {"SysclibForKernel", 0x81D0D1F7u, "memcmp", &host_memcmp},
        {"SysclibForKernel", 0x52DF196Cu, "strlen", &host_strlen},
        {"SysclibForKernel", 0xEC6F1CF2u, "strcpy", &host_strcpy},
        {"SysclibForKernel", 0xC0AB8932u, "strcmp", &host_strcmp},
    };
    std::size_t installed = 0u;
    for (const auto &entry : kStandard) {
        if (const auto addr = rt.find_export(entry.lib, entry.nid)) {
            rt.register_intrinsic(*addr, entry.fn);
            std::fprintf(stderr, "[carmenPSP/intrinsic] intercepted %s::%s @ 0x%08X -> native host SIMD\n",
                         entry.lib, entry.name, *addr);
            ++installed;
        }
    }
    return installed;
}

} // namespace mhf::psp::intrinsics
