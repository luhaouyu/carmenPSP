#include "dissidia_hle.hpp"

#include "mhf/psp/runtime.hpp"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <ctime>

namespace dissidia {

namespace {

using mhf::psp::Context;
using mhf::psp::HleFunction;
using mhf::psp::Runtime;

inline std::uint32_t arg(const Context &ctx, unsigned i) { return ctx.gpr[4u + i]; }
inline std::int32_t sarg(const Context &ctx, unsigned i) { return static_cast<std::int32_t>(ctx.gpr[4u + i]); }
inline void ret(Context &ctx, std::uint32_t v) { ctx.gpr[2] = v; }

void RetZero(Runtime &, Context &ctx) { ret(ctx, 0); }

// ------------------------------------------------------------------ sceUtility (GameDataInstall & MsgDialog)

std::atomic<std::uint32_t> g_gamedata_status{0u}; // 0=NONE, 1=INIT, 2=VISIBLE, 3=QUIT/FINISHED

void UtilityGamedataInstallInitStart(Runtime &, Context &ctx) {
    // Skip UMD->MS data install immediately (game already runs at full speed from ISO/RAM cache).
    g_gamedata_status.store(3u, std::memory_order_relaxed);
    ret(ctx, 0);
}

void UtilityGamedataInstallShutdownStart(Runtime &, Context &ctx) {
    g_gamedata_status.store(0u, std::memory_order_relaxed);
    ret(ctx, 0);
}

void UtilityGamedataInstallUpdate(Runtime &, Context &ctx) { ret(ctx, 0); }

void UtilityGamedataInstallGetStatus(Runtime &, Context &ctx) {
    ret(ctx, g_gamedata_status.load(std::memory_order_relaxed));
}

// ------------------------------------------------------------------ sceMpeg / sceAtrac3plus

void MpegAvcDecodeFlush(Runtime &rt, Context &ctx) {
    if (const auto *fn = rt.find_hle("sceMpeg", 0x707B7629u)) {
        fn->handler(rt, ctx);
        return;
    }
    ret(ctx, 0);
}

void MpegGetPcmAu(Runtime &, Context &ctx) {
    // Return SCE_MPEG_ERROR_NO_DATA so PMF playback continues cleanly with ATRAC audio.
    ret(ctx, 0x80618001u);
}

void AtracGetInternalErrorInfo(Runtime &rt, Context &ctx) {
    const std::uint32_t out_ptr = arg(ctx, 1);
    if (out_ptr != 0u && rt.memory().contains(out_ptr, 4u)) {
        rt.memory().store32(out_ptr, 0u);
    }
    ret(ctx, 0);
}

// ------------------------------------------------------------------ ThreadManForUser

void KernelCancelSema(Runtime &rt, Context &ctx) {
    const std::uint32_t out_waiters = arg(ctx, 2);
    if (out_waiters != 0u && rt.memory().contains(out_waiters, 4u)) {
        rt.memory().store32(out_waiters, 0u);
    }
    ret(ctx, 0);
}

// ------------------------------------------------------------------ sceRtc

constexpr std::uint64_t kUnixEpochToPspUs = 62135596800000000ull;

std::uint64_t read_u64(Runtime &rt, std::uint32_t addr) {
    if (addr == 0u || !rt.memory().contains(addr, 8u)) return 0;
    return static_cast<std::uint64_t>(rt.memory().load32(addr)) |
           (static_cast<std::uint64_t>(rt.memory().load32(addr + 4u)) << 32u);
}

void write_u64(Runtime &rt, std::uint32_t addr, std::uint64_t v) {
    if (addr == 0u || !rt.memory().contains(addr, 8u)) return;
    rt.memory().store32(addr, static_cast<std::uint32_t>(v));
    rt.memory().store32(addr + 4u, static_cast<std::uint32_t>(v >> 32u));
}

void RtcGetTick(Runtime &rt, Context &ctx) {
    const std::uint32_t dt_ptr = arg(ctx, 0);
    const std::uint32_t tick_ptr = arg(ctx, 1);
    if (dt_ptr == 0u || tick_ptr == 0u || !rt.memory().contains(dt_ptr, 16u)) {
        ret(ctx, 0x800001FEu);
        return;
    }
    std::tm t{};
    t.tm_year = static_cast<int>(rt.memory().load16(dt_ptr + 0u)) - 1900;
    t.tm_mon = static_cast<int>(rt.memory().load16(dt_ptr + 2u)) - 1;
    t.tm_mday = static_cast<int>(rt.memory().load16(dt_ptr + 4u));
    t.tm_hour = static_cast<int>(rt.memory().load16(dt_ptr + 6u));
    t.tm_min = static_cast<int>(rt.memory().load16(dt_ptr + 8u));
    t.tm_sec = static_cast<int>(rt.memory().load16(dt_ptr + 10u));
    const std::uint32_t us = rt.memory().load32(dt_ptr + 12u);
#if defined(_WIN32)
    const std::time_t sec = _mkgmtime(&t);
#else
    const std::time_t sec = timegm(&t);
#endif
    const std::uint64_t tick = kUnixEpochToPspUs + static_cast<std::uint64_t>(sec > 0 ? sec : 0) * 1000000ull + us;
    write_u64(rt, tick_ptr, tick);
    ret(ctx, 0);
}

void RtcTickAddDays(Runtime &rt, Context &ctx) {
    const std::uint64_t src = read_u64(rt, arg(ctx, 1));
    const std::int64_t delta = static_cast<std::int64_t>(sarg(ctx, 2)) * 86400000000ll;
    write_u64(rt, arg(ctx, 0), static_cast<std::uint64_t>(static_cast<std::int64_t>(src) + delta));
    ret(ctx, 0);
}

void RtcTickAddSeconds(Runtime &rt, Context &ctx) {
    const std::uint64_t src = read_u64(rt, arg(ctx, 1));
    const std::int64_t sec = static_cast<std::int64_t>(
        static_cast<std::uint64_t>(arg(ctx, 2)) | (static_cast<std::uint64_t>(arg(ctx, 3)) << 32u));
    write_u64(rt, arg(ctx, 0), static_cast<std::uint64_t>(static_cast<std::int64_t>(src) + sec * 1000000ll));
    ret(ctx, 0);
}

void RtcGetDayOfWeek(Runtime &, Context &ctx) {
    int y = sarg(ctx, 0);
    const int m = sarg(ctx, 1);
    const int d = sarg(ctx, 2);
    static constexpr int kT[12] = {0, 3, 2, 5, 0, 3, 5, 1, 4, 6, 2, 4};
    if (m < 3) --y;
    const int dow = (m >= 1 && m <= 12) ? ((y + y / 4 - y / 100 + y / 400 + kT[m - 1] + d) % 7) : 0;
    ret(ctx, static_cast<std::uint32_t>(dow < 0 ? dow + 7 : dow));
}

// ------------------------------------------------------------------ sceNet / sceNetAdhoc / sceNetAdhocMatching

void NetEtherNtostr(Runtime &rt, Context &ctx) {
    const std::uint32_t mac_ptr = arg(ctx, 0);
    const std::uint32_t str_ptr = arg(ctx, 1);
    if (mac_ptr != 0u && str_ptr != 0u && rt.memory().contains(mac_ptr, 6u) && rt.memory().contains(str_ptr, 18u)) {
        char buf[24];
        std::snprintf(buf, sizeof(buf), "%02x:%02x:%02x:%02x:%02x:%02x",
                      rt.memory().load8(mac_ptr + 0u), rt.memory().load8(mac_ptr + 1u),
                      rt.memory().load8(mac_ptr + 2u), rt.memory().load8(mac_ptr + 3u),
                      rt.memory().load8(mac_ptr + 4u), rt.memory().load8(mac_ptr + 5u));
        for (std::uint32_t i = 0; i < 18u; ++i) {
            rt.memory().store8(str_ptr + i, static_cast<std::uint8_t>(buf[i]));
        }
    }
    ret(ctx, 0);
}

void NetAdhocGetPdpStat(Runtime &rt, Context &ctx) {
    const std::uint32_t len_ptr = arg(ctx, 0);
    if (len_ptr != 0u && rt.memory().contains(len_ptr, 4u)) {
        rt.memory().store32(len_ptr, 0u);
    }
    ret(ctx, 0);
}

void NetAdhocctlGetPeerInfo(Runtime &, Context &ctx) {
    // SCE_NET_ADHOCCTL_ERROR_PEER_NOT_FOUND
    ret(ctx, 0x80410B07u);
}

void NetAdhocMatchingCreate(Runtime &, Context &ctx) { ret(ctx, 1u); }

template <std::uint32_t Nid>
void SupPreAccStub(Runtime &, Context &ctx) {
    static bool logged = false;
    if (!logged) {
        logged = true;
        std::fprintf(stderr, "[dissidia/hle] scesupPreAcc_%08X(a0=0x%08X a1=0x%08X) -> 0\n",
                     Nid, arg(ctx, 0), arg(ctx, 1));
    }
    ret(ctx, 0);
}

// ------------------------------------------------------------------ Table

const HleFunction kExtraFunctions[] = {
    // scePower
    {"scePower", 0xEBD177D6u, "scePowerSetClockFrequency", &RetZero},

    // sceUtility (GameDataInstall & MsgDialog)
    {"sceUtility", 0x0251B134u, "sceUtilityGamedataInstallInitStart", &UtilityGamedataInstallInitStart},
    {"sceUtility", 0x4928BD96u, "sceUtilityMsgDialogAbort", &RetZero},
    {"sceUtility", 0xAB083EA9u, "sceUtilityGamedataInstallUpdate", &UtilityGamedataInstallUpdate},
    {"sceUtility", 0xD81957B7u, "sceUtilityGamedataInstallGetStatus", &UtilityGamedataInstallGetStatus},
    {"sceUtility", 0xF9E0008Cu, "sceUtilityGamedataInstallShutdownStart", &UtilityGamedataInstallShutdownStart},

    // sceMpeg
    {"sceMpeg", 0x4571CC64u, "sceMpegAvcDecodeFlush", &MpegAvcDecodeFlush},
    {"sceMpeg", 0x8C1E027Du, "sceMpegGetPcmAu", &MpegGetPcmAu},
    {"sceMpeg", 0xA11C7026u, "sceMpegAvcDecodeMode", &RetZero},

    // sceAtrac3plus
    {"sceAtrac3plus", 0x7DB31251u, "sceAtracAddStreamData", &RetZero},
    {"sceAtrac3plus", 0xE88F759Bu, "sceAtracGetInternalErrorInfo", &AtracGetInternalErrorInfo},

    // IoFileMgrForUser (sceIoIoctlAsync is now natively implemented in hle_io.cpp)
    {"IoFileMgrForUser", 0xB8A740F4u, "sceIoChstat", &RetZero},

    // ThreadManForUser
    {"ThreadManForUser", 0x8FFDF9A2u, "sceKernelCancelSema", &KernelCancelSema},

    // UtilsForUser
    {"UtilsForUser", 0x37FB5C42u, "sceKernelGetGPI", &RetZero},

    // sceRtc
    {"sceRtc", 0x57726BC1u, "sceRtcGetDayOfWeek", &RtcGetDayOfWeek},
    {"sceRtc", 0x6FF40ACCu, "sceRtcGetTick", &RtcGetTick},
    {"sceRtc", 0xE51B4B7Au, "sceRtcTickAddDays", &RtcTickAddDays},
    {"sceRtc", 0xF2A4AFE5u, "sceRtcTickAddSeconds", &RtcTickAddSeconds},

    // sceNet / sceNetAdhoc / sceNetAdhocctl / sceNetAdhocMatching (clean offline stubs)
    {"sceNet", 0x89360950u, "sceNetEtherNtostr", &NetEtherNtostr},
    {"sceNetAdhoc", 0xC7C1FC57u, "sceNetAdhocGetPdpStat", &NetAdhocGetPdpStat},
    {"sceNetAdhocctl", 0x0AD043EDu, "sceNetAdhocctlConnect", &RetZero},
    {"sceNetAdhocctl", 0x5E7F79C9u, "sceNetAdhocctlJoin", &RetZero},
    {"sceNetAdhocctl", 0x8DB83FDCu, "sceNetAdhocctlGetPeerInfo", &NetAdhocctlGetPeerInfo},
    {"sceNetAdhocctl", 0xEC0635C1u, "sceNetAdhocctlCreate", &RetZero},
    {"sceNetAdhocMatching", 0x2A2A1E07u, "sceNetAdhocMatchingInit", &RetZero},
    {"sceNetAdhocMatching", 0x32B156B3u, "sceNetAdhocMatchingStop", &RetZero},
    {"sceNetAdhocMatching", 0x5E3D4B79u, "sceNetAdhocMatchingSelectTarget", &RetZero},
    {"sceNetAdhocMatching", 0x7945ECDAu, "sceNetAdhocMatchingTerm", &RetZero},
    {"sceNetAdhocMatching", 0x93EF3843u, "sceNetAdhocMatchingStart", &RetZero},
    {"sceNetAdhocMatching", 0xB58E61B7u, "sceNetAdhocMatchingSetHelloOpt", &RetZero},
    {"sceNetAdhocMatching", 0xCA5EDA6Fu, "sceNetAdhocMatchingCreate", &NetAdhocMatchingCreate},
    {"sceNetAdhocMatching", 0xEA3C6108u, "sceNetAdhocMatchingCancelTarget", &RetZero},
    {"sceNetAdhocMatching", 0xF16EAF4Fu, "sceNetAdhocMatchingDelete", &RetZero},

    // scesupPreAcc (Square Enix UMD Pre-Access / Data Install cache helper — clean no-op stubs)
    {"scesupPreAcc", 0x110E318Bu, "scesupPreAcc_110E318B", &SupPreAccStub<0x110E318Bu>},
    {"scesupPreAcc", 0x13AE25B3u, "scesupPreAcc_13AE25B3", &SupPreAccStub<0x13AE25B3u>},
    {"scesupPreAcc", 0x28C5F696u, "scesupPreAcc_28C5F696", &SupPreAccStub<0x28C5F696u>},
    {"scesupPreAcc", 0x2EC3F4D9u, "scesupPreAcc_2EC3F4D9", &SupPreAccStub<0x2EC3F4D9u>},
    {"scesupPreAcc", 0x348BA3E2u, "scesupPreAcc_348BA3E2", &SupPreAccStub<0x348BA3E2u>},
    {"scesupPreAcc", 0x86DEBD66u, "scesupPreAcc_86DEBD66", &SupPreAccStub<0x86DEBD66u>},
    {"scesupPreAcc", 0xA0EAF444u, "scesupPreAcc_A0EAF444", &SupPreAccStub<0xA0EAF444u>},
    {"scesupPreAcc", 0xB03FF882u, "scesupPreAcc_B03FF882", &SupPreAccStub<0xB03FF882u>},
};

} // namespace

std::span<const HleFunction> extra_hle_functions() { return kExtraFunctions; }

} // namespace dissidia
