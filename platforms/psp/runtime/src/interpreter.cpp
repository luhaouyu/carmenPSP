// carmenPSP Fast-ICache Fallback Interpreter (docs/04-recompiler.md §7):
// Runs guest code not reached by static analysis (such as dynamic PRX overlays) at near-native speed via:
//   1. 65,536-slot direct-mapped 16-byte POD Decoded Instruction Cache (zero per-instruction decode_allegrex() and
//      zero std::string mnemonic allocations; validated by live guest word for 100% PRX reload/patch safety).
//   2. 4,096-slot direct-mapped native/HLE call target cache (eliminates per-call binary search & hash lookups).
//   3. Inline aot_load/aot_store fast paths, branchless $zero invariant, and zero-overhead call-patch skip.

#include "interpreter.hpp"

#include "kernel.hpp"

#include "mhf/psp/abi.hpp"
#include "mhf/psp/resume.hpp"

#include "psprecomp/common.hpp"
#include "psprecomp/decoder.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <set>
#include <vector>

namespace mhf::psp {

namespace {

std::atomic<std::uint32_t> g_last_backward{0}; // where the interpreter last jumped backwards, for the stall watchdog

using psprecomp::DecodedInstruction;
using K = psprecomp::OpcodeKind;

struct FastInst {
    std::uint32_t pc{0xFFFFFFFFu};
    std::uint32_t word{0};
    std::uint8_t kind{0};
    std::uint8_t rs{0}, rt{0}, rd{0};
    std::uint8_t sa{0}, flags{0}; // bit0 = has_delay_slot, bit1 = is_jr_jalr
    std::int16_t immediate{0};
};
static_assert(sizeof(FastInst) == 16);

struct CallCacheEntry {
    std::uint32_t target{0xFFFFFFFFu};
    std::uint32_t word{0};
    GuestFunction fn{nullptr};
    std::uint8_t state{0}; // 0=empty, 1=AOT GuestFunction, 2=interpreted, 3=dynamic HLE
};

constexpr std::size_t kICacheSlots = 65536u;
constexpr std::size_t kCallCacheSlots = 4096u;
constexpr std::size_t kSeenSlots = 4096u;

std::vector<FastInst> g_icache;
std::array<CallCacheEntry, kCallCacheSlots> g_call_cache{};
std::array<std::uint32_t, kSeenSlots> g_seen_fast{};
std::set<std::uint32_t> g_reported;

inline const FastInst &fetch_inst(psprecomp::GuestMemory &mem, std::uint32_t pc) {
    const std::uint32_t word = mem.aot_load32(pc);
    FastInst &fi = g_icache[(pc >> 2u) & (kICacheSlots - 1u)];
    if (fi.pc == pc && fi.word == word) [[likely]] {
        return fi;
    }
    const DecodedInstruction d = psprecomp::decode_allegrex(word);
    fi.pc = pc;
    fi.word = word;
    fi.kind = static_cast<std::uint8_t>(d.kind);
    fi.rs = static_cast<std::uint8_t>(d.rs);
    fi.rt = static_cast<std::uint8_t>(d.rt);
    fi.rd = static_cast<std::uint8_t>(d.rd);
    fi.sa = static_cast<std::uint8_t>(d.sa);
    fi.flags = (d.has_delay_slot() ? 1u : 0u) | ((d.kind == K::Jr || d.kind == K::Jalr) ? 2u : 0u);
    fi.immediate = d.immediate;
    return fi;
}

struct Interpreter {
    Runtime &rt;
    Context &ctx;
    psprecomp::GuestMemory &mem;

    // ctx.gpr[0] is maintained as 0 so register reads are branchless.
    inline std::uint32_t r(std::uint32_t i) const noexcept { return ctx.gpr[i]; }
    inline void w(std::uint32_t i, std::uint32_t v) noexcept {
        if (i != 0u) ctx.gpr[i] = v;
    }

    // Executes one non-control-flow instruction from 16-byte cached FastInst.
    inline void exec(const FastInst &d, std::uint32_t pc) {
        const auto kind = static_cast<K>(d.kind);
        const auto imm = static_cast<std::int32_t>(d.immediate);
        const auto uimm = static_cast<std::uint32_t>(static_cast<std::uint16_t>(d.immediate));
        switch (kind) {
        case K::Nop: case K::Sync: case K::Cache: return;
        case K::Addiu: w(d.rt, r(d.rs) + static_cast<std::uint32_t>(imm)); return;
        case K::Lw: w(d.rt, mem.aot_load32(r(d.rs) + static_cast<std::uint32_t>(imm))); return;
        case K::Sw: mem.aot_store32(r(d.rs) + static_cast<std::uint32_t>(imm), r(d.rt)); return;
        case K::Lui: w(d.rt, uimm << 16u); return;
        case K::Add: case K::Addu: w(d.rd, r(d.rs) + r(d.rt)); return;
        case K::Or: w(d.rd, r(d.rs) | r(d.rt)); return;
        case K::Ori: w(d.rt, r(d.rs) | uimm); return;
        case K::Sll: w(d.rd, r(d.rt) << d.sa); return;
        case K::Srl: w(d.rd, r(d.rt) >> d.sa); return;
        case K::Sra: w(d.rd, static_cast<std::uint32_t>(static_cast<std::int32_t>(r(d.rt)) >> d.sa)); return;
        case K::And: w(d.rd, r(d.rs) & r(d.rt)); return;
        case K::Andi: w(d.rt, r(d.rs) & uimm); return;
        case K::Sub: case K::Subu: w(d.rd, r(d.rs) - r(d.rt)); return;
        case K::Slt: w(d.rd, static_cast<std::int32_t>(r(d.rs)) < static_cast<std::int32_t>(r(d.rt)) ? 1u : 0u); return;
        case K::Sltu: w(d.rd, r(d.rs) < r(d.rt) ? 1u : 0u); return;
        case K::Slti: w(d.rt, static_cast<std::int32_t>(r(d.rs)) < imm ? 1u : 0u); return;
        case K::Sltiu: w(d.rt, r(d.rs) < static_cast<std::uint32_t>(imm) ? 1u : 0u); return;
        case K::Lwc1: ctx.set_fpr_bits(d.rt, mem.aot_load32(r(d.rs) + static_cast<std::uint32_t>(imm))); return;
        case K::Swc1: mem.aot_store32(r(d.rs) + static_cast<std::uint32_t>(imm), ctx.fpr_bits(d.rt)); return;
        case K::Lbu: w(d.rt, mem.aot_load8(r(d.rs) + static_cast<std::uint32_t>(imm))); return;
        case K::Lb: w(d.rt, static_cast<std::uint32_t>(static_cast<std::int8_t>(mem.aot_load8(r(d.rs) + static_cast<std::uint32_t>(imm))))); return;
        case K::Sb: mem.aot_store8(r(d.rs) + static_cast<std::uint32_t>(imm), static_cast<std::uint8_t>(r(d.rt))); return;
        case K::Lhu: w(d.rt, mem.aot_load16(r(d.rs) + static_cast<std::uint32_t>(imm))); return;
        case K::Lh: w(d.rt, static_cast<std::uint32_t>(static_cast<std::int16_t>(mem.aot_load16(r(d.rs) + static_cast<std::uint32_t>(imm))))); return;
        case K::Sh: mem.aot_store16(r(d.rs) + static_cast<std::uint32_t>(imm), static_cast<std::uint16_t>(r(d.rt))); return;
        case K::AddS: ctx.fpr[d.sa] = ctx.fpr[d.rd] + ctx.fpr[d.rt]; return;
        case K::SubS: ctx.fpr[d.sa] = ctx.fpr[d.rd] - ctx.fpr[d.rt]; return;
        case K::MulS: ctx.fpr[d.sa] = ctx.fpr[d.rd] * ctx.fpr[d.rt]; return;
        case K::DivS: ctx.fpr[d.sa] = ctx.fpr[d.rd] / ctx.fpr[d.rt]; return;
        case K::MovS: ctx.set_fpr_bits(d.sa, ctx.fpr_bits(d.rd)); return;
        case K::Mfc1: w(d.rt, ctx.fpr_bits(d.rd)); return;
        case K::Mtc1: ctx.set_fpr_bits(d.rd, r(d.rt)); return;
        case K::Xori: w(d.rt, r(d.rs) ^ uimm); return;
        case K::Xor: w(d.rd, r(d.rs) ^ r(d.rt)); return;
        case K::Nor: w(d.rd, ~(r(d.rs) | r(d.rt))); return;
        case K::Max: w(d.rd, static_cast<std::int32_t>(r(d.rs)) > static_cast<std::int32_t>(r(d.rt)) ? r(d.rs) : r(d.rt)); return;
        case K::Min: w(d.rd, static_cast<std::int32_t>(r(d.rs)) < static_cast<std::int32_t>(r(d.rt)) ? r(d.rs) : r(d.rt)); return;
        case K::Movz: if (r(d.rt) == 0u) w(d.rd, r(d.rs)); return;
        case K::Movn: if (r(d.rt) != 0u) w(d.rd, r(d.rs)); return;
        case K::Rotr: w(d.rd, std::rotr(r(d.rt), static_cast<int>(d.sa))); return;
        case K::Sllv: w(d.rd, r(d.rt) << (r(d.rs) & 31u)); return;
        case K::Srlv: w(d.rd, r(d.rt) >> (r(d.rs) & 31u)); return;
        case K::Srav: w(d.rd, static_cast<std::uint32_t>(static_cast<std::int32_t>(r(d.rt)) >> (r(d.rs) & 31u))); return;
        case K::Rotrv: w(d.rd, std::rotr(r(d.rt), static_cast<int>(r(d.rs) & 31u))); return;
        case K::Clz: w(d.rd, static_cast<std::uint32_t>(std::countl_zero(r(d.rs)))); return;
        case K::Clo: w(d.rd, static_cast<std::uint32_t>(std::countl_one(r(d.rs)))); return;
        case K::Ext: {
            const std::uint32_t size = static_cast<std::uint32_t>(d.rd) + 1u;
            w(d.rt, (r(d.rs) >> d.sa) & (size == 32u ? 0xFFFFFFFFu : (1u << size) - 1u));
            return;
        }
        case K::Ins: {
            const std::uint32_t size = d.rd >= d.sa ? static_cast<std::uint32_t>(d.rd - d.sa) + 1u : 0u;
            const std::uint32_t mask = size == 32u ? 0xFFFFFFFFu : ((1u << size) - 1u);
            w(d.rt, (r(d.rt) & ~(mask << d.sa)) | ((r(d.rs) & mask) << d.sa));
            return;
        }
        case K::Seb: w(d.rd, static_cast<std::uint32_t>(static_cast<std::int8_t>(r(d.rt)))); return;
        case K::Seh: w(d.rd, static_cast<std::uint32_t>(static_cast<std::int16_t>(r(d.rt)))); return;
        case K::Bitrev: {
            std::uint32_t v = r(d.rt), o = 0;
            for (int i = 0; i < 32; ++i) o |= ((v >> i) & 1u) << (31 - i);
            w(d.rd, o);
            return;
        }
        case K::Wsbh: w(d.rd, ((r(d.rt) & 0x00FF00FFu) << 8u) | ((r(d.rt) & 0xFF00FF00u) >> 8u)); return;
        case K::Wsbw: { const std::uint32_t v = r(d.rt); w(d.rd, (v >> 24u) | ((v >> 8u) & 0xFF00u) | ((v << 8u) & 0xFF0000u) | (v << 24u)); return; }
        case K::Lwl: w(d.rt, mem.load_word_left(r(d.rs) + static_cast<std::uint32_t>(imm), r(d.rt))); return;
        case K::Lwr: w(d.rt, mem.load_word_right(r(d.rs) + static_cast<std::uint32_t>(imm), r(d.rt))); return;
        case K::Swl: mem.store_word_left(r(d.rs) + static_cast<std::uint32_t>(imm), r(d.rt)); return;
        case K::Swr: mem.store_word_right(r(d.rs) + static_cast<std::uint32_t>(imm), r(d.rt)); return;
        case K::Mfhi: w(d.rd, ctx.hi); return;
        case K::Mflo: w(d.rd, ctx.lo); return;
        case K::Mthi: ctx.hi = r(d.rs); return;
        case K::Mtlo: ctx.lo = r(d.rs); return;
        case K::Mult: {
            const auto p = static_cast<std::int64_t>(static_cast<std::int32_t>(r(d.rs))) *
                           static_cast<std::int32_t>(r(d.rt));
            ctx.lo = static_cast<std::uint32_t>(p);
            ctx.hi = static_cast<std::uint32_t>(static_cast<std::uint64_t>(p) >> 32u);
            return;
        }
        case K::Multu: {
            const std::uint64_t p = static_cast<std::uint64_t>(r(d.rs)) * r(d.rt);
            ctx.lo = static_cast<std::uint32_t>(p);
            ctx.hi = static_cast<std::uint32_t>(p >> 32u);
            return;
        }
        case K::Div: {
            const auto a = static_cast<std::int32_t>(r(d.rs)), b = static_cast<std::int32_t>(r(d.rt));
            if (b == 0) { ctx.lo = a >= 0 ? 0xFFFFFFFFu : 1u; ctx.hi = static_cast<std::uint32_t>(a); }
            else if (a == std::numeric_limits<std::int32_t>::min() && b == -1) { ctx.lo = 0x80000000u; ctx.hi = 0; }
            else { ctx.lo = static_cast<std::uint32_t>(a / b); ctx.hi = static_cast<std::uint32_t>(a % b); }
            return;
        }
        case K::Divu: {
            const std::uint32_t a = r(d.rs), b = r(d.rt);
            if (b == 0) { ctx.lo = 0xFFFFFFFFu; ctx.hi = a; }
            else { ctx.lo = a / b; ctx.hi = a % b; }
            return;
        }
        case K::Cfc1: w(d.rt, d.rd == 31u ? ctx.fcr31 : 0u); return;
        case K::Ctc1: if (d.rd == 31u) ctx.fcr31 = r(d.rt) & 0x0181FFFFu; return;
        case K::SqrtS: ctx.fpr[d.sa] = std::sqrt(ctx.fpr[d.rd]); return;
        case K::AbsS: ctx.set_fpr_bits(d.sa, ctx.fpr_bits(d.rd) & 0x7FFFFFFFu); return;
        case K::NegS: ctx.set_fpr_bits(d.sa, ctx.fpr_bits(d.rd) ^ 0x80000000u); return;
        case K::RoundWS: ctx.set_fpr_bits(d.sa, ctx.fpu_float_to_word(ctx.fpr[d.rd], 0u)); return;
        case K::TruncWS: ctx.set_fpr_bits(d.sa, ctx.fpu_float_to_word(ctx.fpr[d.rd], 1u)); return;
        case K::CeilWS: ctx.set_fpr_bits(d.sa, ctx.fpu_float_to_word(ctx.fpr[d.rd], 2u)); return;
        case K::FloorWS: ctx.set_fpr_bits(d.sa, ctx.fpu_float_to_word(ctx.fpr[d.rd], 3u)); return;
        case K::CvtWS: ctx.set_fpr_bits(d.sa, ctx.fpu_float_to_word(ctx.fpr[d.rd], 4u)); return;
        case K::CvtSW: ctx.fpr[d.sa] = static_cast<float>(static_cast<std::int32_t>(ctx.fpr_bits(d.rd))); return;
        case K::FpuCompare: {
            const float fs = ctx.fpr[d.rd], ft = ctx.fpr[d.rt];
            const bool un = std::isnan(fs) || std::isnan(ft);
            bool c = false;
            switch (d.word & 7u) {
            case 0: c = false; break;
            case 1: c = un; break;
            case 2: c = !un && fs == ft; break;
            case 3: c = un || fs == ft; break;
            case 4: c = fs < ft; break;
            case 5: c = un || fs < ft; break;
            case 6: c = fs <= ft; break;
            default: c = un || fs <= ft; break;
            }
            ctx.set_fpu_condition(c);
            return;
        }
        case K::Mfv: w(d.rt, ctx.vfpu_scalar_bits(d.word & 0xFFu)); return;
        case K::Mtv: ctx.set_vfpu_scalar_bits(d.word & 0xFFu, r(d.rt)); return;
        case K::Lvs: {
            const std::uint32_t reg = ((d.word >> 16u) & 0x1Fu) | ((d.word & 3u) << 5u);
            ctx.set_vfpu_scalar_bits(reg, mem.aot_load32(r(d.rs) + static_cast<std::uint32_t>(
                                                             static_cast<std::int32_t>(static_cast<std::int16_t>(d.word & 0xFFFCu)))));
            return;
        }
        case K::Svs: {
            const std::uint32_t reg = ((d.word >> 16u) & 0x1Fu) | ((d.word & 3u) << 5u);
            mem.aot_store32(r(d.rs) + static_cast<std::uint32_t>(static_cast<std::int32_t>(static_cast<std::int16_t>(d.word & 0xFFFCu))),
                            ctx.vfpu_scalar_bits(reg));
            return;
        }
        case K::Lvq: case K::Svq: {
            const std::uint32_t reg = ((d.word >> 16u) & 0x1Fu) | ((d.word & 1u) << 5u);
            const std::uint32_t a = r(d.rs) + static_cast<std::uint32_t>(
                                                  static_cast<std::int32_t>(static_cast<std::int16_t>(d.word & 0xFFFCu)));
            float v[4];
            if (kind == K::Lvq) {
                for (std::uint32_t i = 0; i < 4; ++i) v[i] = std::bit_cast<float>(mem.aot_load32(a + i * 4u));
                ctx.write_vfpu_vector(v, reg, 4u);
            } else {
                ctx.read_vfpu_vector(v, reg, 4u);
                for (std::uint32_t i = 0; i < 4; ++i) mem.aot_store32(a + i * 4u, std::bit_cast<std::uint32_t>(v[i]));
            }
            return;
        }
        case K::Vpfx: {
            const std::uint32_t control = (d.word >> 24u) & 3u;
            ctx.vfpu_ctrl[control] = d.word & (control == 2 ? 0x00000FFFu : 0x000FFFFFu);
            return;
        }
        case K::Vflush:
            if ((d.word & 0xFFFF0000u) != 0xFFFF0000u) ctx.eat_vfpu_prefixes();
            return;
        default:
            break;
        }
        DecodedInstruction full{};
        full.kind = kind;
        full.word = d.word;
        full.rs = d.rs;
        full.rt = d.rt;
        full.rd = d.rd;
        full.sa = d.sa;
        full.immediate = d.immediate;
        if (interpret_vfpu(ctx, mem, full, r((d.word >> 21u) & 31u))) return;
        const std::uint32_t funct = d.word & 0x3Fu;
        // Allegrex multiply-accumulate (not classified by the vendored decoder).
        if ((d.word >> 26u) == 0u && (funct == 0x1Cu || funct == 0x1Du || funct == 0x2Eu || funct == 0x2Fu)) {
            const bool is_signed = funct == 0x1Cu || funct == 0x2Eu;
            const std::int64_t a = is_signed ? static_cast<std::int32_t>(r(d.rs)) : static_cast<std::int64_t>(r(d.rs));
            const std::int64_t b = is_signed ? static_cast<std::int32_t>(r(d.rt)) : static_cast<std::int64_t>(r(d.rt));
            const std::uint64_t acc = (static_cast<std::uint64_t>(ctx.hi) << 32u) | ctx.lo;
            const auto product = static_cast<std::uint64_t>(a * b);
            const std::uint64_t res = (funct >= 0x2Eu) ? acc - product : acc + product;
            ctx.lo = static_cast<std::uint32_t>(res);
            ctx.hi = static_cast<std::uint32_t>(res >> 32u);
            return;
        }
        const DecodedInstruction err_d = psprecomp::decode_allegrex(d.word);
        rt.fatal("interpreter: instruction " + psprecomp::hex32(d.word) + " (" + err_d.mnemonic + ") at " +
                 psprecomp::hex32(pc) + " is not interpreted yet");
    }

    [[nodiscard]] inline bool condition(const FastInst &d) const noexcept {
        switch (static_cast<K>(d.kind)) {
        case K::Beq: case K::Beql: return r(d.rs) == r(d.rt);
        case K::Bne: case K::Bnel: return r(d.rs) != r(d.rt);
        case K::Blez: case K::Blezl: return static_cast<std::int32_t>(r(d.rs)) <= 0;
        case K::Bgtz: case K::Bgtzl: return static_cast<std::int32_t>(r(d.rs)) > 0;
        case K::Bltz: case K::Bltzl: case K::Bltzal: case K::Bltzall: return static_cast<std::int32_t>(r(d.rs)) < 0;
        case K::Bgez: case K::Bgezl: case K::Bgezal: case K::Bgezall: return static_cast<std::int32_t>(r(d.rs)) >= 0;
        case K::Bc1f: case K::Bc1fl: return !ctx.fpu_condition();
        case K::Bc1t: case K::Bc1tl: return ctx.fpu_condition();
        case K::Bvf: case K::Bvfl: return ((ctx.vfpu_ctrl[3] >> ((d.word >> 18u) & 7u)) & 1u) == 0u;
        case K::Bvt: case K::Bvtl: return ((ctx.vfpu_ctrl[3] >> ((d.word >> 18u) & 7u)) & 1u) != 0u;
        default: return false;
        }
    }

    static inline bool likely(K k) noexcept {
        return k == K::Beql || k == K::Bnel || k == K::Blezl || k == K::Bgtzl || k == K::Bltzl || k == K::Bgezl ||
               k == K::Bltzall || k == K::Bgezall || k == K::Bc1fl || k == K::Bc1tl || k == K::Bvfl || k == K::Bvtl;
    }
    static inline bool link(K k) noexcept {
        return k == K::Bltzal || k == K::Bgezal || k == K::Bltzall || k == K::Bgezall;
    }

    // Calls `target` the way the guest would: cached AOT native function or dynamic HLE, else interpreted in place.
    inline bool native_call(std::uint32_t target) {
        const std::uint32_t t = target & 0x3FFFFFFFu;
        const std::uint32_t w0 = mem.aot_load32(t);
        CallCacheEntry &ce = g_call_cache[(t >> 2u) & (kCallCacheSlots - 1u)];
        if (ce.target == t && ce.word == w0 && ce.state != 0u) [[likely]] {
            if (ce.state == 1u) {
                ce.fn(rt, ctx);
                ctx.gpr[0] = 0u;
                return true;
            }
            if (ce.state == 2u) return false;
            const bool handled = rt.dispatch_dynamic_hle(target, ctx);
            ctx.gpr[0] = 0u;
            return handled;
        }
        if (rt.dispatch_dynamic_hle(target, ctx)) {
            ce = {t, w0, nullptr, 3u};
            ctx.gpr[0] = 0u;
            return true;
        }
        if (const GuestFunction f = rt.lookup(t)) {
            ce = {t, w0, f, 1u};
            f(rt, ctx);
            ctx.gpr[0] = 0u;
            return true;
        }
        if (w0 != 0x03E00008u) { // never cache jr $ra stubs as interpreted (could be dynamic HLE after reload)
            ce = {t, w0, nullptr, 2u};
        }
        return false;
    }

    // Runs from `pc` until the function returns to `return_address` with its stack released (`entry_sp`).
    void run(std::uint32_t pc, std::uint32_t return_address, std::uint32_t entry_sp) {
        if (g_icache.empty()) g_icache.resize(kICacheSlots);
        ctx.gpr[0] = 0u;
        const bool has_hooks = rt.has_call_patches();
        for (;;) {
            if (has_hooks) [[unlikely]] {
                if (const HookFunction hook = rt.call_patch_hook(pc)) hook(rt, ctx);
            }
            const FastInst d = fetch_inst(mem, pc);
            if (d.flags == 0u) [[likely]] {
                exec(d, pc);
                pc += 4u;
                continue;
            }
            const FastInst slot = fetch_inst(mem, pc + 4u);
            const std::uint32_t after = pc + 8u;
            const auto kind = static_cast<K>(d.kind);
            if (kind == K::J || kind == K::Jal) {
                const std::uint32_t target = ((pc + 4u) & 0xF0000000u) | ((d.word & 0x03FFFFFFu) << 2u);
                if (kind == K::Jal) w(31, after);
                exec(slot, pc + 4u);
                if (kind == K::Jal) {
                    pc = native_call(target) ? after : target;
                } else if (native_call(target)) {
                    if (ctx.gpr[31] == return_address && ctx.gpr[29] >= entry_sp) return;
                    pc = ctx.gpr[31];
                } else {
                    if (target <= pc) {
                        g_last_backward.store(pc, std::memory_order_relaxed);
                        abi::poll_interrupts(rt);
                    }
                    pc = target;
                }
                continue;
            }
            if (kind == K::Jr || kind == K::Jalr) {
                const std::uint32_t target = r(d.rs);
                if (kind == K::Jalr) w(d.rd == 0u ? 31u : d.rd, after);
                exec(slot, pc + 4u);
                if (kind == K::Jalr) {
                    pc = native_call(target) ? after : target;
                    continue;
                }
                if (target == return_address && ctx.gpr[29] >= entry_sp) {
                    return;
                }
                if (native_call(target)) {
                    if (ctx.gpr[31] == return_address && ctx.gpr[29] >= entry_sp) return;
                    pc = ctx.gpr[31];
                    continue;
                }
                pc = target;
                continue;
            }
            // Conditional branches.
            const bool taken = condition(d);
            const std::uint32_t target = pc + 4u + static_cast<std::uint32_t>(static_cast<std::int32_t>(d.immediate) * 4);
            if (link(kind)) w(31, after);
            if (!likely(kind) || taken) exec(slot, pc + 4u);
            if (taken && link(kind)) {
                pc = native_call(target) ? after : target;
                continue;
            }
            if (taken && target <= pc) {
                g_last_backward.store(pc, std::memory_order_relaxed);
                abi::poll_interrupts(rt);
            }
            pc = taken ? target : after;
        }
    }
};

} // namespace

std::uint32_t interpreter_last_backward_branch() { return g_last_backward.load(std::memory_order_relaxed); }

void interpreter_invalidate_range(std::uint32_t start, std::uint32_t end) {
    const std::uint32_t lo = start & 0x3FFFFFFFu;
    const std::uint32_t hi = end & 0x3FFFFFFFu;
    for (auto &ce : g_call_cache) {
        if (ce.state != 0u && ce.target >= lo && ce.target < hi) {
            ce = CallCacheEntry{};
        }
    }
    if (!g_icache.empty()) {
        for (auto &fi : g_icache) {
            if (fi.pc >= lo && fi.pc < hi) fi.pc = 0xFFFFFFFFu;
        }
    }
}

void interpret_call(Runtime &rt, Context &ctx, std::uint32_t address) {
    std::uint32_t &seen_slot = g_seen_fast[(address >> 2u) & (kSeenSlots - 1u)];
    if (seen_slot != address) [[unlikely]] {
        seen_slot = address;
        if (g_reported.insert(address).second) {
            std::fprintf(stderr, "[interp] interpreting %08X (called from $ra=%08X): not reached by the static analysis\n",
                         address, ctx.gpr[31]);
        }
    }
    Interpreter{rt, ctx, rt.memory()}.run(address & 0x3FFFFFFFu, ctx.gpr[31], ctx.gpr[29]);
}

void abi::resume(Runtime &rt, Context &ctx, std::span<const std::uint32_t> continuations, std::uint32_t caller,
                 std::uint32_t caller_sp) {
    const std::uint32_t pc = ctx.gpr[31];
    if (!std::binary_search(continuations.begin(), continuations.end(), pc)) return;
    Interpreter{rt, ctx, rt.memory()}.run(pc, caller, caller_sp);
}

} // namespace mhf::psp
