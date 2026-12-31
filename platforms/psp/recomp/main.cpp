// mhf_recomp — function-level Allegrex → C++ recompiler (docs/04-recompiler.md).
//
// Input: a decrypted PSP ELF (our own homebrew, or the developer's own game executable). Output: C++ sources in a
// git-ignored folder. Generated code from a game must never be committed (see CONTRIBUTING.md).

#include "analysis.hpp"
#include "emitter.hpp"
#include "mini_toml.hpp"

#include "psprecomp/common.hpp"
#include "psprecomp/elf32.hpp"
#include "psprecomp/guest_memory.hpp"
#include "psprecomp/nid_registry.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <set>
#include <unordered_map>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace mhf::psp::recomp;

namespace {

void usage() {
    std::fprintf(stderr,
                 "usage: mhf_recomp --elf <file.elf> --out <dir> --name <identifier> [--parts N] [--nids nids.csv]\n"
                 "                  [--overlays overlays.toml] [--symbols symbols.toml --hook <name>...]\n"
                 "                  [--base <hex>] [--main-elf <eboot.elf>] [--imm-patch name@rva=imm16]\n"
                 "                  [--no-registry] [--list-imports]\n");
}

// Collects all .lib.ent exports from a loaded PSP module into `out[library][nid] = target_addr`,
// and optionally appends exported function addresses (including module_start/stop) to `exported_funcs`.
std::size_t collect_module_exports(const psprecomp::GuestMemory &mem, const psprecomp::PspModuleInfo &mod,
                                   std::unordered_map<std::string, std::unordered_map<std::uint32_t, std::uint32_t>> &out,
                                   std::vector<std::uint32_t> *exported_funcs = nullptr) {
    if (mod.ent_top == 0u || mod.ent_end <= mod.ent_top) return 0u;
    std::size_t count = 0u;
    std::uint32_t cursor = mod.ent_top;
    while (cursor < mod.ent_end && mem.contains(cursor, 16u)) {
        const std::uint32_t libname_ptr = mem.load32(cursor);
        const std::uint8_t len_words = mem.load8(cursor + 8u);
        const std::uint8_t vcount = mem.load8(cursor + 9u);
        const std::uint16_t fcount = mem.load16(cursor + 10u);
        const std::uint32_t table_ptr = mem.load32(cursor + 12u);
        const std::uint32_t entry_bytes = std::max<std::uint32_t>(16u, static_cast<std::uint32_t>(len_words) * 4u);
        if (entry_bytes == 0u || cursor + entry_bytes < cursor || cursor + entry_bytes > mod.ent_end) break;

        if (table_ptr != 0u) {
            const std::uint32_t total = static_cast<std::uint32_t>(fcount) + static_cast<std::uint32_t>(vcount);
            if (total > 0u && mem.contains(table_ptr, static_cast<std::size_t>(total) * 8u)) {
                const std::string libname = libname_ptr != 0u ? mem.read_c_string(libname_ptr, 128u) : std::string{};
                for (std::uint32_t i = 0u; i < total; ++i) {
                    const std::uint32_t nid = mem.load32(table_ptr + i * 4u);
                    const std::uint32_t target = mem.load32(table_ptr + (total + i) * 4u);
                    if (!libname.empty()) {
                        out[libname][nid] = target;
                        ++count;
                    }
                    if (exported_funcs != nullptr && i < fcount && target != 0u) {
                        exported_funcs->push_back(target);
                    }
                }
            }
        }
        cursor += entry_bytes;
    }
    return count;
}

// Applies PSP PRX variable import relocations (vstub) against main-module exports, matching hle_misc.cpp::link_var_imports.
std::uint32_t link_prx_var_imports(
    psprecomp::GuestMemory &mem, const psprecomp::PspModuleInfo &mod,
    const std::unordered_map<std::string, std::unordered_map<std::uint32_t, std::uint32_t>> &exports,
    std::uint32_t &unresolved_vars) {
    if (mod.stub_top == 0u || mod.stub_end <= mod.stub_top) return 0u;
    std::uint32_t linked_sites = 0u;
    std::uint32_t cursor = mod.stub_top;
    while (cursor < mod.stub_end && mem.contains(cursor, 20u)) {
        const std::uint32_t libname_ptr = mem.load32(cursor);
        const std::uint8_t len_words = mem.load8(cursor + 8u);
        const std::uint8_t vstub_count = mem.load8(cursor + 9u);
        const std::uint32_t table_bytes = std::max<std::uint32_t>(20u, static_cast<std::uint32_t>(len_words) * 4u);
        if (table_bytes == 0u || cursor + table_bytes < cursor || cursor + table_bytes > mod.stub_end) break;

        if (vstub_count > 0u && len_words >= 6u && mem.contains(cursor + 20u, 4u)) {
            const std::string library = libname_ptr != 0u ? mem.read_c_string(libname_ptr, 128u) : std::string{};
            const std::uint32_t vstub_table = mem.load32(cursor + 20u);
            if (vstub_table != 0u && mem.contains(vstub_table, static_cast<std::size_t>(vstub_count) * 8u)) {
                for (std::uint8_t v = 0u; v < vstub_count; ++v) {
                    const std::uint32_t list_addr = mem.load32(vstub_table + static_cast<std::uint32_t>(v) * 8u);
                    const std::uint32_t nid = mem.load32(vstub_table + static_cast<std::uint32_t>(v) * 8u + 4u);
                    const auto lib_it = exports.find(library);
                    if (lib_it == exports.end() || !lib_it->second.contains(nid)) {
                        ++unresolved_vars;
                        continue;
                    }
                    if (list_addr == 0u) continue;
                    const std::uint32_t val_add = lib_it->second.at(nid);
                    struct VarRel {
                        std::uint32_t type;
                        std::uint32_t addr;
                        std::uint32_t orig;
                    };
                    std::vector<VarRel> rels;
                    for (std::uint32_t p = list_addr; mem.contains(p, 4u); p += 4u) {
                        const std::uint32_t raw = mem.load32(p);
                        if (raw == 0u) break;
                        const std::uint32_t rtype = raw >> 26u;
                        const std::uint32_t addr = (raw & 0x03FFFFFFu) << 2u;
                        if (!mem.contains(addr, 4u)) continue;
                        rels.push_back({rtype, addr, mem.load32(addr)});
                    }
                    for (std::size_t i = 0; i < rels.size(); ++i) {
                        std::uint32_t op = rels[i].orig;
                        if (rels[i].type == 2u) {
                            op += val_add;
                        } else if (rels[i].type == 4u) {
                            op = (op & 0xFC000000u) | (((op & 0x03FFFFFFu) + (val_add >> 2u)) & 0x03FFFFFFu);
                        } else if (rels[i].type == 5u) {
                            std::int16_t low = 0;
                            for (std::size_t j = i + 1; j < rels.size(); ++j) {
                                if (rels[j].type == 6u) {
                                    low = static_cast<std::int16_t>(rels[j].orig & 0xFFFFu);
                                    break;
                                }
                            }
                            const std::uint32_t full = ((op & 0xFFFFu) << 16u) +
                                                       static_cast<std::uint32_t>(static_cast<std::int32_t>(low)) +
                                                       val_add;
                            const auto signed_lo = static_cast<std::int16_t>(full & 0xFFFFu);
                            const std::uint32_t hi =
                                ((full - static_cast<std::uint32_t>(static_cast<std::int32_t>(signed_lo))) >> 16u) & 0xFFFFu;
                            op = (op & 0xFFFF0000u) | hi;
                        } else if (rels[i].type == 6u) {
                            op = (op & 0xFFFF0000u) | ((op + val_add) & 0xFFFFu);
                        } else {
                            continue;
                        }
                        mem.store32(rels[i].addr, op);
                        ++linked_sites;
                    }
                }
            }
        }
        cursor += table_bytes;
    }
    return linked_sites;
}

constexpr std::uint32_t kShfAlloc = 0x2u;
constexpr std::uint32_t kShfExec = 0x4u;
constexpr std::uint32_t kShtNobits = 8u;

struct OverlayModule {
    std::string file_name;
    std::string identifier;
    std::uint32_t load_address{};
    std::int32_t overlay_id{};
    std::vector<std::uint8_t> bytes;
    ProgramInput input;
};

std::string identifier_for(const std::string &prefix, const std::string &file_name) {
    std::string stem = fs::path(file_name).stem().string();
    for (char &c : stem) {
        if (!std::isalnum(static_cast<unsigned char>(c))) c = '_';
    }
    return prefix + "_ovl_" + stem;
}

// Reads the manifest written by mhfu_extract_overlays and the overlay files next to it. Layout of each file:
// 64-byte "MWo3" header, then .text (text_size bytes), then .data (data_size bytes), loaded verbatim at load_address.
std::vector<OverlayModule> load_overlays(const fs::path &manifest, const std::string &prefix) {
    const auto doc = toml::parse_file(manifest);
    std::vector<OverlayModule> result;
    const auto it = doc.table_arrays.find("overlay");
    if (it == doc.table_arrays.end()) {
        return result;
    }
    for (const auto &entry : it->second) {
        OverlayModule o;
        o.file_name = toml::get(entry, "name").value_or("");
        o.identifier = identifier_for(prefix, o.file_name);
        o.load_address = static_cast<std::uint32_t>(toml::to_integer(toml::get(entry, "load_address").value_or("0")));
        const auto text = static_cast<std::uint32_t>(toml::to_integer(toml::get(entry, "text_size").value_or("0")));
        const auto data = static_cast<std::uint32_t>(toml::to_integer(toml::get(entry, "data_size").value_or("0")));
        std::ifstream in(manifest.parent_path() / o.file_name, std::ios::binary);
        if (!in) {
            throw std::runtime_error("cannot open overlay " + o.file_name);
        }
        o.bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        if (o.bytes.size() < 64 + static_cast<std::size_t>(text) + data || std::memcmp(o.bytes.data(), "MWo3", 4) != 0) {
            throw std::runtime_error("malformed overlay " + o.file_name);
        }
        std::memcpy(&o.overlay_id, o.bytes.data() + 4, 4);
        // Code is not confined to the declared text size (static constructors follow the data), so the whole
        // image after the header is both a code range and a data range; seeds decide what gets decoded.
        const std::uint32_t image_start = o.load_address + 64u;
        const std::uint32_t image_end = o.load_address + static_cast<std::uint32_t>(o.bytes.size());
        o.input.code.push_back({image_start, image_end});
        o.input.data.push_back({image_start, image_end});
        // Static initializers are entries for sure.
        std::uint32_t init_start = 0, init_end = 0;
        std::memcpy(&init_start, o.bytes.data() + 24, 4);
        std::memcpy(&init_end, o.bytes.data() + 28, 4);
        for (std::uint32_t a = init_start; a + 4 <= init_end && a >= o.load_address &&
                                          a + 4 <= image_end; a += 4) {
            std::uint32_t constructor = 0;
            std::memcpy(&constructor, o.bytes.data() + (a - o.load_address), 4);
            if (constructor != 0) o.input.extra_entries.push_back(constructor);
        }
        (void)text;
        (void)data;
        result.push_back(std::move(o));
    }
    return result;
}

// In a region shared by several overlays, an address taken from elsewhere only makes sense in the overlay where it
// starts a function: a stack-frame prologue, or the instruction right after a return and its delay slot.
// `after_jump` also takes what follows a jump, where a function that ends by calling another one stops; a word of data may
// as well be a case of some switch there, so only an address that code uses gets that.
bool plausible_function_start(const OverlayModule &o, std::uint32_t address, bool after_jump = false) {
    auto word = [&](std::uint32_t a) -> std::uint32_t {
        if (a < o.load_address + 64u || a + 4u > o.load_address + o.bytes.size()) return 0xFFFFFFFFu;
        std::uint32_t w = 0;
        std::memcpy(&w, o.bytes.data() + (a - o.load_address), 4);
        return w;
    };
    const std::uint32_t first = word(address);
    if ((first & 0xFFFF8000u) == 0x27BD8000u) return true;   // addiu $sp, $sp, -N
    const std::uint32_t before = word(address - 8u);
    if (before == 0x03E00008u) return true;                    // jr $ra; <delay slot>; here
    if (after_jump && before != 0xFFFFFFFFu && before >> 26u == 2u) return true; // j <somewhere>; <delay slot>; here
    return false;
}

struct Stats {
    std::size_t functions{}, instructions{}, covered{}, code_words{}, unresolved{};
    void add(const ProgramInput &input, const Analysis &analysis, const EmitResult &r) {
        functions += r.functions;
        instructions += r.instructions;
        unresolved += analysis.unresolved_jumps;
        std::set<std::uint32_t> c;
        for (const auto &[entry, f] : analysis.functions) c.insert(f.instructions.begin(), f.instructions.end());
        covered += c.size();
        for (const auto &range : input.code) code_words += (range.end - range.start) / 4u;
    }
};

void report(const std::string &name, const ProgramInput &input, const Analysis &analysis, const EmitResult &result) {
    Stats s;
    s.add(input, analysis, result);
    std::printf("%s: %zu functions, %zu instructions, %zu imports, %zu jump tables, %zu unresolved jumps, "
                "%zu data-pointer seeds, %zu constant-pointer seeds, coverage %.1f%%\n",
                name.c_str(), result.functions, result.instructions, input.imports.size(), analysis.jump_tables,
                analysis.unresolved_jumps, analysis.data_pointer_seeds, analysis.constant_pointer_seeds,
                s.code_words != 0 ? 100.0 * static_cast<double>(s.covered) / static_cast<double>(s.code_words) : 0.0);
}

} // namespace

int main(int argc, char **argv) {
    fs::path elf_path, main_elf_path, out_dir, nids_path, overlays_path, symbols_path;
    std::vector<std::string> hook_names;
    struct CliImmPatch {
        std::string name;
        std::uint32_t rva{};
        std::uint16_t imm{};
    };
    std::vector<CliImmPatch> cli_imm_patches;
    std::optional<std::uint32_t> explicit_base;
    bool no_registry = false;
    std::string name;
    std::size_t parts = 8;
    bool list_imports = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) {
                usage();
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--elf") elf_path = value();
        else if (arg == "--main-elf") main_elf_path = value();
        else if (arg == "--base") explicit_base = static_cast<std::uint32_t>(std::stoul(value(), nullptr, 0));
        else if (arg == "--imm-patch") {
            const std::string spec = value();
            const auto at = spec.find('@');
            const auto eq = spec.find('=');
            if (at == std::string::npos || eq == std::string::npos || eq <= at + 1) {
                std::fprintf(stderr, "error: --imm-patch expects name@rva=imm16\n");
                return 2;
            }
            CliImmPatch p;
            p.name = spec.substr(0, at);
            p.rva = static_cast<std::uint32_t>(std::stoul(spec.substr(at + 1, eq - at - 1), nullptr, 0));
            p.imm = static_cast<std::uint16_t>(std::stoul(spec.substr(eq + 1), nullptr, 0));
            cli_imm_patches.push_back(std::move(p));
        } else if (arg == "--no-registry") no_registry = true;
        else if (arg == "--out") out_dir = value();
        else if (arg == "--name") name = value();
        else if (arg == "--parts") parts = std::stoul(value());
        else if (arg == "--nids") nids_path = value();
        else if (arg == "--list-imports") list_imports = true;
        else if (arg == "--overlays") overlays_path = value();
        else if (arg == "--symbols") symbols_path = value();
        else if (arg == "--hook") hook_names.push_back(value());
        else {
            usage();
            return 2;
        }
    }
    if (elf_path.empty() || (!list_imports && (out_dir.empty() || name.empty()))) {
        usage();
        return 2;
    }

    try {
        const auto elf = psprecomp::Elf32Image::from_file(elf_path);
        const std::uint32_t load_base =
            explicit_base.has_value() ? *explicit_base
                                      : (elf.is_psp_prx() ? psprecomp::kDefaultPspUserLoadBase : 0u);
        psprecomp::GuestMemory memory;

        // If recompiling a dynamic PRX overlay against a main module EBOOT, load main first to collect its exports.
        std::unordered_map<std::string, std::unordered_map<std::uint32_t, std::uint32_t>> main_exports;
        if (!main_elf_path.empty()) {
            const auto main_elf = psprecomp::Elf32Image::from_file(main_elf_path);
            const std::uint32_t main_base = main_elf.is_psp_prx() ? psprecomp::kDefaultPspUserLoadBase : 0u;
            if (main_elf.is_psp_prx()) (void)main_elf.load_and_relocate(memory, main_base);
            else main_elf.load_into(memory, 0u);
            if (const auto main_mod = main_elf.find_module_info(memory, main_base)) {
                const std::size_t n_exp = collect_module_exports(memory, *main_mod, main_exports);
                std::fprintf(stderr, "info: loaded main ELF '%s' exports (%zu entries)\n",
                             main_mod->name.c_str(), n_exp);
            }
        }

        if (elf.is_psp_prx()) {
            const auto stats = elf.load_and_relocate(memory, load_base);
            std::fprintf(stderr, "info: relocated PRX at 0x%08X (%u relocations, %u unsupported, %u invalid)\n",
                         load_base, stats.total, stats.unsupported, stats.invalid);
        } else {
            elf.load_into(memory, 0u);
        }
        const auto module = elf.find_module_info(memory, load_base);
        if (!module) {
            std::fprintf(stderr, "error: no sceModuleInfo found\n");
            return 1;
        }

        if (!main_exports.empty()) {
            std::uint32_t unres_vars = 0u;
            const std::uint32_t linked_vars = link_prx_var_imports(memory, *module, main_exports, unres_vars);
            std::fprintf(stderr, "info: linked %u PRX var-sites (%u unresolved)\n", linked_vars, unres_vars);
        }

        ProgramInput input;
        input.memory = &memory;
        std::uint32_t stub_code_end = 0u;
        for (const auto &s : elf.sections()) {
            if ((s.flags & kShfAlloc) == 0 || s.size == 0 || (!elf.is_psp_prx() && s.address == 0)) {
                continue;
            }
            const std::uint32_t addr = elf.section_runtime_address(s, load_base);
            if ((s.flags & kShfExec) != 0) {
                if (s.name != ".sceStub.text") {
                    input.code.push_back({addr, addr + s.size});
                } else {
                    stub_code_end = std::max(stub_code_end, addr + s.size);
                }
            } else if (s.type != kShtNobits) {
                input.data.push_back({addr, addr + s.size});
            }
        }
        std::uint32_t resolved_guest_stubs = 0u;
        for (const auto &imp : elf.scan_imports(memory, *module)) {
            if (!main_exports.empty()) {
                const auto lib_it = main_exports.find(imp.library);
                if (lib_it != main_exports.end()) {
                    if (const auto nid_it = lib_it->second.find(imp.nid); nid_it != lib_it->second.end()) {
                        input.resolved_stubs[imp.stub_address] = nid_it->second;
                        ++resolved_guest_stubs;
                        continue;
                    }
                }
            }
            input.imports.push_back({imp.library, imp.nid, imp.stub_address});
        }
        if (resolved_guest_stubs > 0u) {
            std::fprintf(stderr, "info: resolved %u PRX guest import stubs -> main module AOT calls\n",
                         resolved_guest_stubs);
        }
        input.extra_entries.push_back(elf.runtime_entry(load_base));
        if (explicit_base.has_value()) {
            std::unordered_map<std::string, std::unordered_map<std::uint32_t, std::uint32_t>> own_exports;
            collect_module_exports(memory, *module, own_exports, &input.extra_entries);
        }
        if (elf.is_psp_prx()) {
            for (const auto &site : elf.relocation_sites(load_base)) {
                if (site.type == 2u) {
                    const std::uint32_t target = memory.load32(site.patch_address);
                    if ((target & 3u) == 0 && in_ranges(input.code, target)) {
                        input.weak_entries.push_back(target);
                    }
                }
            }
            if (explicit_base.has_value()) {
                // Seed standard MIPS stack-frame prologues following returns so PRX callbacks/vtables reach ~99% AOT.
                for (const auto &range : input.code) {
                    for (std::uint32_t a = range.start + 8u; a + 4u <= range.end; a += 4u) {
                        const std::uint32_t w = memory.load32(a);
                        const std::uint32_t prev2 = memory.load32(a - 8u);
                        if ((w & 0xFFFF8000u) == 0x27BD8000u && (prev2 == 0x03E00008u || (prev2 >> 26u) == 2u)) {
                            input.weak_entries.push_back(a);
                        }
                    }
                }
            }
        }
        for (const auto &p : cli_imm_patches) {
            input.patches[load_base + p.rva] = InstructionPatch{p.name, InstructionPatch::Kind::Immediate, p.imm};
        }

        if (list_imports) {
            psprecomp::NidRegistry nids;
            if (!nids_path.empty()) {
                nids.load_csv(nids_path);
            }
            for (const auto &imp : input.imports) {
                const auto resolved = nids.resolve(imp.library, imp.nid);
                std::printf("%s %s %s\n", imp.library.c_str(), psprecomp::hex32(imp.nid).c_str(),
                            resolved ? resolved->c_str() : "?");
            }
            return 0;
        }

        // Hooks by canonical name (games/<id>/regions/<id>/symbols.toml).
        if (!hook_names.empty()) {
            if (symbols_path.empty()) {
                std::fprintf(stderr, "error: --hook needs --symbols\n");
                return 2;
            }
            const auto symbols = toml::parse_file(symbols_path);
            const auto functions = symbols.tables.find("functions");
            for (const auto &hook : hook_names) {
                const auto value = functions != symbols.tables.end() ? toml::get(functions->second, hook) : std::nullopt;
                if (!value) {
                    std::fprintf(stderr, "error: symbol %s not found in %s\n", hook.c_str(),
                                 symbols_path.string().c_str());
                    return 1;
                }
                input.hooks[static_cast<std::uint32_t>(toml::to_integer(*value))] = hook;
            }
        }
        // Data entries by canonical name, read now so that a broken region map fails before the long emission.
        const RegionData region_data = symbols_path.empty() ? RegionData{} : region_data_entries(symbols_path);

        // Overlays (docs/04-recompiler.md §4): analyzed together with the main module so that calls between them
        // seed each other.
        std::vector<OverlayModule> overlays;
        if (!overlays_path.empty()) {
            overlays = load_overlays(overlays_path, name);
        }
        for (auto &o : overlays) {
            o.input.memory = &memory;
            o.input.imports = {};
            o.input.hooks = input.hooks;
        }
        // Instruction patches (region map [patches], docs/04-recompiler.md §6), each in the module it names.
        const std::vector<RegionPatch> patches =
            symbols_path.empty() ? std::vector<RegionPatch>{} : region_patches(symbols_path);
        for (const auto &p : patches) {
            if (p.module == "executable") {
                input.patches[p.address] = p.patch;
                continue;
            }
            const auto o = std::find_if(overlays.begin(), overlays.end(),
                                        [&](const OverlayModule &m) { return m.file_name == p.module; });
            if (o == overlays.end()) {
                throw std::runtime_error("patch " + p.patch.name + ": no module " + p.module);
            }
            o->input.patches[p.address] = p.patch;
        }
        // Guarded words (region map [guards]), each in the module it names.
        const std::vector<RegionGuard> guards =
            symbols_path.empty() ? std::vector<RegionGuard>{} : region_guards(symbols_path);
        for (const auto &g : guards) {
            ProgramInput *target = &input;
            if (g.module != "executable") {
                const auto o = std::find_if(overlays.begin(), overlays.end(),
                                            [&](const OverlayModule &m) { return m.file_name == g.module; });
                if (o == overlays.end()) throw std::runtime_error("guard: no module " + g.module);
                target = &o->input;
            }
            target->guards.insert(g.addresses.begin(), g.addresses.end());
        }
        // A patch must land on a recompiled instruction of the kind it changes (the module's bytes are in memory).
        auto check_patches = [&](const ProgramInput &module_input, const Analysis &analysis) {
            for (const auto &entry : module_input.patches) {
                const auto address = entry.first;
                const auto &patch = entry.second;
                const bool emitted = std::any_of(analysis.functions.begin(), analysis.functions.end(),
                                                 [&](const auto &f) { return f.second.instructions.contains(address); });
                if (!emitted) {
                    throw std::runtime_error("patch " + patch.name + ": no recompiled instruction at " +
                                             psprecomp::hex32(address));
                }
                const auto d = psprecomp::decode_allegrex(memory.load32(address));
                if (const auto why = patch_mismatch(d, patch); !why.empty()) {
                    throw std::runtime_error("patch " + patch.name + " at " + psprecomp::hex32(address) + ": " + why);
                }
                // A delay slot is emitted inside its branch, where a call patch would not run.
                if (patch.kind == InstructionPatch::Kind::Call) {
                    const auto before = psprecomp::decode_allegrex(memory.load32(address - 4u));
                    const bool after_transfer = before.has_delay_slot() || before.kind == psprecomp::OpcodeKind::Jr ||
                                                before.kind == psprecomp::OpcodeKind::Jalr;
                    const bool same_body = std::any_of(analysis.functions.begin(), analysis.functions.end(), [&](const auto &f) {
                        return f.second.instructions.contains(address) && f.second.instructions.contains(address - 4u);
                    });
                    if (after_transfer && same_body) {
                        throw std::runtime_error("patch " + patch.name + " at " + psprecomp::hex32(address) +
                                                 ": in a delay slot");
                    }
                }
            }
        };
        auto route = [&](std::uint32_t target, bool from_main) {
            if (in_ranges(input.code, target)) {
                if (!from_main) input.extra_entries.push_back(target);
                return;
            }
            for (auto &o : overlays) {
                if (in_ranges(o.input.code, target) && plausible_function_start(o, target, true)) {
                    o.input.weak_entries.push_back(target);
                }
            }
        };
        // A function's address that one module's code builds and that lies in another (a task the executable starts in
        // an overlay): a seed only where a function can start.
        OverlayModule main_module; // the executable, as plausible_function_start wants a module
        main_module.load_address = (input.code.empty() ? 0u : input.code.front().start) - 64u;
        for (const auto &range : input.code) {
            main_module.bytes.resize(range.end - main_module.load_address);
            std::vector<std::uint8_t> bytes(range.end - range.start);
            memory.copy_out(range.start, bytes);
            std::copy(bytes.begin(), bytes.end(), main_module.bytes.begin() + (range.start - main_module.load_address));
        }
        auto route_pointer = [&](std::uint32_t target) {
            if (in_ranges(input.code, target)) {
                if (plausible_function_start(main_module, target, true)) input.weak_entries.push_back(target);
                return;
            }
            for (auto &o : overlays) {
                if (in_ranges(o.input.code, target) && plausible_function_start(o, target, true)) o.input.weak_entries.push_back(target);
            }
        };
        // Function pointers stored in one module's data that point into another module (task tables in the
        // executable that name overlay functions, overlay callbacks into the executable).
        auto route_data_pointers = [&](const std::vector<CodeRange> &data, const std::vector<CodeRange> &own_code) {
            for (const auto &range : data) {
                for (std::uint32_t a = (range.start + 3u) & ~3u; a + 4u <= range.end; a += 4u) {
                    const std::uint32_t value = memory.load32(a);
                    if ((value & 3u) != 0 || in_ranges(own_code, value)) continue;
                    if (in_ranges(input.code, value)) {
                        input.weak_entries.push_back(value);
                        continue;
                    }
                    for (auto &o : overlays) {
                        if (in_ranges(o.input.code, value) && plausible_function_start(o, value)) {
                            o.input.weak_entries.push_back(value);
                        }
                    }
                }
            }
        };
        if (!overlays.empty()) {
            route_data_pointers(input.data, input.code);
        }
        for (auto &o : overlays) {
            memory.copy_in(o.load_address, o.bytes);
            route_data_pointers(o.input.data, o.input.code);
        }
        // Round 1, twice: what the first pass finds in one module is called from another, which calls more.
        Analysis analysis;
        for (int pass = 0; pass < (overlays.empty() ? 1 : 2); ++pass) {
            for (auto &o : overlays) {
                memory.copy_in(o.load_address, o.bytes);
                const auto overlay_analysis = analyze(o.input);
                for (const auto t : overlay_analysis.external_calls) route(t, false);
                for (const auto t : overlay_analysis.external_pointers) route_pointer(t);
            }
            analysis = analyze(input);
            for (const auto t : analysis.external_calls) route(t, true);
            for (const auto t : analysis.external_pointers) route_pointer(t);
        }
        check_patches(input, analysis);

        EmitOptions options;
        options.program_name = name;
        options.entry = elf.runtime_entry(load_base);
        options.gp = module->gp;
        options.parts = parts;
        options.code_start = input.code.empty() ? 0u : input.code.front().start;
        options.code_end = std::max(input.code.empty() ? 0u : input.code.back().end, stub_code_end);
        const auto result = emit_program(input, analysis, options, out_dir);
        std::set<fs::path> produced(result.files.begin(), result.files.end());
        if (!no_registry) produced.insert(out_dir / (name + "_programs.cpp"));
        report(name, input, analysis, result);

        std::vector<std::string> names{name};
        Stats totals;
        for (auto &o : overlays) { // round 2: final analysis and emission
            memory.copy_in(o.load_address, o.bytes);
            const auto overlay_analysis = analyze(o.input);
            check_patches(o.input, overlay_analysis);
            EmitOptions overlay_options;
            overlay_options.program_name = o.identifier;
            overlay_options.gp = module->gp;
            std::size_t overlay_instructions = 0;
            for (const auto &[entry, f] : overlay_analysis.functions) overlay_instructions += f.instructions.size();
            overlay_options.parts = std::max<std::size_t>(1, overlay_instructions / 8000);
            overlay_options.code_start = o.input.code.front().start;
            overlay_options.code_end = o.input.code.front().end;
            overlay_options.overlay_id = o.overlay_id;
            const auto r = emit_program(o.input, overlay_analysis, overlay_options, out_dir);
            produced.insert(r.files.begin(), r.files.end());
            totals.add(o.input, overlay_analysis, r);
            if (std::getenv("MHF_RECOMP_VERBOSE") != nullptr) report(o.identifier, o.input, overlay_analysis, r);
            names.push_back(o.identifier);
        }
        if (!no_registry) {
            emit_registry(name, names, out_dir);
        }
        if (!overlays.empty()) {
            std::printf("overlays: %zu modules, %zu functions, %zu instructions, coverage %.1f%%, %zu unresolved jumps\n",
                        overlays.size(), totals.functions, totals.instructions,
                        totals.code_words != 0 ? 100.0 * static_cast<double>(totals.covered) /
                                                     static_cast<double>(totals.code_words)
                                               : 0.0,
                        totals.unresolved);
        }
        if (!symbols_path.empty()) {
            produced.insert(emit_region_data(name, region_data, out_dir));
        }
        if (!no_registry) {
            // Remove sources left over from earlier runs (a module that now has fewer parts, a renamed overlay), which
            // would otherwise be picked up by the build.
            for (const auto &entry : fs::directory_iterator(out_dir)) {
                const auto ext = entry.path().extension();
                const auto stem = entry.path().filename().string();
                if ((ext == ".cpp" || ext == ".hpp") && stem.rfind(name, 0) == 0 && !produced.contains(entry.path())) {
                    fs::remove(entry.path());
                }
            }
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
