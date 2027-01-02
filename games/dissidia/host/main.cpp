// Dissidia: Final Fantasy (PSP, ULUS10437) native static recompilation host on carmenPSP.
// 99.9% static AOT recompilation (17,477 native ARM64 functions) on Vulkan 1.1 Hardware T&L + SDL3.

#include "dissidia_hle.hpp"
#include "jni_bridge.hpp"

#include "mhf/psp/generated.hpp"
#include "mhf/psp/intrinsics.hpp"
#include "mhf/psp/runtime.hpp"
#include "iso9660.hpp"
#include "host/keymap.hpp"
#include "host/padmap.hpp"

#if defined(MHF_HAS_FRONTEND)
#include "psp_frontend.hpp"
#endif

#include "Core/ELF/PrxDecrypter.h"

#if defined(__ANDROID__)
#include <android/log.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace mhf::psp::generated {
std::span<const Program *const> dissidia_programs();
}

namespace {

namespace fs = std::filesystem;

void log_line(const char *msg) {
    std::fprintf(stderr, "[dissidia] %s\n", msg);
    std::fflush(stderr);
#if defined(__ANDROID__)
    __android_log_print(ANDROID_LOG_INFO, "DISSIDIA", "%s", msg);
#endif
}

std::vector<std::uint8_t> load_and_decrypt_eboot(mhf::psp::IsoImage &iso) {
    auto entry = iso.find("/PSP_GAME/SYSDIR/EBOOT.BIN");
    if (!entry) {
        entry = iso.find("/PSP_GAME/SYSDIR/BOOT.BIN");
    }
    if (!entry) {
        throw std::runtime_error("ISO does not contain /PSP_GAME/SYSDIR/EBOOT.BIN");
    }
    std::vector<std::uint8_t> raw = iso.read_file(*entry, 0, entry->size);
    if (raw.size() >= 4 && std::memcmp(raw.data(), "\x7F" "ELF", 4) == 0) {
        log_line("EBOOT.BIN is already a plain ELF");
        return raw;
    }
    if (raw.size() >= 4 && std::memcmp(raw.data(), "~PSP", 4) == 0) {
        log_line("Decrypting retail ~PSP EBOOT.BIN in RAM...");
        std::vector<std::uint8_t> out(raw.size() * 4 + 65536);
        const int dec_len = pspDecryptPRX(raw.data(), out.data(), static_cast<u32>(raw.size()));
        if (dec_len <= 0) {
            throw std::runtime_error("pspDecryptPRX failed on EBOOT.BIN");
        }
        out.resize(static_cast<std::size_t>(dec_len));
        if (out.size() < 4 || std::memcmp(out.data(), "\x7F" "ELF", 4) != 0) {
            throw std::runtime_error("Decrypted EBOOT.BIN is not a valid ELF");
        }
        std::fprintf(stderr, "[dissidia] Decrypted EBOOT.BIN -> %d bytes ELF\n", dec_len);
        return out;
    }
    throw std::runtime_error("Unsupported EBOOT.BIN header (neither ~PSP nor ELF)");
}

} // namespace

int main(int argc, char **argv) {
    try {
        std::string iso_path;
        std::string project_dir;
        std::string internal_dir;

        for (int i = 1; i + 1 < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--iso") iso_path = argv[++i];
            else if (a == "--dir") project_dir = argv[++i];
        }

#if defined(__ANDROID__)
        const auto paths = dissidia::bridge::wait_for_paths();
        if (project_dir.empty()) project_dir = paths.project_dir;
        if (internal_dir.empty()) internal_dir = paths.internal_dir;
        if (iso_path.empty()) iso_path = paths.iso_path;

        if (!project_dir.empty()) {
            const std::string log_path = project_dir + "/dissidia.log";
            const std::string prev_path = project_dir + "/dissidia_prev.log";
            std::error_code log_ec;
            if (fs::is_regular_file(log_path, log_ec) && fs::file_size(log_path, log_ec) > 2000u) {
                fs::copy_file(log_path, prev_path, fs::copy_options::overwrite_existing, log_ec);
            }
            if (std::freopen(log_path.c_str(), "w", stderr) != nullptr) {
                std::setvbuf(stderr, nullptr, _IONBF, 0);
            }
        }
#endif

        log_line("Dissidia: Final Fantasy Native ARM64 Port booting (carmenPSP)...");
        if (iso_path.empty() || !fs::is_regular_file(iso_path)) {
            std::fprintf(stderr, "[dissidia] Waiting for Dissidia - Final Fantasy.iso in %s/...\n",
                         project_dir.c_str());
            while (true) std::this_thread::sleep_for(std::chrono::seconds(1));
        }

        std::fprintf(stderr, "[dissidia] Opening ISO: %s\n", iso_path.c_str());
        mhf::psp::IsoImage iso(iso_path);
        std::vector<std::uint8_t> elf_bytes = load_and_decrypt_eboot(iso);

        const auto cfg = dissidia::bridge::current_config();
        mhf::psp::RuntimeOptions opts;
        opts.disc_image = iso_path;
        opts.memstick_root = project_dir.empty() ? fs::path("memstick") : (fs::path(project_dir) / "memstick");
        opts.font_directory = internal_dir.empty() ? fs::path("fonts") : (fs::path(internal_dir) / "fonts");
        opts.interactive_dialogs = false;
        opts.system_language = cfg.console_language;
        opts.adhoc_nickname = "Warrior";
        opts.adhoc_product_code = "ULUS10437";
        opts.osk_default_text = "Warrior";
        const char *env_60 = std::getenv("CARMEN_NATIVE_60FPS");
        opts.native_60fps = (env_60 == nullptr || env_60[0] != '0'); // True native 60 FPS (timer+16=1, factor=1 direct present)

        std::error_code ec;
        fs::create_directories(opts.memstick_root, ec);

        mhf::psp::Runtime rt(opts);
        rt.add_hle(dissidia::extra_hle_functions());
        rt.load_elf_bytes(std::move(elf_bytes), "EBOOT.BIN");
        mhf::psp::intrinsics::install_exported_libc_intrinsics(rt);

        const auto programs = mhf::psp::generated::dissidia_programs();
        if (programs.empty() || programs[0] == nullptr) {
            throw std::runtime_error("No generated Dissidia Final Fantasy program linked");
        }

#if defined(MHF_HAS_FRONTEND)
        mhf::psp::Frontend fe;
        fe.set_renderer("vulkan");
        // Dissidia runs at true native 60 Hz -> pass target_fps=30 so VkBackend runs factor=1 (zero interpolation!).
        const int target_fps = 30;
        mhf::psp::TextureFilter tf = mhf::psp::TextureFilter::Auto;
        if (cfg.texture_filter == 1) tf = mhf::psp::TextureFilter::Linear;
        else if (cfg.texture_filter == 2) tf = mhf::psp::TextureFilter::Nearest;

        fe.set_widescreen(cfg.aspect_mode != 0);
        fe.set_smaa(cfg.smaa);
        mhf::host::KeyBindings keys;
        mhf::host::PadBindings pad;
        if (!fe.open("Dissidia: Final Fantasy", /*hidden=*/false, /*scale=*/2, /*gpu=*/true,
                     /*render_scale=*/std::clamp(cfg.render_scale, 1, 6), /*fullscreen=*/true,
                     tf, target_fps, keys, pad)) {
            log_line("Warning: Frontend::open failed, falling back to headless");
        }
        dissidia::bridge::register_frontend(&fe);
        fe.attach(rt);
        log_line("Starting Dissidia: Final Fantasy execution (disc0:/PSP_GAME/SYSDIR/EBOOT.BIN)...");
        const int code = rt.run(*programs[0], "disc0:/PSP_GAME/SYSDIR/EBOOT.BIN");
        dissidia::bridge::register_frontend(nullptr);
        return code;
#else
        return rt.run(*programs[0], "disc0:/PSP_GAME/SYSDIR/EBOOT.BIN");
#endif
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[dissidia] FATAL: %s\n", e.what());
#if defined(__ANDROID__)
        __android_log_print(ANDROID_LOG_ERROR, "DISSIDIA", "FATAL: %s", e.what());
#endif
        return 1;
    }
}
