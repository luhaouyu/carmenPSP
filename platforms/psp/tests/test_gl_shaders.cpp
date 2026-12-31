// The PSP renderer's shaders as desktop OpenGL and OpenGL ES (Android) compile them (gl_shaders.hpp). Run alone it checks
// the rewriting for OpenGL ES; with --dump <folder> it writes every program's two stages both ways, for
// check_gl_shaders_glslang.cmake to compile and link with glslangValidator, so a shader that only desktop OpenGL takes
// is caught without an Android device.

#include "gl_shader_programs.hpp"

#include "check.hpp"

#include <filesystem>
#include <fstream>
#include <string>

namespace {

bool write(const std::filesystem::path &path, const std::string &text) {
    std::ofstream out(path, std::ios::binary);
    out << text;
    return static_cast<bool>(out);
}

} // namespace

int main(int argc, char **argv) {
    using mhf::psp::gl_shaders::gles_shader;
    const auto programs = mhf::psp::test::renderer_programs();
    if (argc == 3 && std::string(argv[1]) == "--dump") {
        const std::filesystem::path folder = argv[2];
        std::filesystem::create_directories(folder);
        bool ok = true;
        for (const auto &p : programs) {
            const std::string name = p.name;
            ok = write(folder / (name + ".desktop.vert"), p.vertex) && ok;
            ok = write(folder / (name + ".desktop.frag"), p.fragment) && ok;
            ok = write(folder / (name + ".es.vert"), gles_shader(p.vertex)) && ok;
            ok = write(folder / (name + ".es.frag"), gles_shader(p.fragment)) && ok;
        }
        return ok ? 0 : 1;
    }

    for (const auto &p : programs) {
        for (const std::string *stage : {&p.vertex, &p.fragment}) {
            MHF_CHECK(stage->rfind("#version 330 core\n", 0) == 0); // every stage is written for GLSL 3.30
            const std::string es = gles_shader(*stage);
            MHF_CHECK(es.rfind("#version 300 es\n", 0) == 0);
            MHF_CHECK(es.find("#version 330") == std::string::npos);
            // With FP16 precision off, the rest of the stage follows unchanged.
            const std::string full = gles_shader(*stage, false);
            MHF_CHECK(es.size() >= full.size());
            // Removing the FP16 interface protection must reproduce the full-precision stage exactly.
            std::string unprotected;
            std::size_t at = 0;
            while (at < es.size()) {
                const std::size_t next = es.find("highp ", at);
                if (next == std::string::npos) {
                    unprotected.append(es, at, std::string::npos);
                    break;
                }
                const bool inserted = (next >= 3 && es.compare(next - 3, 3, "in ") == 0) ||
                                      (next >= 8 && es.compare(next - 8, 8, "uniform ") == 0) ||
                                      (next >= 4 && es.compare(next - 4, 4, "out ") == 0) ||
                                      es.compare(next + 6, std::string_view("float z = gl_FragCoord.z * 65535.0;").size(),
                                                 "float z = gl_FragCoord.z * 65535.0;") == 0;
                if (!inserted) {
                    unprotected.append(es, at, next - at + 6);
                } else {
                    unprotected.append(es, at, next - at);
                }
                at = next + 6;
            }
            constexpr std::string_view kMediump = "precision mediump float;";
            if (const std::size_t p = unprotected.find(kMediump); p != std::string::npos) {
                unprotected.replace(p, kMediump.size(), "precision highp float;");
            }
            MHF_CHECK(unprotected == full);
        }
    }
    MHF_CHECK(gles_shader("#version 300 es\nvoid main() {}\n") == "#version 300 es\nvoid main() {}\n");
    return mhf::test::finish("test_gl_shaders");
}
