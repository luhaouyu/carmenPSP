#pragma once

#include <string>

namespace mhf::psp {
class Frontend;
}

namespace dissidia::bridge {

struct Paths {
    std::string project_dir;
    std::string internal_dir;
    std::string iso_path;
};

struct Config {
    int render_scale = 2;
    int aspect_mode = 0;
    int fps_limit = 60;
    int texture_filter = 0;
    bool smaa = false;
    int master_volume = 100;
    bool muted = false;
    int console_language = 1; // English
};

Paths wait_for_paths();
Config current_config();
void register_frontend(mhf::psp::Frontend *fe);
void apply_current_config_to_frontend();

} // namespace dissidia::bridge
