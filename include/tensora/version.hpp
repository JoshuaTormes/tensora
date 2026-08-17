#pragma once

namespace tensora {

struct Version {
    int major;
    int minor;
    int patch;
};

Version version();

const char* version_string();

} // namespace tensora
