#pragma once
#include <cstdlib>
#include <cstring>

// Read once per switch. Only an explicit 1 opts into an experiment.
#define DS4_OPT15(name) ([] { static const bool enabled = [] { \
    const char* p = std::getenv("DS4_OPT15_" #name); \
    return p && std::strcmp(p, "1") == 0; }(); return enabled; }())
