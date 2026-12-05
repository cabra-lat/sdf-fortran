#include "sdf_core.h"

const char *sdf_status_string(int32_t status) {
    switch (status) {
        case SDF_OK: return "OK";
        case SDF_INVALID_ARGUMENT: return "INVALID_ARGUMENT";
        case SDF_MISS: return "MISS";
        case SDF_INVALID_CSG: return "INVALID_CSG";
        case SDF_NOT_CONVERGED: return "NOT_CONVERGED";
        case SDF_BUFFER_TOO_SMALL: return "BUFFER_TOO_SMALL";
        default: return "UNKNOWN";
    }
}
