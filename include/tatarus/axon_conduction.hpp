#pragma once
#include <algorithm>
#include <cmath>

namespace tatarus::neurobiology {
// Keep the caller's velocity units. Coverage and relative caliber are dimensionless.
inline double myelinatedVelocity(double bare, double covered, double coverage, double caliber) {
    return (bare + (covered - bare) * std::pow(coverage, 0.72))
        * std::sqrt(std::clamp(caliber, 0.55, 1.55));
}

inline std::size_t axonArrivalSlot(std::size_t now, std::size_t delay, std::size_t slots) {
    return (now + delay) % slots;
}
}
