#pragma once
#include <array>
#include <iosfwd>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace tatarus::nervus {

enum class Path : std::size_t {
    carotidIX, aorticX, chemoreceptorIX, pulmonaryX, cardiacVagusB, cardiacVagusC,
    sympatheticB, sympatheticC, phrenic, spinalStretch, spinalMotor, count
};
enum class Fiber { alpha, beta, gamma, delta, b, c };
struct Tract {
    std::string_view name;
    Fiber fiber;
    double lengthM;
    double caliber;
};
const Tract& anatomy(Path path);
double velocity(Fiber fiber, double myelinIntegrity, double caliber);

struct Receptors {
    double mapMmHg = 93.3, po2MmHg = 95, pco2MmHg = 40;
    double glucoseMm = 5, potassiumMm = 4;
    double tidalVolumeL = 0.5, atrialPressureMmHg = 3.5, jointTorqueNm = 0;
    // Optional bounded central social inputs (0.0 preserves exact physiological baseline)
    double socialThreatDrive = 0, socialSafetyDrive = 0;
};

struct Circuit {
    double ntsPressure = 0.5, ntsChemical = 0, cvlm = 0.5, rvlm = 0.6;
    double ambiguus = 0.7, dorsalVagal = 0.5, preBotzingerPhase = 0;
    double hypothalamus = 0, adrenalDrive = 0;
    double cardiacGanglion = 0.7, sympatheticGanglion = 0.6;
    double cardiacLocal = 0, spinalReflex = 0;
    double sympathetic = 0.25, parasympathetic = 0.75, respiratoryDrive = 1;
    double referenceSympathetic = 0.6, referenceParasympathetic = 0.7;
};
struct FiberState {
    double myelin = 1, integrity = 1, supply = 1, velocityMps = 0, received = 0;
    std::uint64_t emitted = 0, delivered = 0;
};
// Six electrically coupled membrane compartments with sealed cable ends.
struct AxonSegment {
    double mv = -65, m = .05293, h = .59612, n = .31768;
};
class Cable {
public:
    bool advance5ms(double pulseCurrent, double supply);
    const auto& segments() const noexcept { return segments_; }
private:
    friend class System;
    std::array<AxonSegment, 6> segments_{};
};
class System {
public:
    System();
    void advance(double seconds, const Receptors& receptors);
    const Circuit& circuit() const noexcept { return circuit_; }
    const FiberState& fiber(Path path) const;
    void setIntegrity(Path path, double axon, double myelin);
    // A block also cancels signals currently travelling on this tract.
    void setBlocked(Path path, bool blocked);
    // Optionally resolve one representative axon within one tract at ion-channel detail.
    void selectDetailedPath(Path path);
    const Cable& cable() const noexcept { return cable_; }
    void save(std::ostream& out) const;
    bool load(std::istream& in);
    bool valid() const noexcept;
private:
    static constexpr std::size_t paths = static_cast<std::size_t>(Path::count);
    static constexpr std::size_t slots = 512;
    struct Line {
        FiberState state;
        std::array<double, slots> arrivals{}; // zero is empty, payload is recruitment + 1
        unsigned refractoryTicks = 0;
        bool blocked = false;
    };
    std::array<Line, paths> lines_{};
    Circuit circuit_;
    Path detailed_ = Path::count;
    Cable cable_;
    double cableRecruitment_ = 0;
    double pulsePhase_ = 0;
    std::size_t slot_ = 0;
    double remainder_ = 0;
    void tick(const Receptors& receptors);
    void send(Path path, double recruitment);
};
}
