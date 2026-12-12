#include "tatarus/nervus.hpp"
#include "tatarus/axon_conduction.hpp"
#include <algorithm>
#include <iomanip>
#include <istream>
#include <ostream>
#include <string>
#include <cmath>
#include <stdexcept>

namespace tatarus::nervus {
namespace {
constexpr double dt = 0.005;
constexpr std::array tracts{
    Tract{"carotid sinus -> NTS (IX)", Fiber::delta, .16, 1},
    Tract{"aortic arch -> NTS (X)", Fiber::delta, .42, .85},
    Tract{"carotid body -> NTS (IX)", Fiber::c, .16, 1},
    Tract{"lung stretch -> NTS (X)", Fiber::beta, .40, .9},
    Tract{"ambiguus -> cardiac ganglion (X)", Fiber::b, .44, 1},
    Tract{"cardiac ganglion -> pacemaker", Fiber::c, .025, 1},
    Tract{"spinal intermediolateral column -> sympathetic ganglion", Fiber::b, .18, 1},
    Tract{"sympathetic ganglion -> heart and vessels", Fiber::c, .35, 1},
    Tract{"respiratory motor pool -> diaphragm", Fiber::alpha, .50, 1},
    Tract{"proprioceptor -> spinal cord", Fiber::alpha, .80, 1},
    Tract{"spinal motor pool -> muscle", Fiber::alpha, .80, 1}
};
static_assert(tracts.size() == static_cast<std::size_t>(Path::count));
std::size_t index(Path p) { return static_cast<std::size_t>(p); }
void relax(double& state, double target, double tau) {
    state += -std::expm1(-dt / tau) * (target - state);
}
double unit(double x) { return std::clamp(x, 0., 1.); }
}
// The removable singularity at zero is evaluated analytically.
double rateRatio(double x) {
    return std::abs(x) < 1e-8 ? 1. : x / -std::expm1(-x);
}
bool Cable::advance5ms(double pulseCurrent, double supply) {
    constexpr double stepMs = .025;
    bool crossed = false;
    for (unsigned step = 0; step < 200; ++step) {
        const auto previous = segments_;
        for (std::size_t i = 0; i < segments_.size(); ++i) {
            const auto& old = previous[i];
            auto& cell = segments_[i];
            const double v = old.mv;
            auto gate = [](double x, double a, double b) {
                return x + (a/(a+b)-x) * -std::expm1(-stepMs*(a+b));
            };
            cell.m = gate(old.m, rateRatio((v+40)/10), 4*std::exp(-(v+65)/18));
            cell.h = gate(old.h, .07*std::exp(-(v+65)/20), 1/(1+std::exp(-(v+35)/10)));
            cell.n = gate(old.n, .1*rateRatio((v+55)/10), .125*std::exp(-(v+65)/80));
            const double sodium = 120*cell.m*cell.m*cell.m*cell.h*(v-50)*supply;
            const double potassium = 36*std::pow(cell.n,4)*(v+77);
            const double leak = .3*(v+54.387);
            const double left = previous[i ? i-1 : i].mv;
            const double right = previous[std::min(i+1, previous.size()-1)].mv;
            const double axial = 2.*(left+right-2*v);
            const double injected = i == 0 && step < 40 ? pulseCurrent : 0.;
            cell.mv = v + stepMs*(injected+axial-sodium-potassium-leak);
        }
        crossed |= previous.back().mv < 0 && segments_.back().mv >= 0;
    }
    return crossed;
}
void System::selectDetailedPath(Path path) {
    if (path != Path::count) (void)anatomy(path);
    detailed_ = path;
    cable_ = Cable{};
    cableRecruitment_ = 0;
    pulsePhase_ = 0;
}
const Tract& anatomy(Path path) { return tracts.at(index(path)); }
double velocity(Fiber fiber, double integrity, double caliber) {
    constexpr std::array speeds{100., 55., 25., 15., 8., 1.};
    return neurobiology::myelinatedVelocity(1., speeds.at(static_cast<std::size_t>(fiber)),
                                           unit(integrity), caliber);
}
System::System() {
    for (std::size_t i = 0; i < paths; ++i)
        lines_[i].state.velocityMps = velocity(tracts[i].fiber, 1, tracts[i].caliber);
}
const FiberState& System::fiber(Path path) const { return lines_.at(index(path)).state; }
void System::setIntegrity(Path path, double axon, double myelin) {
    if (!std::isfinite(axon) || !std::isfinite(myelin))
        throw std::invalid_argument("nonfinite nerve integrity");
    auto& state = lines_.at(index(path)).state;
    state.integrity = unit(axon);
    state.myelin = unit(myelin);
}
void System::setBlocked(Path path, bool blocked) {
    auto& line = lines_.at(index(path));
    line.blocked = blocked;
    if (blocked) {
        line.arrivals.fill(0);
        line.state.received = 0;
    }
}
void System::send(Path path, double recruitment) {
    auto& line = lines_[index(path)];
    if (path == detailed_) {
        pulsePhase_ += dt;
        const bool fire = pulsePhase_ + 1e-12 >= .025;
        if (fire) pulsePhase_ = 0;
        if (fire) cableRecruitment_ = recruitment;
        const bool distalSpike = cable_.advance5ms(
            fire && recruitment > .001 && !line.blocked ? 100.*line.state.integrity : 0.,
            line.state.supply);
        if (!distalSpike) {
            relax(line.state.received, 0., .3);
            return;
        }
        recruitment = cableRecruitment_;
    }
    if (line.blocked || line.refractoryTicks || line.state.integrity < .01) return;
    const auto& tract = anatomy(path);
    const auto delay = static_cast<std::size_t>(std::ceil(
        (tract.lengthM / line.state.velocityMps + .001) / dt));
    const auto arrival = neurobiology::axonArrivalSlot(slot_, delay, slots);
    line.arrivals[arrival] = 1 + std::clamp(recruitment, 0., 5.)
        * line.state.integrity * line.state.supply;
    line.refractoryTicks = tract.fiber == Fiber::c ? 4 : 2;
    ++line.state.emitted;
}
void System::advance(double seconds, const Receptors& r) {
    if (!std::isfinite(seconds) || seconds < 0 || seconds > 86400)
        throw std::invalid_argument("NERVUS step outside 0..86400 seconds");
    for (double x : {r.mapMmHg,r.po2MmHg,r.pco2MmHg,r.glucoseMm,r.potassiumMm,
                     r.tidalVolumeL,r.atrialPressureMmHg,r.jointTorqueNm,
                     r.socialThreatDrive,r.socialSafetyDrive})
        if (!std::isfinite(x)) throw std::invalid_argument("nonfinite NERVUS input");
    remainder_ += seconds;
    const auto n = static_cast<std::uint64_t>(std::floor((remainder_ + 1e-12) / dt));
    remainder_ = std::max(0., remainder_ - static_cast<double>(n) * dt);
    for (std::uint64_t i = 0; i < n; ++i) tick(r);
}
void System::tick(const Receptors& r) {
    const double supply = std::clamp(std::min(r.po2MmHg/75., r.glucoseMm/4.)
        / (1 + std::abs(r.potassiumMm - 4.) * .2), .1, 1.);
    for (std::size_t i = 0; i < paths; ++i) {
        auto& line = lines_[i];
        auto& f = line.state;
        relax(f.supply, supply, .5);
        // Slow Schwann-cell maintenance and metabolic injury in simulation seconds.
        relax(f.myelin, f.supply, 80.);
        relax(f.integrity, f.supply, 150.);
        f.velocityMps = velocity(tracts[i].fiber, f.myelin, tracts[i].caliber)
            * (.5 + .5 * f.supply);
        if (line.refractoryTicks) --line.refractoryTicks;
        double& event = line.arrivals[slot_];
        if (event > 0) {
            f.received = event - 1;
            ++f.delivered;
            event = 0;
        } else if (line.blocked || f.integrity < .01) {
            relax(f.received, 0, .04);
        }
    }
    auto& c = circuit_;
    const double pressure = 1 / (1 + std::exp(-(r.mapMmHg - 93.3) / 12.));
    const double chemistry = std::clamp((90-r.po2MmHg)/40., 0., 2.)
        + std::clamp((r.pco2MmHg-40)/20., 0., 2.);
    c.referenceSympathetic = std::clamp(1.2*(1-pressure)+.4*chemistry,.05,3.);
    c.referenceParasympathetic = std::clamp(1.4*pressure-.3*chemistry,.05,2.5);
    send(Path::carotidIX, pressure);
    send(Path::aorticX, pressure);
    send(Path::chemoreceptorIX, chemistry);
    send(Path::pulmonaryX, std::clamp(r.tidalVolumeL / .5, 0., 3.));
    send(Path::spinalStretch, unit(std::abs(r.jointTorqueNm)/40.));
    auto input = [this](Path p) { return fiber(p).received; };
    relax(c.ntsPressure, .55*input(Path::carotidIX)+.45*input(Path::aorticX), .08);
    relax(c.ntsChemical, input(Path::chemoreceptorIX), .12);
    relax(c.cvlm, c.ntsPressure, .06);
    const double socialThreat = std::clamp(r.socialThreatDrive, 0., .35);
    const double socialSafety = std::clamp(r.socialSafetyDrive, 0., .25);
    const double vagalSocial = std::clamp(socialSafety - .5*socialThreat, -.25, .25);
    relax(c.hypothalamus, unit(.4*c.ntsChemical + (1-supply) + socialThreat), 2.);
    relax(c.adrenalDrive, c.hypothalamus, 12.);
    relax(c.rvlm, std::clamp(1.2*(1-c.cvlm)+.4*c.ntsChemical+.2*c.hypothalamus,.05,3.), .09);
    relax(c.ambiguus, std::clamp(1.4*c.ntsPressure-.3*c.ntsChemical+vagalSocial,.05,2.5), .07);
    relax(c.dorsalVagal, unit(c.ntsPressure-.1*c.ntsChemical), .25);
    send(Path::cardiacVagusB, .9*c.ambiguus+.1*c.dorsalVagal);
    send(Path::sympatheticB, c.rvlm);
    relax(c.cardiacLocal, std::clamp((r.atrialPressureMmHg-3.5)/15., -.3,.3), .16);
    relax(c.cardiacGanglion, std::max(0.,input(Path::cardiacVagusB)-c.cardiacLocal), .08);
    relax(c.sympatheticGanglion, input(Path::sympatheticB), .10);
    send(Path::cardiacVagusC, c.cardiacGanglion);
    send(Path::sympatheticC, c.sympatheticGanglion);
    relax(c.parasympathetic, input(Path::cardiacVagusC), .15);
    relax(c.sympathetic, input(Path::sympatheticC)+.18*c.adrenalDrive, .25);
    const double rhythm = std::clamp(1+.45*c.ntsChemical-.12*(input(Path::pulmonaryX)-1),.3,3.);
    c.preBotzingerPhase = std::fmod(c.preBotzingerPhase + dt*14./60.*rhythm, 1.);
    send(Path::phrenic, rhythm*(1+.15*std::sin(6.283185307179586*c.preBotzingerPhase)));
    relax(c.respiratoryDrive, input(Path::phrenic), .3);
    send(Path::spinalMotor, input(Path::spinalStretch));
    relax(c.spinalReflex, input(Path::spinalMotor), .04);
    slot_ = (slot_ + 1) % slots;
}
namespace {
template<class C, class Visitor>
void visitCircuit(C& c, Visitor visit) {
    visit(c.ntsPressure, c.ntsChemical, c.cvlm, c.rvlm);
    visit(c.ambiguus, c.dorsalVagal, c.preBotzingerPhase, c.hypothalamus);
    visit(c.adrenalDrive, c.cardiacGanglion, c.sympatheticGanglion, c.cardiacLocal);
    visit(c.spinalReflex, c.sympathetic, c.parasympathetic, c.respiratoryDrive);
    visit(c.referenceSympathetic, c.referenceParasympathetic);
}
}
void System::save(std::ostream& out) const {
    out << std::setprecision(17) << "NERVUS1";
    auto write = [&out](const auto&... values) { ((out << ' ' << values), ...); };
    write(slot_, remainder_, index(detailed_), pulsePhase_, cableRecruitment_);
    visitCircuit(circuit_, write);
    for (const auto& c : cable_.segments_) write(c.mv,c.m,c.h,c.n);
    for (const auto& line : lines_) {
        const auto& f = line.state;
        write(f.myelin,f.integrity,f.supply,f.velocityMps,f.received,f.emitted,f.delivered,
              line.refractoryTicks,static_cast<int>(line.blocked));
        for (std::size_t i = 0; i < slots; ++i)
            if (line.arrivals[i] > 0) write(i, line.arrivals[i]);
        write(slots);
    }
    out << " END";
}
bool System::load(std::istream& in) {
    System candidate;
    std::string tag;
    std::size_t detail;
    if (!(in >> tag >> candidate.slot_ >> candidate.remainder_ >> detail
          >> candidate.pulsePhase_ >> candidate.cableRecruitment_) || tag != "NERVUS1" || detail > paths)
        return false;
    candidate.detailed_ = static_cast<Path>(detail);
    auto read = [&in](auto&... values) { (in >> ... >> values); };
    visitCircuit(candidate.circuit_, read);
    for (auto& c : candidate.cable_.segments_) read(c.mv,c.m,c.h,c.n);
    for (auto& line : candidate.lines_) {
        auto& f = line.state;
        unsigned blocked = 0;
        read(f.myelin,f.integrity,f.supply,f.velocityMps,f.received,f.emitted,f.delivered,
             line.refractoryTicks,blocked);
        if (!in || blocked > 1) return false;
        line.blocked = blocked != 0;
        std::size_t i;
        while (in >> i && i != slots) {
            if (i >= slots || line.arrivals[i] != 0 || !(in >> line.arrivals[i]) ||
                line.arrivals[i] < 1) return false;
        }
        if (!in) return false;
    }
    if (!(in >> tag) || tag != "END" || !candidate.valid()) return false;
    *this = candidate;
    return true;
}
bool System::valid() const noexcept {
    bool circuitValid = true;
    visitCircuit(circuit_, [&circuitValid](auto... x) {
        circuitValid = circuitValid && ((std::isfinite(x) && x >= -.3 && x <= 6.) && ...);
    });
    if (!circuitValid || !(pulsePhase_ >= 0 && pulsePhase_ < .026)
        || !(cableRecruitment_ >= 0 && cableRecruitment_ <= 6)) return false;
    for (const auto& segment : cable_.segments()) {
        if (!(segment.mv >= -120 && segment.mv <= 120)) return false;
        for (double gate : {segment.m,segment.h,segment.n})
            if (!(gate >= 0 && gate <= 1)) return false;
    }
    if (index(detailed_) > paths) return false;
    if (slot_ >= slots || !(remainder_ >= 0 && remainder_ < dt)) return false;
    for (const auto& line : lines_) {
        if (line.refractoryTicks > 4 || !(line.state.received >= 0 && line.state.received <= 5)
            || line.state.delivered > line.state.emitted) return false;
        if (!(line.state.velocityMps > 0 && line.state.velocityMps <= 130)) return false;
        for (double x : {line.state.myelin, line.state.integrity, line.state.supply})
            if (!(x >= 0 && x <= 1)) return false;
        for (double x : line.arrivals) if (!(x >= 0 && x <= 6)) return false;
    }
    return true;
}
}
