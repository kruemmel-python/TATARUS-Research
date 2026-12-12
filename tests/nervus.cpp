#include "tatarus/organism.hpp"
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <utility>
using namespace tatarus::nervus;

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void pressureAndDelay() {
    System high, low;
    Receptors a, b;
    a.mapMmHg = 125;
    b.mapMmHg = 65;
    high.advance(.005, a);
    require(high.fiber(Path::carotidIX).delivered == 0, "instant carotid transmission");
    high.advance(.025, a);
    require(high.fiber(Path::carotidIX).delivered > 0, "missing fast afferent");
    require(high.fiber(Path::chemoreceptorIX).delivered == 0, "instant slow afferent");
    high.advance(4.97, a);
    low.advance(5, b);
    require(high.circuit().sympathetic < low.circuit().sympathetic &&
            high.circuit().parasympathetic > low.circuit().parasympathetic, "baroreflex sign");
    std::cout << "MAP 65 / 125: sympathetic " << low.circuit().sympathetic << " / "
              << high.circuit().sympathetic << ", vagal " << low.circuit().parasympathetic
              << " / " << high.circuit().parasympathetic << '\n';
    high.setBlocked(Path::cardiacVagusB, true);
    high.advance(3, a);
    require(high.circuit().parasympathetic < .01, "vagal block bypassed");
}
void supplyAndReflex() {
    System reference, altered;
    Receptors hypoxic;
    hypoxic.po2MmHg = 48;
    hypoxic.glucoseMm = 3;
    hypoxic.jointTorqueNm = 32;
    reference.advance(8, {});
    altered.advance(8, hypoxic);
    require(altered.circuit().respiratoryDrive > reference.circuit().respiratoryDrive*.75 &&
            altered.circuit().ntsChemical > .3 && altered.circuit().adrenalDrive > .01,
            "metabolic response");
    require(altered.circuit().spinalReflex > .1, "spinal reflex absent");
    altered.setBlocked(Path::spinalStretch, true);
    altered.advance(1, hypoxic);
    require(altered.circuit().spinalReflex < .01, "reflex bypassed sensory block");
    altered.setIntegrity(Path::aorticX, .5, .15);
    altered.advance(.005, {});
    auto injured = altered.fiber(Path::aorticX);
    altered.advance(10, {});
    auto repaired = altered.fiber(Path::aorticX);
    require(repaired.integrity > injured.integrity && repaired.velocityMps > injured.velocityMps,
            "missing repair or conduction change");
}
void detailedAndTiming() {
    System single, split;
    single.selectDetailedPath(Path::carotidIX);
    split.selectDetailedPath(Path::carotidIX);
    single.advance(.31, {});
    for (int i=0; i<310; ++i) split.advance(.001, {});
    require(single.fiber(Path::carotidIX).delivered > 0, "distal cable never fired");
    require(single.fiber(Path::carotidIX).delivered == split.fiber(Path::carotidIX).delivered &&
            single.circuit().ntsPressure == split.circuit().ntsPressure, "clock partition drift");
}
void effectorCoupling() {
    tatarus::organism::SyntheticOrganism control, blocked;
    blocked.nervusSystem().setBlocked(Path::cardiacVagusC, true);
    blocked.nervusSystem().setBlocked(Path::phrenic, true);
    for (int i = 0; i < 80; ++i) {
        control.step({}, {}, .05);
        blocked.step({}, {}, .05);
    }
    const auto normal = control.telemetry();
    const auto cut = blocked.telemetry();
    require(cut.heart.heartRateBpm > normal.heart.heartRateBpm, "no cardiac effector response");
    require(cut.lung.minuteVentilationLPerMin < normal.lung.minuteVentilationLPerMin,
            "no pulmonary effector response");
    std::cout << "Intact / blocked: HR " << normal.heart.heartRateBpm << " / "
              << cut.heart.heartRateBpm << ", ventilation " << normal.lung.minuteVentilationLPerMin
              << " / " << cut.lung.minuteVentilationLPerMin << '\n';
}
void externalStimulusIntegration() {
    using namespace tatarus::organism;

    SyntheticOrganism control;
    SyntheticOrganism stimulated;
    tatarus::Experience neutral;
    tatarus::Experience external;
    external.timestampNs = 1'000'000;
    external.visualFrame = tatarus::VisualFrame{
        2, 2,
        {1.0, 0.0, 0.0,  0.0, 1.0, 0.0,
         0.0, 0.0, 1.0,  1.0, 1.0, 1.0}};
    external.audio = {0.9, -0.8, 0.7, -0.6};
    external.touch = {0.9, 0.4};
    external.imu.acceleration = {3.0, -1.5, 10.5};
    external.imu.rotation = {0.7, -0.4, 0.3};
    external.environment = {0.8, 0.9, 0.85, 36.0, 0.95};
    external.body.joints.push_back({1, 0.2, 4.0, 40.0, 45.0});

    AtmosphericEnvironment normal;
    AtmosphericEnvironment hostile = normal;
    hostile.o2Fraction = 0.12;
    hostile.co2Fraction = 0.03;
    hostile.dustPpm = 500.0;

    RobotPhysicalLoad idle;
    RobotPhysicalLoad exertion = idle;
    exertion.jointTorqueNm = 40.0;
    exertion.mechanicalPowerW = 180.0;
    exertion.cpuGpuPowerW = 90.0;

    tatarus::ScannerFrame scan;
    scan.environmentId = 7;
    scan.readings.push_back({{1.0, 0.0, 0.0}, 0.6, 5.0, 1.0, true, "obstacle"});

    tatarus::ExplorerResult observed;
    for (int i = 0; i < 160; ++i) {
        control.stepWithLoad(neutral, normal, idle, 0.05);
        external.timestampNs += 50'000'000;
        scan.timestampNs = external.timestampNs;
        observed = stimulated.stepExplorerWithLoad(external, scan, hostile, exertion, 0.05);
    }

    const auto baseline = control.telemetry();
    const auto response = stimulated.telemetry();
    std::cout << "External stimulus: dendritic spikes " << control.mind().biology().dendriticSpikes
              << " / " << observed.cognition.biology.dendriticSpikes << ", chemical "
              << baseline.nervus.ntsChemical << " / "
              << response.nervus.ntsChemical << ", respiratory drive "
              << baseline.nervus.respiratoryDrive << " / " << response.nervus.respiratoryDrive
              << ", ventilation " << baseline.lung.minuteVentilationLPerMin << " / "
              << response.lung.minuteVentilationLPerMin << ", spinal reflex "
              << baseline.nervus.spinalReflex << " / " << response.nervus.spinalReflex << '\n';
    require(observed.cartography.acceptedRays > 0 && observed.cartography.summary.mappedVoxels > 0,
            "scanner stimulus was not integrated");
    require(observed.cognition.biology.available
                && observed.cognition.biology.dendriticSpikes > control.mind().biology().dendriticSpikes,
            "external sensory input did not increase neurobiological activity");
    require(observed.cognition.motor.available,
            "neurobiology did not expose motor output after sensory stimulation");
    require(response.nervus.ntsChemical > baseline.nervus.ntsChemical + 0.05,
            "blood-gas stimulus did not reach the NERVUS chemosensors");
    require(std::abs(response.nervus.respiratoryDrive - baseline.nervus.respiratoryDrive) > 0.02,
            "chemosensory response did not alter respiratory drive");
    require(std::abs(response.nervus.spinalReflex - baseline.nervus.spinalReflex) > 0.05,
            "joint-torque stimulus did not reach the spinal reflex");
    require(std::abs(response.lung.minuteVentilationLPerMin - baseline.lung.minuteVentilationLPerMin) > 0.1,
            "NERVUS respiratory output did not alter the lung");

}
void organismReplay() {
    namespace fs = std::filesystem;
    using tatarus::organism::SyntheticOrganism;
    SyntheticOrganism body;
    body.nervusSystem().setBlocked(Path::sympatheticB, true);
    body.step({}, {}, .057);
    const auto text = body.serializeState();
    SyntheticOrganism fromText;
    require(fromText.deserializeState(text), "text load failed");
    const auto restoredText = fromText.serializeState();
    require(restoredText.substr(restoredText.find("NERVUS1")) == text.substr(text.find("NERVUS1")),
            "text nerve state round trip failed");
    require(!fromText.deserializeState(text.substr(0,text.size()-1))
            && fromText.serializeState() == restoredText, "failed text load changed state");
    const auto location = fs::temp_directory_path() /
        ("tatarus-nervus-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directory(location);
    try {
        body.saveSnapshot(location);
        SyntheticOrganism restored;
        require(restored.loadSnapshot(location), "snapshot restore failed");
        SyntheticOrganism moved(std::move(restored));
        body.step({}, {}, .073);
        moved.step({}, {}, .073);
        require(body.organismJson() == moved.organismJson(), "coupled replay diverged");
        require(body.telemetry().nervus.ntsPressure == body.nervusSystem().circuit().ntsPressure,
                "stale typed telemetry");
        const auto file = location / "organism-body-v1.bin";
        fs::resize_file(file, fs::file_size(file)-1);
        require(!moved.loadSnapshot(location), "truncated snapshot accepted");
        std::ifstream snapshot(file, std::ios::binary);
        const std::string bytesOnDisk((std::istreambuf_iterator<char>(snapshot)), {});
        snapshot.close();
        const auto extension = bytesOnDisk.rfind("NERVUS1");
        require(extension != std::string::npos, "missing snapshot extension");
        fs::resize_file(file, extension);
        std::fstream bytes(file, std::ios::in|std::ios::out|std::ios::binary);
        bytes.seekp(15);
        bytes.put('1');
        bytes.close();
        require(moved.loadSnapshot(location), "legacy snapshot failed");
    } catch (...) {
        fs::remove_all(location);
        throw;
    }
    fs::remove_all(location);
}
}
int main() {
    try {
        pressureAndDelay();
        supplyAndReflex();
        detailedAndTiming();
        effectorCoupling();
        externalStimulusIntegration();
        organismReplay();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
