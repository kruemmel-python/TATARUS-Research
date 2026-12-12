#include <tatarus/organism.hpp>
#include <tatarus/social_appraisal.hpp>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using namespace tatarus;
using namespace tatarus::organism;
using namespace tatarus::social;

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("TEST FAILED: " + msg);
    }
}

OrganismConfig makeDeterministicConfig(bool socialEnabled) {
    OrganismConfig cfg;
    cfg.mind.seed = 4242;
    cfg.mind.neuronCount = 96;
    cfg.mind.microstepsPerObservation = 6;
    cfg.mind.enableIdentity = false;
    cfg.mind.enableCartography = false;
    cfg.social.enabled = socialEnabled;
    return cfg;
}

Experience makeNeutralExperience(std::uint64_t stepIdx) {
    Experience exp;
    exp.timestampNs = stepIdx * 100'000'000ULL;
    exp.vision = {0.3, 0.3, 0.3, 0.3};
    exp.audio = {0.05, 0.04, 0.03, 0.02};
    exp.touch = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    exp.imu.acceleration = {0.0, 9.81, 0.0};
    exp.environment.light = 0.6;
    exp.environment.soundLevel = 0.05;
    exp.environment.temperature = 21.0;
    exp.body.battery = 0.95;
    return exp;
}

RobotPhysicalLoad makeRestingLoad() {
    RobotPhysicalLoad load;
    load.jointTorqueNm = 2.0;
    load.angularVelocityRadPerS = 0.0;
    load.mechanicalPowerW = 0.0;
    load.cpuGpuPowerW = 3.0;
    load.motorCurrentA = 1.0;
    return load;
}

void advanceSteps(
    SyntheticOrganism& org,
    int count,
    const AtmosphericEnvironment& atm,
    const RobotPhysicalLoad& load,
    double dt = 0.1) {
    for (int i = 0; i < count; ++i) {
        org.stepWithLoad(makeNeutralExperience(static_cast<std::uint64_t>(i + 1)), atm, load, dt);
    }
}

void test1_NeutralAndDisabledBaseline() {
    SyntheticOrganism base(makeDeterministicConfig(false));
    SyntheticOrganism neutralEnabled(makeDeterministicConfig(true));
    base.resetSocialSession(1);
    neutralEnabled.resetSocialSession(1);

    AtmosphericEnvironment earth;
    RobotPhysicalLoad rest = makeRestingLoad();

    // Neutral observation with zero emotional content on enabled organism
    SocialObservation neutralObs;
    neutralObs.sessionId = 1;
    neutralObs.eventId = 1;
    neutralObs.modalities = ModalityText;
    neutralObs.meaning.unclear = 0.0;
    neutralObs.meaningConfidence = 0.0;
    neutralEnabled.submitSocialObservation(neutralObs);

    advanceSteps(base, 80, earth, rest, 0.1);
    advanceSteps(neutralEnabled, 80, earth, rest, 0.1);

    const auto tBase = base.telemetry();
    const auto tNeu = neutralEnabled.telemetry();
    require(std::abs(tBase.heart.heartRateBpm - tNeu.heart.heartRateBpm) < 1e-9,
            "Disabled vs neutral HR drifted beyond tolerance");
    require(std::abs(tBase.circulation.meanArterialPressureMmHg - tNeu.circulation.meanArterialPressureMmHg) < 1e-9,
            "Disabled vs neutral MAP drifted beyond tolerance");
    require(std::abs(tBase.nervus.sympathetic - tNeu.nervus.sympathetic) < 1e-9,
            "Disabled vs neutral sympathetic drifted beyond tolerance");
    require(std::abs(base.mind().physiology().dopamine - neutralEnabled.mind().physiology().dopamine) < 1e-9,
            "Disabled vs neutral dopamine drifted beyond tolerance");
    std::cout << "[PASS] 1. Neutral & disabled baseline invariant (diff < 1e-9)\n";
}

void test2_JoyVsReproachSameArousal() {
    SyntheticOrganism joyOrg(makeDeterministicConfig(true));
    SyntheticOrganism repOrg(makeDeterministicConfig(true));
    joyOrg.resetSocialSession(1);
    repOrg.resetSocialSession(1);

    AtmosphericEnvironment earth;
    RobotPhysicalLoad rest = makeRestingLoad();
    // Warm up both identically
    advanceSteps(joyOrg, 40, earth, rest, 0.1);
    advanceSteps(repOrg, 40, earth, rest, 0.1);

    // Identical high partner arousal (0.82), opposite social meaning & valence
    SocialObservation joyObs;
    joyObs.sessionId = 1;
    joyObs.eventId = 10;
    joyObs.modalities = ModalityText | ModalityAudio;
    joyObs.hasPartnerArousal = true;
    joyObs.partnerArousal = 0.82;
    joyObs.arousalConfidence = 0.90;
    joyObs.hasPartnerValence = true;
    joyObs.partnerValence = 0.85;
    joyObs.valenceConfidence = 0.90;
    joyObs.meaning.praise = 0.90;
    joyObs.meaning.support = 0.50;
    joyObs.meaningConfidence = 0.90;
    joyObs.target = SocialTarget::Tatarus;
    joyObs.targetConfidence = 0.95;
    joyObs.goalRelevant = true;

    SocialObservation repObs;
    repObs.sessionId = 1;
    repObs.eventId = 10;
    repObs.modalities = ModalityText | ModalityAudio;
    repObs.hasPartnerArousal = true;
    repObs.partnerArousal = 0.82;
    repObs.arousalConfidence = 0.90;
    repObs.hasPartnerValence = true;
    repObs.partnerValence = -0.85;
    repObs.valenceConfidence = 0.90;
    repObs.meaning.criticism = 0.90;
    repObs.meaning.warning = 0.70;
    repObs.meaningConfidence = 0.90;
    repObs.target = SocialTarget::Tatarus;
    repObs.targetConfidence = 0.95;

    require(joyOrg.submitSocialObservation(joyObs), "joyObs should apply");
    require(repOrg.submitSocialObservation(repObs), "repObs should apply");

    require(joyOrg.socialState().orienting > 0.35, "Joy should raise orienting");
    require(repOrg.socialState().orienting > 0.35, "Reproach should raise orienting");
    require(joyOrg.socialState().positiveValue > 0.45, "Joy should raise positiveValue");
    require(repOrg.socialState().threatLoad > 0.35, "Reproach should raise threatLoad");
    require(joyOrg.socialState().initiativeBias > repOrg.socialState().initiativeBias,
            "Joy should increase initiativeBias over reproach");

    advanceSteps(joyOrg, 60, earth, rest, 0.1);
    advanceSteps(repOrg, 60, earth, rest, 0.1);

    const auto tJoy = joyOrg.telemetry();
    const auto tRep = repOrg.telemetry();
    const double daJoy = joyOrg.mind().physiology().dopamine;
    const double daRep = repOrg.mind().physiology().dopamine;

    require(tRep.nervus.hypothalamus > tJoy.nervus.hypothalamus,
            "Reproach must elevate hypothalamus above joy");
    require(tRep.nervus.sympathetic > tJoy.nervus.sympathetic,
            "Reproach must elevate sympathetic tone above joy");
    require(tRep.heart.heartRateBpm > tJoy.heart.heartRateBpm,
            "Reproach must elevate heart rate above joy");
    require(daJoy > daRep, "Joy/praise must elevate RobotMind dopamine above reproach");

    std::cout << "[PASS] 2. Joy vs Reproach (same arousal 0.82): "
              << "HR joy=" << tJoy.heart.heartRateBpm << " vs rep=" << tRep.heart.heartRateBpm
              << " | DA joy=" << daJoy << " vs rep=" << daRep
              << " | Symp joy=" << tJoy.nervus.sympathetic << " vs rep=" << tRep.nervus.sympathetic << "\n";
}

void test3_ThreatThenCredibleClarification() {
    SyntheticOrganism org(makeDeterministicConfig(true));
    org.resetSocialSession(1);
    AtmosphericEnvironment earth;
    RobotPhysicalLoad rest = makeRestingLoad();
    advanceSteps(org, 30, earth, rest, 0.1);

    SocialObservation threat;
    threat.sessionId = 1;
    threat.eventId = 20;
    threat.modalities = ModalityText | ModalityAudio;
    threat.meaning.criticism = 0.85;
    threat.meaning.warning = 0.75;
    threat.meaningConfidence = 0.90;
    threat.target = SocialTarget::Tatarus;
    threat.targetConfidence = 0.90;
    org.submitSocialObservation(threat);

    const double peakThreat = org.socialState().threatLoad;
    require(peakThreat > 0.35, "Threat should raise threatLoad");
    advanceSteps(org, 30, earth, rest, 0.1);
    const double peakHypo = org.telemetry().nervus.hypothalamus;

    // Credible clarification: "Das war auf meinen eigenen Fehler bezogen"
    SocialObservation clarify;
    clarify.sessionId = 1;
    clarify.eventId = 21;
    clarify.revisesEventId = 20;
    clarify.modalities = ModalityText | ModalityAudio;
    clarify.meaning.clarification = 0.92;
    clarify.meaning.support = 0.75;
    clarify.meaningConfidence = 0.90;
    clarify.target = SocialTarget::Speaker;
    clarify.targetConfidence = 0.90;
    org.submitSocialObservation(clarify);

    const double afterClarifyThreat = org.socialState().threatLoad;
    require(afterClarifyThreat < peakThreat * 0.45, "Clarification must substantially revise prior threatLoad");
    require(org.socialState().safety > 0.40, "Clarification/support must increase safety");

    advanceSteps(org, 80, earth, rest, 0.1);
    require(org.telemetry().nervus.hypothalamus < peakHypo,
            "Hypothalamus drive must recover after credible clarification");
    std::cout << "[PASS] 3. Threat -> Clarification recovery: threat "
              << peakThreat << " -> " << afterClarifyThreat
              << ", hypo " << peakHypo << " -> " << org.telemetry().nervus.hypothalamus << "\n";
}

void test4_RepeatVsDuplicateAndSessionAndSelfVoice() {
    SyntheticOrganism org(makeDeterministicConfig(true));
    org.resetSocialSession(1);

    // Stage 1 precursor then Stage 2 full observation of the SAME eventId (both must apply!)
    SocialObservation precursor;
    precursor.sessionId = 1;
    precursor.eventId = 30;
    precursor.modalities = ModalityAudio;
    precursor.isAcousticPrecursor = true;
    precursor.hasPartnerArousal = true;
    precursor.partnerArousal = 0.75;
    precursor.arousalConfidence = 0.80;
    require(org.submitSocialObservation(precursor), "Stage 1 acoustic precursor must apply");
    require(org.socialState().orienting > 0.20, "Precursor must immediately raise orienting");

    SocialObservation reproach1;
    reproach1.sessionId = 1;
    reproach1.eventId = 30; // Same eventId, now Stage 2 full multimodal appraisal
    reproach1.modalities = ModalityText | ModalityAudio;
    reproach1.isAcousticPrecursor = false;
    reproach1.meaning.criticism = 0.80;
    reproach1.meaningConfidence = 0.85;
    reproach1.target = SocialTarget::Tatarus;
    reproach1.targetConfidence = 0.90;
    require(org.submitSocialObservation(reproach1), "Stage 2 full appraisal of same eventId must apply");
    const double afterFirst = org.socialState().threatLoad;

    // Exact technical duplicate of eventId 30 -> MUST be ignored!
    require(!org.submitSocialObservation(reproach1), "Duplicate eventId must be rejected");
    require(org.socialState().ignoredDuplicates == 1, "ignoredDuplicates must be 1");
    require(std::abs(org.socialState().threatLoad - afterFirst) < 1e-12,
            "Duplicate must not change threatLoad");

    // Genuine second spoken reproach (new eventId 31) -> MUST accumulate!
    SocialObservation reproach2 = reproach1;
    reproach2.eventId = 31;
    require(org.submitSocialObservation(reproach2), "Second genuine event must apply");
    require(org.socialState().threatLoad > afterFirst + 0.15,
            "Second genuine reproach must accumulate threatLoad");
    require(org.socialState().consecutiveNegativeTurns == 2,
            "consecutiveNegativeTurns must equal 2");

    // Self-voice guard -> MUST be rejected!
    SocialObservation selfEcho = reproach2;
    selfEcho.eventId = 32;
    selfEcho.fromSelfVoice = true;
    require(!org.submitSocialObservation(selfEcho), "Self-voice echo must be rejected");
    require(org.socialState().ignoredSelfVoice == 1, "ignoredSelfVoice must be 1");

    // Session reset -> stale event from session 1 MUST be rejected in session 2!
    org.resetSocialSession(2);
    SocialObservation stale = reproach2;
    stale.sessionId = 1;
    stale.eventId = 33;
    require(!org.submitSocialObservation(stale), "Stale session event after reset must be rejected");
    require(org.socialState().ignoredStaleSession == 1, "ignoredStaleSession must be 1");

    // Speaker self-disclosure ("Ich habe Angst"): target=Speaker -> orienting up, threatLoad stays low
    SocialObservation speakerFear;
    speakerFear.sessionId = 2;
    speakerFear.eventId = 40;
    speakerFear.modalities = ModalityText;
    speakerFear.hasPartnerValence = true;
    speakerFear.partnerValence = -0.80;
    speakerFear.valenceConfidence = 0.85;
    speakerFear.meaning.warning = 0.30;
    speakerFear.meaningConfidence = 0.80;
    speakerFear.target = SocialTarget::Speaker;
    speakerFear.targetConfidence = 0.90;
    require(org.submitSocialObservation(speakerFear), "Speaker self-disclosure must apply");
    require(org.socialState().orienting > 0.15, "Speaker fear should orient attention");
    require(org.socialState().threatLoad < 0.10, "Speaker self-disclosure must not trigger high self-threat");

    std::cout << "[PASS] 4. Duplicate vs Repeat, 2-Stage Precursor, Self-Voice, Reset Isolation & Speaker Fear\n";
}

void test5_SocialReassuranceWithPersistentPhysiologicalStimulus() {
    SyntheticOrganism control(makeDeterministicConfig(false));
    SyntheticOrganism org(makeDeterministicConfig(true));
    control.resetSocialSession(1);
    org.resetSocialSession(1);

    AtmosphericEnvironment hypoxia;
    hypoxia.o2Fraction = 0.13;
    hypoxia.co2Fraction = 0.025;
    RobotPhysicalLoad heavyLoad = makeRestingLoad();
    heavyLoad.jointTorqueNm = 55.0;
    heavyLoad.mechanicalPowerW = 12.0;

    // Strong social reassurance while body is under hypoxia + heavy mechanical torque
    SocialObservation reassure;
    reassure.sessionId = 1;
    reassure.eventId = 50;
    reassure.modalities = ModalityText | ModalityAudio;
    reassure.meaning.support = 0.95;
    reassure.meaning.clarification = 0.85;
    reassure.meaningConfidence = 0.95;
    reassure.target = SocialTarget::Tatarus;
    reassure.targetConfidence = 0.95;
    org.submitSocialObservation(reassure);

    advanceSteps(control, 60, hypoxia, heavyLoad, 0.1);
    advanceSteps(org, 60, hypoxia, heavyLoad, 0.1);
    const auto tCtrl = control.telemetry();
    const auto tel = org.telemetry();

    require(tel.social.safety > 0.35, "Social safety must still register");
    require(tel.lung.alveolarHypoxiaIndex > 0.20, "Hypoxia physics must remain fully active");
    require(tel.nervus.ntsChemical > 0.25 && std::abs(tel.nervus.ntsChemical - tCtrl.nervus.ntsChemical) < 0.01,
            "Chemoreceptor alarm must remain effective despite social calm");
    require(tel.nervus.spinalReflex > 0.005 && std::abs(tel.nervus.spinalReflex - tCtrl.nervus.spinalReflex) < 0.005,
            "Spinal reflex under hypoxia must match control despite social calm");

    // Also verify normoxic mechanical load (55 Nm) + social reassurance preserves full spinal reflex
    SyntheticOrganism torqueCtrl(makeDeterministicConfig(false));
    SyntheticOrganism torqueSoc(makeDeterministicConfig(true));
    torqueCtrl.resetSocialSession(1);
    torqueSoc.resetSocialSession(1);
    torqueSoc.submitSocialObservation(reassure);
    AtmosphericEnvironment earth;
    advanceSteps(torqueCtrl, 20, earth, heavyLoad, 0.1);
    advanceSteps(torqueSoc, 20, earth, heavyLoad, 0.1);
    const double rCtrl = torqueCtrl.telemetry().nervus.spinalReflex;
    const double rSoc = torqueSoc.telemetry().nervus.spinalReflex;
    require(rSoc > 0.50 && std::abs(rSoc - rCtrl) < 0.01,
            "Normoxic spinal reflex must remain full strength despite social calm");

    std::cout << "[PASS] 5. Social reassurance does NOT suppress hypoxia or spinal reflex: "
              << "safety=" << tel.social.safety
              << " ntsChem=" << tel.nervus.ntsChemical << "/" << tCtrl.nervus.ntsChemical
              << " normoxicReflex=" << rSoc << "/" << rCtrl << "\n";
}

void test6_SilentOutputMeasurableEffect() {
    // No LLM reply text, no TTS, no avatar animation — pure native organism step
    SyntheticOrganism baseline(makeDeterministicConfig(true));
    SyntheticOrganism silentSocial(makeDeterministicConfig(true));
    baseline.resetSocialSession(1);
    silentSocial.resetSocialSession(1);

    AtmosphericEnvironment earth;
    RobotPhysicalLoad rest = makeRestingLoad();
    advanceSteps(baseline, 30, earth, rest, 0.1);
    advanceSteps(silentSocial, 30, earth, rest, 0.1);

    SocialObservation obs;
    obs.sessionId = 1;
    obs.eventId = 60;
    obs.modalities = ModalityText;
    obs.meaning.warning = 0.90;
    obs.meaning.criticism = 0.80;
    obs.meaningConfidence = 0.90;
    obs.target = SocialTarget::Tatarus;
    obs.targetConfidence = 0.95;
    silentSocial.submitSocialObservation(obs);

    advanceSteps(baseline, 50, earth, rest, 0.1);
    advanceSteps(silentSocial, 50, earth, rest, 0.1);

    const double dHypo = silentSocial.telemetry().nervus.hypothalamus - baseline.telemetry().nervus.hypothalamus;
    const double dSymp = silentSocial.telemetry().nervus.sympathetic - baseline.telemetry().nervus.sympathetic;
    const double dHr = silentSocial.telemetry().heart.heartRateBpm - baseline.telemetry().heart.heartRateBpm;
    const double dNora = silentSocial.mind().physiology().noradrenaline - baseline.mind().physiology().noradrenaline;
    require(dHypo > 0.05, "Silent social event must measurably elevate hypothalamus");
    require(dSymp > 0.01, "Silent social event must measurably elevate sympathetic tone");
    require(dHr > 0.5, "Silent social event must measurably elevate heart rate");
    require(dNora > 1e-5, "Silent social event must measurably elevate noradrenaline");

    std::cout << "[PASS] 6. Silent output measurable effect (no TTS/reply): "
              << "dHypo=" << dHypo << " dSymp=" << dSymp << " dHR=" << dHr << " dNora=" << dNora << "\n";
}

} // namespace

int main() {
    try {
        test1_NeutralAndDisabledBaseline();
        test2_JoyVsReproachSameArousal();
        test3_ThreatThenCredibleClarification();
        test4_RepeatVsDuplicateAndSessionAndSelfVoice();
        test5_SocialReassuranceWithPersistentPhysiologicalStimulus();
        test6_SilentOutputMeasurableEffect();
        std::cout << "ALL 6 PART-A C++20 SOCIAL APPRAISAL & ORGANISM TESTS PASSED.\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
