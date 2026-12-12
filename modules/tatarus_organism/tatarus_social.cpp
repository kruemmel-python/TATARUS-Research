#include "tatarus/social_appraisal.hpp"

#include <algorithm>
#include <cmath>

namespace tatarus::social {
namespace {

constexpr std::size_t kMaxSeenEvents = 256;

double clamp01(double v) noexcept {
    if (!std::isfinite(v)) return 0.0;
    return std::clamp(v, 0.0, 1.0);
}

double clampSigned(double v) noexcept {
    if (!std::isfinite(v)) return 0.0;
    return std::clamp(v, -1.0, 1.0);
}

// Soft saturation toward 1.0: prevents runaway values while allowing accumulation.
double saturateAdd(double current, double delta) noexcept {
    if (delta <= 0.0) return clamp01(current);
    return clamp01(current + (1.0 - current) * clamp01(delta));
}

} // namespace

SocialAppraisalEngine::SocialAppraisalEngine(SocialAppraisalConfig config)
    : config_(config) {
    state_.enabled = config_.enabled;
    updateDerivedOutputs();
}

void SocialAppraisalEngine::reset(std::uint64_t newSessionId) {
    state_ = SocialAppraisalState{};
    state_.available = true;
    state_.enabled = config_.enabled;
    state_.sessionId = newSessionId;
    seenEvents_.clear();
    updateDerivedOutputs();
}

void SocialAppraisalEngine::setConfig(const SocialAppraisalConfig& config) noexcept {
    config_ = config;
    state_.enabled = config_.enabled;
    if (!config_.enabled) {
        state_.centralThreatDrive = 0.0;
        state_.centralSafetyDrive = 0.0;
        state_.initiativeBias = 0.0;
        state_.cautionBias = 0.0;
    } else {
        updateDerivedOutputs();
    }
}

bool SocialAppraisalEngine::isDuplicate(std::uint64_t eventId, bool isPrecursor) const {
    if (eventId == 0) return false;
    const EventKey key{eventId, isPrecursor};
    return std::find(seenEvents_.begin(), seenEvents_.end(), key) != seenEvents_.end();
}

void SocialAppraisalEngine::recordSeen(std::uint64_t eventId, bool isPrecursor) {
    if (eventId == 0) return;
    seenEvents_.push_back(EventKey{eventId, isPrecursor});
    if (seenEvents_.size() > kMaxSeenEvents) {
        seenEvents_.pop_front();
    }
}

bool SocialAppraisalEngine::submitObservation(
    const SocialObservation& obs,
    double currentVisceralDistress,
    double currentSimTimeS) {
    (void)currentSimTimeS;

    if (!config_.enabled) {
        return false;
    }
    if (obs.fromSelfVoice) {
        ++state_.ignoredSelfVoice;
        return false;
    }
    if (obs.sessionId != 0 && state_.sessionId != 0 && obs.sessionId != state_.sessionId) {
        ++state_.ignoredStaleSession;
        return false;
    }
    if (obs.modalities == ModalityNone) {
        return false;
    }
    if (isDuplicate(obs.eventId, obs.isAcousticPrecursor)) {
        ++state_.ignoredDuplicates;
        return false;
    }
    recordSeen(obs.eventId, obs.isAcousticPrecursor);
    state_.lastEventId = obs.eventId;
    ++state_.processedEvents;

    // Sanitize bounded inputs
    const double arousal = obs.hasPartnerArousal ? clamp01(obs.partnerArousal) : 0.0;
    const double arousalConf = obs.hasPartnerArousal ? clamp01(obs.arousalConfidence) : 0.0;
    const double valence = obs.hasPartnerValence ? clampSigned(obs.partnerValence) : 0.0;
    const double valenceConf = obs.hasPartnerValence ? clamp01(obs.valenceConfidence) : 0.0;
    const double meanConf = clamp01(obs.meaningConfidence);
    const double targetConf = clamp01(obs.targetConfidence);
    const double conflict = clamp01(obs.conflictScore);
    const double distress = clamp01(currentVisceralDistress);

    const double praise = clamp01(obs.meaning.praise);
    const double support = clamp01(obs.meaning.support);
    const double criticism = clamp01(obs.meaning.criticism);
    const double warning = clamp01(obs.meaning.warning);
    const double humor = clamp01(obs.meaning.humor);
    const double unclear = clamp01(obs.meaning.unclear);
    const double clarification = clamp01(obs.meaning.clarification);

    state_.lastConflictScore = conflict;

    // Stage 1: Fast acoustic precursor triggers rapid orienting only (no premature threat/praise).
    if (obs.isAcousticPrecursor) {
        const double orientDelta = config_.gainOrienting * 0.65 * arousal * std::max(0.35, arousalConf);
        state_.orienting = saturateAdd(state_.orienting, orientDelta);
        updateDerivedOutputs();
        return true;
    }

    // Target weighting: statements directed at TATARUS carry full self-relevance;
    // speaker self-disclosure (e.g., "Ich habe Angst") or third-party/quoted remarks
    // orient attention without falsely registering as a direct attack on TATARUS.
    double targetSelfWeight = 0.35;
    switch (obs.target) {
        case SocialTarget::Tatarus:
            targetSelfWeight = 0.55 + 0.45 * targetConf;
            break;
        case SocialTarget::Speaker:
            targetSelfWeight = 0.12;
            break;
        case SocialTarget::ThirdParty:
            targetSelfWeight = 0.10;
            break;
        case SocialTarget::QuotedOrHypothetical:
            targetSelfWeight = 0.08;
            break;
        case SocialTarget::Unknown:
            targetSelfWeight = 0.30;
            break;
    }

    // Ambiguity / irony attenuation: high humor or unclear/conflict dampens strong threat or praise,
    // while increasing orienting and caution.
    const double ironyAmbiguity = clamp01(0.65 * humor + 0.55 * conflict + 0.45 * unclear);

    // 1. Orienting & Attention: rises on direct address, arousal (joy OR warning!), conflict, or speaker distress.
    const double directAddressCue = (obs.target == SocialTarget::Tatarus) ? 0.55 * targetConf : 0.0;
    const double conversationalCue = (obs.modalities != ModalityNone && meanConf > 0.25) ? 0.20 * meanConf : 0.0;
    const double speakerDistressCue = (obs.target == SocialTarget::Speaker && obs.hasPartnerValence && valence < -0.2)
        ? 0.35 * (-valence) * valenceConf
        : 0.0;
    const double orientInput =
        0.55 * arousal * arousalConf
        + 0.45 * conflict
        + 0.35 * std::max(warning, praise) * meanConf
        + directAddressCue
        + conversationalCue
        + speakerDistressCue;
    state_.orienting = saturateAdd(state_.orienting, config_.gainOrienting * orientInput);

    // 2. Clarification / Revision of prior threatLoad (e.g., "Das war auf meinen eigenen Fehler bezogen")
    const double revisionStrength = std::max(
        clarification * meanConf,
        (obs.revisesEventId > 0 && support > 0.3) ? support * meanConf : 0.0);
    if (revisionStrength > 0.15) {
        const double reduction = clamp01(config_.clarificationRevisionRate * revisionStrength);
        state_.threatLoad *= (1.0 - reduction);
        state_.consecutiveNegativeTurns = 0;
    }

    // 3. Expected Social Threat / Strain (Belastung):
    // Rises on credible criticism or warning directed at TATARUS; calm criticism (low arousal)
    // still registers via meaning without requiring high acoustic arousal.
    const double negValenceCue = (obs.hasPartnerValence && valence < 0.0)
        ? (-valence) * valenceConf
        : 0.0;
    const double rawNegative = std::max(warning * 1.0, criticism * 0.85) * meanConf;
    const double humorShield = 1.0 - 0.65 * humor * meanConf;
    const double physiologicalVulnerability = 1.0 + 0.25 * distress;

    const double directedThreat =
        (rawNegative + 0.25 * negValenceCue * meanConf)
        * targetSelfWeight
        * std::max(0.15, humorShield)
        * physiologicalVulnerability;

    if (directedThreat > 0.12) {
        ++state_.consecutiveNegativeTurns;
        const double repeatScale = 1.0 + config_.repeatEscalationGain
            * std::min(3.0, static_cast<double>(state_.consecutiveNegativeTurns - 1));
        state_.threatLoad = saturateAdd(state_.threatLoad, config_.gainThreat * directedThreat * repeatScale);
        // Acute directed threat partially erodes immediate sense of safety
        state_.safety = clamp01(state_.safety * (1.0 - 0.35 * directedThreat));
    } else if (support * meanConf > 0.35 || praise * meanConf > 0.35 || revisionStrength > 0.25) {
        state_.consecutiveNegativeTurns = 0;
    }

    // 4. Social Safety & Recovery (Sicherheit & Erholung):
    // Rises on credible support, reassurance, or clarification.
    const double posValenceCue = (obs.hasPartnerValence && valence > 0.0)
        ? valence * valenceConf
        : 0.0;
    const double safetyInput =
        (0.75 * support + 0.65 * clarification + 0.20 * posValenceCue)
        * meanConf
        * (1.0 - 0.55 * conflict);
    if (safetyInput > 0.05) {
        state_.safety = saturateAdd(state_.safety, config_.gainSafety * safetyInput);
        // Credible safety gently accelerates recovery of residual threatLoad
        state_.threatLoad = clamp01(state_.threatLoad * (1.0 - 0.28 * safetyInput));
    }

    // 5. Positive Social Value (Positiver sozialer Wert):
    // Rises on praise directed at TATARUS (boosted if goalRelevant), dampened under irony/conflict.
    const double goalBoost = obs.goalRelevant ? 1.25 : 1.0;
    const double sincereFactor = std::max(0.10, 1.0 - 0.75 * ironyAmbiguity);
    const double positiveInput =
        (0.80 * praise * meanConf + 0.25 * posValenceCue)
        * targetSelfWeight
        * sincereFactor
        * goalBoost;
    if (positiveInput > 0.04) {
        state_.positiveValue = saturateAdd(state_.positiveValue, config_.gainPositiveValue * positiveInput);
    }

    updateDerivedOutputs();
    return true;
}

void SocialAppraisalEngine::step(double dtSeconds) {
    if (!std::isfinite(dtSeconds) || dtSeconds <= 0.0) return;

    auto decay = [dtSeconds](double& v, double tau) {
        if (tau <= 1e-6) {
            v = 0.0;
            return;
        }
        v = clamp01(v * std::exp(-dtSeconds / tau));
    };

    decay(state_.orienting, config_.tauOrientingS);
    // Safety slightly speeds up recovery of threatLoad
    const double effectiveThreatTau = config_.tauThreatLoadS / (1.0 + 0.60 * state_.safety);
    decay(state_.threatLoad, effectiveThreatTau);
    decay(state_.safety, config_.tauSafetyS);
    decay(state_.positiveValue, config_.tauPositiveValueS);

    updateDerivedOutputs();
}

void SocialAppraisalEngine::updateDerivedOutputs() noexcept {
    if (!config_.enabled) {
        state_.centralThreatDrive = 0.0;
        state_.centralSafetyDrive = 0.0;
        state_.initiativeBias = 0.0;
        state_.cautionBias = 0.0;
        return;
    }

    // Bounded central threat drive into NERVUS hypothalamus (attenuated by safety)
    const double netThreat = clamp01(state_.threatLoad * (1.0 - 0.45 * state_.safety));
    state_.centralThreatDrive = config_.maxCentralThreatDrive * netThreat;

    // Bounded central safety drive supporting vagal recovery (attenuated by active threat)
    const double netSafety = clamp01(state_.safety * (1.0 - 0.65 * state_.threatLoad));
    state_.centralSafetyDrive = config_.maxCentralSafetyDrive * netSafety;

    // Behavioral/conversational tendencies returned to the Sprachorgan
    state_.initiativeBias = clamp01(0.55 * state_.positiveValue + 0.35 * state_.orienting + 0.25 * state_.safety - 0.45 * state_.threatLoad);
    state_.cautionBias = clamp01(0.65 * state_.threatLoad + 0.35 * state_.lastConflictScore - 0.30 * state_.safety);
}

} // namespace tatarus::social
