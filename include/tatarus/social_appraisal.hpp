#pragma once

#include <cstdint>
#include <deque>
#include <string>

namespace tatarus::social {

// Bitmask of modalities actually present in a social observation event.
// Supports all 7 non-empty combinations of Text, Audio, and Vision.
enum SocialModality : std::uint8_t {
    ModalityNone   = 0U,
    ModalityText   = 1U << 0U,
    ModalityAudio  = 1U << 1U,
    ModalityVision = 1U << 2U,
};

enum class SocialTarget : std::uint8_t {
    Unknown = 0,
    Tatarus = 1,
    Speaker = 2,
    ThirdParty = 3,
    QuotedOrHypothetical = 4,
};

// Multiple categories may be plausible simultaneously so ambiguity (e.g., praise vs. irony)
// is preserved instead of collapsing prematurely to one label.
struct SocialMeaningWeights {
    double praise = 0.0;        // Anerkennung / Lob
    double support = 0.0;       // Unterstützung / Beruhigung
    double criticism = 0.0;     // Kritik / Vorwurf
    double warning = 0.0;       // Warnung / Drohung
    double humor = 0.0;         // Scherz / Humor / Ironie-Hinweis
    double unclear = 0.0;       // Unklar / mehrdeutig
    double clarification = 0.0; // Glaubwürdige Klärung / Entwarnung / Revision
};

// Validated multimodal social observation delivered from host / Omni model.
// The LLM never writes heart rate, blood pressure, or neurotransmitter values;
// it only supplies this structured social observation.
struct SocialObservation {
    std::uint64_t sessionId = 0;
    std::uint64_t conversationId = 0;
    std::uint64_t eventId = 0;
    std::uint8_t modalities = ModalityNone;

    // Two-stage timing of the same conversational event:
    //   true  = fast acoustic precursor (immediate orienting on sudden voice onset)
    //   false = full multimodal social appraisal (confirms, differentiates, or decays)
    bool isAcousticPrecursor = false;

    double capturedAtSimS = 0.0;
    double arrivedAtSimS = 0.0;

    // Partner impression (unknown values remain explicitly unknown via has* flags)
    bool hasPartnerArousal = false;
    double partnerArousal = 0.0;    // [0, 1]
    double arousalConfidence = 0.0; // [0, 1]

    bool hasPartnerValence = false;
    double partnerValence = 0.0;    // [-1, 1]
    double valenceConfidence = 0.0; // [0, 1]

    SocialMeaningWeights meaning;
    double meaningConfidence = 0.0; // [0, 1]

    SocialTarget target = SocialTarget::Unknown;
    double targetConfidence = 0.0;  // [0, 1]

    // Degree of cross-modal or semantic contradiction (e.g., positive words + harsh tone)
    double conflictScore = 0.0;     // [0, 1]
    bool goalRelevant = false;
    bool fromSelfVoice = false;     // Guard against self-TTS feedback loops
    std::uint64_t revisesEventId = 0;
};

// All time constants and gains are explicitly labeled as simulation parameters
// (not empirically calibrated clinical constants). Directions follow published
// affective neuroscience findings (see documentation).
struct SocialAppraisalConfig {
    bool enabled = true;

    // Time constants in simulation seconds (Simulationsparameter)
    double tauOrientingS = 14.0;     // Orienting stays visibly engaged across a conversational turn, then decays
    double tauThreatLoadS = 35.0;    // Slower decay so repeated criticism accumulates across turns
    double tauSafetyS = 28.0;        // Social safety & recovery window
    double tauPositiveValueS = 25.0; // Positive social value window

    // Appraisal gains (Simulationsparameter)
    double gainOrienting = 0.72;
    double gainThreat = 0.58;
    double gainSafety = 0.65;
    double gainPositiveValue = 0.65;
    double repeatEscalationGain = 0.30;
    double clarificationRevisionRate = 0.72;

    // Strictly bounded autonomic coupling limits (Simulationsparameter)
    double maxCentralThreatDrive = 0.28; // Bounded additive drive to NERVUS hypothalamus
    double maxCentralSafetyDrive = 0.22; // Bounded vagal recovery support in NERVUS ambiguus

    // Strictly bounded RobotMind coupling limits (Simulationsparameter)
    double maxNoveltyBoost = 0.32;       // Drives NA/ACh orienting without overriding vision/audio
    double maxRewardBoost = 0.24;        // Drives DA social value without inflating factual truth
};

struct SocialAppraisalState {
    bool available = true;
    bool enabled = true;
    std::uint64_t sessionId = 0;

    // Four core appraisal dimensions in [0, 1]
    double orienting = 0.0;     // Orientierung & Aufmerksamkeit
    double threatLoad = 0.0;    // Erwartete soziale Belastung
    double safety = 0.0;        // Soziale Sicherheit & Erholung
    double positiveValue = 0.0; // Positiver sozialer Wert

    // Bounded central outputs fed into NERVUS and RobotMind
    double centralThreatDrive = 0.0;
    double centralSafetyDrive = 0.0;
    double initiativeBias = 0.0; // Readiness to contribute / ask follow-ups
    double cautionBias = 0.0;    // Careful/hedged stance under threat or ambiguity

    // Event & deduplication accounting
    std::uint64_t lastEventId = 0;
    std::uint64_t processedEvents = 0;
    std::uint64_t ignoredDuplicates = 0;
    std::uint64_t ignoredStaleSession = 0;
    std::uint64_t ignoredSelfVoice = 0;
    std::uint64_t consecutiveNegativeTurns = 0;
    double lastConflictScore = 0.0;
};

class SocialAppraisalEngine {
public:
    explicit SocialAppraisalEngine(SocialAppraisalConfig config = {});

    void reset(std::uint64_t newSessionId);
    void setConfig(const SocialAppraisalConfig& config) noexcept;
    [[nodiscard]] const SocialAppraisalConfig& config() const noexcept { return config_; }

    // Submit a validated social observation. Returns true if applied, false if ignored
    // (disabled, duplicate event, stale session, self-voice, or invalid/empty).
    bool submitObservation(
        const SocialObservation& obs,
        double currentVisceralDistress,
        double currentSimTimeS);

    // Advance time-dependent decay and recompute bounded central autonomic drives.
    void step(double dtSeconds);

    [[nodiscard]] const SocialAppraisalState& state() const noexcept { return state_; }

private:
    struct EventKey {
        std::uint64_t eventId = 0;
        bool isPrecursor = false;
        friend bool operator==(const EventKey&, const EventKey&) = default;
    };

    SocialAppraisalConfig config_;
    SocialAppraisalState state_;
    std::deque<EventKey> seenEvents_;

    bool isDuplicate(std::uint64_t eventId, bool isPrecursor) const;
    void recordSeen(std::uint64_t eventId, bool isPrecursor);
    void updateDerivedOutputs() noexcept;
};

} // namespace tatarus::social
