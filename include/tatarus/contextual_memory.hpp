#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace tatarus::cortex {

enum class KnowledgeState : std::uint8_t {
    ValidApplicable,
    ValidSuspended,
    InsufficientlyVerified,
    Disproven,
};

enum class RevisionEvent : std::uint8_t {
    Updated,
    RegimeChanged,
    ReactivationProposed,
    Reactivated,
    ReactivationRejected,
};

struct ContextualMemoryConfig {
    bool enabled = true;
    bool reactivationEnabled = true;
    // This gate can only permit a bounded autonomy probe. It never grants
    // motor, file, network, or other host authority.
    bool autonomyGateEnabled = true;
    double maximumOutcomeCost = 1.0;
    double maximumVisceralDistress = 0.85;
    double temporalDecay = 0.94;
    std::size_t activeWindow = 32;
    std::size_t recentWindow = 4;
    std::size_t minimumRegimeSamples = 12;
    double regimeChangeThreshold = 0.65;
    double archiveMatchThreshold = 0.25;
    double contextMatchThreshold = 0.90;
    std::size_t reactivationValidationSamples = 4;
    double validationSuccessThreshold = 0.75;
    std::size_t maximumEpisodes = 128;
};

struct ContextualObservation {
    std::string competence;
    std::vector<double> context;
    double prediction = 0.5;
    bool successful = false;
    std::uint64_t step = 0;
};

struct ContextualMemoryStatus {
    KnowledgeState state = KnowledgeState::InsufficientlyVerified;
    RevisionEvent event = RevisionEvent::Updated;
    double forecast = 0.5;
    double recentError = 0.0;
    std::size_t activeSamples = 0;
    std::size_t archivedEpisodes = 0;
    std::size_t validationSamples = 0;
};

class AdaptiveContextualMemory {
public:
    explicit AdaptiveContextualMemory(ContextualMemoryConfig config = {});
    ~AdaptiveContextualMemory();
    AdaptiveContextualMemory(const AdaptiveContextualMemory&) = delete;
    AdaptiveContextualMemory& operator=(const AdaptiveContextualMemory&) = delete;
    AdaptiveContextualMemory(AdaptiveContextualMemory&&) noexcept;
    AdaptiveContextualMemory& operator=(AdaptiveContextualMemory&&) noexcept;

    [[nodiscard]] ContextualMemoryStatus observe(const ContextualObservation& observation);
    [[nodiscard]] ContextualMemoryStatus status(const std::string& competence) const;
    // Read-only context-sensitive view. A competence that is currently valid
    // is suspended for this decision when the supplied context is dissimilar.
    [[nodiscard]] ContextualMemoryStatus status(
        const std::string& competence, const std::vector<double>& context) const;
    void markDisproven(const std::string& competence);
    void saveState(const std::filesystem::path& path) const;
    void loadState(const std::filesystem::path& path);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

[[nodiscard]] const char* toString(KnowledgeState value) noexcept;
[[nodiscard]] const char* toString(RevisionEvent value) noexcept;

} // namespace tatarus::cortex
