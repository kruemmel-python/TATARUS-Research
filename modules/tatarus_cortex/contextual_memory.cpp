#include "tatarus/contextual_memory.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <system_error>

namespace tatarus::cortex {
namespace {

struct Sample { bool success = false; double loss = 0.0; std::uint64_t step = 0; };
struct Episode { std::vector<Sample> samples; std::vector<double> context; };
struct Memory {
    KnowledgeState state = KnowledgeState::InsufficientlyVerified;
    std::deque<Sample> active;
    std::vector<Episode> archive;
    std::vector<double> context;
    std::size_t fresh = 0;
    std::size_t validationSamples = 0;
    std::size_t validationSuccesses = 0;
    std::size_t candidate = std::numeric_limits<std::size_t>::max();
    RevisionEvent lastEvent = RevisionEvent::Updated;
};

double estimate(const auto& samples, double decay) {
    double weighted = 0.5;
    double weights = 1.0;
    double weight = 1.0;
    for (auto it = samples.rbegin(); it != samples.rend(); ++it) {
        weighted += weight * (it->success ? 1.0 : 0.0);
        weights += weight;
        weight *= decay;
    }
    return weighted / weights;
}

double meanRecent(const std::deque<Sample>& samples, std::size_t count) {
    const auto first = samples.end() - static_cast<std::ptrdiff_t>(count);
    return std::accumulate(first, samples.end(), 0.0,
        [](double sum, const Sample& sample) { return sum + (sample.success ? 1.0 : 0.0); })
        / static_cast<double>(count);
}

double contextSimilarity(const std::vector<double>& left, const std::vector<double>& right) {
    if (left.empty() || left.size() != right.size()) return 0.0;
    double dot = 0.0, leftNorm = 0.0, rightNorm = 0.0;
    for (std::size_t i = 0; i < left.size(); ++i) {
        dot += left[i] * right[i]; leftNorm += left[i] * left[i]; rightNorm += right[i] * right[i];
    }
    if (leftNorm == 0.0 || rightNorm == 0.0) return left == right ? 1.0 : 0.0;
    return std::clamp(dot / std::sqrt(leftNorm * rightNorm), -1.0, 1.0);
}

template<class T> void write(std::ostream& out, const T& value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(value));
}
template<class T> void read(std::istream& in, T& value) {
    in.read(reinterpret_cast<char*>(&value), sizeof(value));
    if (!in) throw std::runtime_error("truncated TACMR state");
}
void writeString(std::ostream& out, const std::string& value) {
    const std::uint64_t size = value.size(); write(out, size); out.write(value.data(), static_cast<std::streamsize>(size));
}
std::string readString(std::istream& in, std::uint64_t maximum) {
    std::uint64_t size = 0; read(in, size);
    if (size > maximum) throw std::runtime_error("implausible TACMR string length");
    std::string value(static_cast<std::size_t>(size), '\0');
    in.read(value.data(), static_cast<std::streamsize>(size));
    if (!in) throw std::runtime_error("truncated TACMR string");
    return value;
}
}

class AdaptiveContextualMemory::Impl {
public:
    explicit Impl(ContextualMemoryConfig value) : config(value) {
        const auto unit = [](double value) { return std::isfinite(value) && value >= 0.0 && value <= 1.0; };
        if (!unit(config.maximumOutcomeCost) || !unit(config.maximumVisceralDistress)
            || !unit(config.temporalDecay) || config.temporalDecay == 0.0
            || !unit(config.regimeChangeThreshold) || !unit(config.archiveMatchThreshold)
            || !unit(config.contextMatchThreshold) || !unit(config.validationSuccessThreshold)
            || config.activeWindow < 2U || config.recentWindow == 0U
            || config.recentWindow >= config.activeWindow
            || config.minimumRegimeSamples <= config.recentWindow
            || config.reactivationValidationSamples == 0U || config.maximumEpisodes == 0U) {
            throw std::invalid_argument("invalid TACMR configuration");
        }
    }

    ContextualMemoryStatus observe(const ContextualObservation& input) {
        if (input.competence.empty() || !std::isfinite(input.prediction)
            || input.prediction < 0.0 || input.prediction > 1.0
            || std::any_of(input.context.begin(), input.context.end(), [](double v) { return !std::isfinite(v); })) {
            throw std::invalid_argument("invalid TACMR observation");
        }
        std::scoped_lock lock(mutex);
        auto& memory = memories[input.competence];
        if (!config.enabled) return makeStatus(memory);
        const auto departingContext = memory.context;
        const Sample sample{input.successful, std::pow(input.prediction - (input.successful ? 1.0 : 0.0), 2.0), input.step};
        memory.active.push_back(sample);
        while (memory.active.size() > config.activeWindow) memory.active.pop_front();
        memory.context = input.context;
        ++memory.fresh;
        memory.lastEvent = RevisionEvent::Updated;

        if (memory.candidate != std::numeric_limits<std::size_t>::max()) {
            ++memory.validationSamples;
            if (input.successful) ++memory.validationSuccesses;
            if (memory.validationSamples >= config.reactivationValidationSamples) {
                const double rate = static_cast<double>(memory.validationSuccesses) / static_cast<double>(memory.validationSamples);
                if (rate >= config.validationSuccessThreshold) {
                    const auto episode = memory.archive[memory.candidate];
                    memory.active.clear();
                    const auto start = episode.samples.size() > config.minimumRegimeSamples
                        ? episode.samples.size() - config.minimumRegimeSamples : 0U;
                    memory.active.insert(memory.active.end(), episode.samples.begin() + static_cast<std::ptrdiff_t>(start), episode.samples.end());
                    memory.active.push_back(sample);
                    while (memory.active.size() > config.activeWindow) memory.active.pop_front();
                    memory.state = KnowledgeState::ValidApplicable;
                    memory.lastEvent = RevisionEvent::Reactivated;
                } else {
                    memory.state = KnowledgeState::InsufficientlyVerified;
                    memory.lastEvent = RevisionEvent::ReactivationRejected;
                }
                memory.candidate = std::numeric_limits<std::size_t>::max();
                memory.validationSamples = 0; memory.validationSuccesses = 0;
            }
            return makeStatus(memory);
        }

        if (memory.fresh >= config.minimumRegimeSamples && memory.active.size() > config.recentWindow) {
            const std::vector<Sample> older(memory.active.begin(), memory.active.end() - static_cast<std::ptrdiff_t>(config.recentWindow));
            const double recent = meanRecent(memory.active, config.recentWindow);
            if (std::abs(estimate(older, config.temporalDecay) - recent) >= config.regimeChangeThreshold) {
                if (memory.archive.size() == config.maximumEpisodes) memory.archive.erase(memory.archive.begin());
                std::size_t best = std::numeric_limits<std::size_t>::max();
                double bestDistance = std::numeric_limits<double>::infinity();
                for (std::size_t i = 0; config.reactivationEnabled && i < memory.archive.size(); ++i) {
                    if (contextSimilarity(memory.archive[i].context, input.context) < config.contextMatchThreshold) continue;
                    const double distance = std::abs(estimate(memory.archive[i].samples, config.temporalDecay) - recent);
                    if (distance < bestDistance) { bestDistance = distance; best = i; }
                }
                memory.archive.push_back(Episode{older, departingContext});
                memory.active.erase(memory.active.begin(), memory.active.end() - static_cast<std::ptrdiff_t>(config.recentWindow));
                memory.fresh = config.recentWindow;
                memory.state = KnowledgeState::ValidSuspended;
                memory.lastEvent = RevisionEvent::RegimeChanged;
                if (best != std::numeric_limits<std::size_t>::max() && bestDistance <= config.archiveMatchThreshold) {
                    memory.candidate = best;
                    memory.state = KnowledgeState::InsufficientlyVerified;
                    memory.lastEvent = RevisionEvent::ReactivationProposed;
                }
            }
        }
        if (memory.state == KnowledgeState::InsufficientlyVerified
            && memory.active.size() >= config.minimumRegimeSamples) {
            memory.state = KnowledgeState::ValidApplicable;
        }
        return makeStatus(memory);
    }

    ContextualMemoryStatus status(const std::string& key) const {
        std::scoped_lock lock(mutex);
        const auto it = memories.find(key);
        return it == memories.end() ? ContextualMemoryStatus{} : makeStatus(it->second);
    }
    ContextualMemoryStatus status(const std::string& key, const std::vector<double>& context) const {
        if (std::any_of(context.begin(), context.end(), [](double value) { return !std::isfinite(value); })) {
            throw std::invalid_argument("invalid TACMR context query");
        }
        std::scoped_lock lock(mutex);
        const auto it = memories.find(key);
        if (it == memories.end()) return ContextualMemoryStatus{};
        auto result = makeStatus(it->second);
        if (result.state == KnowledgeState::ValidApplicable
            && contextSimilarity(it->second.context, context) < config.contextMatchThreshold) {
            result.state = KnowledgeState::ValidSuspended;
        }
        return result;
    }
    void markDisproven(const std::string& key) { std::scoped_lock lock(mutex); memories[key].state = KnowledgeState::Disproven; }

    ContextualMemoryStatus makeStatus(const Memory& memory) const {
        ContextualMemoryStatus out;
        out.state = memory.state; out.event = memory.lastEvent;
        out.forecast = estimate(memory.active, config.temporalDecay);
        const std::size_t count = std::min(config.recentWindow, memory.active.size());
        if (count != 0U) {
            const auto first = memory.active.end() - static_cast<std::ptrdiff_t>(count);
            out.recentError = std::accumulate(first, memory.active.end(), 0.0,
                [](double sum, const Sample& sample) { return sum + sample.loss; }) / static_cast<double>(count);
        }
        out.activeSamples = memory.active.size(); out.archivedEpisodes = memory.archive.size();
        out.validationSamples = memory.validationSamples;
        return out;
    }

    void save(const std::filesystem::path& path) const {
        std::scoped_lock lock(mutex);
        const auto parent = path.parent_path(); if (!parent.empty()) std::filesystem::create_directories(parent);
        const auto temporary = path.string() + ".tmp";
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("cannot create TACMR state");
        constexpr std::array<char, 8> magic{'T','A','C','M','R','0','0','1'}; out.write(magic.data(), magic.size());
        const std::uint64_t count = memories.size(); write(out, count);
        for (const auto& [key, memory] : memories) {
            writeString(out, key); write(out, memory.state); write(out, memory.fresh);
            write(out, memory.validationSamples); write(out, memory.validationSuccesses);
            write(out, memory.candidate); write(out, memory.lastEvent);
            const auto writeSamples = [&out](const auto& samples) { const std::uint64_t n = samples.size(); write(out, n); for (const auto& s : samples) { write(out, s.success); write(out, s.loss); write(out, s.step); } };
            const auto writeContext = [&out](const auto& context) { const std::uint64_t n = context.size(); write(out, n); for (double v : context) write(out, v); };
            writeSamples(memory.active); writeContext(memory.context);
            const std::uint64_t episodes = memory.archive.size(); write(out, episodes);
            for (const auto& episode : memory.archive) { writeSamples(episode.samples); writeContext(episode.context); }
        }
        out.close(); if (!out) throw std::runtime_error("failed to write TACMR state");
        std::error_code error; std::filesystem::remove(path, error); error.clear(); std::filesystem::rename(temporary, path, error);
        if (error) { std::filesystem::remove(temporary); throw std::runtime_error("failed to commit TACMR state"); }
    }

    void load(const std::filesystem::path& path) {
        std::ifstream in(path, std::ios::binary); if (!in) throw std::runtime_error("cannot open TACMR state");
        std::array<char, 8> magic{}; in.read(magic.data(), magic.size());
        constexpr std::array<char, 8> expected{'T','A','C','M','R','0','0','1'};
        if (!in || magic != expected) throw std::runtime_error("unknown TACMR state format");
        std::uint64_t count = 0; read(in, count); if (count > 100'000U) throw std::runtime_error("implausible TACMR competence count");
        std::map<std::string, Memory> loaded;
        const auto readSamples = [&in, this]() { std::uint64_t n = 0; read(in, n); if (n > config.activeWindow) throw std::runtime_error("implausible TACMR sample count"); std::vector<Sample> values(static_cast<std::size_t>(n)); for (auto& s : values) { read(in, s.success); read(in, s.loss); read(in, s.step); if (!std::isfinite(s.loss) || s.loss < 0.0 || s.loss > 1.0) throw std::runtime_error("invalid TACMR loss value"); } return values; };
        const auto readContext = [&in]() { std::uint64_t n = 0; read(in, n); if (n > 4096U) throw std::runtime_error("implausible TACMR context size"); std::vector<double> values(static_cast<std::size_t>(n)); for (double& v : values) { read(in, v); if (!std::isfinite(v)) throw std::runtime_error("invalid TACMR context value"); } return values; };
        for (std::uint64_t i = 0; i < count; ++i) {
            const auto key = readString(in, 4096U); Memory memory; read(in, memory.state); read(in, memory.fresh);
            if (memory.state > KnowledgeState::Disproven) throw std::runtime_error("invalid TACMR knowledge state");
            read(in, memory.validationSamples); read(in, memory.validationSuccesses);
            read(in, memory.candidate); read(in, memory.lastEvent);
            if (memory.lastEvent > RevisionEvent::ReactivationRejected
                || memory.validationSamples > config.reactivationValidationSamples
                || memory.validationSuccesses > memory.validationSamples) {
                throw std::runtime_error("invalid TACMR validation state");
            }
            const auto active = readSamples(); memory.active.assign(active.begin(), active.end()); memory.context = readContext();
            std::uint64_t episodes = 0; read(in, episodes); if (episodes > config.maximumEpisodes) throw std::runtime_error("TACMR archive exceeds configured bound");
            for (std::uint64_t j = 0; j < episodes; ++j) memory.archive.push_back(Episode{readSamples(), readContext()});
            if (memory.candidate != std::numeric_limits<std::size_t>::max()
                && memory.candidate >= memory.archive.size()) {
                throw std::runtime_error("invalid TACMR archive candidate");
            }
            loaded.emplace(key, std::move(memory));
        }
        if (in.peek() != std::char_traits<char>::eof()) throw std::runtime_error("trailing TACMR state data");
        std::scoped_lock lock(mutex); memories = std::move(loaded);
    }

    ContextualMemoryConfig config; mutable std::mutex mutex; std::map<std::string, Memory> memories;
};

AdaptiveContextualMemory::AdaptiveContextualMemory(ContextualMemoryConfig config) : impl_(std::make_unique<Impl>(config)) {}
AdaptiveContextualMemory::~AdaptiveContextualMemory() = default;
AdaptiveContextualMemory::AdaptiveContextualMemory(AdaptiveContextualMemory&&) noexcept = default;
AdaptiveContextualMemory& AdaptiveContextualMemory::operator=(AdaptiveContextualMemory&&) noexcept = default;
ContextualMemoryStatus AdaptiveContextualMemory::observe(const ContextualObservation& value) { return impl_->observe(value); }
ContextualMemoryStatus AdaptiveContextualMemory::status(const std::string& key) const { return impl_->status(key); }
ContextualMemoryStatus AdaptiveContextualMemory::status(
    const std::string& key, const std::vector<double>& context) const {
    return impl_->status(key, context);
}
void AdaptiveContextualMemory::markDisproven(const std::string& key) { impl_->markDisproven(key); }
void AdaptiveContextualMemory::saveState(const std::filesystem::path& path) const { impl_->save(path); }
void AdaptiveContextualMemory::loadState(const std::filesystem::path& path) { impl_->load(path); }
const char* toString(KnowledgeState value) noexcept { switch (value) { case KnowledgeState::ValidApplicable: return "VALID_APPLICABLE"; case KnowledgeState::ValidSuspended: return "VALID_SUSPENDED"; case KnowledgeState::InsufficientlyVerified: return "INSUFFICIENTLY_VERIFIED"; case KnowledgeState::Disproven: return "DISPROVEN"; } return "INSUFFICIENTLY_VERIFIED"; }
const char* toString(RevisionEvent value) noexcept { switch (value) { case RevisionEvent::Updated: return "UPDATED"; case RevisionEvent::RegimeChanged: return "REGIME_CHANGED"; case RevisionEvent::ReactivationProposed: return "REACTIVATION_PROPOSED"; case RevisionEvent::Reactivated: return "REACTIVATED"; case RevisionEvent::ReactivationRejected: return "REACTIVATION_REJECTED"; } return "UPDATED"; }
} // namespace tatarus::cortex
