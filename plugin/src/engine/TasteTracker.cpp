#include "TasteTracker.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>

#if ! defined (_WIN32)
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace semantifx::engine
{
namespace
{
int positionInChain (const ChainState& state, int slotIdx) noexcept
{
    const auto target = slots::slotAt (slotIdx);
    const auto& items = state.composition.items;
    for (std::size_t i = 0; i < items.size(); ++i)
        if (items[i] == target)
            return static_cast<int> (i);
    return -1;
}

std::filesystem::path resolvePreferencesPath()
{
    if (const char* envPath = std::getenv ("SEMANTIFX_PREFERENCES_PATH"); envPath != nullptr && envPath[0] != '\0')
        return std::filesystem::path (envPath);
    if (const char* envHome = std::getenv ("SEMANTIFX_HOME"); envHome != nullptr && envHome[0] != '\0')
        return std::filesystem::path (envHome) / "preferences.json";
    if (const char* home = std::getenv ("HOME"); home != nullptr && home[0] != '\0')
        return std::filesystem::path (home) / ".semantifx" / "preferences.json";
    return {};
}
}

TasteTracker::TasteTracker (TasteTrackerConfig config)
    : cfg (config)
{
}

void TasteTracker::reset() noexcept
{
    currentState = TasteTrackerState::Idle;
    trackedRequestId.clear();
    trackedCaptureId = 0;
    trackedFeedbackToken.clear();
    trackedTargetUrl.clear();
    trackedPrompt.clear();
    trackedMode = "shape";
    trackedExplore = false;
    previewArrivedMs = 0;
    acceptedAtMs = 0;
    lastEditAtMs = 0;
    postEditAudiblePlayMs = 0;
    userEditCount = 0;
}

void TasteTracker::onPreviewFinalArrived (const std::string& requestId,
                                          std::uint64_t captureId,
                                          const std::string& feedbackToken,
                                          const std::string& targetUrl,
                                          const std::string& prompt,
                                          const std::string& mode,
                                          bool explore,
                                          const ChainState& preSuggestionChain,
                                          const ChainState& suggestedChain,
                                          std::int64_t nowMs)
{
    currentState = TasteTrackerState::Previewing;
    trackedRequestId = requestId;
    trackedCaptureId = captureId;
    trackedFeedbackToken = feedbackToken;
    trackedTargetUrl = targetUrl;
    trackedPrompt = prompt;
    trackedMode = mode.empty() ? "shape" : mode;
    trackedExplore = explore;
    preSuggestion = preSuggestionChain;
    suggested = suggestedChain;
    current = suggestedChain;
    previewArrivedMs = nowMs;
    acceptedAtMs = 0;
    lastEditAtMs = 0;
    postEditAudiblePlayMs = 0;
    userEditCount = 0;
}

void TasteTracker::onPreviewAccepted (std::int64_t nowMs)
{
    if (currentState != TasteTrackerState::Previewing)
        return;
    currentState = TasteTrackerState::Tracking;
    acceptedAtMs = nowMs;
    lastEditAtMs = nowMs;
    postEditAudiblePlayMs = 0;
    userEditCount = 0;
    current = suggested;
}

std::optional<TasteEvent> TasteTracker::onPreviewRejected (std::int64_t nowMs)
{
    if (currentState != TasteTrackerState::Previewing)
        return std::nullopt;
    TasteEvent ev;
    ev.requestId = trackedRequestId;
    ev.captureId = trackedCaptureId;
    ev.feedbackToken = trackedFeedbackToken;
    ev.targetUrl = trackedTargetUrl;
    ev.prompt = trackedPrompt;
    ev.mode = trackedMode;
    ev.explore = trackedExplore;
    ev.suggestedChain = suggested;
    ev.settledChain = preSuggestion;
    ev.signalType = TasteSignalType::RejectedPreview;
    ev.dwellSeconds = static_cast<float> (std::max<std::int64_t> (0, nowMs - previewArrivedMs)) / 1000.0f;
    ev.editDeltaL2 = 0.0f;
    ev.timestampMs = nowMs;
    reset();
    return ev;
}

void TasteTracker::onEdit (const ChainState& newChain, EditOrigin origin, std::int64_t nowMs)
{
    if (currentState == TasteTrackerState::Idle)
        return;
    if (origin == EditOrigin::HostAutomation)
    {
        ++droppedSessions;
        reset();
        return;
    }
    if (currentState == TasteTrackerState::Previewing)
        onPreviewAccepted (nowMs);

    current = newChain;
    lastEditAtMs = nowMs;
    postEditAudiblePlayMs = 0;
    ++userEditCount;
}

std::optional<TasteEvent> TasteTracker::tryEmitTracking (TasteSignalType type, float delta, std::int64_t nowMs)
{
    if (! passesGuardrails (preSuggestion, suggested, current, cfg))
    {
        ++droppedSessions;
        reset();
        return std::nullopt;
    }
    TasteEvent ev;
    ev.requestId = trackedRequestId;
    ev.captureId = trackedCaptureId;
    ev.feedbackToken = trackedFeedbackToken;
    ev.targetUrl = trackedTargetUrl;
    ev.prompt = trackedPrompt;
    ev.mode = trackedMode;
    ev.explore = trackedExplore;
    ev.suggestedChain = suggested;
    ev.settledChain = current;
    ev.signalType = type;
    ev.dwellSeconds = static_cast<float> (std::max<std::int64_t> (0, nowMs - acceptedAtMs)) / 1000.0f;
    ev.editDeltaL2 = delta;
    ev.timestampMs = nowMs;
    reset();
    return ev;
}

std::optional<TasteEvent> TasteTracker::onAudioActivityTick (bool audioBlocksAdvanced,
                                                             bool wetSignalAboveFloor,
                                                             bool isAbDry,
                                                             bool isNonRealtime,
                                                             std::int64_t deltaMs,
                                                             std::int64_t nowMs)
{
    if (currentState != TasteTrackerState::Tracking)
        return std::nullopt;

    const std::int64_t clampedDt = std::clamp<std::int64_t> (deltaMs, 0, cfg.maxTickDeltaMs);
    if (audioBlocksAdvanced && wetSignalAboveFloor && ! isAbDry && ! isNonRealtime)
        postEditAudiblePlayMs += clampedDt;

    const std::int64_t quietMs = std::max<std::int64_t> (0, nowMs - lastEditAtMs);
    const float delta = computeEditDeltaL2 (suggested, current);

    if (userEditCount > 0)
    {
        if (quietMs >= cfg.dwellMs && postEditAudiblePlayMs >= cfg.minPostEditPlayMs)
        {
            if (delta <= cfg.minEditDeltaL2)
            {
                ++droppedSessions;
                reset();
                return std::nullopt;
            }
            return tryEmitTracking (TasteSignalType::SettledEdit, delta, nowMs);
        }
        return std::nullopt;
    }

    if (postEditAudiblePlayMs >= cfg.acceptedAsIsPlayMs && delta <= cfg.minEditDeltaL2)
        return tryEmitTracking (TasteSignalType::AcceptedAsIs, 0.0f, nowMs);

    return std::nullopt;
}

std::optional<TasteEvent> TasteTracker::onStateSaved (std::int64_t nowMs)
{
    if (currentState != TasteTrackerState::Tracking)
        return std::nullopt;

    const std::int64_t quietMs = std::max<std::int64_t> (0, nowMs - lastEditAtMs);
    if (userEditCount <= 0 || quietMs < cfg.saveFlushMinQuietMs || postEditAudiblePlayMs < cfg.minPostEditPlayMs)
        return std::nullopt;

    const float delta = computeEditDeltaL2 (suggested, current);
    if (delta <= cfg.minEditDeltaL2)
        return std::nullopt;

    return tryEmitTracking (TasteSignalType::SettledEdit, delta, nowMs);
}

std::optional<TasteEvent> TasteTracker::onNewPromptSubmitted (const std::string& newPrompt,
                                                              const std::string& newMode,
                                                              std::int64_t nowMs)
{
    if (currentState == TasteTrackerState::Previewing)
        return onPreviewRejected (nowMs);

    if (currentState != TasteTrackerState::Tracking)
        return std::nullopt;

    if (newMode == "refine")
    {
        reset();
        return std::nullopt;
    }

    const std::int64_t quietMs = std::max<std::int64_t> (0, nowMs - lastEditAtMs);
    const float delta = computeEditDeltaL2 (suggested, current);
    if (newPrompt != trackedPrompt
        && userEditCount > 0
        && delta > cfg.minEditDeltaL2
        && quietMs >= cfg.newPromptFlushMinQuietMs
        && postEditAudiblePlayMs >= cfg.minPostEditPlayMs)
    {
        return tryEmitTracking (TasteSignalType::SettledEdit, delta, nowMs);
    }

    reset();
    return std::nullopt;
}

float TasteTracker::normalizeParameterValue (float value, const protocol::ParameterSpec& spec) noexcept
{
    const float lo = spec.minimum;
    const float hi = spec.maximum;
    if (hi <= lo)
        return 0.0f;
    const float v = std::clamp (std::isfinite (value) ? value : spec.defaultValue, lo, hi);
    if (spec.logarithmic)
    {
        const double logLo = std::log (static_cast<double> (std::max (lo, 1.0e-9f)));
        const double logHi = std::log (static_cast<double> (std::max (hi, 1.0e-9f)));
        if (logHi <= logLo)
            return 0.0f;
        const double logV = std::log (static_cast<double> (std::max (v, 1.0e-9f)));
        return static_cast<float> (std::clamp ((logV - logLo) / (logHi - logLo), 0.0, 1.0));
    }
    return std::clamp ((v - lo) / (hi - lo), 0.0f, 1.0f);
}

float TasteTracker::computeEditDeltaL2 (const ChainState& a, const ChainState& b) noexcept
{
    double sumSq = 0.0;
    const double amtDiff = static_cast<double> (b.amount) - static_cast<double> (a.amount);
    sumSq += amtDiff * amtDiff;

    for (int slotIdx = 0; slotIdx < slots::kSlotCount; ++slotIdx)
    {
        const int posA = positionInChain (a, slotIdx);
        const int posB = positionInChain (b, slotIdx);
        const bool inA = posA >= 0;
        const bool inB = posB >= 0;
        if (! inA && ! inB)
            continue;
        if (inA != inB)
        {
            sumSq += 0.25;
            continue;
        }
        const auto sIdx = static_cast<std::size_t> (slotIdx);
        if (a.bypassed[sIdx] != b.bypassed[sIdx])
            sumSq += 0.16;
        if (posA != posB)
            sumSq += 0.0625;

        const auto slot = slots::slotAt (slotIdx);
        const auto& typeSpec = protocol::effectTypes[static_cast<std::size_t> (slot.typeIndex)];
        for (std::size_t p = 0; p < typeSpec.parameterCount; ++p)
        {
            const auto& pSpec = protocol::parameters[typeSpec.firstParameter + p];
            const double ua = static_cast<double> (normalizeParameterValue (a.params[sIdx][p], pSpec));
            const double ub = static_cast<double> (normalizeParameterValue (b.params[sIdx][p], pSpec));
            const double d = ub - ua;
            sumSq += d * d;
        }
    }
    return static_cast<float> (std::sqrt (std::max (0.0, sumSq)));
}

bool TasteTracker::passesGuardrails (const ChainState& preSuggestion,
                                     const ChainState& suggested,
                                     const ChainState& current,
                                     const TasteTrackerConfig& cfg) noexcept
{
    const std::size_t totalSlots = current.composition.items.size();
    if (totalSlots == 0)
        return false;
    if (current.amount < cfg.minGlobalAmount)
        return false;

    std::size_t bypassedCount = 0;
    std::array<int, protocol::kEffectTypeCount> curCounts {};
    int curActiveTotal = 0;
    for (const auto slot : current.composition.items)
    {
        const auto sIdx = static_cast<std::size_t> (slots::slotIndex (slot));
        if (current.bypassed[sIdx])
        {
            ++bypassedCount;
        }
        else if (slot.typeIndex >= 0 && slot.typeIndex < static_cast<int> (protocol::kEffectTypeCount))
        {
            ++curCounts[static_cast<std::size_t> (slot.typeIndex)];
            ++curActiveTotal;
        }
    }
    if (bypassedCount * 2u > totalSlots)
        return false;

    if (computeEditDeltaL2 (suggested, preSuggestion) > cfg.minEditDeltaL2
        && computeEditDeltaL2 (current, preSuggestion) <= cfg.minEditDeltaL2)
    {
        return false;
    }

    std::array<int, protocol::kEffectTypeCount> sugCounts {};
    int sugActiveTotal = 0;
    for (const auto slot : suggested.composition.items)
    {
        const auto sIdx = static_cast<std::size_t> (slots::slotIndex (slot));
        if (! suggested.bypassed[sIdx]
            && slot.typeIndex >= 0
            && slot.typeIndex < static_cast<int> (protocol::kEffectTypeCount))
        {
            ++sugCounts[static_cast<std::size_t> (slot.typeIndex)];
            ++sugActiveTotal;
        }
    }

    const int denom = std::max (sugActiveTotal, curActiveTotal);
    if (denom > 0)
    {
        int overlap = 0;
        for (std::size_t t = 0; t < protocol::kEffectTypeCount; ++t)
            overlap += std::min (sugCounts[t], curCounts[t]);
        const float replacedFrac = 1.0f - (static_cast<float> (overlap) / static_cast<float> (denom));
        if (replacedFrac > cfg.maxReplacedTypeFraction + 1.0e-5f)
            return false;
    }

    return true;
}

const char* TasteTracker::signalTypeName (TasteSignalType type) noexcept
{
    switch (type)
    {
        case TasteSignalType::SettledEdit: return "settled_edit";
        case TasteSignalType::AcceptedAsIs: return "accepted_as_is";
        case TasteSignalType::RejectedPreview: return "rejected_preview";
    }
    return "settled_edit";
}

std::string TasteTracker::serializeFeedbackJson (const TasteEvent& event)
{
    std::ostringstream os;
    os << "{"
       << "\"feedback_token\":\"" << EditorModel::escapeJsonString (event.feedbackToken) << "\","
       << "\"request_id\":\"" << EditorModel::escapeJsonString (event.requestId) << "\","
       << "\"capture_id\":\"" << event.captureId << "\","
       << "\"prompt\":\"" << EditorModel::escapeJsonString (event.prompt) << "\","
       << "\"mode\":\"" << EditorModel::escapeJsonString (event.mode) << "\","
       << "\"explore\":" << (event.explore ? "true" : "false") << ","
       << "\"suggested_chain\":" << EditorModel::serializeChainJson (event.suggestedChain) << ","
       << "\"settled_chain\":" << EditorModel::serializeChainJson (event.settledChain) << ","
       << "\"signal_type\":\"" << signalTypeName (event.signalType) << "\","
       << "\"dwell_s\":" << (std::isfinite (event.dwellSeconds) ? event.dwellSeconds : 0.0f) << ","
       << "\"edit_delta_l2\":" << (std::isfinite (event.editDeltaL2) ? event.editDeltaL2 : 0.0f)
       << "}";
    return os.str();
}

bool TasteTracker::isLoopbackUrl (std::string_view url) noexcept
{
    std::string s (url);
    while (! s.empty() && std::isspace (static_cast<unsigned char> (s.front())))
        s.erase (s.begin());
    while (! s.empty() && std::isspace (static_cast<unsigned char> (s.back())))
        s.pop_back();
    for (char& ch : s)
        ch = static_cast<char> (std::tolower (static_cast<unsigned char> (ch)));
    if (s.rfind ("http://", 0) == 0)
        s.erase (0, 7);
    else if (s.rfind ("https://", 0) == 0)
        s.erase (0, 8);
    else if (s.rfind ("ws://", 0) == 0)
        s.erase (0, 5);
    else if (s.rfind ("wss://", 0) == 0)
        s.erase (0, 6);

    const auto slash = s.find ('/');
    if (slash != std::string::npos)
        s.resize (slash);

    if (s.rfind ("[::1]", 0) == 0)
        return s.size() == 5 || s[5] == ':';

    const auto colon = s.find (':');
    const std::string host = (colon != std::string::npos) ? s.substr (0, colon) : s;
    return host == "127.0.0.1" || host == "localhost" || host == "::1";
}

bool TasteTracker::loadGlobalTasteLoggingEnabled()
{
    const auto path = resolvePreferencesPath();
    if (path.empty() || ! std::filesystem::exists (path))
        return true;
    std::ifstream ifs (path);
    if (! ifs.is_open())
        return true;
    std::ostringstream ss;
    ss << ifs.rdbuf();
    try
    {
        const auto root = json::parse (ss.str());
        if (root.isObject() && root.contains ("taste_logging_enabled") && root.at ("taste_logging_enabled").isBool())
            return root.at ("taste_logging_enabled").asBool();
    }
    catch (const std::exception&)
    {
    }
    return true;
}

bool TasteTracker::saveGlobalTasteLoggingEnabled (bool enabled)
{
    const auto path = resolvePreferencesPath();
    if (path.empty())
        return false;
    std::error_code ec;
    std::filesystem::create_directories (path.parent_path(), ec);
    if (ec)
        return false;

    const auto tmpPath = path.parent_path() / ("preferences.tmp." + std::to_string (
#if ! defined (_WIN32)
        static_cast<long> (::getpid())
#else
        0L
#endif
    ));
    {
        std::ofstream ofs (tmpPath, std::ios::trunc);
        if (! ofs.is_open())
            return false;
        ofs << "{\"taste_logging_enabled\":" << (enabled ? "true" : "false") << "}\n";
    }
#if ! defined (_WIN32)
    ::chmod (tmpPath.c_str(), 0600);
#endif
    std::filesystem::rename (tmpPath, path, ec);
    if (ec)
        return false;
#if ! defined (_WIN32)
    ::chmod (path.c_str(), 0600);
#endif
    return true;
}
}
