#pragma once

#include "EditorModel.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace semantifx::engine
{
enum class TasteSignalType : std::uint8_t
{
    SettledEdit = 0,
    AcceptedAsIs = 1,
    RejectedPreview = 2,
};

enum class EditOrigin : std::uint8_t
{
    User = 0,
    HostAutomation = 1,
};

enum class TasteTrackerState : std::uint8_t
{
    Idle = 0,
    Previewing = 1,
    Tracking = 2,
};

struct TasteTrackerConfig
{
    float minEditDeltaL2 { 0.03f };
    std::int64_t dwellMs { 20000 };
    std::int64_t minPostEditPlayMs { 3000 };
    std::int64_t acceptedAsIsPlayMs { 20000 };
    std::int64_t saveFlushMinQuietMs { 8000 };
    std::int64_t newPromptFlushMinQuietMs { 5000 };
    std::int64_t maxTickDeltaMs { 100 };
    float minGlobalAmount { 0.05f };
    float maxReplacedTypeFraction { 0.50f };
};

struct TasteEvent
{
    std::string requestId;
    std::uint64_t captureId {};
    std::string feedbackToken;
    std::string targetUrl;
    std::string prompt;
    std::string mode { "shape" };
    bool explore { false };
    ChainState suggestedChain;
    ChainState settledChain;
    TasteSignalType signalType { TasteSignalType::SettledEdit };
    float dwellSeconds { 0.0f };
    float editDeltaL2 { 0.0f };
    std::int64_t timestampMs {};
};

class TasteTracker final
{
public:
    explicit TasteTracker (TasteTrackerConfig config = {});

    TasteTrackerState state() const noexcept { return currentState; }
    std::uint64_t droppedCount() const noexcept { return droppedSessions; }
    std::int64_t postEditPlayMs() const noexcept { return postEditAudiblePlayMs; }
    int editCount() const noexcept { return userEditCount; }

    void reset() noexcept;

    void onPreviewFinalArrived (const std::string& requestId,
                                std::uint64_t captureId,
                                const std::string& feedbackToken,
                                const std::string& targetUrl,
                                const std::string& prompt,
                                const std::string& mode,
                                bool explore,
                                const ChainState& preSuggestionChain,
                                const ChainState& suggestedChain,
                                std::int64_t nowMs);

    void onPreviewAccepted (std::int64_t nowMs);

    std::optional<TasteEvent> onPreviewRejected (std::int64_t nowMs);

    void onEdit (const ChainState& newChain, EditOrigin origin, std::int64_t nowMs);

    std::optional<TasteEvent> onAudioActivityTick (bool audioBlocksAdvanced,
                                                   bool wetSignalAboveFloor,
                                                   bool isAbDry,
                                                   bool isNonRealtime,
                                                   std::int64_t deltaMs,
                                                   std::int64_t nowMs);

    std::optional<TasteEvent> onStateSaved (std::int64_t nowMs);

    std::optional<TasteEvent> onNewPromptSubmitted (const std::string& newPrompt,
                                                    const std::string& newMode,
                                                    std::int64_t nowMs);

    static float normalizeParameterValue (float value, const protocol::ParameterSpec& spec) noexcept;
    static float computeEditDeltaL2 (const ChainState& a, const ChainState& b) noexcept;
    static bool passesGuardrails (const ChainState& preSuggestion,
                                  const ChainState& suggested,
                                  const ChainState& current,
                                  const TasteTrackerConfig& cfg) noexcept;
    static const char* signalTypeName (TasteSignalType type) noexcept;
    static std::string serializeFeedbackJson (const TasteEvent& event);
    static bool isLoopbackUrl (std::string_view url) noexcept;

    static bool loadGlobalTasteLoggingEnabled();
    static bool saveGlobalTasteLoggingEnabled (bool enabled);

private:
    std::optional<TasteEvent> tryEmitTracking (TasteSignalType type, float delta, std::int64_t nowMs);

    TasteTrackerConfig cfg;
    TasteTrackerState currentState { TasteTrackerState::Idle };

    std::string trackedRequestId;
    std::uint64_t trackedCaptureId {};
    std::string trackedFeedbackToken;
    std::string trackedTargetUrl;
    std::string trackedPrompt;
    std::string trackedMode { "shape" };
    bool trackedExplore { false };

    ChainState preSuggestion;
    ChainState suggested;
    ChainState current;

    std::int64_t previewArrivedMs {};
    std::int64_t acceptedAtMs {};
    std::int64_t lastEditAtMs {};
    std::int64_t postEditAudiblePlayMs {};
    int userEditCount {};
    std::uint64_t droppedSessions {};
};
}
