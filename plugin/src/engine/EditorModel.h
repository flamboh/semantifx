#pragma once

#include "../SlotPool.h"
#include "../generated/EffectParameters.h"
#include "MiniJson.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace semantifx::engine
{
struct ChainState
{
    static constexpr std::size_t kMaxParamsPerSlot = 18u;

    slots::Composition composition;
    std::array<std::array<float, kMaxParamsPerSlot>, slots::kSlotCount> params {};
    std::array<bool, slots::kSlotCount> bypassed {};
    float amount { 1.0f };
    float abMakeupDb { 0.0f };

    static ChainState makeDefault() noexcept;
    bool operator== (const ChainState& other) const noexcept;
    bool operator!= (const ChainState& other) const noexcept { return ! (*this == other); }
};

struct PreviewMeta
{
    std::string prompt;
    std::string mode { "shape" };
    std::string engineBadge { "Local" };
    std::string engineerNote;
    std::string qwenIntent;
    std::string source;
    std::string feedbackToken;
    bool acceptedOptimization { false };
    bool qwenUsed { false };
    bool isFinal { false };
    float abMakeupDb { 0.0f };
    float analyzedWindowStartS { 0.0f };
    float analyzedWindowEndS { 0.0f };
    float previewLatencyMs { 0.0f };
    float latencyMs { 0.0f };
    float fxClapCos { 0.0f };
    float vanillaClapCos { 0.0f };
    float ensembleScore { 0.0f };
};

struct HistoryEntry
{
    std::uint64_t id {};
    std::string prompt;
    std::string mode { "shape" };
    std::string engineBadge { "Local" };
    std::int64_t timestampMs {};
    ChainState chain;
    std::string engineerNote;
    std::string qwenIntent;
    float abMakeupDb { 0.0f };
    float analyzedWindowStartS { 0.0f };
    float analyzedWindowEndS { 0.0f };
    bool edited { false };
};

struct ActiveRequest
{
    std::uint64_t attemptId {};
    std::string requestId;
    std::uint64_t captureId {};
    std::uint64_t baseRevision {};
    std::string prompt;
    std::string mode { "shape" };
    std::string engineBadge { "Local" };
    ChainState baseChain;
    bool active { false };
    bool hasPreview { false };
    std::string stage;
    int progressStep {};
    int progressTotal {};
    float progressFraction { 0.0f };
    float progressScore { 0.0f };
};

enum class EngineMode : std::uint8_t
{
    Local = 0,
    Server = 1,
};

enum class EngineStatus : std::uint8_t
{
    Ready = 0,
    Loading = 1,
    Connecting = 2,
    Queued = 3,
    FallbackActive = 4,
    Offline = 5,
    Error = 6,
};

struct ParsedAnalyzeResponse
{
    bool valid { false };
    std::string error;
    std::string requestId;
    std::uint64_t captureId {};
    std::uint64_t baseRevision {};
    ChainState chain;
    PreviewMeta meta;
};

class EditorModel final
{
public:
    static constexpr std::size_t kMaxUndoDepth = 32u;
    static constexpr std::size_t kMaxHistoryEntries = 16u;
    static constexpr std::size_t kMaxLatencySamples = 20u;

    EditorModel();

    const ChainState& committedState() const noexcept { return committed; }
    const std::optional<ChainState>& previewState() const noexcept { return preview; }
    const ChainState& audibleState() const noexcept { return preview.has_value() ? *preview : committed; }
    bool isPreviewActive() const noexcept { return preview.has_value(); }
    const PreviewMeta& getPreviewMeta() const noexcept { return previewMeta; }
    const ActiveRequest& getActiveRequest() const noexcept { return activeRequest; }

    std::uint64_t getRevision() const noexcept { return currentRevision; }
    int getSelectedSlotIndex() const noexcept { return selectedSlotIndex; }
    void setSelectedSlotIndex (int slotIndex) noexcept { selectedSlotIndex = slotIndex; }

    ActiveRequest beginRequest (const std::string& prompt,
                                const std::string& mode,
                                std::uint64_t captureId,
                                const std::string& engineBadge);

    bool acceptStage (std::uint64_t attemptId, const std::string& requestId, const std::string& stage);
    bool acceptProgress (std::uint64_t attemptId, const std::string& requestId,
                         int step, int totalSteps, float fraction, float score);
    bool acceptPreview (std::uint64_t attemptId, const std::string& requestId,
                        std::uint64_t captureId, std::uint64_t baseRevision,
                        const ChainState& chain, const PreviewMeta& meta);
    bool acceptFinal (std::uint64_t attemptId, const std::string& requestId,
                      std::uint64_t captureId, std::uint64_t baseRevision,
                      const ChainState& chain, const PreviewMeta& meta,
                      std::int64_t timestampMs = 0);
    bool acceptError (std::uint64_t attemptId, const std::string& requestId, const std::string& error);
    void cancelRequest();

    bool commitPreview();
    bool discardPreview();

    void beginEditGesture();
    void endEditGesture();
    bool setSlotParameter (int slotIndex, int paramIndex, float value, bool pushUndo = true);
    bool setAmount (float value, bool pushUndo = true);
    std::optional<slots::Slot> addSlot (int typeIndex);
    bool removeSlot (int slotIndex);
    bool moveSlot (int fromIndex, int toIndex);
    bool toggleSlotBypass (int slotIndex);
    bool revertSlotToCommitted (int slotIndex);
    void clearChain();

    bool canUndo() const noexcept { return ! undoStack.empty(); }
    bool canRedo() const noexcept { return ! redoStack.empty(); }
    std::size_t undoDepth() const noexcept { return undoStack.size(); }
    std::size_t redoDepth() const noexcept { return redoStack.size(); }
    bool undo();
    bool redo();

    const std::vector<HistoryEntry>& getHistory() const noexcept { return history; }
    bool recallHistoryEntry (std::size_t index);
    void setHistory (std::vector<HistoryEntry> entries);

    void loadRestoredState (const ChainState& restored);

    EngineMode getEngineMode() const noexcept { return engineMode; }
    void setEngineMode (EngineMode mode) noexcept { engineMode = mode; }

    const std::string& getServerUrl() const noexcept { return serverUrl; }
    void setServerUrl (const std::string& url) { serverUrl = url; }

    const std::string& getLocalUrl() const noexcept { return localUrl; }
    void setLocalUrl (const std::string& url) { localUrl = url; }

    bool getUploadConsent() const noexcept { return uploadConsent; }
    void setUploadConsent (bool consent) noexcept { uploadConsent = consent; }

    bool getFallbackToLocal() const noexcept { return fallbackToLocal; }
    void setFallbackToLocal (bool fallback) noexcept { fallbackToLocal = fallback; }

    EngineStatus getEngineStatus() const noexcept { return engineStatus; }
    void setEngineStatus (EngineStatus status, const std::string& detail = {});
    const std::string& getStatusDetail() const noexcept { return statusDetail; }
    const std::string& getLastError() const noexcept { return lastError; }
    void clearError() { lastError.clear(); }

    const std::vector<float>& getLatencyHistoryMs() const noexcept { return latencyHistoryMs; }
    void recordLatencyMs (float latencyMs);

    static std::string escapeJsonString (std::string_view s);
    static std::string serializeChainJson (const ChainState& state);
    static std::string buildAnalyzeRequestJson (const ActiveRequest& req,
                                                const std::string& audioB64,
                                                int sampleRate,
                                                int channels,
                                                bool optimize = true,
                                                int steps = 0);
    static ParsedAnalyzeResponse parseAnalyzeResponseJson (std::string_view jsonText,
                                                           const ChainState& baseState);

private:
    void pushUndoSnapshot (const ChainState& snap);
    void commitPreviewIfReadyForEdit();
    void markLatestHistoryEdited();
    bool matchesActiveRequest (std::uint64_t attemptId, const std::string& requestId) const noexcept;
    bool matchesActiveRequestFull (std::uint64_t attemptId, const std::string& requestId,
                                   std::uint64_t captureId, std::uint64_t baseRevision) const noexcept;

    ChainState committed;
    std::optional<ChainState> preview;
    PreviewMeta previewMeta;
    ActiveRequest activeRequest;

    std::vector<ChainState> undoStack;
    std::vector<ChainState> redoStack;
    std::vector<HistoryEntry> history;
    std::vector<float> latencyHistoryMs;

    std::uint64_t currentRevision { 1ull };
    std::uint64_t nextAttemptId { 1ull };
    std::uint64_t nextHistoryId { 1ull };
    std::uint64_t activeHistoryId { 0ull };
    int selectedSlotIndex { -1 };
    bool inEditGesture { false };

    EngineMode engineMode { EngineMode::Local };
    std::string serverUrl { "http://127.0.0.1:8420" };
    std::string localUrl { "http://127.0.0.1:8421" };
    bool uploadConsent { false };
    bool fallbackToLocal { true };
    EngineStatus engineStatus { EngineStatus::Offline };
    std::string statusDetail;
    std::string lastError;
};
}
