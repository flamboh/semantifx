#pragma once

#include "../PluginProcessor.h"
#include "Primitives.h"

#include <array>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace semantifx::ui
{
struct UiState
{
    engine::ChainState audible;
    engine::ChainState committed;
    bool previewActive { false };
    engine::PreviewMeta meta;
    engine::ActiveRequest request;
    std::vector<engine::HistoryEntry> history;
    std::vector<float> latencyMs;
    int selectedSlot { -1 };
    engine::EngineMode engineMode { engine::EngineMode::Local };
    engine::EngineStatus engineStatus { engine::EngineStatus::Offline };
    std::string statusDetail;
    std::string lastError;
    std::string serverUrl;
    bool uploadConsent { false };
    bool fallbackToLocal { true };
    float explore { 0.0f };
    bool deepPolish { true };
    std::uint64_t captureEpoch { 0 };
    bool tasteLoggingEnabled { true };
    int tasteEditsCollected { 0 };
    int tasteEditsTrained { 0 };
    bool tasteAdapterActive { false };
    bool abDry { false };
    bool limiterEnabled { true };
    float limiterCeilingDb { -1.0f };
    bool canUndo { false };
    bool canRedo { false };
    bool standalone { false };
    double sampleRate { 48000.0 };
    std::uint64_t revision { 0 };
};

enum class SpectrumMode
{
    off,
    post,
    prePost,
};

enum class SlotDiff
{
    none,
    changed,
    added,
    removed,
};

class UiContext final
{
public:
    struct Listener
    {
        virtual ~Listener() = default;
        virtual void uiStateChanged() = 0;
    };

    UiContext (SemantiFXAudioProcessor& processorRef, AnimationClock& clockRef, PopoverOverlay& overlayRef);

    SemantiFXAudioProcessor& processor;
    AnimationClock& clock;
    PopoverOverlay& overlay;

    const UiState& state() const noexcept { return current; }
    bool refresh (bool force = false);
    void addListener (Listener* l);
    void removeListener (Listener* l);
    void notifyLocalChange();

    float paramValue (int slotIndex, int paramIndex) const noexcept;
    float effectiveValue (int slotIndex, int paramIndex) const noexcept;
    std::optional<float> committedGhostValue (int slotIndex, int paramIndex) const noexcept;
    float suggestedValue (int slotIndex, int paramIndex) const noexcept;
    const float* slotParams (int slotIndex) const noexcept;
    std::array<float, engine::ChainState::kMaxParamsPerSlot> effectiveParams (int slotIndex) const noexcept;
    const float* committedParams (int slotIndex) const noexcept;
    bool hasCommittedGhost (int slotIndex) const noexcept;
    bool isInAudible (int slotIndex) const noexcept;
    bool isInCommitted (int slotIndex) const noexcept;
    SlotDiff diffFor (int slotIndex) const noexcept;
    bool isBypassed (int slotIndex) const noexcept;
    float amount() const noexcept { return current.audible.amount; }
    bool amountReduced() const noexcept { return current.audible.amount < 0.995f; }
    bool editsLocked() const noexcept { return current.request.active; }
    bool previewReady() const noexcept { return current.previewActive && current.meta.isFinal && ! current.request.active; }
    int typeCount (int typeIndex) const noexcept;
    int chainPosition (int slotIndex) const noexcept;
    bool reorderChain (int fromIndex, int toIndex);
    bool canAddType (int typeIndex) const noexcept;
    std::optional<int> addEffect (int typeIndex, int insertIndex = -1);
    void removeEffect (int slotIndex);
    void toggleBypass (int slotIndex);
    void resetSlot (int slotIndex);
    juce::String slotShortName (int slotIndex) const;
    ThemeMode themeMode() const noexcept { return currentThemeMode(); }
    void setThemeMode (ThemeMode mode);
    int instanceDisplayIndex (int slotIndex) const noexcept;
    juce::String slotDisplayName (int slotIndex) const;

    void beginParamGesture();
    void setParam (int slotIndex, int paramIndex, float value);
    void endParamGesture();
    void setParamDiscrete (int slotIndex, int paramIndex, float value);
    void selectSlot (int slotIndex);

    static constexpr int kExploreLevels = 3;
    static float exploreValueFor (int index) noexcept;
    int exploreIndex() const noexcept;
    void setExploreIndex (int index);
    void setDeepPolish (bool enabled);
    bool varyReady() const;
    const std::vector<engine::ChainState>& getAvoidChains() const noexcept { return avoidChains; }

    void submitPrompt();
    void rememberTakeForTesting();
    void acceptPreview();
    void cancelPreviewOrRequest();
    bool canSubmit (juce::String* reason = nullptr) const;
    bool hasCaptureAudio() const;

    juce::String promptText;
    juce::String submittedPromptText;
    bool refineMode { false };
    bool autoPinned { false };
    int historyCursor { -1 };
    juce::String lastAppliedPrompt;
    juce::String lastAppliedNote;
    std::array<int, slots::kSlotCount> eqSelectedBand {};
    std::array<int, slots::kSlotCount> focusParam {};
    std::array<bool, slots::kSlotCount> delaySync {};
    SpectrumMode spectrumMode { SpectrumMode::prePost };
    bool reducedMotion { false };
    float uiScale { 1.0f };
    bool tooltipsEnabled { true };

    std::function<void()> onFocusPrompt;
    std::function<void (float)> onScaleRequested;
    std::function<void (bool)> onTooltipsToggled;
    std::function<void()> onThemeChanged;
    std::function<void()> onOpenAudioSettings;

private:
    struct Take
    {
        juce::String prompt;
        std::uint64_t captureEpoch { 0 };
        int explore { 0 };
        bool valid { false };
    };

    void notifyListeners();
    bool takeMatches (const Take& take) const;
    void syncTake();
    void rememberTake();

    Take lastTake;
    std::vector<engine::ChainState> avoidChains;

    UiState current;
    std::vector<Listener*> listeners;
    std::uint64_t lastRevision { 0 };
    int gestureDepth { 0 };
};
}
