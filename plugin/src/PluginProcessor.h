#pragma once

#include "CaptureBuffer.h"
#include "JuceConvolver.h"
#include "SlotPool.h"
#include "dsp/ConstantLatencyPad.h"
#include "dsp/TruePeakLimiter.h"
#include "engine/AudioTelemetry.h"
#include "engine/AuditionPlayer.h"
#include "engine/ChainEngine.h"
#include "engine/EditorModel.h"
#include "engine/EngineClient.h"
#include "engine/TasteTracker.h"

#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_dsp/juce_dsp.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace semantifx
{
namespace paramIds
{
inline constexpr const char* kAmount = "amount";
inline constexpr const char* kLimiterEnabled = "limiter_enabled";
inline constexpr const char* kLimiterCeiling = "limiter_ceiling";
inline constexpr const char* kAbDry = "ab_dry";
}

class SemantiFXAudioProcessor final
    : public juce::AudioProcessor,
      public juce::ChangeBroadcaster,
      private juce::AudioProcessorValueTreeState::Listener,
      private juce::Timer
{
public:
    SemantiFXAudioProcessor();
    ~SemantiFXAudioProcessor() override;

    static juce::AudioProcessorValueTreeState::ParameterLayout createParameterLayout();
    static float ceilingChoiceToDb (int choiceIndex) noexcept;
    static int ceilingDbToChoice (float db) noexcept;

    void prepareToPlay (double sampleRate, int samplesPerBlock) override;
    void releaseResources() override;
    bool isBusesLayoutSupported (const BusesLayout& layouts) const override;
    void processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midiMessages) override;

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }

    const juce::String getName() const override { return "Semantifx"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return 4.65; }

    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const juce::String getProgramName (int) override { return {}; }
    void changeProgramName (int, const juce::String&) override {}

    void getStateInformation (juce::MemoryBlock& destData) override;
    void setStateInformation (const void* data, int sizeInBytes) override;

    juce::AudioProcessorValueTreeState& getAPVTS() noexcept { return apvts; }
    const juce::AudioProcessorValueTreeState& getAPVTS() const noexcept { return apvts; }

    CaptureBuffer& getCaptureBuffer() noexcept { return captureBuffer; }
    const CaptureBuffer& getCaptureBuffer() const noexcept { return captureBuffer; }

    engine::AudioTelemetry& getAudioTelemetry() noexcept { return telemetry; }
    const engine::AudioTelemetry& getAudioTelemetry() const noexcept { return telemetry; }

    engine::AuditionPlayer& getAuditionPlayer() noexcept { return auditionPlayer; }
    const engine::AuditionPlayer& getAuditionPlayer() const noexcept { return auditionPlayer; }

    engine::EngineClient& getEngineClient() noexcept { return engineClient; }

    bool isStandaloneMode() const noexcept { return wrapperType == wrapperType_Standalone; }

    engine::ChainState getAudibleChainState() const;
    engine::ChainState getCommittedChainState() const;
    bool isPreviewActive() const;
    engine::PreviewMeta getPreviewMeta() const;
    engine::ActiveRequest getActiveRequest() const;
    std::vector<engine::HistoryEntry> getHistorySnapshot() const;
    std::vector<float> getLatencyHistorySnapshot() const;
    int getSelectedSlotIndex() const;
    void setSelectedSlotIndex (int slotIndex);

    bool canUndo() const;
    bool canRedo() const;
    bool undo();
    bool redo();
    bool commitPreview();
    bool discardPreview();
    bool recallHistoryEntry (std::size_t index);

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
    void setAbMakeupDb (float db);

    void setAbDry (bool dry);
    bool isAbDry() const noexcept;
    void setLimiterEnabled (bool enabled);
    bool isLimiterEnabled() const noexcept;
    void setLimiterCeilingDb (float db);
    float getLimiterCeilingDb() const noexcept;

    engine::EngineMode getEngineMode() const;
    void setEngineMode (engine::EngineMode mode);
    std::string getServerUrl() const;
    void setServerUrl (const std::string& url);
    std::string getLocalUrl() const;
    void setLocalUrl (const std::string& url);
    bool getUploadConsent() const;
    void setUploadConsent (bool consent);
    bool getFallbackToLocal() const;
    void setFallbackToLocal (bool fallback);
    bool isTasteLoggingEnabled() const noexcept;
    void setTasteLoggingEnabled (bool enabled);
    int getTasteEditsCollected() const noexcept;
    int getTasteEditsTrained() const noexcept;
    bool isTasteAdapterActive() const noexcept;
    void refreshTasteStats();
    void resetTasteLog();
    engine::EngineStatus getEngineStatus() const;
    std::string getStatusDetail() const;
    std::string getLastError() const;
    engine::HealthInfo getLastHealthInfo() const;

    void setExplore (float amount);
    float getExplore() const noexcept { return exploreAmount.load (std::memory_order_relaxed); }
    void setDeepPolish (bool enabled);
    bool getDeepPolish() const noexcept { return deepPolishEnabled.load (std::memory_order_relaxed); }
    std::uint64_t getCaptureSourceEpoch() const noexcept { return captureSourceEpoch.load (std::memory_order_acquire); }

    bool requestShape (const std::string& prompt, std::vector<engine::ChainState> avoidChains = {});
    bool requestRefine (const std::string& prompt);
    void cancelActiveRequest();
    void checkEngineHealth();

    std::shared_ptr<const CaptureSnapshot> pinCurrentCapture();
    void pinSnapshot (std::shared_ptr<const CaptureSnapshot> snap);
    void unpinCapture();
    void clearCapture();
    bool ensureCaptureReadyForStandalone();

    float getCompressorGainReductionDb (int slotIndex) const noexcept;
    float getCompressorInputDb (int slotIndex) const noexcept;
    float getSaturationInputPeak (int slotIndex) const noexcept;
    float getSaturationHissGate (int slotIndex) const noexcept;
    float getLimiterGainReductionDb() const noexcept;
    double getHostBpm() const noexcept { return hostBpm.load (std::memory_order_relaxed); }

    bool injectPreviewForTesting (const engine::ChainState& chain, const engine::PreviewMeta& meta, bool final);
    void injectEngineStatusForTesting (engine::EngineStatus status, const std::string& detail, float latencyMs);
    void injectProgressForTesting (const std::string& stage, int step, int total, float fraction);

    std::uint64_t getUiRevision() const noexcept { return uiRevision.load (std::memory_order_acquire); }
    void rebuildReverbsNow();
    void snapAudioEngineForTesting();

    void applyModelChainState (const engine::ChainState& state, bool crossfade);

private:
    class ReverbBuilderThread final : public juce::Thread
    {
    public:
        explicit ReverbBuilderThread (SemantiFXAudioProcessor& ownerProcessor);
        void run() override;

    private:
        SemantiFXAudioProcessor& owner;
    };

    void parameterChanged (const juce::String& parameterID, float newValue) override;
    void timerCallback() override;

    bool launchAnalysisRequest (const std::string& prompt, const std::string& mode, engine::AnalyzeRequest options);
    void dispatchToEndpoint (const engine::ActiveRequest& req,
                             const engine::AnalyzeRequest& options,
                             const std::string& audioB64,
                             int sampleRate,
                             int channels,
                             const std::string& targetUrl,
                             bool allowFallbackRetry);
    static std::string encodeSnapshotToWavBase64 (const CaptureSnapshot& snap);

    void stageEngineState (int engineIdx, const engine::ChainState& state, bool requestSnap);
    void syncApvtsFromAudibleState (const engine::ChainState& state);
    void syncModelFromExternalApvts();
    void notifyUiChanged();
    void dispatchTasteEvent (const engine::TasteEvent& event);

    struct TasteSharedState
    {
        std::atomic<int> editsCollected { 0 };
        std::atomic<int> editsTrained { 0 };
        std::atomic<bool> adapterActive { false };
        std::atomic<bool> loggingEnabled { true };
        std::atomic<bool> dirty { false };
    };

    juce::AudioProcessorValueTreeState apvts;
    juce::dsp::ConvolutionMessageQueue convolutionQueue { 64 };

    std::array<std::unique_ptr<engine::ChainEngine>, 2> engines;
    std::array<std::atomic<float>, 2> engineTargetMakeupDb {};
    std::array<std::atomic<bool>, 2> engineNeedsSnap {};
    std::atomic<int> desiredEngineIdx { 0 };
    std::atomic<std::uint64_t> transitionSerial { 0ull };

    int audioCurrentEngineIdx { 0 };
    std::uint64_t audioObservedSerial { 0ull };
    int fadeFromIdx { 0 };
    int fadeToIdx { 0 };
    int fadePos { 0 };
    int fadeLengthSamples { 3840 };
    bool crossfading { false };

    double currentSampleRate { 48000.0 };
    int currentMaxBlockSize { 512 };
    double abSmoothCoeff { 0.002 };
    double makeupSmoothCoeff { 0.002 };
    double currentAbMix { 0.0 };
    std::array<double, 2> smoothedMakeupLin {{ 1.0, 1.0 }};
    bool audioInitialized { false };

    dsp::ConstantLatencyPad dryLatencyPad;
    dsp::TruePeakLimiter masterLimiter;

    juce::AudioBuffer<float> dryScratch;
    juce::AudioBuffer<float> wetScratchA;
    juce::AudioBuffer<float> wetScratchB;

    CaptureBuffer captureBuffer;
    engine::AudioTelemetry telemetry;
    engine::AuditionPlayer auditionPlayer;
    engine::EngineClient engineClient;

    mutable std::mutex modelMutex;
    engine::EditorModel editorModel;
    engine::TasteTracker tasteTracker;
    std::vector<engine::TasteEvent> pendingTasteEvents;
    std::string activeRequestTargetUrl;
    engine::HealthInfo lastHealth;
    std::shared_ptr<std::atomic<bool>> aliveFlag { std::make_shared<std::atomic<bool>> (true) };
    std::shared_ptr<TasteSharedState> tasteShared { std::make_shared<TasteSharedState>() };

    std::atomic<bool> suppressApvtsListener { false };
    std::atomic<bool> externalApvtsDirty { false };
    std::atomic<bool> abDryTarget { false };
    std::atomic<std::uint64_t> uiRevision { 1ull };
    std::atomic<std::uint64_t> audioBlockCounter { 0ull };
    std::atomic<bool> lastBlockWetActive { false };
    std::uint64_t lastObservedAudioBlock { 0ull };
    std::int64_t lastTimerTickMs { 0 };
    std::array<std::array<std::atomic<float>, engine::ChainState::kMaxParamsPerSlot>, slots::kSlotCount>
        apvtsShadowParams {};
    std::array<std::atomic<bool>, slots::kSlotCount> apvtsShadowBypass {};
    std::atomic<float> apvtsShadowAmount { 1.0f };
    std::atomic<double> hostBpm { 0.0 };
    std::atomic<float> exploreAmount { 0.0f };
    std::atomic<bool> deepPolishEnabled { true };
    std::atomic<std::uint64_t> captureSourceEpoch { 0ull };

    std::unique_ptr<ReverbBuilderThread> reverbThread;
};
}

using SemantiFXAudioProcessor = semantifx::SemantiFXAudioProcessor;
