#pragma once

#include "UiContext.h"

#include <memory>

namespace semantifx::ui
{
class WaveformWell final : public juce::Component
{
public:
    explicit WaveformWell (UiContext& context);

    void update (bool force);
    void paint (juce::Graphics& g) override;

    juce::String loadedName;
    juce::String transientMessage;
    double transientUntil { 0.0 };

private:
    UiContext& ctx;
    CaptureBuffer::WaveformSummary summary;
    bool wasPinned { false };
    juce::Time pinnedAt;
};

class MicKey final : public juce::Button
{
public:
    explicit MicKey (UiContext& context);
    void paintButton (juce::Graphics& g, bool highlighted, bool down) override;

private:
    UiContext& ctx;
};

class CaptureStrip final : public juce::Component,
                           public UiContext::Listener,
                           public AnimationClock::Client
{
public:
    explicit CaptureStrip (UiContext& context);
    ~CaptureStrip() override;

    bool loadAudioFile (const juce::File& file);
    bool isStandalone() const noexcept { return standalone; }

    std::function<void()> onOpenAudioSettings;

    void uiStateChanged() override;
    void animationTick (double dtSeconds, bool liveFrame) override;
    void paint (juce::Graphics& g) override;
    void resized() override;

private:
    void selectSource (int index);
    void chooseFile();
    void togglePlay();
    void toggleMic();
    void confirmMic();
    void togglePin();
    void recapture();
    void refreshCaptureFromLoop();
    void syncControls();

    UiContext& ctx;
    const bool standalone;
    WaveformWell well;
    RaisedKey pinKey { "Pin capture" };
    RaisedKey recaptureKey { "Recapture" };
    SegmentedControl source { juce::StringArray { "Guitar", "Drums", "Piano", "WAV" } };
    RaisedKey playKey { "Play loop" };
    MicKey micKey;
    RaisedKey audioKey { juce::String::fromUTF8 ("Audio\xe2\x80\xa6") };
    std::unique_ptr<juce::FileChooser> chooser;
    juce::File lastUserFile;
};
}
