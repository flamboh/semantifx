#pragma once

#include "UiContext.h"

#include <memory>

namespace semantifx::ui
{
class WaveformScrubber final : public juce::Component,
                               public juce::SettableTooltipClient
{
public:
    explicit WaveformScrubber (UiContext& context);

    void update (bool force);
    void paint (juce::Graphics& g) override;
    void mouseDown (const juce::MouseEvent& e) override;
    void mouseDrag (const juce::MouseEvent& e) override;
    void mouseUp (const juce::MouseEvent& e) override;

    juce::String message;
    double messageUntil { 0.0 };

private:
    void seekTo (float x);

    UiContext& ctx;
    CaptureBuffer::WaveformSummary summary;
    float scrubPosition { -1.0f };
};

class LimiterPill final : public juce::Button
{
public:
    explicit LimiterPill (UiContext& context);
    void paintButton (juce::Graphics& g, bool highlighted, bool down) override;
    void mouseDown (const juce::MouseEvent& e) override;
    void openCeilingMenu();

private:
    UiContext& ctx;
};

class FooterBar final : public juce::Component,
                        public UiContext::Listener,
                        public AnimationClock::Client
{
public:
    static constexpr int kHeight = 42;

    explicit FooterBar (UiContext& context);
    ~FooterBar() override;

    bool loadAudioFile (const juce::File& file);
    bool isStandalone() const noexcept { return standalone; }
    void openSourceMenu();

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
    juce::String sourceName() const;

    UiContext& ctx;
    const bool standalone;
    TextPill sourcePill { "Guitar", TextPill::Style::quiet };
    IconButton playButton { "Play loop", glyphs::play() };
    WaveformScrubber waveform;
    IconButton pinButton { "Pin capture", glyphs::pin() };
    IconButton recaptureButton { "Take a fresh capture", glyphs::recapture() };
    IconButton micButton { "Live input", glyphs::micOff() };
    HairSlider amount;
    LimiterPill limiter;
    std::unique_ptr<juce::FileChooser> chooser;
    juce::File lastUserFile;
    int amountTextX { 0 };
};
}
