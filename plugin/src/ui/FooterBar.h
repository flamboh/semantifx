#pragma once

#include "UiContext.h"

namespace semantifx::ui
{
class IoMeters final : public juce::Component, public juce::SettableTooltipClient
{
public:
    explicit IoMeters (UiContext& context);
    void update();
    void paint (juce::Graphics& g) override;
    void mouseUp (const juce::MouseEvent& e) override;

private:
    UiContext& ctx;
    engine::AudioTelemetry::MeterSnapshot meters;
};

class LimiterKey final : public juce::Button
{
public:
    explicit LimiterKey (UiContext& context);
    void paintButton (juce::Graphics& g, bool highlighted, bool down) override;
    void mouseDown (const juce::MouseEvent& e) override;
    void mouseUp (const juce::MouseEvent& e) override;
    void openCeilingMenu();

private:
    UiContext& ctx;
    double pressStart { 0.0 };
    bool menuOpenedByPress { false };
};

class FooterBar final : public juce::Component,
                        public UiContext::Listener,
                        public AnimationClock::Client
{
public:
    explicit FooterBar (UiContext& context);
    ~FooterBar() override;

    void uiStateChanged() override;
    void animationTick (double dtSeconds, bool liveFrame) override;
    void paint (juce::Graphics& g) override;
    void resized() override;

private:
    struct Chip
    {
        juce::String text;
        juce::Colour colour;
        juce::String tooltip;
    };

    Chip statusChip() const;
    juce::String progressLabel() const;
    void paintNote (juce::Graphics& g, juce::Rectangle<float> area);
    void syncControls();

    UiContext& ctx;
    RaisedKey undoKey { "Undo" };
    RaisedKey redoKey { "Redo" };
    RaisedKey cancelKey { "Cancel" };
    RaisedKey acceptKey { "Accept" };
    IoMeters meters;
    LimiterKey limiterKey;
};
}
