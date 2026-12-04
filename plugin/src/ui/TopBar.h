#pragma once

#include "UiContext.h"

#include <memory>

namespace semantifx::ui
{
class InspirationTray final : public juce::Component
{
public:
    explicit InspirationTray (UiContext& context);
    void rebuild (bool refine);
    void paint (juce::Graphics& g) override;
    void resized() override;
    std::function<void (const juce::String&)> onChip;

private:
    UiContext& ctx;
    std::vector<std::unique_ptr<RaisedKey>> chips;
};

class PromptEditor final : public juce::TextEditor
{
public:
    PromptEditor();
    std::function<void (bool)> onFocusChange;
    void focusGained (FocusChangeType cause) override;
    void focusLost (FocusChangeType cause) override;
};

class GenerateKey final : public RaisedKey
{
public:
    GenerateKey();
    void setBusy (bool isBusy, double phase);
    bool isBusy() const noexcept { return busy; }
    void paintButton (juce::Graphics& g, bool highlighted, bool down) override;

private:
    bool busy { false };
    double spinPhase { 0.0 };
};

class AbToggle final : public juce::Component
{
public:
    explicit AbToggle (UiContext& context);
    void paint (juce::Graphics& g) override;
    void mouseDown (const juce::MouseEvent& e) override;
    void mouseUp (const juce::MouseEvent& e) override;
    bool keyPressed (const juce::KeyPress& key) override;

private:
    juce::Rectangle<float> segment (int index) const;
    UiContext& ctx;
    bool latchedBeforePress { false };
    double pressStart { 0.0 };
    bool pressChanged { false };
};

class EnginePill final : public juce::Button
{
public:
    explicit EnginePill (UiContext& context);
    void paintButton (juce::Graphics& g, bool highlighted, bool down) override;
    juce::String statusText() const;
    juce::Colour statusColour() const;

private:
    UiContext& ctx;
};

class TopBar final : public juce::Component,
                     public UiContext::Listener,
                     public AnimationClock::Client,
                     private juce::Timer
{
public:
    explicit TopBar (UiContext& context);
    ~TopBar() override;

    InspirationTray& getTray() noexcept { return tray; }
    void focusPrompt();
    void setPromptText (const juce::String& text);
    bool isPromptFocused() const;
    void openEngineSettings();

    std::function<void()> onEscape;

    void uiStateChanged() override;
    void animationTick (double dtSeconds, bool liveFrame) override;
    void paint (juce::Graphics& g) override;
    void resized() override;

private:
    void timerCallback() override;
    void handleReturn();
    void updateGenerate();
    void updateTray();
    void stepHistory (int direction);
    void openHistory();
    juce::Rectangle<int> capsuleBounds() const;

    UiContext& ctx;
    SegmentedControl modePill { juce::StringArray { "Shape", "Refine" } };
    PromptEditor prompt;
    RaisedKey historyListKey { "Recent prompts" };
    GenerateKey generate;
    RaisedKey backKey { "Older suggestion" };
    RaisedKey forwardKey { "Newer suggestion" };
    AmountFader amount;
    AbToggle abToggle;
    EnginePill enginePill;
    InspirationTray tray;
    bool promptHasFocus { false };
    bool suppressTextCallback { false };
};
}
