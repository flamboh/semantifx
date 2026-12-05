#pragma once

#include "UiContext.h"

#include <memory>

namespace semantifx::ui
{
class PromptEditor final : public juce::TextEditor
{
public:
    PromptEditor();
    std::function<void (bool)> onFocusChange;
    void focusGained (FocusChangeType cause) override;
    void focusLost (FocusChangeType cause) override;
};

class SubmitButton final : public juce::Button
{
public:
    SubmitButton();
    void setBusy (bool isBusy, double phase);
    bool isBusy() const noexcept { return busy; }
    void setVary (bool shouldVary);
    bool isVary() const noexcept { return vary; }
    void paintButton (juce::Graphics& g, bool highlighted, bool down) override;

private:
    bool busy { false };
    bool vary { false };
    double pulse { 0.0 };
};

struct NoteRuns
{
    juce::String before;
    juce::String highlight;
    juce::String after;
};

NoteRuns splitEngineerNote (const juce::String& note, int typeIndex);

class HeaderBar final : public juce::Component,
                        public UiContext::Listener,
                        public AnimationClock::Client
{
public:
    static constexpr int kHeight = 140;

    explicit HeaderBar (UiContext& context);
    ~HeaderBar() override;

    void focusPrompt();
    void setPromptText (const juce::String& text);
    bool isPromptFocused() const;
    void openSettings();
    void openHistory();
    juce::Component& getSettingsButton() noexcept { return settingsButton; }

    std::function<void()> onEscape;

    void uiStateChanged() override;
    void animationTick (double dtSeconds, bool liveFrame) override;
    void paint (juce::Graphics& g) override;
    void resized() override;

private:
    void handleReturn();
    void syncControls();
    void applyTheme();
    juce::String noteText (juce::Colour& colourOut, bool& highlightable) const;
    juce::String engineSummary() const;
    juce::Colour engineDotColour() const;
    void paintNote (juce::Graphics& g, juce::Rectangle<float> area);

    UiContext& ctx;
    PillSegments modePill { juce::StringArray { "Shape", "Refine" } };
    PillSegments explorePill { juce::StringArray { "Faithful", "Creative", "Wild" } };
    IconButton undoButton { "Undo", glyphs::undo() };
    IconButton redoButton { "Redo", glyphs::redo() };
    PillSegments abPill { juce::StringArray { "A", "B" } };
    IconButton settingsButton { "Engine and settings", glyphs::chip() };
    PromptEditor prompt;
    IconButton historyButton { "Recent prompts", glyphs::history() };
    SubmitButton submit;
    IconButton cancelButton { "Discard suggestion", glyphs::close() };
    TextPill acceptPill { "Accept", TextPill::Style::tertiary };
    bool promptHasFocus { false };
    bool suppressTextCallback { false };
    float progressPhase { 0.0f };
    ThemeMode appliedTheme { ThemeMode::Dark };
};
}
