#pragma once

#include "PluginProcessor.h"
#include "ui/ChainRail.h"
#include "ui/FooterBar.h"
#include "ui/HeaderBar.h"
#include "ui/inspector/ModuleInspector.h"

#include <juce_gui_basics/juce_gui_basics.h>

#include <memory>

namespace semantifx
{
class SemantiFXAudioProcessorEditor final : public juce::AudioProcessorEditor,
                                            public juce::FileDragAndDropTarget,
                                            private juce::ChangeListener,
                                            private ui::AnimationClock::Client
{
public:
    static constexpr int kDesignWidth = 1080;
    static constexpr int kDesignHeight = 680;

    explicit SemantiFXAudioProcessorEditor (SemantiFXAudioProcessor& processorRef, bool connectToEngine = true);
    ~SemantiFXAudioProcessorEditor() override;

    void paint (juce::Graphics& g) override;
    void paintOverChildren (juce::Graphics& g) override;
    void resized() override;
    bool keyPressed (const juce::KeyPress& key) override;

    bool isInterestedInFileDrag (const juce::StringArray& files) override;
    void fileDragEnter (const juce::StringArray& files, int x, int y) override;
    void fileDragExit (const juce::StringArray& files) override;
    void filesDropped (const juce::StringArray& files, int x, int y) override;

    ui::UiContext& getUiContext() noexcept { return context; }
    ui::AnimationClock& getAnimationClock() noexcept { return clock; }
    ui::PopoverOverlay& getOverlay() noexcept { return overlay; }
    ui::HeaderBar& getHeaderBar() noexcept { return header; }
    ui::ChainRail& getChainRail() noexcept { return chainRail; }
    ui::FooterBar& getFooterBar() noexcept { return footer; }
    ui::ModuleInspector& getInspector() noexcept { return inspector; }
    juce::Component& getScaledRoot() noexcept { return root; }

    static constexpr int kInspectorTop = ui::HeaderBar::kHeight;
    static constexpr int kInspectorHeight = 380;
    static constexpr int kRailTop = kInspectorTop + kInspectorHeight;
    static constexpr int kFooterTop = 617;

    void setUiScale (float scale);
    void setThemeMode (ui::ThemeMode mode);
    bool handleEscape();
    void openAudioSettings();

private:
    class ScaledRoot final : public juce::Component
    {
    public:
        void paint (juce::Graphics& g) override;
    };

    void changeListenerCallback (juce::ChangeBroadcaster* source) override;
    void animationTick (double dtSeconds, bool liveFrame) override;
    juce::Rectangle<int> maximumSize() const;
    void setTooltipsEnabled (bool enabled);
    void applyTheme();
    bool togglePlayback();
    static bool isAudioFile (const juce::String& path);

    SemantiFXAudioProcessor& audioProcessor;
    ui::SemantiLookAndFeel lookAndFeel;
    ui::AnimationClock clock;
    ScaledRoot root;
    ui::PopoverOverlay overlay;
    ui::UiContext context;
    ui::HeaderBar header;
    ui::ModuleInspector inspector;
    ui::ChainRail chainRail;
    ui::FooterBar footer;
    std::unique_ptr<juce::TooltipWindow> tooltipWindow;
    bool dropHover { false };

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (SemantiFXAudioProcessorEditor)
};
}
