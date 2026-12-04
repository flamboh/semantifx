#pragma once

#include "EffectView.h"

#include <memory>
#include <vector>

namespace semantifx::ui
{
class EqBandSelector final : public juce::Component
{
public:
    std::function<void (int)> onSelect;
    void setSelected (int band);
    void paint (juce::Graphics& g) override;
    void mouseDown (const juce::MouseEvent& e) override;
    bool keyPressed (const juce::KeyPress& key) override;

private:
    juce::Rectangle<float> chipBounds (int band) const;
    int selected { 3 };
};

class ModuleInspector final : public juce::Component,
                              public UiContext::Listener
{
public:
    explicit ModuleInspector (UiContext& context);
    ~ModuleInspector() override;

    void uiStateChanged() override;
    void paint (juce::Graphics& g) override;
    void resized() override;
    bool cancelActiveDrag();
    EffectView* getView() const noexcept { return view.get(); }

private:
    struct RailItem
    {
        int param { -1 };
        juce::String label;
        bool divider { false };
    };

    void syncSlot();
    void buildRail();
    void layoutRail();
    void updateKnobs();
    void openHeaderMenu();
    std::vector<RailItem> railSpecFor (int typeIndex) const;
    juce::Rectangle<int> headerArea() const;
    juce::Rectangle<int> wellArea() const;
    juce::Rectangle<int> railArea() const;
    int currentSlot() const noexcept;

    UiContext& ctx;
    std::unique_ptr<EffectView> view;
    int viewType { -1 };
    int shownSlot { -1 };
    int railBand { -1 };
    RaisedKey resetKey { "Reset" };
    RaisedKey menuKey { "More" };
    EqBandSelector bandSelector;
    std::vector<std::unique_ptr<TactileKnob>> knobs;
    std::vector<int> knobParams;
    std::vector<float> dividerXs;
    std::vector<std::unique_ptr<RaisedKey>> chips;
};
}
