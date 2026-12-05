#pragma once

#include "EffectView.h"
#include "EqView.h"

#include <array>
#include <memory>
#include <vector>

namespace semantifx::ui
{
class ModuleInspector final : public juce::Component,
                              public UiContext::Listener
{
public:
    static constexpr int kCanvasTop = 4;
    static constexpr int kCanvasHeight = 296;
    static constexpr int kRowTop = kCanvasTop + kCanvasHeight;

    explicit ModuleInspector (UiContext& context);
    ~ModuleInspector() override;

    void uiStateChanged() override;
    void paint (juce::Graphics& g) override;
    void resized() override;
    bool cancelActiveDrag();
    EffectView* getView() const noexcept { return view.get(); }

private:
    struct RingItem
    {
        int param { -1 };
        juce::String label;
        RingKnob::Size size { RingKnob::Size::full };
    };

    void syncSlot();
    void buildControls();
    void layoutControls();
    void updateControls();
    std::vector<RingItem> ringsFor (int typeIndex) const;
    std::vector<juce::Component*> accessoriesFor (int typeIndex);
    int currentSlot() const noexcept;
    void seedFocus (int slotIndex);
    void applyModulationCharacter (int index);
    juce::Rectangle<int> canvasBounds() const noexcept;
    juce::Rectangle<int> rowBounds() const noexcept;

    UiContext& ctx;
    std::unique_ptr<EffectView> view;
    int viewType { -1 };
    int shownSlot { -2 };
    int builtBand { -1 };
    EqBandShapes bandShapes;
    PillSegments topologyPill { juce::StringArray { "Tube", "Tape", "Fuzz" } };
    PillSegments characterPill { juce::StringArray { "Chorus", "Flanger", "Tape" } };
    PillSegments delayModePill { juce::StringArray { "Stereo", "Ping-pong" } };
    PillSegments syncPill { juce::StringArray { "Free", "Sync" } };
    PillSegments resonatorPill { juce::StringArray { "String", "Formant", "Bell" } };
    std::vector<std::unique_ptr<RingKnob>> rings;
    std::vector<int> ringParams;
    std::vector<std::unique_ptr<TextPill>> starters;
    std::array<bool, slots::kSlotCount> focusSeeded {};
};
}
