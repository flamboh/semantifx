#pragma once

#include "FrequencyGraph.h"

namespace semantifx::ui
{
class EqView final : public FrequencyGraph
{
public:
    explicit EqView (UiContext& context);

    juce::Component* headerAccessory() override { return &rangeControl; }
    void refreshFromState() override;
    void slotChanged() override;

    void paint (juce::Graphics& g) override;
    void mouseMove (const juce::MouseEvent& e) override;
    void mouseExit (const juce::MouseEvent& e) override;
    void mouseDown (const juce::MouseEvent& e) override;
    void mouseDrag (const juce::MouseEvent& e) override;
    void mouseUp (const juce::MouseEvent& e) override;
    void mouseDoubleClick (const juce::MouseEvent& e) override;
    void mouseWheelMove (const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel) override;

private:
    int selectedBand() const noexcept;
    void selectBand (int band);
    juce::Point<float> nodePos (int band) const noexcept;
    int hitNode (juce::Point<float> p) const noexcept;
    void applyRange (double maxDb);
    void autoExpandIfNeeded();
    double requiredRange() const noexcept;

    SegmentedControl rangeControl { juce::StringArray { juce::String::fromUTF8 ("\xc2\xb1") + "6",
                                                        juce::String::fromUTF8 ("\xc2\xb1") + "12",
                                                        juce::String::fromUTF8 ("\xc2\xb1") + "18" } };
    double rangeDb { 12.0 };
    bool adjustingQ { false };
    float dragStartQ { 1.0f };
    float dragStartY { 0.0f };
    juce::Point<float> dragOffset;
};
}
