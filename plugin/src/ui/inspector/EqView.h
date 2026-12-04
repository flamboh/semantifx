#pragma once

#include "FrequencyGraph.h"

#include <array>

namespace semantifx::ui
{
class EqBandShapes final : public juce::Component,
                           public juce::TooltipClient
{
public:
    static constexpr float kCellWidth = 34.0f;
    static constexpr float kCellGap = 4.0f;

    EqBandShapes();

    void setState (int selectedBand, const std::array<float, 6>& gains);
    float idealWidth() const noexcept { return 6.0f * kCellWidth + 5.0f * kCellGap; }

    std::function<void (int)> onSelect;

    void paint (juce::Graphics& g) override;
    void mouseMove (const juce::MouseEvent& e) override;
    void mouseExit (const juce::MouseEvent& e) override;
    void mouseDown (const juce::MouseEvent& e) override;
    bool keyPressed (const juce::KeyPress& key) override;
    juce::String getTooltip() override;

private:
    juce::Rectangle<float> cellBounds (int band) const noexcept;
    int cellAt (juce::Point<float> p) const noexcept;

    int selected { 0 };
    int hovered { -1 };
    std::array<float, 6> bandGains {};
};

class EqView final : public FrequencyGraph
{
public:
    explicit EqView (UiContext& context);

    int selectedBand() const noexcept;
    void selectBand (int band);

    void paint (juce::Graphics& g) override;
    void mouseMove (const juce::MouseEvent& e) override;
    void mouseExit (const juce::MouseEvent& e) override;
    void mouseDown (const juce::MouseEvent& e) override;
    void mouseDrag (const juce::MouseEvent& e) override;
    void mouseUp (const juce::MouseEvent& e) override;
    void mouseDoubleClick (const juce::MouseEvent& e) override;
    void mouseWheelMove (const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel) override;

private:
    void fitDbRange (const float* p) noexcept;
    juce::Point<float> handlePosition (int band) const noexcept;
    int handleAt (juce::Point<float> p) const noexcept;

    float dragStartGain { 0.0f };
    float dragStartY { 0.0f };
};
}
