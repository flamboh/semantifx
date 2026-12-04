#pragma once

#include "FrequencyGraph.h"

namespace semantifx::ui
{
class FilterView final : public FrequencyGraph
{
public:
    explicit FilterView (UiContext& context);

    void paint (juce::Graphics& g) override;
    void mouseMove (const juce::MouseEvent& e) override;
    void mouseExit (const juce::MouseEvent& e) override;
    void mouseDown (const juce::MouseEvent& e) override;
    void mouseDrag (const juce::MouseEvent& e) override;
    void mouseUp (const juce::MouseEvent& e) override;
    void mouseDoubleClick (const juce::MouseEvent& e) override;
    void mouseWheelMove (const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel) override;

private:
    double magnitudeDb (const float* p, double hz) const noexcept;
    juce::Point<float> handlePosition (int handle) const noexcept;
    int handleAt (juce::Point<float> p) const noexcept;
    int selectedHandle() const noexcept;

    float dragStartQ { 0.7071f };
    float dragStartY { 0.0f };
};
}
