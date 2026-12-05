#pragma once

#include "FrequencyGraph.h"

namespace semantifx::ui
{
class ResonatorView final : public FrequencyGraph
{
public:
    explicit ResonatorView (UiContext& context);

    void paint (juce::Graphics& g) override;
    void mouseMove (const juce::MouseEvent& e) override;
    void mouseExit (const juce::MouseEvent& e) override;
    void mouseDown (const juce::MouseEvent& e) override;
    void mouseDrag (const juce::MouseEvent& e) override;
    void mouseUp (const juce::MouseEvent& e) override;
    void mouseDoubleClick (const juce::MouseEvent& e) override;
    void mouseWheelMove (const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel) override;

    static int characterIndex (float character) noexcept;
    static float characterValue (int index) noexcept;

private:
    double magnitudeDb (const float* p, double hz) const noexcept;
    juce::Point<float> handlePosition() const noexcept;

    float dragStartMix { 0.0f };
    float dragStartY { 0.0f };
};
}
