#pragma once

#include "EffectView.h"

namespace semantifx::ui
{
class TremoloView final : public EffectView
{
public:
    explicit TremoloView (UiContext& context);

    void paint (juce::Graphics& g) override;
    void mouseMove (const juce::MouseEvent& e) override;
    void mouseExit (const juce::MouseEvent& e) override;
    void mouseDown (const juce::MouseEvent& e) override;
    void mouseDrag (const juce::MouseEvent& e) override;
    void mouseUp (const juce::MouseEvent& e) override;
    void mouseDoubleClick (const juce::MouseEvent& e) override;
    void mouseWheelMove (const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel) override;

private:
    static constexpr double kSpanSeconds = 2.0;

    float baselineY() const noexcept;
    float unityY() const noexcept;
    float leftX() const noexcept;
    float rightX() const noexcept;
    float xForSeconds (double s) const noexcept;
    float yForGain (double gain) const noexcept;
    float xForRate (double rate) const noexcept;
    double rateForX (float x) const noexcept;
    double depthForY (float y) const noexcept;
    juce::Path gainPath (const float* p, double phaseOffset) const;
    juce::Point<float> handlePosition() const noexcept;
};
}
