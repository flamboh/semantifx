#pragma once

#include "EffectView.h"

#include <vector>

namespace semantifx::ui
{
class BitcrusherView final : public EffectView
{
public:
    explicit BitcrusherView (UiContext& context);

    void paint (juce::Graphics& g) override;
    void mouseMove (const juce::MouseEvent& e) override;
    void mouseExit (const juce::MouseEvent& e) override;
    void mouseDown (const juce::MouseEvent& e) override;
    void mouseDrag (const juce::MouseEvent& e) override;
    void mouseUp (const juce::MouseEvent& e) override;
    void mouseDoubleClick (const juce::MouseEvent& e) override;
    void mouseWheelMove (const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel) override;

private:
    float baselineY() const noexcept;
    float topY() const noexcept;
    float midY() const noexcept;
    float amplitude() const noexcept;
    float padLeft() const noexcept;
    float padRight() const noexcept;
    float xForRate (double downsample) const noexcept;
    double rateForX (float x) const noexcept;
    float yForBits (double bits) const noexcept;
    double bitsForY (float y) const noexcept;
    juce::Point<float> handlePosition() const noexcept;
    void computeWave (const float* p, std::vector<float>& dry, std::vector<float>& wet) const;
    juce::Path wavePath (const std::vector<float>& values) const;
};
}
