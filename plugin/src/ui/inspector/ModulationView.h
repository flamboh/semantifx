#pragma once

#include "EffectView.h"

#include <array>

namespace semantifx::ui
{
class ModulationView final : public EffectView
{
public:
    explicit ModulationView (UiContext& context);

    void paint (juce::Graphics& g) override;
    void liveTick (double dtSeconds) override;
    void mouseDown (const juce::MouseEvent& e) override;
    void mouseDrag (const juce::MouseEvent& e) override;
    void mouseUp (const juce::MouseEvent& e) override;
    void mouseDoubleClick (const juce::MouseEvent& e) override;

    static int characterIndex (const float* params) noexcept;
    static std::array<float, 4> characterPreset (int index) noexcept;

private:
    static constexpr double kWindowSeconds = 2.0;

    juce::Rectangle<float> plotArea() const noexcept;
    float xForTime (double t) const noexcept;
    float yForMs (double ms, double lo, double hi) const noexcept;
    double delayAt (const float* p, double t, bool right) const noexcept;
    juce::Path buildTrace (const float* p, bool right, double lo, double hi, std::vector<juce::Point<float>>* points) const;

    double playTime { 0.0 };
    float dragStartRate { 0.8f };
    float dragStartDepth { 14.0f };
    juce::Point<float> dragStart;
};
}
