#pragma once

#include "EffectView.h"

#include <array>

namespace semantifx::ui
{
class DelayView final : public EffectView
{
public:
    explicit DelayView (UiContext& context);

    void paint (juce::Graphics& g) override;
    void mouseMove (const juce::MouseEvent& e) override;
    void mouseExit (const juce::MouseEvent& e) override;
    void mouseDown (const juce::MouseEvent& e) override;
    void mouseDrag (const juce::MouseEvent& e) override;
    void mouseUp (const juce::MouseEvent& e) override;
    void mouseDoubleClick (const juce::MouseEvent& e) override;

    static double effectiveBpm (double hostBpm) noexcept;
    static float snapToDivision (float ms, double bpm) noexcept;
    static juce::String divisionLabel (float ms, double bpm);

private:
    static constexpr int kMaxTaps = 16;

    struct Taps
    {
        std::array<float, kMaxTaps> left {};
        std::array<float, kMaxTaps> right {};
        int count { 0 };
        double timeMs { 280.0 };
    };

    Taps computeTaps (const float* p) const noexcept;
    double rangeMs() const noexcept;
    float midY() const noexcept;
    float laneHeight() const noexcept;
    float xForMs (double ms) const noexcept;
    double msForX (float x) const noexcept;
    float stemHeight (float amp) const noexcept;
    juce::Point<float> tapHead (const Taps& taps, int index) const noexcept;
    juce::Point<float> handlePosition (int handle) const noexcept;
    int handleAt (juce::Point<float> p) const noexcept;
    int selectedHandle() const noexcept;

    double frozenRangeMs { 0.0 };
    float dragStartFeedback { 0.0f };
    float dragStartY { 0.0f };
};
}
