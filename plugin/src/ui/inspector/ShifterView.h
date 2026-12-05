#pragma once

#include "EffectView.h"

namespace semantifx::ui
{
class ShifterView final : public EffectView
{
public:
    explicit ShifterView (UiContext& context);

    void paint (juce::Graphics& g) override;
    void mouseMove (const juce::MouseEvent& e) override;
    void mouseExit (const juce::MouseEvent& e) override;
    void mouseDown (const juce::MouseEvent& e) override;
    void mouseDrag (const juce::MouseEvent& e) override;
    void mouseUp (const juce::MouseEvent& e) override;
    void mouseDoubleClick (const juce::MouseEvent& e) override;
    void mouseWheelMove (const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel) override;

private:
    static constexpr double kMaxHz = 2000.0;
    static constexpr double kFundamentalHz = 440.0;
    static constexpr int kPartials = 3;
    static constexpr int kLadder = 4;

    float baselineY() const noexcept;
    float topY() const noexcept;
    float leftX() const noexcept;
    float rightX() const noexcept;
    float xForHz (double hz) const noexcept;
    double hzForX (float x) const noexcept;
    float yForFeedback (double fb) const noexcept;
    double feedbackForY (float y) const noexcept;
    float stemHeight (double amp) const noexcept;
    static double partialAmp (int harmonic) noexcept;
    juce::Point<float> handlePosition() const noexcept;

    float dragStartShift { 0.0f };
    float dragStartX { 0.0f };
    bool dragFromHandle { false };
};
}
