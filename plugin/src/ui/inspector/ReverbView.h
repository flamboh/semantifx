#pragma once

#include "EffectView.h"

#include <array>

namespace semantifx::ui
{
class ReverbView final : public EffectView
{
public:
    explicit ReverbView (UiContext& context);

    void paint (juce::Graphics& g) override;
    void mouseMove (const juce::MouseEvent& e) override;
    void mouseExit (const juce::MouseEvent& e) override;
    void mouseDown (const juce::MouseEvent& e) override;
    void mouseDrag (const juce::MouseEvent& e) override;
    void mouseUp (const juce::MouseEvent& e) override;
    void mouseDoubleClick (const juce::MouseEvent& e) override;

private:
    static constexpr int kBands = static_cast<int> (semantifx::dsp::kReverbBandCount);

    enum Handle
    {
        predelayHandle = 0,
        sizeHandle = 1,
        decayHandle = 2,
    };

    double timeMax() const noexcept;
    float midY() const noexcept;
    float maxHalfHeight() const noexcept;
    float plotRight() const noexcept;
    float xForSeconds (double s) const noexcept;
    double secondsForX (float x) const noexcept;
    float envelopeHeight (const float* p, double t60, double t) const noexcept;
    juce::Path bandOutline (const float* p, double t60, bool upper) const;
    juce::Point<float> handlePosition (int handle) const noexcept;
    int handleAt (juce::Point<float> p) const noexcept;
    int selectedHandle() const noexcept;
    void paintWidthArc (juce::Graphics& g, const float* p);

    double frozenTimeMax { 0.0 };
    float dragStartValue { 0.0f };
    float dragStartY { 0.0f };
};
}
