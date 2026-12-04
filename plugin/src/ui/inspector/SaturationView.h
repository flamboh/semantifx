#pragma once

#include "EffectView.h"

#include <array>

namespace semantifx::ui
{
class SaturationView final : public EffectView
{
public:
    explicit SaturationView (UiContext& context);

    void paint (juce::Graphics& g) override;
    void liveTick (double dtSeconds) override;
    void slotChanged() override;

    void mouseMove (const juce::MouseEvent& e) override;
    void mouseExit (const juce::MouseEvent& e) override;
    void mouseDown (const juce::MouseEvent& e) override;
    void mouseDrag (const juce::MouseEvent& e) override;
    void mouseUp (const juce::MouseEvent& e) override;
    void mouseDoubleClick (const juce::MouseEvent& e) override;
    void mouseWheelMove (const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel) override;

private:
    enum Handle
    {
        driveHandle = 0,
        topologyHandle = 1,
    };

    static constexpr int kTrailLength = 18;

    juce::Rectangle<float> plotArea() const noexcept;
    juce::Rectangle<float> harmonicsArea() const noexcept;
    juce::Rectangle<float> trackArea() const noexcept;
    juce::Rectangle<float> gritArea() const noexcept;
    juce::Rectangle<float> hissArea() const noexcept;
    juce::Rectangle<float> toneArea() const noexcept;
    float xForDb (double db) const noexcept;
    float yForDb (double db) const noexcept;
    float xForTopology (float t) const noexcept;
    float topologyForX (float x) const noexcept;
    juce::Point<float> driveHandlePos() const noexcept;
    juce::Path buildTransfer (float drive, float topo, float asym, float grit, bool negative) const;
    int handleAt (juce::Point<float> p) const noexcept;
    juce::String topologyLabel (float t) const;

    void paintTransfer (juce::Graphics& g);
    void paintHarmonics (juce::Graphics& g);
    void paintSide (juce::Graphics& g);
    void paintLeds (juce::Graphics& g, juce::Rectangle<float> r, float lit, float flicker, bool active) const;

    std::array<float, kTrailLength> trail {};
    int trailPos { 0 };
    float inputPeak { 0.0f };
    float hissGate { 0.0f };
    float dragStartValue { 0.0f };
    float dragStartY { 0.0f };
};
}
