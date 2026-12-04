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

    static int topologyIndex (float topology) noexcept;
    static float topologyValue (int index) noexcept;

private:
    static constexpr double kMinDb = -48.0;
    static constexpr double kMaxDb = 0.0;
    static constexpr int kHarmonics = 10;

    float splitX() const noexcept;
    float baselineY() const noexcept;
    float pxPerDb() const noexcept;
    float xForDb (double db) const noexcept;
    double dbForX (float x) const noexcept;
    float yForDb (double db) const noexcept;
    double outputDb (const float* p, double inputDb) const noexcept;
    juce::Point<float> driveHandle() const noexcept;
    std::array<float, kHarmonics> harmonicsDb (const float* p) const noexcept;
    void paintTransfer (juce::Graphics& g, const float* p);
    void paintHarmonics (juce::Graphics& g, const float* p);

    float inputPeak { 0.0f };
};
}
