#pragma once

#include "EffectView.h"

#include <array>

namespace semantifx::ui
{
class CompressorView final : public EffectView
{
public:
    explicit CompressorView (UiContext& context);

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
    static constexpr double kMinDb = -60.0;
    static constexpr double kMaxDb = 0.0;
    static constexpr float kMaxGrDb = 18.0f;
    static constexpr int kHistory = 240;

    float splitX() const noexcept;
    float baselineY() const noexcept;
    float xForDb (double db) const noexcept;
    double dbForX (float x) const noexcept;
    float yForDb (double db) const noexcept;
    double outputDb (const float* p, double inputDb) const noexcept;
    juce::Point<float> thresholdHandle() const noexcept;
    juce::Rectangle<float> traceArea() const noexcept;
    float yForGr (float gr) const noexcept;
    void paintTransfer (juce::Graphics& g, const float* p);
    void paintTrace (juce::Graphics& g);

    std::array<float, kHistory> history {};
    int writeIndex { 0 };
    float latestInputDb { -120.0f };
    float latestGrDb { 0.0f };
    float shownGrDb { 0.0f };
};
}
