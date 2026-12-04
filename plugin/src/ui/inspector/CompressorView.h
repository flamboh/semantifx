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
    void resized() override;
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
        thresholdHandle = 0,
        ratioHandle = 1,
    };

    static constexpr int kHistory = 128;

    juce::Rectangle<float> plotArea() const noexcept;
    juce::Rectangle<float> timelineArea() const noexcept;
    juce::Rectangle<float> meterArea() const noexcept;
    juce::Rectangle<float> sketchArea() const noexcept;
    float xForIn (double db) const noexcept;
    double inForX (float x) const noexcept;
    float yForDb (double db) const noexcept;
    double ratioHandleInputDb (double thresholdDb) const noexcept;
    juce::Point<float> thresholdPos() const noexcept;
    juce::Point<float> ratioPos() const noexcept;
    juce::Path buildCurve (double th, double ratio, double knee, double makeup) const;
    int handleAt (juce::Point<float> p) const noexcept;

    void paintPlot (juce::Graphics& g);
    void paintTimeline (juce::Graphics& g);
    void paintSide (juce::Graphics& g);

    SegmentedControl zoom { juce::StringArray { "1s", "4s" } };
    std::array<float, kHistory> inputHistory {};
    std::array<float, kHistory> grHistory {};
    int historyPos { 0 };
    float latestInputDb { -120.0f };
    float latestGrDb { 0.0f };
    float holdGrDb { 0.0f };
    double holdTimer { 0.0 };
    float dragStartValue { 0.0f };
    float dragStartCoord { 0.0f };
};
}
