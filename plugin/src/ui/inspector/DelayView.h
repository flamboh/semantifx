#pragma once

#include "EffectView.h"

#include <array>

namespace semantifx::ui
{
class DelayView final : public EffectView
{
public:
    explicit DelayView (UiContext& context);

    void refreshFromState() override;
    void paint (juce::Graphics& g) override;
    void resized() override;
    void mouseMove (const juce::MouseEvent& e) override;
    void mouseExit (const juce::MouseEvent& e) override;
    void mouseDown (const juce::MouseEvent& e) override;
    void mouseDrag (const juce::MouseEvent& e) override;
    void mouseUp (const juce::MouseEvent& e) override;
    void mouseDoubleClick (const juce::MouseEvent& e) override;

private:
    static constexpr int kMaxTaps = 48;

    enum HandleId
    {
        handleTime = 0,
        handleFeedback = 1,
        handleHighpass = 2,
        handleDamping = 3,
        handlePingPong = 4,
    };

    struct TapSet
    {
        std::array<float, kMaxTaps> left {};
        std::array<float, kMaxTaps> right {};
        int count { 0 };
        double timeMs { 280.0 };
        bool valid { false };
    };

    TapSet computeTaps (const float* params) const;
    void recompute();
    void updateRange();
    double neededRangeSeconds() const noexcept;

    juce::Rectangle<float> timelineArea() const noexcept;
    float xForSeconds (double s) const noexcept;
    double secondsForX (float x) const noexcept;
    float laneHeight() const noexcept;
    float yLeft (float amp) const noexcept;
    float yRight (float amp) const noexcept;
    juce::Rectangle<float> tonePlotArea() const noexcept;
    float xForToneHz (double hz) const noexcept;
    float yForToneDb (double db) const noexcept;
    juce::Rectangle<float> pingTrackArea() const noexcept;

    juce::Point<float> handlePosition (int id) const noexcept;
    int hitHandle (juce::Point<float> p) const noexcept;
    int paramForHandle (int id) const noexcept;
    juce::String handleReadout (int id) const;
    juce::Path tapEnvelope (const TapSet& taps, bool leftLane) const;
    juce::Path toneCurve (const float* params) const;
    float feedbackSlope() const noexcept;

    void paintTimeline (juce::Graphics& g);
    void paintToneWindow (juce::Graphics& g);

    TapSet setTaps;
    TapSet heardTaps;
    TapSet ghostTaps;
    juce::Path toneSet;
    juce::Path toneHeard;
    juce::Path toneGhost;
    bool hasToneGhost { false };
    double rangeSeconds { 1.0 };
    float dragValue { 0.0f };
    juce::Point<float> lastDragPos;
};
}
