#pragma once

#include "EffectView.h"

namespace semantifx::ui
{
class ModulationView final : public EffectView
{
public:
    explicit ModulationView (UiContext& context);

    void paint (juce::Graphics& g) override;
    void liveTick (double dtSeconds) override;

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
        phaseHandle = 0,
    };

    static constexpr double kWindowSeconds = 2.0;

    struct Params
    {
        double base;
        double rate;
        double depth;
        double drift;
        double stereo;
    };

    bool motionPaused() const noexcept;
    Params setParams() const noexcept;
    Params heardParams() const noexcept;
    juce::Rectangle<float> plotArea() const noexcept;
    juce::Point<float> orbitCentre() const noexcept;
    float orbitRadius() const noexcept;
    float xForTime (double t) const noexcept;
    float yForMs (double ms) const noexcept;
    double delayAt (const Params& p, double t, double phi) const noexcept;
    juce::Path buildTrace (const Params& p, double phi) const;
    juce::Point<float> orbitPoint (double angle, double drift) const noexcept;
    juce::String characterTag() const;
    int handleAt (juce::Point<float> p) const noexcept;
    void setPhaseFromPoint (juce::Point<float> p);

    void paintLfo (juce::Graphics& g);
    void paintOrbit (juce::Graphics& g);

    double playTime { 0.0 };
    double orbitAngle { 0.0 };
    double yMinMs { 0.0 };
    double yMaxMs { 20.0 };
};
}
