#pragma once

#include "EffectView.h"

#include <array>
#include <vector>

namespace semantifx::ui
{
class ReverbView final : public EffectView
{
public:
    explicit ReverbView (UiContext& context);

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
    enum HandleId
    {
        handlePredelay = 0,
        handleDecay = 1,
        handleDamping = 2,
        handleSize = 3,
        handleWidth = 4,
    };

    struct Geometry
    {
        juce::Path fan;
        juce::Path broadband;
        juce::Path broadbandFill;
        juce::Path lowBand;
        juce::Path highBand;
        std::array<juce::Point<float>, 12> stemTops {};
        std::array<float, 12> erPan {};
        std::array<float, 12> erTimeNorm {};
        std::array<float, 12> erGainDb {};
        std::array<float, 8> t60s {};
        double predelayMs { 0.0 };
        bool valid { false };
    };

    Geometry buildGeometry (const float* params) const;
    void recompute();

    juce::Rectangle<float> energyArea() const noexcept;
    float xForSeconds (double s) const noexcept;
    double secondsForX (float x) const noexcept;
    float yForDb (double db) const noexcept;

    juce::Point<float> listenerPoint() const noexcept;
    float maxArcRadius() const noexcept;
    float arcRadiusFor (float size) const noexcept;
    float roomHalfWidthFor (float size) const noexcept;
    float spreadFor (float width) const noexcept;

    juce::Point<float> handlePosition (int id) const noexcept;
    int hitHandle (juce::Point<float> p) const noexcept;
    int paramForHandle (int id) const noexcept;
    juce::String handleReadout (int id) const;

    void paintEnergy (juce::Graphics& g);
    void paintWidthField (juce::Graphics& g);

    Geometry setGeo;
    Geometry heardGeo;
    Geometry ghostGeo;
    bool heardDiffers { false };
    juce::Point<float> dragPoint;
    juce::Point<float> lastDragPos;
};
}
