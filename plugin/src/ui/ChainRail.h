#pragma once

#include "UiContext.h"

#include <array>
#include <vector>

namespace semantifx::ui
{
class ChainRail final : public juce::Component,
                        public UiContext::Listener,
                        public AnimationClock::Client,
                        public juce::TooltipClient
{
public:
    static constexpr int kHeight = 76;
    static constexpr float kTileTop = 10.0f;
    static constexpr float kTileHeight = 56.0f;

    explicit ChainRail (UiContext& context);
    ~ChainRail() override;

    void uiStateChanged() override;
    void animationTick (double dtSeconds, bool liveFrame) override;
    void paint (juce::Graphics& g) override;
    void resized() override;
    void mouseMove (const juce::MouseEvent& e) override;
    void mouseExit (const juce::MouseEvent& e) override;
    void mouseDown (const juce::MouseEvent& e) override;
    void mouseDrag (const juce::MouseEvent& e) override;
    void mouseUp (const juce::MouseEvent& e) override;
    void mouseWheelMove (const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel) override;
    bool keyPressed (const juce::KeyPress& key) override;
    juce::String getTooltip() override;

    bool cancelDrag();
    void openAddPalette (int insertIndex = -1);
    void openTileMenu (int slotIndex);
    void simulateDragForTesting (int fromIndex, float pointerX);
    juce::Rectangle<float> tileBoundsForSlot (int slotIndex) const;
    bool isScrollable() const noexcept { return maxScroll > 0.5f; }
    void setScrollFractionForTesting (float fraction);

private:
    enum class Density
    {
        normal,
        compact,
        mini,
    };

    enum class Target
    {
        none,
        tile,
        power,
        remove,
        add,
        meterIn,
        meterOut,
    };

    struct Tile
    {
        int slot { -1 };
        int chainIndex { -1 };
        bool ghost { false };
        juce::Rectangle<float> bounds;
    };

    struct Hit
    {
        Target target { Target::none };
        int tile { -1 };
    };

    struct MeterState
    {
        std::array<float, 2> level {};
        std::array<float, 2> peakDb {{ -120.0f, -120.0f }};
        std::array<bool, 2> clip {};
    };

    void rebuild();
    void layoutTiles();
    juce::Rectangle<float> viewport() const noexcept;
    float minimumTileWidth() const;
    void setScrollTarget (float target, bool immediate);
    void revealSlot (int slotIndex, bool immediate);
    void updateDropGap();
    void paintEdgeFades (juce::Graphics& g);
    Hit findTarget (juce::Point<float> p) const;
    juce::Rectangle<float> powerBounds (const Tile& t) const;
    juce::Rectangle<float> removeBounds (const Tile& t) const;
    juce::Rectangle<float> meterBounds (bool input) const;
    int insertionGapFor (float centreX) const;
    float gapX (int gapIndex) const;
    juce::String summaryFor (int slot) const;
    void paintTile (juce::Graphics& g, const Tile& t, juce::Rectangle<float> r, bool lifted);
    void paintMeter (juce::Graphics& g, bool input, const MeterState& m);
    void updateMeters (double dt);

    UiContext& ctx;
    std::vector<Tile> tiles;
    juce::Rectangle<float> addBounds;
    bool showAdd { true };
    Density density { Density::normal };
    float tileWidth { 148.0f };
    float gap { 10.0f };
    juce::Rectangle<float> viewArea;
    float scrollX { 0.0f };
    float scrollTarget { 0.0f };
    float maxScroll { 0.0f };
    float autoScrollSpeed { 0.0f };
    float lastDragPointerX { 0.0f };
    int revealedSlot { -1 };
    Hit hover;
    int pressedTile { -1 };
    Target pressedTarget { Target::none };
    bool dragging { false };
    float dragX { 0.0f };
    float grabOffset { 0.0f };
    int dropGap { -1 };
    MeterState inMeter;
    MeterState outMeter;
};
}
