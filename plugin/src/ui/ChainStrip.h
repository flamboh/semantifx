#pragma once

#include "UiContext.h"

#include <memory>
#include <vector>

namespace semantifx::ui
{
class ChainStrip;

class ModuleCard final : public juce::Component
{
public:
    static constexpr float kMargin = 7.0f;

    ModuleCard (UiContext& context, ChainStrip& owner, int slotIndex, bool ghost);

    int getSlot() const noexcept { return slot; }
    bool isGhost() const noexcept { return ghostCard; }
    void setGhost (bool g) noexcept { ghostCard = g; }
    float cardWidth() const noexcept { return static_cast<float> (getWidth()) - 2.0f * kMargin; }
    juce::Rectangle<float> cardBounds() const noexcept;

    float targetX { 0.0f };
    float currentX { 0.0f };
    bool lifted { false };

    void paint (juce::Graphics& g) override;
    void mouseEnter (const juce::MouseEvent& e) override;
    void mouseExit (const juce::MouseEvent& e) override;
    void mouseMove (const juce::MouseEvent& e) override;
    void mouseDown (const juce::MouseEvent& e) override;
    void mouseDrag (const juce::MouseEvent& e) override;
    void mouseUp (const juce::MouseEvent& e) override;
    bool keyPressed (const juce::KeyPress& key) override;
    void focusGained (FocusChangeType) override { repaint(); }
    void focusLost (FocusChangeType) override { repaint(); }
    std::unique_ptr<juce::AccessibilityHandler> createAccessibilityHandler() override;

private:
    enum class Zone
    {
        body,
        power,
        menu,
        remove,
    };

    Zone zoneAt (juce::Point<float> p) const;
    juce::Rectangle<float> powerBounds() const;
    juce::Rectangle<float> menuBounds() const;
    juce::Rectangle<float> removeBounds() const;

    UiContext& ctx;
    ChainStrip& strip;
    const int slot;
    bool ghostCard { false };
    bool hovering { false };
    Zone hoverZone { Zone::body };
    Zone downZone { Zone::body };
    bool dragging { false };
};

class ChainStrip final : public juce::Component,
                         public UiContext::Listener,
                         public AnimationClock::Client,
                         private juce::Timer
{
public:
    static constexpr float kCableY = 94.0f;
    static constexpr float kCardTop = 4.0f;
    static constexpr float kCardHeight = 80.0f;
    static constexpr float kBandHeight = 112.0f;

    explicit ChainStrip (UiContext& context);
    ~ChainStrip() override;

    void uiStateChanged() override;
    void animationTick (double dtSeconds, bool liveFrame) override;
    void paint (juce::Graphics& g) override;
    void paintOverChildren (juce::Graphics& g) override;
    void resized() override;
    bool hitTest (int x, int y) override;

    void beginCardDrag (ModuleCard& card, const juce::MouseEvent& e);
    void dragCard (ModuleCard& card, const juce::MouseEvent& e);
    void endCardDrag (ModuleCard& card, bool commit);
    bool cancelDrag();
    void openPalette (juce::Rectangle<int> anchorInOverlay, int insertIndex);
    void openPaletteFromAddTile();
    void openCardMenu (ModuleCard& card);
    int positionOf (int slotIndex) const noexcept;
    void moveSelection (int delta);
    void focusSelectedCard();

private:
    class Content;
    class AddTile;

    void timerCallback() override;
    void rebuildCards();
    void layoutCards (bool snap);
    float cardWidthFor (int count, float available, float& gapOut) const noexcept;
    int predictedIndex (float x) const;
    juce::Colour cableColour() const;
    float jackY() const noexcept { return kCableY; }
    void paintContent (juce::Graphics& g, juce::Component& c);
    void contentHover (juce::Point<float> p);
    void contentClick (juce::Point<float> p);

    UiContext& ctx;
    juce::Viewport viewport;
    std::unique_ptr<Content> content;
    std::vector<std::unique_ptr<ModuleCard>> cards;
    std::unique_ptr<AddTile> addTile;
    std::vector<int> displayOrder;
    std::vector<bool> displayGhost;
    ModuleCard* dragCardPtr { nullptr };
    int dragFromIndex { -1 };
    int dragInsertIndex { -1 };
    float dragGrabOffset { 0.0f };
    float cardW { 148.0f };
    float gap { 24.0f };
    int gapHover { -1 };
    int gapHoverPending { -1 };
    double pulsePhase { 0.0 };
    float outputLevel { 0.0f };

    friend class ModuleCard;
};
}
