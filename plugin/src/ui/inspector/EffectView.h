#pragma once

#include "../UiContext.h"

#include <juce_gui_basics/juce_gui_basics.h>

#include <functional>
#include <optional>

namespace semantifx::ui
{
class EffectView : public juce::Component,
                   public AnimationClock::Client,
                   public juce::SettableTooltipClient
{
public:
    static constexpr float kSideWidth = 300.0f;
    static constexpr float kSplitGap = 12.0f;
    static constexpr float kHandleSize = 14.0f;
    static constexpr float kHandleHit = 11.0f;

    EffectView (UiContext& context, int effectTypeIndex);
    ~EffectView() override;

    void setSlot (int slotIndex);
    int getSlot() const noexcept { return slot; }
    int getTypeIndex() const noexcept { return typeIndex; }

    virtual void refreshFromState() { repaint(); }
    virtual juce::Component* headerAccessory() { return nullptr; }
    virtual void slotChanged() {}
    void animationTick (double dtSeconds, bool liveFrame) override;
    virtual void liveTick (double dtSeconds) { juce::ignoreUnused (dtSeconds); }

    bool cancelActiveDrag();

protected:
    float set (int p) const noexcept { return ctx.paramValue (slot, p); }
    float eff (int p) const noexcept { return ctx.effectiveValue (slot, p); }
    std::optional<float> ghost (int p) const noexcept { return ctx.committedGhostValue (slot, p); }
    bool ghostActive() const noexcept { return ctx.hasCommittedGhost (slot); }
    bool amountReduced() const noexcept { return ctx.amountReduced(); }
    bool locked() const noexcept { return ctx.editsLocked(); }
    const protocol::ParameterSpec& spec (int p) const noexcept;
    juce::Colour identity() const noexcept { return identityFor (typeIndex).colour; }
    double sampleRate() const noexcept { return ctx.state().sampleRate; }
    bool isInspectedLive() const noexcept;

    void beginEdit();
    void edit (int p, float v);
    void endEdit();
    void editDiscrete (int p, float v);

    juce::Rectangle<float> mainArea() const noexcept;
    juce::Rectangle<float> sideArea() const noexcept;
    juce::Rectangle<float> fullArea() const noexcept;

    void drawHandle (juce::Graphics& g, juce::Point<float> pos, juce::Colour colour,
                     bool hollow = false, bool hot = false, float size = kHandleSize) const;
    void drawReadout (juce::Graphics& g, const juce::String& text, juce::Point<float> anchor,
                      juce::Rectangle<float> bounds) const;
    void drawAxisLabel (juce::Graphics& g, const juce::String& text, juce::Rectangle<float> r,
                        juce::Justification just = juce::Justification::centred) const;
    void drawCurveLayers (juce::Graphics& g, const juce::Path& setCurve, const juce::Path* fill,
                          const juce::Path* ghostCurve, juce::Colour colour, bool fillIsHeard) const;
    void drawLockedVeil (juce::Graphics& g, juce::Rectangle<float> r) const;

    UiContext& ctx;
    const int typeIndex;
    int slot { -1 };
    int activeHandle { -1 };
    int hoverHandle { -1 };
    bool gestureOpen { false };
};
}
