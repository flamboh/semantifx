#pragma once

#include "../UiContext.h"
#include "../../dsp/ResponseMath.h"

#include <juce_gui_basics/juce_gui_basics.h>

#include <functional>
#include <optional>

namespace semantifx::ui
{
namespace response = semantifx::dsp::response;

class EffectView : public juce::Component,
                   public AnimationClock::Client,
                   public juce::SettableTooltipClient
{
public:
    static constexpr float kNodeHit = 13.0f;
    static constexpr float kAxisBand = 24.0f;

    EffectView (UiContext& context, int effectTypeIndex);
    ~EffectView() override;

    void setSlot (int slotIndex);
    int getSlot() const noexcept { return slot; }
    int getTypeIndex() const noexcept { return typeIndex; }

    virtual void refreshFromState() { repaint(); }
    virtual void slotChanged() {}
    void animationTick (double dtSeconds, bool liveFrame) override;
    virtual void liveTick (double dtSeconds) { juce::ignoreUnused (dtSeconds); }

    bool cancelActiveDrag();

protected:
    float set (int p) const noexcept { return ctx.paramValue (slot, p); }
    float eff (int p) const noexcept { return ctx.effectiveValue (slot, p); }
    std::optional<float> ghost (int p) const noexcept { return ctx.committedGhostValue (slot, p); }
    bool ghostActive() const noexcept { return ctx.hasCommittedGhost (slot); }
    float ghostOr (int p) const noexcept { return ghost (p).value_or (set (p)); }
    bool locked() const noexcept { return ctx.editsLocked(); }
    const protocol::ParameterSpec& spec (int p) const noexcept;
    double sampleRate() const noexcept { return ctx.state().sampleRate; }
    bool isInspectedLive() const noexcept;

    void beginEdit();
    void edit (int p, float v);
    void endEdit();
    void editDiscrete (int p, float v);
    void touchParam (int p);

    juce::Rectangle<float> canvas() const noexcept { return getLocalBounds().toFloat(); }
    float axisY() const noexcept { return static_cast<float> (getHeight()) - 12.0f; }

    static juce::Colour gridColour();
    void drawGridV (juce::Graphics& g, float x, float y0, float y1) const;
    void drawGridH (juce::Graphics& g, float y, float x0, float x1, bool strong = false) const;
    void drawTick (juce::Graphics& g, const juce::String& text, juce::Rectangle<float> r,
                   juce::Justification just = juce::Justification::centredLeft) const;
    void drawNode (juce::Graphics& g, juce::Point<float> pos, bool selected, bool hot) const;
    void strokeCurve (juce::Graphics& g, const juce::Path& p, juce::Colour colour, float width = 1.6f) const;
    void strokeGhost (juce::Graphics& g, const juce::Path& p) const;
    void drawLockedVeil (juce::Graphics& g) const;

    UiContext& ctx;
    const int typeIndex;
    int slot { -1 };
    int activeHandle { -1 };
    int hoverHandle { -1 };
    bool gestureOpen { false };
};
}
