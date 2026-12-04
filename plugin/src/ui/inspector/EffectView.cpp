#include "EffectView.h"

namespace semantifx::ui
{
EffectView::EffectView (UiContext& context, int effectTypeIndex)
    : ctx (context),
      typeIndex (effectTypeIndex)
{
    setOpaque (false);
    setWantsKeyboardFocus (false);
    ctx.clock.add (this);
}

EffectView::~EffectView()
{
    ctx.clock.remove (this);
    if (gestureOpen)
        ctx.endParamGesture();
}

void EffectView::setSlot (int slotIndex)
{
    if (slot == slotIndex)
        return;
    cancelActiveDrag();
    slot = slotIndex;
    slotChanged();
    refreshFromState();
}

bool EffectView::cancelActiveDrag()
{
    if (activeHandle < 0)
        return false;
    activeHandle = -1;
    endEdit();
    repaint();
    return true;
}

void EffectView::animationTick (double dtSeconds, bool liveFrame)
{
    if (! liveFrame)
        return;
    for (const juce::Component* c = this; c != nullptr; c = c->getParentComponent())
        if (! c->isVisible())
            return;
    liveTick (dtSeconds);
}

const protocol::ParameterSpec& EffectView::spec (int p) const noexcept
{
    const auto& type = protocol::effectTypes[static_cast<std::size_t> (typeIndex)];
    return protocol::parameters[type.firstParameter + static_cast<std::size_t> (std::clamp (p, 0, static_cast<int> (type.parameterCount) - 1))];
}

bool EffectView::isInspectedLive() const noexcept
{
    return slot >= 0 && ctx.isInAudible (slot) && ! ctx.isBypassed (slot);
}

void EffectView::beginEdit()
{
    if (gestureOpen || locked())
        return;
    gestureOpen = true;
    ctx.beginParamGesture();
}

void EffectView::edit (int p, float v)
{
    if (! gestureOpen)
        return;
    const auto& s = spec (p);
    ctx.setParam (slot, p, std::clamp (v, s.minimum, s.maximum));
}

void EffectView::endEdit()
{
    if (! gestureOpen)
        return;
    gestureOpen = false;
    ctx.endParamGesture();
}

void EffectView::editDiscrete (int p, float v)
{
    if (locked())
        return;
    beginEdit();
    edit (p, v);
    endEdit();
}

juce::Rectangle<float> EffectView::fullArea() const noexcept
{
    return getLocalBounds().toFloat();
}

juce::Rectangle<float> EffectView::mainArea() const noexcept
{
    auto r = fullArea();
    return r.withTrimmedRight (kSideWidth + kSplitGap);
}

juce::Rectangle<float> EffectView::sideArea() const noexcept
{
    auto r = fullArea();
    return r.removeFromRight (kSideWidth);
}

void EffectView::drawHandle (juce::Graphics& g, juce::Point<float> pos, juce::Colour colour,
                             bool hollow, bool hot, float size) const
{
    const float s = hot ? size + 2.0f : size;
    auto r = juce::Rectangle<float> (s, s).withCentre (pos);
    g.setColour (juce::Colours::black.withAlpha (0.45f));
    g.fillEllipse (r.translated (0.0f, 1.0f).expanded (1.0f));
    if (hollow)
    {
        g.setColour (colours::well);
        g.fillEllipse (r);
        g.setColour (colour);
        g.drawEllipse (r.reduced (1.0f), 2.0f);
    }
    else
    {
        g.setColour (colour);
        g.fillEllipse (r);
        g.setColour (colours::well);
        g.drawEllipse (r.reduced (0.75f), 1.5f);
    }
    if (hot)
    {
        g.setColour (colour.withAlpha (0.25f));
        g.drawEllipse (r.expanded (3.0f), 2.0f);
    }
}

void EffectView::drawReadout (juce::Graphics& g, const juce::String& text, juce::Point<float> anchor,
                              juce::Rectangle<float> bounds) const
{
    const auto font = fonts::mono (13.0f, fonts::Weight::medium);
    const float w = fonts::textWidth (font, text) + 16.0f;
    auto r = juce::Rectangle<float> (w, 22.0f).withCentre (anchor.translated (0.0f, -24.0f));
    r = r.constrainedWithin (bounds.reduced (4.0f));
    g.setColour (juce::Colours::black.withAlpha (0.4f));
    g.fillRoundedRectangle (r.translated (0.0f, 1.0f), 5.0f);
    g.setColour (colours::raised);
    g.fillRoundedRectangle (r, 5.0f);
    g.setColour (colours::lineStrong);
    g.drawRoundedRectangle (r.reduced (0.5f), 5.0f, hairline (g));
    drawText (g, text, r, font, colours::textPrimary, juce::Justification::centred);
}

void EffectView::drawAxisLabel (juce::Graphics& g, const juce::String& text, juce::Rectangle<float> r,
                                juce::Justification just) const
{
    drawText (g, text, r, fonts::ui (11.0f, fonts::Weight::medium), colours::textTertiary, just);
}

void EffectView::drawCurveLayers (juce::Graphics& g, const juce::Path& setCurve, const juce::Path* fill,
                                  const juce::Path* ghostCurve, juce::Colour colour, bool fillIsHeard) const
{
    if (fill != nullptr)
    {
        g.setColour (colour.withAlpha (fillIsHeard ? 0.24f : 0.14f));
        g.fillPath (*fill);
        if (fillIsHeard)
        {
            g.setColour (colour.withAlpha (0.4f));
            g.strokePath (*fill, juce::PathStrokeType (1.0f));
        }
    }

    if (ghostCurve != nullptr)
    {
        g.setColour (colour.withAlpha (0.55f));
        drawDashedPath (g, *ghostCurve, 1.5f, 5.0f, 4.0f);
    }

    g.setColour (colour);
    g.strokePath (setCurve, juce::PathStrokeType (2.0f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
}

void EffectView::drawLockedVeil (juce::Graphics& g, juce::Rectangle<float> r) const
{
    if (! locked())
        return;
    const float pulse = 0.5f + 0.5f * std::sin (static_cast<float> (ctx.clock.now()) * 3.0f);
    g.setColour (colours::info.withAlpha (0.05f + 0.04f * pulse));
    g.fillRoundedRectangle (r, 8.0f);
}
}
