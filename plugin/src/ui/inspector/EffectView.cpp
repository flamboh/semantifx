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

void EffectView::touchParam (int p)
{
    if (slot < 0)
        return;
    auto& f = ctx.focusParam[static_cast<std::size_t> (slot)];
    if (f != p)
    {
        f = p;
        ctx.notifyLocalChange();
    }
}

juce::Colour EffectView::gridColour()
{
    const auto& c = pal();
    return currentThemeMode() == ThemeMode::Dark ? c.outlineVariant.withAlpha (0.75f) : c.outlineVariant.withAlpha (0.8f);
}

void EffectView::drawGridV (juce::Graphics& g, float x, float y0, float y1) const
{
    drawVLine (g, x, y0, y1, gridColour());
}

void EffectView::drawGridH (juce::Graphics& g, float y, float x0, float x1, bool strong) const
{
    drawHLine (g, y, x0, x1, strong ? pal().outlineVariant.brighter (currentThemeMode() == ThemeMode::Dark ? 0.25f : 0.0f) : gridColour());
}

void EffectView::drawTick (juce::Graphics& g, const juce::String& text, juce::Rectangle<float> r, juce::Justification just) const
{
    const auto col = pal().onSurfaceVariant.withAlpha (currentThemeMode() == ThemeMode::Dark ? 0.78f : 0.86f);
    drawText (g, text, r, fonts::ui (10.5f), col, just);
}

void EffectView::drawNode (juce::Graphics& g, juce::Point<float> pos, bool selected, bool hot) const
{
    const auto& c = pal();
    if (selected)
    {
        drawHalo (g, pos, hot ? 6.0f : 5.5f, hot ? 12.5f : 11.0f);
        return;
    }
    const float r = hot ? 5.5f : 4.75f;
    const auto box = juce::Rectangle<float> (r * 2.0f, r * 2.0f).withCentre (pos);
    g.setColour (c.surface);
    g.fillEllipse (box);
    g.setColour (c.onSurface);
    g.drawEllipse (box.reduced (0.75f), 1.5f);
}

void EffectView::strokeCurve (juce::Graphics& g, const juce::Path& p, juce::Colour colour, float width) const
{
    g.setColour (colour);
    g.strokePath (p, juce::PathStrokeType (width, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
}

void EffectView::strokeGhost (juce::Graphics& g, const juce::Path& p) const
{
    g.setColour (pal().outline);
    drawDashedPath (g, p, 1.3f, 2.5f, 4.0f);
}

void EffectView::drawLockedVeil (juce::Graphics& g) const
{
    if (! locked())
        return;
    const float pulse = 0.5f + 0.5f * std::sin (static_cast<float> (ctx.clock.now()) * 3.0f);
    g.setColour (pal().tertiary.withAlpha (0.025f + 0.025f * pulse));
    g.fillRect (canvas());
}
}
