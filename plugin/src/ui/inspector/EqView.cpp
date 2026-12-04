#include "EqView.h"

namespace semantifx::ui
{
EqBandShapes::EqBandShapes()
{
    setWantsKeyboardFocus (true);
    setMouseClickGrabsKeyboardFocus (false);
    setTitle ("EQ bands");
}

void EqBandShapes::setState (int selectedBand, const std::array<float, 6>& gains)
{
    if (selectedBand == selected && gains == bandGains)
        return;
    selected = selectedBand;
    bandGains = gains;
    repaint();
}

juce::Rectangle<float> EqBandShapes::cellBounds (int band) const noexcept
{
    const float h = 30.0f;
    return { static_cast<float> (band) * (kCellWidth + kCellGap), (static_cast<float> (getHeight()) - h) * 0.5f, kCellWidth, h };
}

int EqBandShapes::cellAt (juce::Point<float> p) const noexcept
{
    for (int b = 0; b < 6; ++b)
        if (cellBounds (b).expanded (kCellGap * 0.5f, 6.0f).contains (p))
            return b;
    return -1;
}

void EqBandShapes::paint (juce::Graphics& g)
{
    const auto& c = pal();
    for (int b = 0; b < 6; ++b)
    {
        const auto r = cellBounds (b);
        const bool on = b == selected;
        juce::Colour fg = c.onSurfaceVariant;
        if (on)
        {
            g.setColour (c.primaryContainer);
            g.fillRoundedRectangle (r, r.getHeight() * 0.5f);
            fg = c.onPrimaryContainer;
        }
        else if (b == hovered)
        {
            g.setColour (c.onSurface.withAlpha (0.08f));
            g.fillRoundedRectangle (r, r.getHeight() * 0.5f);
            fg = c.onSurface;
        }
        drawGlyph (g, glyphs::eqBand (b, bandGains[static_cast<std::size_t> (b)]), r.withSizeKeepingCentre (18.0f, 18.0f), fg, 1.6f);
    }
    if (hasKeyboardFocus (false))
        drawFocusRing (g, cellBounds (selected), 15.0f);
}

void EqBandShapes::mouseMove (const juce::MouseEvent& e)
{
    const int b = cellAt (e.position);
    if (b != hovered)
    {
        hovered = b;
        repaint();
    }
}

void EqBandShapes::mouseExit (const juce::MouseEvent&)
{
    hovered = -1;
    repaint();
}

void EqBandShapes::mouseDown (const juce::MouseEvent& e)
{
    const int b = cellAt (e.position);
    if (b >= 0 && onSelect)
        onSelect (b);
}

bool EqBandShapes::keyPressed (const juce::KeyPress& key)
{
    if (key == juce::KeyPress::leftKey || key == juce::KeyPress::rightKey)
    {
        const int next = std::clamp (selected + (key == juce::KeyPress::rightKey ? 1 : -1), 0, 5);
        if (next != selected && onSelect)
            onSelect (next);
        return true;
    }
    return false;
}

juce::String EqBandShapes::getTooltip()
{
    const int b = cellAt (getMouseXYRelative().toFloat());
    return b >= 0 ? juce::String (eqBandLongName (b)) : juce::String();
}

EqView::EqView (UiContext& context)
    : FrequencyGraph (context, static_cast<int> (EffectKind::eq))
{
    setDbRange (-12.0, 12.0);
}

int EqView::selectedBand() const noexcept
{
    if (slot < 0)
        return 0;
    return std::clamp (ctx.eqSelectedBand[static_cast<std::size_t> (slot)], 0, 5);
}

void EqView::selectBand (int band)
{
    if (slot < 0)
        return;
    auto& b = ctx.eqSelectedBand[static_cast<std::size_t> (slot)];
    const int clamped = std::clamp (band, 0, 5);
    ctx.focusParam[static_cast<std::size_t> (slot)] = clamped * 3;
    if (b != clamped)
        b = clamped;
    ctx.notifyLocalChange();
    repaint();
}

void EqView::fitDbRange (const float* p) noexcept
{
    if (p == nullptr)
    {
        setDbRange (-12.0, 12.0);
        return;
    }
    const double sr = sampleRate();
    double peak = 0.0;
    for (int b = 0; b < 6; ++b)
    {
        peak = std::max (peak, std::abs (static_cast<double> (p[b * 3])));
        peak = std::max (peak, std::abs (response::eqTotalMagnitudeDb (p, sr, p[b * 3 + 1])));
    }
    const double bound = peak > 10.5 ? 20.0 : 12.0;
    setDbRange (-bound, bound);
}

juce::Point<float> EqView::handlePosition (int band) const noexcept
{
    const float* p = ctx.slotParams (slot);
    if (p == nullptr)
        return {};
    const double f = p[band * 3 + 1];
    const double db = response::eqTotalMagnitudeDb (p, sampleRate(), f);
    return { xForHz (f), yForDb (std::clamp (db, getDbMin() + 0.5, getDbMax() - 0.5)) };
}

int EqView::handleAt (juce::Point<float> p) const noexcept
{
    int best = -1;
    float bestD = kNodeHit;
    const int sel = selectedBand();
    if (handlePosition (sel).getDistanceFrom (p) < kNodeHit)
        return sel;
    for (int b = 0; b < 6; ++b)
    {
        const float d = handlePosition (b).getDistanceFrom (p);
        if (d < bestD)
        {
            best = b;
            bestD = d;
        }
    }
    return best;
}

void EqView::paint (juce::Graphics& g)
{
    const auto& c = pal();
    const float* p = ctx.slotParams (slot);
    fitDbRange (p);
    paintBackdrop (g);
    if (p == nullptr)
        return;
    const double sr = sampleRate();
    const bool scaled = ctx.amountReduced();
    const auto eff = ctx.effectiveParams (slot);
    const float* audible = scaled ? eff.data() : p;
    const auto total = [audible, sr] (double f) { return response::eqTotalMagnitudeDb (audible, sr, f); };
    const auto zero = [] (double) { return 0.0; };

    g.setColour (c.tint);
    g.fillPath (regionBetween (total, zero, kMinHz, kMaxHz, 240));

    const int sel = selectedBand();
    const auto bandFn = [audible, sr, sel] (double f)
    {
        return response::eqBandMagnitudeDb (sel, audible[sel * 3], audible[sel * 3 + 1], audible[sel * 3 + 2], sr, f);
    };
    g.setColour (c.wash);
    g.fillPath (regionBetween (bandFn, zero, kMinHz, kMaxHz, 240));

    if (ghostActive())
    {
        if (const float* gp = ctx.committedParams (slot))
            strokeGhost (g, buildCurve ([gp, sr] (double f) { return response::eqTotalMagnitudeDb (gp, sr, f); }));
    }
    else if (scaled)
    {
        strokeGhost (g, buildCurve ([p, sr] (double f) { return response::eqTotalMagnitudeDb (p, sr, f); }));
    }

    strokeCurve (g, buildCurve (total), c.onSurface, 1.8f);
    for (int b = 0; b < 6; ++b)
        if (b != sel)
            drawNode (g, handlePosition (b), false, hoverHandle == b);
    drawNode (g, handlePosition (sel), true, hoverHandle == sel || activeHandle == sel);
    drawLockedVeil (g);
}

void EqView::mouseMove (const juce::MouseEvent& e)
{
    const int h = handleAt (e.position);
    if (h != hoverHandle)
    {
        hoverHandle = h;
        setMouseCursor (h >= 0 && ! locked() ? juce::MouseCursor::DraggingHandCursor : juce::MouseCursor::NormalCursor);
        setTooltip (h >= 0 ? juce::String (eqBandLongName (h)) : juce::String());
        repaint();
    }
}

void EqView::mouseExit (const juce::MouseEvent&)
{
    if (hoverHandle >= 0)
    {
        hoverHandle = -1;
        repaint();
    }
}

void EqView::mouseDown (const juce::MouseEvent& e)
{
    const int h = handleAt (e.position);
    if (h < 0 || slot < 0)
        return;
    selectBand (h);
    if (locked())
        return;
    activeHandle = h;
    dragStartGain = set (h * 3);
    dragStartY = e.position.y;
    beginEdit();
}

void EqView::mouseDrag (const juce::MouseEvent& e)
{
    if (activeHandle < 0)
        return;
    const int b = activeHandle;
    const auto& lim = response::kEqBandLimits[static_cast<std::size_t> (b)];
    const double f = std::clamp (hzForX (e.position.x), lim.minFreq, lim.maxFreq);
    edit (b * 3 + 1, static_cast<float> (f));
    const float fine = e.mods.isShiftDown() ? 0.25f : 1.0f;
    const double delta = (dbForY (e.position.y) - dbForY (dragStartY)) * fine;
    edit (b * 3, dragStartGain + static_cast<float> (delta));
    repaint();
}

void EqView::mouseUp (const juce::MouseEvent&)
{
    if (activeHandle < 0)
        return;
    activeHandle = -1;
    endEdit();
    repaint();
}

void EqView::mouseDoubleClick (const juce::MouseEvent& e)
{
    const int h = handleAt (e.position);
    if (h < 0 || locked())
        return;
    editDiscrete (h * 3, 0.0f);
    repaint();
}

void EqView::mouseWheelMove (const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel)
{
    const int h = handleAt (e.position);
    if (h < 0 || locked())
        return;
    const int qp = h * 3 + 2;
    const auto& lim = response::kEqBandLimits[static_cast<std::size_t> (h)];
    editDiscrete (qp, static_cast<float> (std::clamp (static_cast<double> (set (qp)) * std::exp (wheel.deltaY * 0.6), lim.minQ, lim.maxQ)));
    selectBand (h);
}
}
