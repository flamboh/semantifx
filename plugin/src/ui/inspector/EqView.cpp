#include "EqView.h"

#include "../../dsp/ResponseMath.h"

namespace semantifx::ui
{
namespace response = semantifx::dsp::response;

EqView::EqView (UiContext& context)
    : FrequencyGraph (context, 1)
{
    rangeControl.setSelected (1);
    rangeControl.setCompact (true);
    rangeControl.setFont (fonts::mono (11.0f, fonts::Weight::medium));
    rangeControl.setTitle ("EQ display range");
    rangeControl.onChange = [this] (int idx) { applyRange (6.0 * (idx + 1)); };
    setDbRange (-12.0, 12.0);
}

int EqView::selectedBand() const noexcept
{
    if (slot < 0)
        return 3;
    return std::clamp (ctx.eqSelectedBand[static_cast<std::size_t> (slot)], 0, 5);
}

void EqView::selectBand (int band)
{
    if (slot < 0)
        return;
    ctx.eqSelectedBand[static_cast<std::size_t> (slot)] = std::clamp (band, 0, 5);
    ctx.notifyLocalChange();
}

void EqView::applyRange (double maxDb)
{
    rangeDb = maxDb;
    setDbRange (-maxDb, maxDb);
    rangeControl.setSelected (juce::roundToInt (maxDb / 6.0) - 1);
    repaint();
}

double EqView::requiredRange() const noexcept
{
    if (slot < 0)
        return 6.0;
    float maxGain = 0.0f;
    for (int b = 0; b < 6; ++b)
        maxGain = std::max (maxGain, std::abs (set (b * 3)));
    if (maxGain > 12.0f)
        return 18.0;
    if (maxGain > 6.0f)
        return 12.0;
    return 6.0;
}

void EqView::autoExpandIfNeeded()
{
    const double need = requiredRange();
    if (need > rangeDb)
        applyRange (need);
}

void EqView::refreshFromState()
{
    if (activeHandle < 0)
        autoExpandIfNeeded();
    repaint();
}

void EqView::slotChanged()
{
    FrequencyGraph::slotChanged();
    applyRange (std::max (12.0, requiredRange()));
}

juce::Point<float> EqView::nodePos (int band) const noexcept
{
    const auto a = plotArea();
    return { xForHz (set (band * 3 + 1)),
             juce::jlimit (a.getY() + 8.0f, a.getBottom() - 8.0f, yForDb (set (band * 3))) };
}

int EqView::hitNode (juce::Point<float> p) const noexcept
{
    if (slot < 0)
        return -1;
    const int sel = selectedBand();
    if (p.getDistanceFrom (nodePos (sel)) <= kHandleHit + 2.0f)
        return sel;
    int best = -1;
    float bestD = kHandleHit + 2.0f;
    for (int b = 5; b >= 0; --b)
    {
        const float d = p.getDistanceFrom (nodePos (b));
        if (d < bestD)
        {
            bestD = d;
            best = b;
        }
    }
    return best;
}

void EqView::paint (juce::Graphics& g)
{
    const double step = rangeDb <= 6.0 ? 3.0 : 6.0;
    paintGrid (g, step);
    if (slot < 0)
        return;
    const auto a = plotArea();
    const double sr = sampleRate();
    const float* setP = ctx.slotParams (slot);
    const auto effP = ctx.effectiveParams (slot);
    const float zeroY = yForDb (0.0);

    paintSpectrum (g);

    g.saveState();
    g.reduceClipRegion (a.toNearestInt());

    const int sel = selectedBand();
    for (int b = 0; b < 6; ++b)
    {
        const float gain = setP[b * 3];
        if (std::abs (gain) <= 0.05f)
            continue;
        const auto band = buildCurve ([&] (double f)
        {
            return response::eqBandMagnitudeDb (b, setP[b * 3], setP[b * 3 + 1], setP[b * 3 + 2], sr, f);
        }, 160);
        const auto c = eqBandColour (b);
        g.setColour (c.withAlpha (b == sel ? 0.2f : 0.12f));
        g.fillPath (closeToBaseline (band, zeroY));
        if (b == sel && (activeHandle == b || adjustingQ))
        {
            g.setColour (c.withAlpha (0.6f));
            g.strokePath (band, juce::PathStrokeType (1.0f));
        }
    }

    const auto sumCurve = buildCurve ([&] (double f) { return response::eqTotalMagnitudeDb (setP, sr, f); });
    juce::Path heardFill;
    const bool heard = amountReduced();
    if (heard)
        heardFill = closeToBaseline (buildCurve ([&] (double f) { return response::eqTotalMagnitudeDb (effP.data(), sr, f); }), zeroY);
    juce::Path ghostCurve;
    const bool hasGhost = ghostActive();
    if (hasGhost)
        ghostCurve = buildCurve ([&] (double f) { return response::eqTotalMagnitudeDb (ctx.committedParams (slot), sr, f); });
    drawCurveLayers (g, sumCurve, heard ? &heardFill : nullptr, hasGhost ? &ghostCurve : nullptr, colours::textPrimary, heard);
    g.restoreState();

    if (activeHandle >= 0)
    {
        const auto& lim = response::kEqBandLimits[static_cast<std::size_t> (activeHandle)];
        const float x0 = xForHz (lim.minFreq);
        const float x1 = xForHz (std::min (lim.maxFreq, 0.46 * sr));
        g.setColour (eqBandColour (activeHandle));
        g.fillRoundedRectangle (juce::Rectangle<float> (x0, a.getBottom() - 3.0f, x1 - x0, 2.0f), 1.0f);
    }

    auto drawNode = [&] (int b)
    {
        const auto pos = nodePos (b);
        const auto c = eqBandColour (b);
        const float gain = setP[b * 3];
        const float q = setP[b * 3 + 2];
        const bool unity = std::abs (gain) <= 0.25f;
        const bool hot = activeHandle == b || hoverHandle == b;
        const float size = 18.0f;
        if (b == sel)
        {
            g.setColour (c.withAlpha (0.18f));
            g.fillEllipse (juce::Rectangle<float> (size + 12.0f, size + 12.0f).withCentre (pos));
        }
        if (std::abs (gain) > 12.0f || q > 4.0f)
        {
            g.setColour (c.withAlpha (0.8f));
            g.drawEllipse (juce::Rectangle<float> (size + 7.0f, size + 7.0f).withCentre (pos), 1.0f);
        }
        drawHandle (g, pos, c, unity, hot, size);
        drawText (g, juce::String (b + 1), juce::Rectangle<float> (size, size).withCentre (pos),
                  fonts::mono (11.0f, fonts::Weight::medium), unity ? c : colours::ink, juce::Justification::centred);
        if (b == 0 || b == 5)
        {
            juce::Path shelf;
            if (b == 0)
            {
                shelf.startNewSubPath (4.0f, 8.0f);
                shelf.lineTo (12.0f, 8.0f);
                shelf.lineTo (20.0f, 16.0f);
            }
            else
            {
                shelf.startNewSubPath (4.0f, 16.0f);
                shelf.lineTo (12.0f, 8.0f);
                shelf.lineTo (20.0f, 8.0f);
            }
            drawGlyph (g, shelf, juce::Rectangle<float> (14.0f, 14.0f).withCentre (pos.translated (0.0f, -17.0f)), c, 1.5f);
        }
    };

    for (int b = 0; b < 6; ++b)
        if (b != sel)
            drawNode (b);
    drawNode (sel);

    const int shown = activeHandle >= 0 ? activeHandle : hoverHandle;
    if (shown >= 0)
    {
        const auto dot = juce::String::fromUTF8 ("  \xc2\xb7  ");
        const auto text = juce::String (eqBandLongName (shown)) + dot + format::hz (setP[shown * 3 + 1]) + dot
                        + format::db (setP[shown * 3]) + dot + "Q " + juce::String (setP[shown * 3 + 2], 2);
        drawReadout (g, text, nodePos (shown), a);
    }

    drawLockedVeil (g, fullArea());
}

void EqView::mouseMove (const juce::MouseEvent& e)
{
    const int h = hitNode (e.position);
    if (h != hoverHandle)
    {
        hoverHandle = h;
        setMouseCursor (h >= 0 && ! locked() ? juce::MouseCursor::DraggingHandCursor : juce::MouseCursor::NormalCursor);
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
    const int h = hitNode (e.position);
    if (h < 0)
        return;
    selectBand (h);
    if (locked())
        return;
    activeHandle = h;
    adjustingQ = e.mods.isAltDown();
    dragStartQ = set (h * 3 + 2);
    dragStartY = e.position.y;
    dragOffset = e.position - nodePos (h);
    beginEdit();
    repaint();
}

void EqView::mouseDrag (const juce::MouseEvent& e)
{
    if (activeHandle < 0)
        return;
    const int b = activeHandle;
    const bool fine = e.mods.isShiftDown();
    if (adjustingQ)
    {
        const float dy = dragStartY - e.position.y;
        edit (b * 3 + 2, dragStartQ * std::exp (dy / (fine ? 600.0f : 90.0f)));
        repaint();
        return;
    }
    const auto& lim = response::kEqBandLimits[static_cast<std::size_t> (b)];
    const auto target = e.position - dragOffset;
    double hz = hzForX (target.x);
    double db = dbForY (target.y);
    if (fine)
    {
        const double curHz = set (b * 3 + 1);
        const double curDb = set (b * 3);
        hz = curHz * std::pow (hz / std::max (curHz, 1.0), 0.1);
        db = curDb + 0.1 * (db - curDb);
    }
    hz = std::clamp (hz, lim.minFreq, lim.maxFreq);
    db = std::clamp (db, -18.0, 18.0);
    edit (b * 3 + 1, static_cast<float> (hz));
    edit (b * 3, static_cast<float> (db));
    repaint();
}

void EqView::mouseUp (const juce::MouseEvent&)
{
    if (activeHandle < 0)
        return;
    activeHandle = -1;
    adjustingQ = false;
    endEdit();
    autoExpandIfNeeded();
    repaint();
}

void EqView::mouseDoubleClick (const juce::MouseEvent& e)
{
    if (locked())
        return;
    const int h = hitNode (e.position);
    if (h >= 0)
        editDiscrete (h * 3, 0.0f);
}

void EqView::mouseWheelMove (const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel)
{
    if (wheel.isInertial || locked())
        return;
    const int h = hitNode (e.position);
    if (h < 0)
        return;
    const float raw = wheel.deltaY;
    if (juce::approximatelyEqual (raw, 0.0f))
        return;
    selectBand (h);
    const float step = (wheel.isSmooth ? raw * 0.6f : (raw > 0.0f ? 0.06f : -0.06f)) * (e.mods.isShiftDown() ? 0.1f : 1.0f);
    adjustingQ = true;
    editDiscrete (h * 3 + 2, set (h * 3 + 2) * std::exp (step));
    adjustingQ = false;
    repaint();
}
}
