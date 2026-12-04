#include "FilterView.h"

#include "../../dsp/ResponseMath.h"

namespace semantifx::ui
{
namespace response = semantifx::dsp::response;

FilterView::FilterView (UiContext& context)
    : FrequencyGraph (context, 0)
{
    setDbRange (-48.0, 12.0);
}

double FilterView::curveDb (const float* p, double hz) const noexcept
{
    return response::filterMagnitudeDb (p[0], p[1], p[2], p[3], sampleRate(), hz);
}

juce::Point<float> FilterView::handlePos (int handle) const noexcept
{
    const auto a = plotArea();
    const float* p = ctx.slotParams (slot);
    if (p == nullptr)
        return {};
    const double f = handle == hpfHandle ? p[0] : p[2];
    const double db = curveDb (p, f);
    return { xForHz (f), juce::jlimit (a.getY() + 7.0f, a.getBottom() - 7.0f, yForDb (db)) };
}

int FilterView::hitHandle (juce::Point<float> pt) const noexcept
{
    if (slot < 0)
        return -1;
    int best = -1;
    float bestD = kHandleHit + 2.0f;
    for (int h : { lpfHandle, hpfHandle })
    {
        const float d = pt.getDistanceFrom (handlePos (h));
        if (d < bestD)
        {
            bestD = d;
            best = h;
        }
    }
    return best;
}

void FilterView::paint (juce::Graphics& g)
{
    paintGrid (g, 12.0);
    if (slot < 0)
        return;
    const auto a = plotArea();
    const auto col = identity();
    const double sr = sampleRate();
    const float* setP = ctx.slotParams (slot);
    const auto effP = ctx.effectiveParams (slot);
    const double nyquistLimit = 0.46 * sr;

    paintSpectrum (g);

    g.saveState();
    g.reduceClipRegion (a.toNearestInt());

    if (nyquistLimit < kMaxHz)
    {
        const float x = xForHz (nyquistLimit);
        auto hatch = juce::Rectangle<float> (x, a.getY(), a.getRight() - x, a.getHeight());
        g.setColour (colours::warn.withAlpha (0.05f));
        g.fillRect (hatch);
        g.setColour (colours::warn.withAlpha (0.18f));
        for (float hx = hatch.getX() - hatch.getHeight(); hx < hatch.getRight(); hx += 8.0f)
            g.drawLine (hx, hatch.getBottom(), hx + hatch.getHeight(), hatch.getY(), hairline (g));
        drawAxisLabel (g, "above 0.46 sr", hatch.withHeight (18.0f).translated (0.0f, 4.0f));
    }

    const bool hpfOpen = setP[0] <= 21.0f;
    const bool lpfOpen = setP[2] >= 19500.0f;
    if (hpfOpen)
    {
        g.setColour (col.withAlpha (0.05f));
        g.fillRect (a.withWidth (std::max (24.0f, xForHz (40.0) - a.getX())));
    }
    if (lpfOpen)
    {
        const float x = xForHz (12000.0);
        g.setColour (col.withAlpha (0.05f));
        g.fillRect (a.withLeft (x));
    }

    const auto setCurve = buildCurve ([&] (double f) { return curveDb (setP, f); });
    const float base = a.getBottom() + 2.0f;
    juce::Path fill;
    const bool heard = amountReduced();
    if (heard)
        fill = closeToBaseline (buildCurve ([&] (double f) { return curveDb (effP.data(), f); }), base);
    else
        fill = closeToBaseline (setCurve, base);
    juce::Path ghostCurve;
    const bool hasGhost = ghostActive();
    if (hasGhost)
        ghostCurve = buildCurve ([&] (double f) { return curveDb (ctx.committedParams (slot), f); });
    drawCurveLayers (g, setCurve, &fill, hasGhost ? &ghostCurve : nullptr, col, heard);
    g.restoreState();

    const double effLpf = response::effectiveFilterLpfHz (setP[0], setP[2], sr);
    const double effHpf = response::effectiveFilterHpfHz (setP[0], sr);
    const bool lpfHeld = std::abs (effLpf - static_cast<double> (setP[2])) > 0.5;

    juce::String pass = format::hz (effHpf) + juce::String::fromUTF8 ("  \xe2\x80\x94  ") + format::hz (effLpf);
    if (hpfOpen && lpfOpen)
        pass = "Open  " + juce::String::fromUTF8 ("\xc2\xb7") + "  full range";
    const float passX = 0.5f * (xForHz (std::max (effHpf, kMinHz)) + xForHz (std::min (effLpf, kMaxHz)));
    const auto passFont = fonts::mono (13.0f, fonts::Weight::medium);
    const float pw = fonts::textWidth (passFont, pass) + 20.0f;
    auto passBox = juce::Rectangle<float> (pw, 22.0f).withCentre ({ passX, a.getY() + 16.0f }).constrainedWithin (a.reduced (6.0f));
    g.setColour (colours::well.withAlpha (0.85f));
    g.fillRoundedRectangle (passBox, 11.0f);
    g.setColour (col.withAlpha (0.35f));
    g.drawRoundedRectangle (passBox.reduced (0.5f), 11.0f, hairline (g));
    drawText (g, pass, passBox, passFont, colours::textPrimary, juce::Justification::centred);

    const auto hpfPos = handlePos (hpfHandle);
    const auto lpfPos = handlePos (lpfHandle);

    if (lpfHeld)
    {
        const float ex = xForHz (effLpf);
        const float ey = juce::jlimit (a.getY() + 7.0f, a.getBottom() - 7.0f, yForDb (curveDb (setP, effLpf)));
        g.setColour (col.withAlpha (0.5f));
        g.drawLine (lpfPos.x, lpfPos.y, ex, ey, 1.0f);
        drawHandle (g, { ex, ey }, col, false, false, 9.0f);
        const bool heldByHpf = setP[0] * 1.25 > setP[2] && setP[0] * 1.25 <= nyquistLimit;
        drawAxisLabel (g, heldByHpf ? juce::String::fromUTF8 ("Held at 1.25\xc3\x97 HPF") : "Held at 0.46 sr",
                       juce::Rectangle<float> (130.0f, 14.0f).withCentre ({ ex, ey + 18.0f }).constrainedWithin (a));
    }

    drawHandle (g, hpfPos, col, false, activeHandle == hpfHandle || hoverHandle == hpfHandle);
    drawHandle (g, lpfPos, col, lpfHeld, activeHandle == lpfHandle || hoverHandle == lpfHandle);

    if (lpfHeld)
        drawAxisLabel (g, hpfOpen ? "HPF open" : "HPF",
                       juce::Rectangle<float> (70.0f, 14.0f).withCentre ({ hpfPos.x - 45.0f, hpfPos.y }).constrainedWithin (a),
                       juce::Justification::centredRight);
    else
        drawAxisLabel (g, hpfOpen ? "HPF open" : "HPF", juce::Rectangle<float> (70.0f, 14.0f).withCentre (hpfPos.translated (0.0f, 18.0f)).constrainedWithin (a));
    if (! lpfHeld)
        drawAxisLabel (g, lpfOpen ? "LPF open" : "LPF", juce::Rectangle<float> (70.0f, 14.0f).withCentre (lpfPos.translated (0.0f, 18.0f)).constrainedWithin (a));

    const int shown = activeHandle >= 0 ? activeHandle : hoverHandle;
    if (shown >= 0)
    {
        const int fp = shown == hpfHandle ? 0 : 2;
        const auto text = (shown == hpfHandle ? juce::String ("HPF ") : juce::String ("LPF "))
                        + format::hz (setP[fp]) + juce::String::fromUTF8 ("  \xc2\xb7  Q ") + juce::String (setP[fp + 1], 2);
        drawReadout (g, text, shown == hpfHandle ? hpfPos : lpfPos, a);
    }

    drawLockedVeil (g, fullArea());
}

void FilterView::mouseMove (const juce::MouseEvent& e)
{
    const int h = hitHandle (e.position);
    if (h != hoverHandle)
    {
        hoverHandle = h;
        setMouseCursor (h >= 0 && ! locked() ? juce::MouseCursor::DraggingHandCursor : juce::MouseCursor::NormalCursor);
        repaint();
    }
}

void FilterView::mouseExit (const juce::MouseEvent&)
{
    if (hoverHandle >= 0)
    {
        hoverHandle = -1;
        repaint();
    }
}

void FilterView::mouseDown (const juce::MouseEvent& e)
{
    if (locked() || slot < 0)
        return;
    activeHandle = hitHandle (e.position);
    if (activeHandle < 0)
        return;
    const int fp = activeHandle == hpfHandle ? 0 : 2;
    dragStartQ = set (fp + 1);
    dragStartY = e.position.y;
    dragOffsetX = e.position.x - handlePos (activeHandle).x;
    beginEdit();
    repaint();
}

void FilterView::mouseDrag (const juce::MouseEvent& e)
{
    if (activeHandle < 0)
        return;
    const int fp = activeHandle == hpfHandle ? 0 : 2;
    const bool fine = e.mods.isShiftDown();
    const float x = e.position.x - dragOffsetX;
    const double targetHz = hzForX (x);
    const double currentHz = set (fp);
    const double hz = fine ? currentHz * std::pow (targetHz / std::max (currentHz, 1.0), 0.1) : targetHz;
    edit (fp, static_cast<float> (hz));
    const float dy = dragStartY - e.position.y;
    const float q = dragStartQ * std::exp (dy / (fine ? 600.0f : 90.0f));
    edit (fp + 1, q);
    repaint();
}

void FilterView::mouseUp (const juce::MouseEvent&)
{
    if (activeHandle < 0)
        return;
    activeHandle = -1;
    endEdit();
    repaint();
}

void FilterView::mouseDoubleClick (const juce::MouseEvent& e)
{
    if (locked())
        return;
    const int h = hitHandle (e.position);
    if (h < 0)
        return;
    const int fp = h == hpfHandle ? 0 : 2;
    beginEdit();
    edit (fp, spec (fp).neutralValue);
    edit (fp + 1, spec (fp + 1).neutralValue);
    endEdit();
}

void FilterView::nudgeQ (int handle, float factor)
{
    const int fp = handle == hpfHandle ? 0 : 2;
    editDiscrete (fp + 1, set (fp + 1) * factor);
}

void FilterView::mouseWheelMove (const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel)
{
    if (wheel.isInertial || locked())
        return;
    const int h = hitHandle (e.position);
    if (h < 0)
        return;
    const float raw = wheel.deltaY;
    if (juce::approximatelyEqual (raw, 0.0f))
        return;
    const float step = (wheel.isSmooth ? raw * 0.6f : (raw > 0.0f ? 0.06f : -0.06f)) * (e.mods.isShiftDown() ? 0.1f : 1.0f);
    nudgeQ (h, std::exp (step));
}
}
