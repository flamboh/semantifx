#include "ReverbView.h"

namespace semantifx::ui
{
namespace
{
constexpr double kLn1000 = 6.90775527898213705205;
constexpr float kWidthArcSpan = 1.2f;
}

ReverbView::ReverbView (UiContext& context)
    : EffectView (context, static_cast<int> (EffectKind::reverb))
{
}

double ReverbView::timeMax() const noexcept
{
    if (activeHandle >= 0 && frozenTimeMax > 0.0)
        return frozenTimeMax;
    const float* p = ctx.slotParams (slot);
    if (p == nullptr)
        return 2.5;
    return std::max (1.0, (static_cast<double> (p[2]) + p[0] * 0.001) * 1.18);
}

float ReverbView::midY() const noexcept
{
    return std::round ((14.0f + static_cast<float> (getHeight()) - 36.0f) * 0.5f);
}

float ReverbView::maxHalfHeight() const noexcept
{
    return midY() - 22.0f;
}

float ReverbView::plotRight() const noexcept
{
    return static_cast<float> (getWidth()) - 190.0f;
}

float ReverbView::xForSeconds (double s) const noexcept
{
    const float x0 = kGutter;
    return x0 + (plotRight() - x0) * static_cast<float> (std::sqrt (std::max (0.0, s) / timeMax()));
}

double ReverbView::secondsForX (float x) const noexcept
{
    const float x0 = kGutter;
    const double u = std::clamp (static_cast<double> ((x - x0) / std::max (1.0f, plotRight() - x0)), 0.0, 1.0);
    return u * u * timeMax();
}

float ReverbView::envelopeHeight (const float* p, double t60, double t) const noexcept
{
    const double pd = std::clamp (static_cast<double> (p[0]), 0.0, 120.0) * 0.001;
    const double sz = std::clamp (static_cast<double> (p[1]), 0.1, 1.0);
    if (t <= pd)
        return 0.0f;
    const double tRel = t - pd;
    const double tAttack = 0.012 + 0.048 * sz;
    const double env = (1.0 - std::exp (-tRel / tAttack)) * std::exp (-kLn1000 / std::max (0.05, t60) * tRel);
    const double db = 20.0 * std::log10 (std::max (env, 1.0e-9));
    const double shape = std::clamp ((db + 60.0) / 60.0, 0.0, 1.0);
    const double scale = 0.62 + 0.38 * sz;
    return maxHalfHeight() * static_cast<float> (shape * scale);
}

juce::Path ReverbView::bandOutline (const float* p, double t60, bool upper) const
{
    juce::Path path;
    const double pd = std::clamp (static_cast<double> (p[0]), 0.0, 120.0) * 0.001;
    const double end = pd + t60;
    const float mid = midY();
    constexpr int kPoints = 180;
    for (int i = 0; i < kPoints; ++i)
    {
        const double u = static_cast<double> (i) / (kPoints - 1);
        const double t = pd + (end - pd) * u * u;
        const float h = envelopeHeight (p, t60, t);
        const juce::Point<float> pt { xForSeconds (t), upper ? mid - h : mid + h };
        if (i == 0)
            path.startNewSubPath (pt);
        else
            path.lineTo (pt);
    }
    return path;
}

juce::Point<float> ReverbView::handlePosition (int handle) const noexcept
{
    const float* p = ctx.slotParams (slot);
    if (p == nullptr)
        return {};
    const double pd = p[0] * 0.001;
    const auto t60 = response::reverbBandT60s (p[2], p[3]);
    switch (handle)
    {
        case predelayHandle:
            return { xForSeconds (pd), midY() };
        case sizeHandle:
        {
            double bestT = pd;
            float bestH = 0.0f;
            for (int i = 1; i <= 120; ++i)
            {
                const double t = pd + 0.4 * i / 120.0;
                const float h = envelopeHeight (p, t60[0], t);
                if (h > bestH)
                {
                    bestH = h;
                    bestT = t;
                }
            }
            return { xForSeconds (bestT), midY() - bestH };
        }
        default:
            return { xForSeconds (pd + static_cast<double> (t60[0])), midY() };
    }
}

int ReverbView::handleAt (juce::Point<float> p) const noexcept
{
    for (const int h : { decayHandle, sizeHandle, predelayHandle })
        if (handlePosition (h).getDistanceFrom (p) < kNodeHit)
            return h;
    return -1;
}

int ReverbView::selectedHandle() const noexcept
{
    if (activeHandle >= 0)
        return activeHandle;
    if (slot < 0)
        return decayHandle;
    const int f = ctx.focusParam[static_cast<std::size_t> (slot)];
    return f == 0 ? predelayHandle : f == 1 ? sizeHandle : decayHandle;
}

void ReverbView::paint (juce::Graphics& g)
{
    const auto& c = pal();
    const float* p = ctx.slotParams (slot);
    const float base = static_cast<float> (getHeight()) - 36.0f;
    const float w = static_cast<float> (getWidth());
    const float mid = midY();
    if (p == nullptr)
        return;

    const std::array<std::pair<double, const char*>, 6> ticks {{ { 0.05, "0.05 s" }, { 0.1, "0.1 s" }, { 0.5, "0.5 s" },
                                                                  { 1.0, "1 s" }, { 2.0, "2 s" }, { 4.0, "4 s" } }};
    for (const auto& [t, text] : ticks)
    {
        if (t > timeMax() * 0.97)
            continue;
        const float x = xForSeconds (t);
        drawGridV (g, x, 0.0f, base);
        drawTick (g, text, { x + 6.0f, base + 10.0f, 50.0f, 14.0f });
    }
    drawGridH (g, base, 0.0f, w);
    drawGridH (g, mid, 0.0f, w);

    const float dryH = maxHalfHeight() + 6.0f;
    g.setColour (c.onSurface);
    g.fillRoundedRectangle (juce::Rectangle<float> (kGutter - 1.25f, mid - dryH, 2.5f, dryH * 2.0f), 1.25f);

    const auto t60 = response::reverbBandT60s (p[2], p[3]);
    const double pd = p[0] * 0.001;

    juce::Path body = bandOutline (p, t60[0], true);
    {
        const auto lower = bandOutline (p, t60[0], false);
        juce::Path::Iterator it (lower);
        std::vector<juce::Point<float>> pts;
        while (it.next())
            if (it.elementType == juce::Path::Iterator::startNewSubPath || it.elementType == juce::Path::Iterator::lineTo)
                pts.push_back ({ it.x1, it.y1 });
        for (auto r = pts.rbegin(); r != pts.rend(); ++r)
            body.lineTo (*r);
        body.closeSubPath();
    }
    g.setColour (c.wash.withMultipliedAlpha (0.5f));
    g.fillPath (body);

    if (ghostActive())
        if (const float* gp = ctx.committedParams (slot))
        {
            const auto gt = response::reverbBandT60s (gp[2], gp[3]);
            strokeGhost (g, bandOutline (gp, gt[0], true));
            strokeGhost (g, bandOutline (gp, gt[0], false));
        }

    for (int k = kBands - 1; k >= 1; --k)
    {
        const float alpha = 0.28f + 0.3f * static_cast<float> (kBands - k) / static_cast<float> (kBands);
        for (const bool upper : { true, false })
        {
            g.setColour (c.primary.withAlpha (alpha));
            g.strokePath (bandOutline (p, t60[static_cast<std::size_t> (k)], upper), juce::PathStrokeType (1.0f));
        }
        const float x = xForSeconds (pd + t60[static_cast<std::size_t> (k)]);
        g.fillRect (juce::Rectangle<float> (x - 0.5f, mid - 4.0f, 1.0f, 8.0f));
    }
    strokeCurve (g, bandOutline (p, t60[0], true), c.primary, 2.0f);
    strokeCurve (g, bandOutline (p, t60[0], false), c.primary, 2.0f);

    const float xLow = xForSeconds (pd + t60[0]);
    const float xHigh = xForSeconds (pd + t60[static_cast<std::size_t> (kBands - 1)]);
    auto drawMaskedLabel = [&] (const juce::String& label, float cx, float cy)
    {
        const auto font = fonts::ui (10.5f);
        const float tw = fonts::textWidth (font, label);
        const juce::Rectangle<float> pill (cx - tw * 0.5f - 6.0f, cy - 8.0f, tw + 12.0f, 16.0f);
        g.setColour (c.surface.withAlpha (0.88f));
        g.fillRoundedRectangle (pill, 4.0f);
        drawTick (g, label, pill, juce::Justification::centred);
    };
    drawMaskedLabel ("Lows", xLow, mid + 18.0f);
    if (xLow - xHigh > 70.0f)
        drawMaskedLabel ("Highs", xHigh, mid + 18.0f);

    const auto ers = response::reverbEarlyReflections (p[0], p[1], p[3], p[4]);
    const auto stem = c.onSurface.withAlpha (0.78f);
    for (std::size_t idx = 0; idx < ers.size(); ++idx)
    {
        const auto& er = ers[idx];
        const double tSec = er.timeMs * 0.001;
        const float x = xForSeconds (tSec);
        const bool upper = (idx % 2) == 0;
        const float gain = std::abs (upper ? er.gainLeft : er.gainRight);
        if (gain < 1.0e-4f)
            continue;
        const float db = 20.0f * std::log10 (gain);
        const float envCap = std::max (8.0f, envelopeHeight (p, t60[0], tSec) * 0.72f);
        const float rawH = maxHalfHeight() * 0.70f * std::clamp ((db + 36.0f) / 36.0f, 0.08f, 1.0f);
        const float h = std::min (rawH, envCap);
        const float y = upper ? mid - h : mid + h;
        g.setColour (stem);
        g.fillRect (juce::Rectangle<float> (x - 0.6f, std::min (y, mid), 1.2f, h));
        g.fillEllipse (juce::Rectangle<float> (4.5f, 4.5f).withCentre ({ x, y }));
    }

    paintWidthArc (g, p);

    const int sel = selectedHandle();
    for (const int h : { predelayHandle, sizeHandle, decayHandle })
        if (h != sel)
            drawNode (g, handlePosition (h), false, hoverHandle == h);
    drawNode (g, handlePosition (sel), true, hoverHandle == sel || activeHandle == sel);
    drawLockedVeil (g);
}

void ReverbView::paintWidthArc (juce::Graphics& g, const float* p)
{
    const auto& c = pal();
    const float mid = midY();
    const float r = 56.0f;
    const juce::Point<float> centre { static_cast<float> (getWidth()) - kGutter - 40.0f - r, mid };
    const float rightAngle = juce::MathConstants<float>::halfPi;
    juce::Path track;
    track.addCentredArc (centre.x, centre.y, r, r, 0.0f, rightAngle - kWidthArcSpan, rightAngle + kWidthArcSpan, true);
    g.setColour (c.surfaceContainerHighest);
    g.strokePath (track, juce::PathStrokeType (2.0f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));

    const float span = kWidthArcSpan * std::clamp (p[4], 0.0f, 1.0f);
    if (span > 0.01f)
    {
        juce::Path active;
        active.addCentredArc (centre.x, centre.y, r, r, 0.0f, rightAngle - span, rightAngle + span, true);
        g.setColour (c.primary);
        g.strokePath (active, juce::PathStrokeType (2.4f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
    }
    for (const float sign : { -1.0f, 1.0f })
    {
        const float a = rightAngle + sign * std::max (span, 0.02f);
        const juce::Point<float> end { centre.x + r * std::sin (a), centre.y - r * std::cos (a) };
        g.setColour (c.primary);
        g.fillEllipse (juce::Rectangle<float> (6.0f, 6.0f).withCentre (end));
    }
    const auto legend = fonts::ui (11.0f, fonts::Weight::semibold);
    const float topY = centre.y - r * std::cos (rightAngle - kWidthArcSpan);
    drawText (g, "L", { centre.x + r * std::sin (rightAngle - kWidthArcSpan) - 7.0f, topY - 22.0f, 14.0f, 14.0f }, legend,
              c.onSurfaceVariant, juce::Justification::centred);
    drawText (g, "R", { centre.x + r * std::sin (rightAngle - kWidthArcSpan) - 7.0f, centre.y + (centre.y - topY) + 8.0f, 14.0f, 14.0f },
              legend, c.onSurfaceVariant, juce::Justification::centred);
    drawTick (g, format::percent (p[4]), { centre.x + r + 8.0f, mid - 7.0f, 44.0f, 14.0f });
}

void ReverbView::mouseMove (const juce::MouseEvent& e)
{
    const int h = handleAt (e.position);
    if (h != hoverHandle)
    {
        hoverHandle = h;
        setMouseCursor (h < 0 || locked()   ? juce::MouseCursor::NormalCursor
                        : h == sizeHandle ? juce::MouseCursor::UpDownResizeCursor
                                          : juce::MouseCursor::LeftRightResizeCursor);
        setTooltip (h == predelayHandle ? "Pre-delay" : h == sizeHandle ? "Room size" : h == decayHandle ? "Decay time" : juce::String());
        repaint();
    }
}

void ReverbView::mouseExit (const juce::MouseEvent&)
{
    if (hoverHandle >= 0)
    {
        hoverHandle = -1;
        repaint();
    }
}

void ReverbView::mouseDown (const juce::MouseEvent& e)
{
    if (locked() || slot < 0)
        return;
    const int h = handleAt (e.position);
    if (h < 0)
        return;
    frozenTimeMax = timeMax();
    activeHandle = h;
    const int param = h == predelayHandle ? 0 : h == sizeHandle ? 1 : 2;
    dragStartValue = set (param);
    dragStartY = e.position.y;
    touchParam (param);
    beginEdit();
}

void ReverbView::mouseDrag (const juce::MouseEvent& e)
{
    if (activeHandle < 0)
        return;
    if (activeHandle == predelayHandle)
    {
        edit (0, static_cast<float> (secondsForX (e.position.x) * 1000.0));
    }
    else if (activeHandle == sizeHandle)
    {
        edit (1, dragStartValue + (dragStartY - e.position.y) / std::max (1.0f, maxHalfHeight()));
    }
    else
    {
        edit (2, static_cast<float> (secondsForX (e.position.x) - set (0) * 0.001));
    }
    repaint();
}

void ReverbView::mouseUp (const juce::MouseEvent&)
{
    if (activeHandle < 0)
        return;
    activeHandle = -1;
    frozenTimeMax = 0.0;
    endEdit();
    repaint();
}

void ReverbView::mouseDoubleClick (const juce::MouseEvent& e)
{
    const int h = handleAt (e.position);
    if (h < 0 || locked())
        return;
    const int param = h == predelayHandle ? 0 : h == sizeHandle ? 1 : 2;
    editDiscrete (param, spec (param).defaultValue);
    repaint();
}
}
