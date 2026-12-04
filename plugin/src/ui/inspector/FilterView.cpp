#include "FilterView.h"

namespace semantifx::ui
{
FilterView::FilterView (UiContext& context)
    : FrequencyGraph (context, static_cast<int> (EffectKind::filter))
{
    setDbRange (-24.0, 12.0);
}

double FilterView::magnitudeDb (const float* p, double hz) const noexcept
{
    if (p == nullptr)
        return 0.0;
    return response::filterMagnitudeDb (p[0], p[1], p[2], p[3], sampleRate(), hz);
}

juce::Point<float> FilterView::handlePosition (int handle) const noexcept
{
    const float* p = ctx.slotParams (slot);
    if (p == nullptr)
        return {};
    const double sr = sampleRate();
    const double hz = handle == 0 ? response::effectiveFilterHpfHz (p[0], sr) : response::effectiveFilterLpfHz (p[0], p[2], sr);
    return { xForHz (hz), yForDb (std::clamp (magnitudeDb (p, hz), getDbMin() + 2.0, getDbMax() - 1.0)) };
}

int FilterView::handleAt (juce::Point<float> p) const noexcept
{
    int best = -1;
    float bestD = kNodeHit;
    for (int h = 0; h < 2; ++h)
    {
        const float d = handlePosition (h).getDistanceFrom (p);
        if (d < bestD)
        {
            best = h;
            bestD = d;
        }
    }
    return best;
}

int FilterView::selectedHandle() const noexcept
{
    if (activeHandle >= 0)
        return activeHandle;
    if (slot < 0)
        return 0;
    return ctx.focusParam[static_cast<std::size_t> (slot)] >= 2 ? 1 : 0;
}

void FilterView::paint (juce::Graphics& g)
{
    const auto& c = pal();
    paintBackdrop (g);
    const float* p = ctx.slotParams (slot);
    if (p == nullptr)
        return;
    const auto a = plotArea();
    const auto curveFn = [this, p] (double f) { return magnitudeDb (p, f); };
    const auto curve = buildCurve (curveFn);

    g.setColour (c.tint);
    g.fillPath (closeToBaseline (curve, a.getBottom()));

    const double sr = sampleRate();
    const double hpf = response::effectiveFilterHpfHz (p[0], sr);
    const double lpf = response::effectiveFilterLpfHz (p[0], p[2], sr);
    const double split = std::sqrt (hpf * lpf);
    const int sel = selectedHandle();
    const auto zero = [] (double) { return 0.0; };
    g.setColour (c.wash);
    if (sel == 0)
        g.fillPath (regionBetween (zero, curveFn, kMinHz, split));
    else
        g.fillPath (regionBetween (zero, curveFn, split, kMaxHz));

    if (ghostActive())
        if (const float* gp = ctx.committedParams (slot))
            strokeGhost (g, buildCurve ([this, gp] (double f) { return magnitudeDb (gp, f); }));

    strokeCurve (g, curve, c.onSurface, 1.8f);
    for (int h = 0; h < 2; ++h)
        if (h != sel)
            drawNode (g, handlePosition (h), false, hoverHandle == h);
    drawNode (g, handlePosition (sel), true, hoverHandle == sel || activeHandle == sel);
    drawLockedVeil (g);
}

void FilterView::mouseMove (const juce::MouseEvent& e)
{
    const int h = handleAt (e.position);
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
    int h = handleAt (e.position);
    if (h < 0)
    {
        const double hz = hzForX (e.position.x);
        h = std::abs (std::log (hz / std::max (1.0f, set (0)))) <= std::abs (std::log (hz / std::max (1.0f, set (2)))) ? 0 : 1;
    }
    activeHandle = h;
    dragStartQ = set (h == 0 ? 1 : 3);
    dragStartY = e.position.y;
    touchParam (h == 0 ? 0 : 2);
    beginEdit();
    mouseDrag (e);
}

void FilterView::mouseDrag (const juce::MouseEvent& e)
{
    if (activeHandle < 0)
        return;
    const int fp = activeHandle == 0 ? 0 : 2;
    edit (fp, static_cast<float> (hzForX (e.position.x)));
    const float dy = e.position.y - dragStartY;
    const auto& qs = spec (fp + 1);
    edit (fp + 1, std::clamp (dragStartQ * std::exp (-dy / 70.0f), qs.minimum, qs.maximum));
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
    const int h = handleAt (e.position);
    if (h < 0 || locked())
        return;
    const int fp = h == 0 ? 0 : 2;
    beginEdit();
    edit (fp, spec (fp).neutralValue);
    edit (fp + 1, spec (fp + 1).neutralValue);
    endEdit();
    repaint();
}

void FilterView::mouseWheelMove (const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel)
{
    const int h = handleAt (e.position);
    if (h < 0 || locked())
        return;
    const int qp = h == 0 ? 1 : 3;
    const auto& qs = spec (qp);
    editDiscrete (qp, std::clamp (set (qp) * std::exp (wheel.deltaY * 0.6f), qs.minimum, qs.maximum));
    touchParam (qp);
    repaint();
}
}
