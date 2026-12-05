#include "ResonatorView.h"

namespace semantifx::ui
{
ResonatorView::ResonatorView (UiContext& context)
    : FrequencyGraph (context, static_cast<int> (EffectKind::resonator))
{
    setDbRange (-24.0, 12.0);
}

int ResonatorView::characterIndex (float character) noexcept
{
    for (int i = 0; i < 3; ++i)
        if (std::abs (character - characterValue (i)) < 0.02f)
            return i;
    return -1;
}

float ResonatorView::characterValue (int index) noexcept
{
    return static_cast<float> (std::clamp (index, 0, 2)) * 0.5f;
}

double ResonatorView::magnitudeDb (const float* p, double hz) const noexcept
{
    if (p == nullptr)
        return 0.0;
    const double dbL = response::resonatorMagnitudeDb (p[0], p[1], p[2], p[3], p[4], p[5], sampleRate(), hz, 0);
    if (p[4] <= 1.0e-4f)
        return dbL;
    const double dbR = response::resonatorMagnitudeDb (p[0], p[1], p[2], p[3], p[4], p[5], sampleRate(), hz, 1);
    const double pwr = 0.5 * (std::pow (10.0, dbL / 10.0) + std::pow (10.0, dbR / 10.0));
    return 10.0 * std::log10 (std::max (pwr, 1.0e-9));
}

juce::Point<float> ResonatorView::handlePosition() const noexcept
{
    const float* p = ctx.slotParams (slot);
    if (p == nullptr)
        return {};
    const double root = p[0];
    const double db = std::clamp (magnitudeDb (p, root), getDbMin() + 2.0, getDbMax() - 1.0);
    return { xForHz (root), yForDb (db) };
}

void ResonatorView::paint (juce::Graphics& g)
{
    const auto& c = pal();
    paintBackdrop (g);
    const float* p = ctx.slotParams (slot);
    if (p == nullptr)
        return;
    const auto a = plotArea();
    const bool scaled = ctx.amountReduced();
    const auto eff = ctx.effectiveParams (slot);
    const float* audible = scaled ? eff.data() : p;
    const auto curveFn = [this, audible] (double f) { return magnitudeDb (audible, f); };
    const auto curve = buildCurve (curveFn, 520);
    const double floorDb = std::max (getDbMin(), 20.0 * std::log10 (std::max (1.0 - static_cast<double> (audible[5]), 0.05)));
    const auto floorFn = [floorDb, curveFn] (double f) { return std::min (floorDb, curveFn (f)); };

    g.setColour (c.wash);
    g.fillPath (regionBetween (curveFn, floorFn, kMinHz, kMaxHz, 520));

    if (ghostActive())
    {
        if (const float* gp = ctx.committedParams (slot))
            strokeGhost (g, buildCurve ([this, gp] (double f) { return magnitudeDb (gp, f); }, 520));
    }
    else if (scaled)
    {
        strokeGhost (g, buildCurve ([this, p] (double f) { return magnitudeDb (p, f); }, 520));
    }

    const auto node = handlePosition();
    g.setColour (c.primary.withAlpha (0.55f));
    g.fillRect (juce::Rectangle<float> (node.x - 0.5f, node.y, 1.0f, a.getBottom() - node.y));

    strokeCurve (g, curve, c.onSurface, 1.8f);
    drawNode (g, node, true, hoverHandle == 0 || activeHandle == 0);
    drawLockedVeil (g);
}

void ResonatorView::mouseMove (const juce::MouseEvent& e)
{
    const int h = handlePosition().getDistanceFrom (e.position) < kNodeHit ? 0 : -1;
    if (h != hoverHandle)
    {
        hoverHandle = h;
        setMouseCursor (h >= 0 && ! locked() ? juce::MouseCursor::DraggingHandCursor : juce::MouseCursor::NormalCursor);
        setTooltip (h >= 0 ? juce::String ("Drag sideways for the root note, up and down for mix. Scroll for decay.") : juce::String());
        repaint();
    }
}

void ResonatorView::mouseExit (const juce::MouseEvent&)
{
    if (hoverHandle >= 0)
    {
        hoverHandle = -1;
        repaint();
    }
}

void ResonatorView::mouseDown (const juce::MouseEvent& e)
{
    if (locked() || slot < 0)
        return;
    activeHandle = 0;
    dragStartMix = set (5);
    dragStartY = e.position.y;
    touchParam (0);
    beginEdit();
    mouseDrag (e);
}

void ResonatorView::mouseDrag (const juce::MouseEvent& e)
{
    if (activeHandle != 0)
        return;
    edit (0, static_cast<float> (hzForX (e.position.x)));
    edit (5, dragStartMix + (dragStartY - e.position.y) / 160.0f);
    repaint();
}

void ResonatorView::mouseUp (const juce::MouseEvent&)
{
    if (activeHandle < 0)
        return;
    activeHandle = -1;
    endEdit();
    repaint();
}

void ResonatorView::mouseDoubleClick (const juce::MouseEvent& e)
{
    if (locked() || handlePosition().getDistanceFrom (e.position) >= kNodeHit)
        return;
    beginEdit();
    edit (0, spec (0).defaultValue);
    edit (5, spec (5).defaultValue);
    endEdit();
    repaint();
}

void ResonatorView::mouseWheelMove (const juce::MouseEvent&, const juce::MouseWheelDetails& wheel)
{
    if (locked() || slot < 0)
        return;
    const auto& s = spec (2);
    editDiscrete (2, std::clamp (set (2) + wheel.deltaY * 0.2f, s.minimum, s.maximum));
    touchParam (2);
    repaint();
}
}
