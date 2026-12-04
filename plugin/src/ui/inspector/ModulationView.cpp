#include "ModulationView.h"

namespace semantifx::ui
{
ModulationView::ModulationView (UiContext& context)
    : EffectView (context, static_cast<int> (EffectKind::modulation))
{
    setTooltip ("Drag up or down for depth, left or right for rate");
}

int ModulationView::characterIndex (const float* params) noexcept
{
    if (params == nullptr)
        return 0;
    if (params[3] >= 0.5f)
        return 2;
    if (params[0] < 4.0f)
        return 1;
    return 0;
}

std::array<float, 4> ModulationView::characterPreset (int index) noexcept
{
    switch (index)
    {
        case 1: return { 2.0f, 0.25f, 10.0f, 0.0f };
        case 2: return { 6.0f, 0.5f, 18.0f, 0.75f };
        default: return { 9.0f, 0.8f, 14.0f, 0.2f };
    }
}

void ModulationView::liveTick (double dtSeconds)
{
    if (ctx.reducedMotion || ctx.clock.isReducedMotion())
        return;
    playTime += dtSeconds;
    repaint();
}

juce::Rectangle<float> ModulationView::plotArea() const noexcept
{
    const auto c = canvas();
    return { c.getX(), 26.0f, c.getWidth(), c.getHeight() - 26.0f - 40.0f };
}

float ModulationView::xForTime (double t) const noexcept
{
    const auto a = plotArea();
    return a.getX() + a.getWidth() * static_cast<float> (t / kWindowSeconds);
}

float ModulationView::yForMs (double ms, double lo, double hi) const noexcept
{
    const auto a = plotArea();
    return a.getBottom() - a.getHeight() * static_cast<float> ((ms - lo) / std::max (1.0e-6, hi - lo));
}

double ModulationView::delayAt (const float* p, double t, bool right) const noexcept
{
    const double tau = juce::MathConstants<double>::twoPi;
    const double phase = tau * static_cast<double> (p[1]) * t;
    const double phi = right ? juce::MathConstants<double>::pi * static_cast<double> (p[4]) : 0.0;
    return response::modulationDelayMs (phase, tau * 0.13 * t, tau * 0.29 * t + 1.1, tau * 0.53 * t + 2.3,
                                        p[0], p[1], p[2], p[3], phi);
}

juce::Path ModulationView::buildTrace (const float* p, bool right, double lo, double hi, std::vector<juce::Point<float>>* points) const
{
    juce::Path path;
    constexpr int kPoints = 360;
    for (int i = 0; i < kPoints; ++i)
    {
        const double t = kWindowSeconds * i / (kPoints - 1);
        const juce::Point<float> pt { xForTime (t), yForMs (delayAt (p, t + playTime, right), lo, hi) };
        if (i == 0)
            path.startNewSubPath (pt);
        else
            path.lineTo (pt);
        if (points != nullptr)
            points->push_back (pt);
    }
    return path;
}

void ModulationView::paint (juce::Graphics& g)
{
    const auto& c = pal();
    const auto a = plotArea();
    const float* p = ctx.slotParams (slot);
    const float base = static_cast<float> (getHeight()) - 36.0f;
    for (const double t : { 0.5, 1.0, 1.5 })
    {
        drawGridV (g, xForTime (t), 0.0f, base);
        drawTick (g, t == 1.0 ? juce::String ("1 s") : juce::String (t, 1) + " s", { xForTime (t) + 6.0f, base + 10.0f, 50.0f, 14.0f });
    }
    drawGridH (g, base, 0.0f, static_cast<float> (getWidth()));
    if (p == nullptr)
        return;

    const double centre = p[0];
    const double exc = response::modulationExcursionMs (p[0], p[1], p[2]);
    const double half = std::max (exc * 1.5, 0.6);
    const double lo = centre - half;
    const double hi = centre + half;

    drawGridH (g, yForMs (centre, lo, hi), a.getX(), a.getRight(), true);
    const auto tickRight = a.getRight() - kGutter - 60.0f;
    drawTick (g, format::ms (centre), { tickRight, yForMs (centre, lo, hi) - 17.0f, 60.0f, 14.0f }, juce::Justification::centredRight);

    juce::Path upper, lower;
    upper.startNewSubPath (a.getX(), yForMs (centre + exc, lo, hi));
    upper.lineTo (a.getRight(), yForMs (centre + exc, lo, hi));
    lower.startNewSubPath (a.getX(), yForMs (centre - exc, lo, hi));
    lower.lineTo (a.getRight(), yForMs (centre - exc, lo, hi));
    strokeGhost (g, upper);
    strokeGhost (g, lower);
    drawTick (g, format::ms (centre + exc), { tickRight, yForMs (centre + exc, lo, hi) - 17.0f, 60.0f, 14.0f }, juce::Justification::centredRight);
    drawTick (g, format::ms (std::max (0.0, centre - exc)), { tickRight, yForMs (centre - exc, lo, hi) + 3.0f, 60.0f, 14.0f },
              juce::Justification::centredRight);

    std::vector<juce::Point<float>> left, right;
    const auto lPath = buildTrace (p, false, lo, hi, &left);
    const auto rPath = buildTrace (p, true, lo, hi, &right);
    juce::Path spread;
    for (std::size_t i = 0; i < left.size(); ++i)
        if (i == 0)
            spread.startNewSubPath (left[i]);
        else
            spread.lineTo (left[i]);
    for (auto it = right.rbegin(); it != right.rend(); ++it)
        spread.lineTo (*it);
    spread.closeSubPath();
    g.setColour (c.wash.withMultipliedAlpha (0.45f));
    g.fillPath (spread);

    if (ghostActive())
        if (const float* gp = ctx.committedParams (slot))
            strokeGhost (g, buildTrace (gp, false, lo, hi, nullptr));

    strokeCurve (g, rPath, c.tertiary, 1.7f);
    strokeCurve (g, lPath, c.primary, 1.9f);

    const auto legend = fonts::ui (11.0f, fonts::Weight::semibold);
    drawText (g, "L", { kGutter, 4.0f, 14.0f, 16.0f }, legend, c.primary);
    drawText (g, "R", { kGutter + 20.0f, 4.0f, 14.0f, 16.0f }, legend, c.tertiary);
    drawLockedVeil (g);
}

void ModulationView::mouseDown (const juce::MouseEvent& e)
{
    if (locked() || slot < 0)
        return;
    activeHandle = 0;
    dragStart = e.position;
    dragStartRate = set (1);
    dragStartDepth = set (2);
    touchParam (2);
    beginEdit();
}

void ModulationView::mouseDrag (const juce::MouseEvent& e)
{
    if (activeHandle != 0)
        return;
    const auto d = e.position - dragStart;
    const float fine = e.mods.isShiftDown() ? 0.25f : 1.0f;
    edit (1, dragStartRate * std::exp (d.x / 260.0f * fine));
    edit (2, dragStartDepth - d.y / 4.0f * fine);
    repaint();
}

void ModulationView::mouseUp (const juce::MouseEvent&)
{
    if (activeHandle < 0)
        return;
    activeHandle = -1;
    endEdit();
}

void ModulationView::mouseDoubleClick (const juce::MouseEvent&)
{
    if (locked())
        return;
    beginEdit();
    edit (1, spec (1).defaultValue);
    edit (2, spec (2).defaultValue);
    endEdit();
}
}
