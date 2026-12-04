#include "ModulationView.h"

#include "../../dsp/ResponseMath.h"

#include <cmath>

namespace semantifx::ui
{
namespace
{
namespace rm = semantifx::dsp::response;
constexpr double kPi = juce::MathConstants<double>::pi;
constexpr double kTwoPi = juce::MathConstants<double>::twoPi;
}

ModulationView::ModulationView (UiContext& context)
    : EffectView (context, 4)
{
}

bool ModulationView::motionPaused() const noexcept
{
    return ctx.reducedMotion || ctx.clock.isReducedMotion();
}

ModulationView::Params ModulationView::setParams() const noexcept
{
    return { set (0), set (1), set (2), set (3), set (4) };
}

ModulationView::Params ModulationView::heardParams() const noexcept
{
    return { eff (0), eff (1), eff (2), eff (3), eff (4) };
}

juce::Rectangle<float> ModulationView::plotArea() const noexcept
{
    const auto m = mainArea();
    return { m.getX() + 46.0f, m.getY() + 30.0f, m.getWidth() - 46.0f - 14.0f, m.getHeight() - 30.0f - 22.0f };
}

juce::Point<float> ModulationView::orbitCentre() const noexcept
{
    const auto s = sideArea();
    return { s.getCentreX(), s.getCentreY() + 8.0f };
}

float ModulationView::orbitRadius() const noexcept
{
    return 76.0f;
}

float ModulationView::xForTime (double t) const noexcept
{
    const auto p = plotArea();
    return p.getX() + p.getWidth() * static_cast<float> (std::clamp (t / kWindowSeconds, 0.0, 1.0));
}

float ModulationView::yForMs (double ms) const noexcept
{
    const auto p = plotArea();
    const double t = (ms - yMinMs) / std::max (1.0e-6, yMaxMs - yMinMs);
    return p.getBottom() - p.getHeight() * static_cast<float> (t);
}

double ModulationView::delayAt (const Params& p, double t, double phi) const noexcept
{
    const double phase = kTwoPi * std::clamp (p.rate, 0.15, 6.0) * t;
    return rm::modulationDelayMs (phase, 0.4 + 0.37 * phase, 1.9 + 0.71 * phase, 3.1 + 1.13 * phase,
                                  p.base, p.rate, p.depth, p.drift, phi);
}

juce::Path ModulationView::buildTrace (const Params& p, double phi) const
{
    juce::Path path;
    constexpr int kPoints = 360;
    for (int i = 0; i < kPoints; ++i)
    {
        const double t = kWindowSeconds * static_cast<double> (i) / static_cast<double> (kPoints - 1);
        const juce::Point<float> pt { xForTime (t), yForMs (delayAt (p, t, phi)) };
        if (i == 0)
            path.startNewSubPath (pt);
        else
            path.lineTo (pt);
    }
    return path;
}

juce::Point<float> ModulationView::orbitPoint (double angle, double drift) const noexcept
{
    const auto c = orbitCentre();
    const float r = orbitRadius() * static_cast<float> (1.0 + 0.06 * drift * std::sin (3.1 * angle + 0.4));
    return { c.x + r * static_cast<float> (std::sin (angle)), c.y - r * static_cast<float> (std::cos (angle)) };
}

juce::String ModulationView::characterTag() const
{
    const double base = set (0);
    const double rate = set (1);
    const double drift = set (3);
    const double mix = set (5);
    const bool wow = rate < 1.0 && drift > 0.5;
    if (mix >= 0.85)
        return wow ? "Tape Wow" : "Vibrato";
    if (wow)
        return "Wow & flutter";
    if (base < 5.0)
        return "Flanger-like";
    return "Chorus";
}

void ModulationView::liveTick (double dtSeconds)
{
    if (motionPaused())
        return;
    playTime = std::fmod (playTime + dtSeconds, kWindowSeconds);
    if (activeHandle != phaseHandle)
        orbitAngle = std::fmod (orbitAngle + dtSeconds * kTwoPi * std::clamp (static_cast<double> (eff (1)), 0.15, 6.0), kTwoPi);
    repaint();
}

void ModulationView::paint (juce::Graphics& g)
{
    drawWell (g, mainArea(), 8.0f);
    drawWell (g, sideArea(), 8.0f);
    paintLfo (g);
    paintOrbit (g);
    drawLockedVeil (g, fullArea());
}

void ModulationView::paintLfo (juce::Graphics& g)
{
    const auto m = mainArea();
    const auto p = plotArea();
    const float hl = hairline (g);
    const auto colour = identity();
    const auto sp = setParams();
    const auto hp = heardParams();

    const double base = std::clamp (sp.base, 1.0, 18.0);
    const double limit = 0.85 * base;
    double span = limit * 1.2;
    if (const auto gb = ghost (0))
        span = std::max (span, 0.85 * static_cast<double> (*gb) * 1.2 + std::abs (*gb - base));
    yMinMs = base - span;
    yMaxMs = base + span;

    for (double t = 0.0; t <= kWindowSeconds + 1.0e-6; t += 0.25)
    {
        const bool major = std::abs (std::fmod (t, 0.5)) < 1.0e-6;
        g.setColour (major ? colours::gridMajor : colours::gridMinor);
        g.fillRect (juce::Rectangle<float> (snapToPixel (g, xForTime (t)) - hl * 0.5f, p.getY(), hl, p.getHeight()));
        if (major)
            drawAxisLabel (g, juce::String (t, 1) + " s", { xForTime (t) - 20.0f, p.getBottom() + 3.0f, 40.0f, 13.0f });
    }

    g.setColour (colours::gridMajor.brighter (0.3f));
    g.fillRect (juce::Rectangle<float> (p.getX(), snapToPixel (g, yForMs (base)) - hl, p.getWidth(), hl * 2.0f));
    drawAxisLabel (g, juce::String (base, 1) + " ms", { m.getX() + 2.0f, yForMs (base) - 7.0f, 42.0f, 14.0f }, juce::Justification::centredRight);

    for (const double sgn : { 1.0, -1.0 })
    {
        const float y = yForMs (base + sgn * limit);
        g.setColour (colour.withAlpha (0.28f));
        g.fillRect (juce::Rectangle<float> (p.getX(), snapToPixel (g, y) - hl * 0.5f, p.getWidth(), hl));
        drawAxisLabel (g, juce::String (base + sgn * limit, 1), { m.getX() + 2.0f, y - 7.0f, 42.0f, 14.0f }, juce::Justification::centredRight);
    }
    drawAxisLabel (g, juce::String::fromUTF8 ("max excursion \xc2\xb1") + juce::String (limit, 1) + " ms",
                   { p.getRight() - 150.0f, yForMs (base + limit) - 15.0f, 146.0f, 13.0f }, juce::Justification::centredRight);

    g.saveState();
    g.reduceClipRegion (p.toNearestInt());

    const double phiR = kPi * sp.stereo;
    const auto traceL = buildTrace (sp, 0.0);
    const auto traceR = buildTrace (sp, phiR);

    juce::Path fill;
    const bool reduced = amountReduced();
    if (reduced)
    {
        fill = buildTrace (hp, 0.0);
        fill.lineTo (p.getRight(), yForMs (base));
        fill.lineTo (p.getX(), yForMs (base));
        fill.closeSubPath();
    }
    juce::Path ghostTrace;
    const bool hasGhost = ghostActive();
    if (hasGhost)
    {
        const Params gp { ghost (0).value_or (set (0)), ghost (1).value_or (set (1)), ghost (2).value_or (set (2)),
                          ghost (3).value_or (set (3)), ghost (4).value_or (set (4)) };
        ghostTrace = buildTrace (gp, 0.0);
    }

    g.setColour (colour.withAlpha (0.6f));
    g.strokePath (traceR, juce::PathStrokeType (1.2f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
    drawCurveLayers (g, traceL, reduced ? &fill : nullptr, hasGhost ? &ghostTrace : nullptr, colour, reduced);

    const float px = xForTime (playTime);
    g.setColour (colours::textSecondary.withAlpha (0.45f));
    g.fillRect (juce::Rectangle<float> (px - 0.5f, p.getY(), 1.0f, p.getHeight()));
    for (const double phi : { 0.0, phiR })
    {
        const auto dot = juce::Rectangle<float> (7.0f, 7.0f).withCentre ({ px, yForMs (delayAt (sp, playTime, phi)) });
        g.setColour (phi == 0.0 ? colour : colour.withAlpha (0.6f));
        g.fillEllipse (dot);
    }
    g.restoreState();

    drawText (g, "L", { p.getRight() - 30.0f, p.getY() + 2.0f, 12.0f, 14.0f }, fonts::ui (11.0f, fonts::Weight::semibold), colour);
    drawText (g, "R", { p.getRight() - 16.0f, p.getY() + 2.0f, 12.0f, 14.0f }, fonts::ui (11.0f, fonts::Weight::semibold), colour.withAlpha (0.6f));

    const auto tag = characterTag();
    const auto tagFont = fonts::ui (12.0f, fonts::Weight::medium);
    const float tw = fonts::textWidth (tagFont, tag) + 20.0f;
    auto chip = juce::Rectangle<float> (m.getX() + 10.0f, m.getY() + 7.0f, tw, 18.0f);
    g.setColour (colour.withAlpha (0.16f));
    g.fillRoundedRectangle (chip, 9.0f);
    g.setColour (colour.withAlpha (0.5f));
    g.drawRoundedRectangle (chip.reduced (0.5f), 9.0f, hl);
    drawText (g, tag, chip, tagFont, colour, juce::Justification::centred);

    const double cents = rm::modulationEffectiveCents (hp.base, hp.rate, hp.depth);
    juce::String readout = juce::String::fromUTF8 ("\xc2\xb1") + juce::String (cents, 1) + " ct";
    if (sp.depth > cents + 0.5)
        readout << " (clamped)";
    readout << juce::String::fromUTF8 ("  \xc2\xb7  ") << format::hz (hp.rate);
    if (motionPaused())
        readout << juce::String::fromUTF8 ("  \xc2\xb7  paused");
    drawText (g, readout, { chip.getRight() + 12.0f, m.getY() + 7.0f, m.getRight() - chip.getRight() - 24.0f, 18.0f },
              fonts::mono (12.0f), colours::textSecondary, juce::Justification::centredRight);
}

void ModulationView::paintOrbit (juce::Graphics& g)
{
    const auto s = sideArea();
    const auto c = orbitCentre();
    const float r = orbitRadius();
    const auto colour = identity();
    const double drift = set (3);
    const double stereo = set (4);

    drawCaps (g, "Stereo phase", { s.getX() + 12.0f, s.getY() + 8.0f, 160.0f, 14.0f }, colours::textSecondary);

    g.setColour (colours::gridMajor);
    g.drawEllipse (juce::Rectangle<float> (2.0f * r, 2.0f * r).withCentre (c), 1.5f);
    g.setColour (colours::gridMinor);
    g.drawEllipse (juce::Rectangle<float> (r, r).withCentre (c), 1.0f);

    juce::Path wobble;
    for (int i = 0; i <= 120; ++i)
    {
        const double a = kTwoPi * static_cast<double> (i) / 120.0;
        const auto pt = orbitPoint (a, drift);
        if (i == 0)
            wobble.startNewSubPath (pt);
        else
            wobble.lineTo (pt);
    }
    g.setColour (colour.withAlpha (0.18f));
    g.strokePath (wobble, juce::PathStrokeType (1.0f));

    const double aL = orbitAngle;
    const double aR = orbitAngle + kPi * stereo;
    juce::Path sep;
    sep.addCentredArc (c.x, c.y, r, r, 0.0f, static_cast<float> (aL), static_cast<float> (aR), true);
    g.setColour (colour.withAlpha (0.45f));
    g.strokePath (sep, juce::PathStrokeType (3.0f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));

    if (const auto gv = ghost (4))
    {
        const auto gp = orbitPoint (orbitAngle + kPi * static_cast<double> (*gv), drift);
        juce::Path ring;
        ring.addEllipse (juce::Rectangle<float> (16.0f, 16.0f).withCentre (gp));
        g.setColour (colour.withAlpha (0.55f));
        drawDashedPath (g, ring, 1.2f, 3.0f, 2.5f);
    }

    const auto pL = orbitPoint (aL, drift);
    const auto pR = orbitPoint (aR, drift);
    g.setColour (colour);
    g.fillEllipse (juce::Rectangle<float> (12.0f, 12.0f).withCentre (pL));
    drawText (g, "L", juce::Rectangle<float> (12.0f, 12.0f).withCentre (pL), fonts::ui (11.0f, fonts::Weight::semibold),
              colours::ink, juce::Justification::centred);
    const bool hot = activeHandle == phaseHandle || hoverHandle == phaseHandle;
    drawHandle (g, pR, colour.withAlpha (0.75f), false, hot, 16.0f);
    drawText (g, "R", juce::Rectangle<float> (16.0f, 16.0f).withCentre (pR), fonts::ui (11.0f, fonts::Weight::semibold),
              colours::ink, juce::Justification::centred);

    drawText (g, juce::String (juce::roundToInt (stereo * 180.0)) + juce::String::fromUTF8 ("\xc2\xb0"),
              juce::Rectangle<float> (100.0f, 28.0f).withCentre (c.translated (0.0f, -6.0f)),
              fonts::mono (22.0f, fonts::Weight::medium), colours::textPrimary, juce::Justification::centred);
    drawCaps (g, juce::String::fromUTF8 ("L \xe2\x86\x94 R"), juce::Rectangle<float> (80.0f, 14.0f).withCentre (c.translated (0.0f, 14.0f)),
              colours::textTertiary, juce::Justification::centred);
}

int ModulationView::handleAt (juce::Point<float> p) const noexcept
{
    const auto pR = orbitPoint (orbitAngle + kPi * set (4), set (3));
    if (p.getDistanceFrom (pR) <= 13.0f)
        return phaseHandle;
    const float d = p.getDistanceFrom (orbitCentre());
    if (std::abs (d - orbitRadius()) <= 12.0f)
        return phaseHandle;
    return -1;
}

void ModulationView::setPhaseFromPoint (juce::Point<float> p)
{
    const auto c = orbitCentre();
    const double a = std::atan2 (static_cast<double> (p.x - c.x), static_cast<double> (c.y - p.y));
    double sepAngle = std::fmod (a - orbitAngle + 4.0 * kTwoPi, kTwoPi);
    if (sepAngle > kPi)
        sepAngle = sepAngle > 1.5 * kPi ? 0.0 : kPi;
    edit (4, static_cast<float> (sepAngle / kPi));
}

void ModulationView::mouseMove (const juce::MouseEvent& e)
{
    const int h = handleAt (e.position);
    if (h != hoverHandle)
    {
        hoverHandle = h;
        repaint();
    }
    setMouseCursor (h >= 0 ? juce::MouseCursor::DraggingHandCursor : juce::MouseCursor::NormalCursor);
}

void ModulationView::mouseExit (const juce::MouseEvent&)
{
    hoverHandle = -1;
    repaint();
}

void ModulationView::mouseDown (const juce::MouseEvent& e)
{
    if (locked() || slot < 0 || handleAt (e.position) != phaseHandle)
        return;
    activeHandle = phaseHandle;
    beginEdit();
    setPhaseFromPoint (e.position);
    repaint();
}

void ModulationView::mouseDrag (const juce::MouseEvent& e)
{
    if (activeHandle != phaseHandle)
        return;
    setPhaseFromPoint (e.position);
}

void ModulationView::mouseUp (const juce::MouseEvent&)
{
    if (activeHandle < 0)
        return;
    activeHandle = -1;
    endEdit();
    repaint();
}

void ModulationView::mouseDoubleClick (const juce::MouseEvent& e)
{
    if (handleAt (e.position) == phaseHandle)
        editDiscrete (4, spec (4).neutralValue);
}

void ModulationView::mouseWheelMove (const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel)
{
    if (wheel.isInertial || locked() || slot < 0 || handleAt (e.position) != phaseHandle)
        return;
    const float raw = std::abs (wheel.deltaY) > std::abs (wheel.deltaX) ? wheel.deltaY : -wheel.deltaX;
    if (juce::approximatelyEqual (raw, 0.0f))
        return;
    const float fine = e.mods.isShiftDown() ? 0.1f : 1.0f;
    const float step = wheel.isSmooth ? raw * 0.5f * fine : (raw > 0.0f ? 0.01f : -0.01f) * fine;
    editDiscrete (4, std::clamp (set (4) + step, 0.0f, 1.0f));
}
}
