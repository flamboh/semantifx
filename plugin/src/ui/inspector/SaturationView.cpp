#include "SaturationView.h"

#include "../../dsp/ResponseMath.h"

#include <cmath>

namespace semantifx::ui
{
namespace
{
namespace rm = semantifx::dsp::response;

constexpr double kInMinDb = -48.0;
constexpr double kInMaxDb = 0.0;
constexpr double kOutMinDb = -48.0;
constexpr double kOutMaxDb = 6.0;
constexpr float kTrackWidth = 260.0f;

double toDb (double lin) noexcept
{
    return 20.0 * std::log10 (std::max (std::abs (lin), 1.0e-7));
}
}

SaturationView::SaturationView (UiContext& context)
    : EffectView (context, 2)
{
    trail.fill (0.0f);
}

void SaturationView::slotChanged()
{
    trail.fill (0.0f);
    trailPos = 0;
    inputPeak = 0.0f;
    hissGate = 0.0f;
}

juce::Rectangle<float> SaturationView::plotArea() const noexcept
{
    const auto m = mainArea();
    const float size = m.getHeight() - 12.0f - 36.0f;
    return { m.getX() + 40.0f, m.getY() + 12.0f, size, size };
}

juce::Rectangle<float> SaturationView::harmonicsArea() const noexcept
{
    const auto m = mainArea();
    const auto p = plotArea();
    return { p.getRight() + 40.0f, p.getY() + 18.0f, m.getRight() - 16.0f - (p.getRight() + 40.0f), p.getHeight() - 18.0f };
}

juce::Rectangle<float> SaturationView::trackArea() const noexcept
{
    const auto s = sideArea();
    return { s.getCentreX() - kTrackWidth * 0.5f, s.getY() + 32.0f, kTrackWidth, 24.0f };
}

juce::Rectangle<float> SaturationView::gritArea() const noexcept
{
    const auto s = sideArea();
    return { s.getCentreX() - kTrackWidth * 0.5f, s.getY() + 102.0f, kTrackWidth, 22.0f };
}

juce::Rectangle<float> SaturationView::hissArea() const noexcept
{
    const auto s = sideArea();
    return { s.getCentreX() - kTrackWidth * 0.5f, s.getY() + 146.0f, kTrackWidth, 22.0f };
}

juce::Rectangle<float> SaturationView::toneArea() const noexcept
{
    const auto s = sideArea();
    return { s.getCentreX() - kTrackWidth * 0.5f, s.getY() + 190.0f, kTrackWidth, 20.0f };
}

float SaturationView::xForDb (double db) const noexcept
{
    const auto p = plotArea();
    const double t = (std::clamp (db, kInMinDb, kInMaxDb) - kInMinDb) / (kInMaxDb - kInMinDb);
    return p.getX() + p.getWidth() * static_cast<float> (t);
}

float SaturationView::yForDb (double db) const noexcept
{
    const auto p = plotArea();
    const double t = (std::clamp (db, kOutMinDb - 6.0, kOutMaxDb + 6.0) - kOutMinDb) / (kOutMaxDb - kOutMinDb);
    return p.getBottom() - p.getHeight() * static_cast<float> (t);
}

float SaturationView::xForTopology (float t) const noexcept
{
    const auto r = trackArea().reduced (10.0f, 0.0f);
    return r.getX() + r.getWidth() * std::clamp (t, 0.0f, 1.0f);
}

float SaturationView::topologyForX (float x) const noexcept
{
    const auto r = trackArea().reduced (10.0f, 0.0f);
    return std::clamp ((x - r.getX()) / r.getWidth(), 0.0f, 1.0f);
}

juce::Point<float> SaturationView::driveHandlePos() const noexcept
{
    constexpr double inDb = -12.0;
    const double y = rm::saturationTransfer (std::pow (10.0, inDb / 20.0), set (0), set (1), set (2), set (4));
    return { xForDb (inDb), yForDb (toDb (y)) };
}

juce::Path SaturationView::buildTransfer (float drive, float topo, float asym, float grit, bool negative) const
{
    juce::Path p;
    constexpr int kPoints = 160;
    for (int i = 0; i < kPoints; ++i)
    {
        const double db = kInMinDb + (kInMaxDb - kInMinDb) * static_cast<double> (i) / static_cast<double> (kPoints - 1);
        const double lin = std::pow (10.0, db / 20.0) * (negative ? -1.0 : 1.0);
        const double y = rm::saturationTransfer (lin, drive, topo, asym, grit);
        const auto pt = juce::Point<float> (xForDb (db), yForDb (toDb (y)));
        if (i == 0)
            p.startNewSubPath (pt);
        else
            p.lineTo (pt);
    }
    return p;
}

juce::String SaturationView::topologyLabel (float t) const
{
    if (std::abs (t) < 0.005f)
        return "Tube";
    if (std::abs (t - 0.5f) < 0.005f)
        return "Tape";
    if (std::abs (t - 1.0f) < 0.005f)
        return "Fuzz";
    const auto arrow = juce::String::fromUTF8 ("\xe2\x86\x92");
    if (t < 0.5f)
        return "Tube" + arrow + "Tape " + juce::String (juce::roundToInt (t / 0.5f * 100.0f)) + " %";
    return "Tape" + arrow + "Fuzz " + juce::String (juce::roundToInt ((t - 0.5f) / 0.5f * 100.0f)) + " %";
}

int SaturationView::handleAt (juce::Point<float> p) const noexcept
{
    const auto puck = juce::Point<float> (xForTopology (set (1)), trackArea().getCentreY());
    if (p.getDistanceFrom (puck) <= 14.0f || trackArea().expanded (0.0f, 6.0f).contains (p))
        return topologyHandle;
    if (p.getDistanceFrom (driveHandlePos()) <= kHandleHit || plotArea().contains (p))
        return driveHandle;
    return -1;
}

void SaturationView::liveTick (double)
{
    const float peak = isInspectedLive() ? ctx.processor.getSaturationInputPeak (slot) : 0.0f;
    const float gate = isInspectedLive() ? ctx.processor.getSaturationHissGate (slot) : 0.0f;
    const bool changed = ! juce::approximatelyEqual (peak, inputPeak) || ! juce::approximatelyEqual (gate, hissGate)
                      || trail[static_cast<std::size_t> ((trailPos + kTrailLength - 1) % kTrailLength)] > 0.0f;
    inputPeak = peak;
    hissGate = gate;
    trail[static_cast<std::size_t> (trailPos)] = peak;
    trailPos = (trailPos + 1) % kTrailLength;
    if (changed || locked())
        repaint();
}

void SaturationView::paint (juce::Graphics& g)
{
    drawWell (g, mainArea(), 8.0f);
    drawWell (g, sideArea(), 8.0f);
    paintTransfer (g);
    paintHarmonics (g);
    paintSide (g);
    drawLockedVeil (g, fullArea());
}

void SaturationView::paintTransfer (juce::Graphics& g)
{
    const auto p = plotArea();
    const float hl = hairline (g);

    for (double db = kInMinDb; db <= kInMaxDb + 0.01; db += 12.0)
    {
        g.setColour (std::abs (db) < 0.01 ? colours::gridMajor : colours::gridMinor);
        g.fillRect (juce::Rectangle<float> (snapToPixel (g, xForDb (db)) - hl * 0.5f, p.getY(), hl, p.getHeight()));
        drawAxisLabel (g, std::abs (db) < 0.01 ? juce::String ("0") : juce::String::fromUTF8 ("\xe2\x88\x92") + juce::String (static_cast<int> (-db)),
                       { xForDb (db) - 14.0f, p.getBottom() + 4.0f, 28.0f, 13.0f });
    }
    for (double db = kOutMinDb; db <= kOutMaxDb + 0.01; db += 12.0)
    {
        g.setColour (std::abs (db) < 0.01 ? colours::gridMajor : colours::gridMinor);
        g.fillRect (juce::Rectangle<float> (p.getX(), snapToPixel (g, yForDb (db)) - hl * 0.5f, p.getWidth(), hl));
        const float ly = db <= kOutMinDb + 0.01 ? yForDb (db) - 11.0f : yForDb (db) - 7.0f;
        drawAxisLabel (g, std::abs (db) < 0.01 ? juce::String ("0") : juce::String::fromUTF8 ("\xe2\x88\x92") + juce::String (static_cast<int> (-db)),
                       { p.getX() - 34.0f, ly, 28.0f, 14.0f }, juce::Justification::centredRight);
    }
    drawAxisLabel (g, "IN dBFS", { p.getRight() - 66.0f, p.getBottom() + 18.0f, 66.0f, 13.0f }, juce::Justification::centredRight);

    g.setColour (colours::gridMajor);
    g.drawLine ({ xForDb (kInMinDb), yForDb (kInMinDb), xForDb (kInMaxDb), yForDb (kInMaxDb) }, 1.0f);

    g.saveState();
    g.reduceClipRegion (p.toNearestInt());

    const auto colour = identity();
    const auto setCurve = buildTransfer (set (0), set (1), set (2), set (4), false);
    juce::Path heard;
    const bool reduced = amountReduced();
    if (reduced)
    {
        heard = buildTransfer (eff (0), eff (1), eff (2), eff (4), false);
        heard.lineTo (p.getRight(), p.getBottom());
        heard.lineTo (p.getX(), p.getBottom());
        heard.closeSubPath();
    }
    else
    {
        heard = setCurve;
        heard.lineTo (p.getRight(), p.getBottom());
        heard.lineTo (p.getX(), p.getBottom());
        heard.closeSubPath();
    }
    juce::Path ghostCurve;
    const bool hasGhost = ghostActive();
    if (hasGhost)
        ghostCurve = buildTransfer (ghost (0).value_or (set (0)), ghost (1).value_or (set (1)),
                                    ghost (2).value_or (set (2)), ghost (4).value_or (set (4)), false);

    if (std::abs (set (2)) > 0.005f)
    {
        g.setColour (colour.withAlpha (0.45f));
        g.strokePath (buildTransfer (set (0), set (1), set (2), set (4), true), juce::PathStrokeType (1.0f));
    }

    drawCurveLayers (g, setCurve, &heard, hasGhost ? &ghostCurve : nullptr, colour, reduced);

    for (int i = 1; i <= kTrailLength; ++i)
    {
        const int idx = (trailPos - i + kTrailLength) % kTrailLength;
        const float pk = trail[static_cast<std::size_t> (idx)];
        if (pk <= 1.0e-4f)
            continue;
        const double inDb = toDb (pk);
        if (inDb < kInMinDb)
            continue;
        const double y = rm::saturationTransfer (pk, eff (0), eff (1), eff (2), eff (4));
        const float age = static_cast<float> (i) / static_cast<float> (kTrailLength);
        const float size = i == 1 ? 8.0f : 6.0f * (1.0f - 0.5f * age);
        g.setColour (colour.withAlpha (i == 1 ? 1.0f : 0.55f * (1.0f - age)));
        g.fillEllipse (juce::Rectangle<float> (size, size).withCentre ({ xForDb (inDb), yForDb (toDb (y)) }));
        if (i == 1)
        {
            g.setColour (colours::textPrimary);
            g.drawEllipse (juce::Rectangle<float> (size, size).withCentre ({ xForDb (inDb), yForDb (toDb (y)) }), 1.0f);
        }
    }
    g.restoreState();

    const bool hot = activeHandle == driveHandle || hoverHandle == driveHandle;
    drawHandle (g, driveHandlePos(), colour, false, hot);
    if (hot)
        drawReadout (g, "Drive " + format::db (set (0), false), driveHandlePos(), mainArea());

    drawCaps (g, "Transfer", { p.getX() + 6.0f, p.getY() + 4.0f, 120.0f, 14.0f }, colours::textTertiary);
}

void SaturationView::paintHarmonics (juce::Graphics& g)
{
    const auto h = harmonicsArea();
    const float hl = hairline (g);
    const bool live = toDb (inputPeak) >= -60.0;
    const double level = live ? static_cast<double> (inputPeak) : std::pow (10.0, -6.0 / 20.0);

    std::array<float, 8> bars {};
    rm::saturationHarmonicsDb (level, eff (0), eff (1), eff (2), eff (4), bars);

    const auto title = live ? juce::String ("Harmonics @ ") + format::db (toDb (inputPeak), false) + "FS"
                            : juce::String ("Harmonics ") + juce::String::fromUTF8 ("\xc2\xb7 ref \xe2\x88\x92") + "6 dBFS";
    drawCaps (g, title, { h.getX(), h.getY() - 18.0f, h.getWidth(), 14.0f }, colours::textTertiary);

    auto plot = h.withTrimmedBottom (16.0f).withTrimmedLeft (26.0f).withTrimmedTop (4.0f);
    constexpr double kFloor = -80.0;
    for (double db = 0.0; db >= kFloor; db -= 20.0)
    {
        const float y = plot.getY() + plot.getHeight() * static_cast<float> (db / kFloor);
        g.setColour (colours::gridMinor);
        g.fillRect (juce::Rectangle<float> (plot.getX(), snapToPixel (g, y) - hl * 0.5f, plot.getWidth(), hl));
        drawAxisLabel (g, std::abs (db) < 0.01 ? juce::String ("0") : juce::String::fromUTF8 ("\xe2\x88\x92") + juce::String (static_cast<int> (-db)),
                       { h.getX() - 6.0f, y - 7.0f, 26.0f, 14.0f }, juce::Justification::centredRight);
    }

    const float slotW = plot.getWidth() / 8.0f;
    const float barW = std::min (22.0f, slotW * 0.55f);
    const auto ember = identity();
    for (int i = 0; i < 8; ++i)
    {
        const int harmonic = i + 2;
        const bool even = harmonic % 2 == 0;
        const double db = std::clamp (static_cast<double> (bars[static_cast<std::size_t> (i)]), kFloor, 0.0);
        const float frac = static_cast<float> (1.0 - db / kFloor);
        const float cx = plot.getX() + slotW * (static_cast<float> (i) + 0.5f);
        auto bar = juce::Rectangle<float> (cx - barW * 0.5f, plot.getBottom() - plot.getHeight() * frac, barW, plot.getHeight() * frac);
        g.setColour (ember.withAlpha ((even ? 1.0f : 0.6f) * (live ? 1.0f : 0.4f)));
        g.fillRoundedRectangle (bar, 2.0f);
        drawAxisLabel (g, "H" + juce::String (harmonic), { cx - 14.0f, plot.getBottom() + 2.0f, 28.0f, 13.0f });
    }
}

void SaturationView::paintLeds (juce::Graphics& g, juce::Rectangle<float> r, float lit, float flicker, bool active) const
{
    g.setColour (colours::raised.darker (0.3f));
    g.fillRoundedRectangle (r, 5.0f);
    g.setColour (colours::lineHair);
    g.drawRoundedRectangle (r.reduced (0.5f), 5.0f, 1.0f);
    constexpr int kSteps = 16;
    auto inner = r.reduced (5.0f, 5.0f);
    const float gap = 2.5f;
    const float w = (inner.getWidth() - gap * static_cast<float> (kSteps - 1)) / static_cast<float> (kSteps);
    const int litCount = juce::roundToInt (std::clamp (lit, 0.0f, 1.0f) * static_cast<float> (kSteps));
    const float t = static_cast<float> (ctx.clock.now());
    const auto c = identity();
    for (int i = 0; i < kSteps; ++i)
    {
        const auto cell = juce::Rectangle<float> (inner.getX() + static_cast<float> (i) * (w + gap), inner.getY(), w, inner.getHeight());
        float a = 0.08f;
        if (i < litCount)
        {
            if (active)
            {
                const float wob = 0.5f + 0.5f * std::sin (t * 23.0f + static_cast<float> (i) * 2.7f);
                a = 0.6f + 0.4f * (1.0f - flicker * wob);
            }
            else
            {
                a = 0.2f;
            }
        }
        g.setColour (c.withAlpha (a));
        g.fillRoundedRectangle (cell, 1.5f);
        if (i < litCount && active)
        {
            g.setColour (c.withAlpha (0.18f * a));
            g.fillRoundedRectangle (cell.expanded (1.5f), 2.5f);
        }
    }
}

void SaturationView::paintSide (juce::Graphics& g)
{
    const auto s = sideArea();
    const auto track = trackArea();
    const auto colour = identity();
    const float topo = set (1);

    drawCaps (g, "Topology", { track.getX(), s.getY() + 10.0f, 120.0f, 14.0f }, colours::textSecondary);
    drawText (g, topologyLabel (topo), { track.getX(), s.getY() + 10.0f, track.getWidth(), 14.0f },
              fonts::mono (12.0f, fonts::Weight::medium), colours::textPrimary, juce::Justification::centredRight);

    auto groove = track.withSizeKeepingCentre (track.getWidth(), 6.0f);
    g.setColour (colours::well);
    g.fillRoundedRectangle (groove, 3.0f);
    g.setColour (juce::Colours::black.withAlpha (0.6f));
    g.drawRoundedRectangle (groove.reduced (0.5f), 3.0f, 1.0f);

    const std::array<std::pair<float, const char*>, 3> detents {{ { 0.0f, "TUBE" }, { 0.5f, "TAPE" }, { 1.0f, "FUZZ" } }};
    for (const auto& [d, name] : detents)
    {
        const float x = xForTopology (d);
        g.setColour (colours::textTertiary);
        g.fillRect (juce::Rectangle<float> (x - 0.75f, track.getY() - 3.0f, 1.5f, 4.0f));
        g.fillRect (juce::Rectangle<float> (x - 0.75f, track.getBottom() - 1.0f, 1.5f, 4.0f));
        const bool atDetent = std::abs (topo - d) < 0.005f;
        auto labelBox = juce::Rectangle<float> (x - 24.0f, track.getBottom() + 4.0f, 48.0f, 14.0f);
        auto just = juce::Justification::centred;
        if (d < 0.25f)
        {
            labelBox = { track.getX(), track.getBottom() + 4.0f, 60.0f, 14.0f };
            just = juce::Justification::centredLeft;
        }
        else if (d > 0.75f)
        {
            labelBox = { track.getRight() - 60.0f, track.getBottom() + 4.0f, 60.0f, 14.0f };
            just = juce::Justification::centredRight;
        }
        drawCaps (g, name, labelBox, atDetent ? colour : colours::textTertiary, just);
    }

    if (amountReduced() || ghostActive())
    {
        if (const auto gv = ghost (1))
        {
            const float gx = xForTopology (*gv);
            g.setColour (colour.withAlpha (0.55f));
            juce::Path outline;
            outline.addRoundedRectangle (juce::Rectangle<float> (20.0f, 20.0f).withCentre ({ gx, track.getCentreY() }), 5.0f);
            drawDashedPath (g, outline, 1.2f, 3.0f, 2.5f);
        }
    }

    const auto puck = juce::Rectangle<float> (20.0f, 20.0f).withCentre ({ xForTopology (topo), track.getCentreY() });
    const bool hot = activeHandle == topologyHandle || hoverHandle == topologyHandle;
    drawRaised (g, puck, 5.0f, hot ? colours::raisedHover.brighter (0.2f) : colours::raisedHover, activeHandle == topologyHandle);
    g.setColour (colour);
    g.fillRoundedRectangle (puck.withSizeKeepingCentre (2.0f, 10.0f), 1.0f);

    const auto grit = gritArea();
    drawCaps (g, "Grit", { grit.getX(), grit.getY() - 17.0f, 100.0f, 14.0f }, colours::textSecondary);
    drawText (g, format::percent (eff (4)), { grit.getX(), grit.getY() - 17.0f, grit.getWidth(), 14.0f },
              fonts::mono (12.0f), colours::textPrimary, juce::Justification::centredRight);
    const float levelNorm = static_cast<float> (std::clamp ((toDb (inputPeak) + 60.0) / 60.0, 0.0, 1.0));
    paintLeds (g, grit, eff (4), levelNorm, inputPeak > 1.0e-3f);

    const auto hiss = hissArea();
    const bool gateOpen = hissGate > 0.05f;
    drawCaps (g, "Hiss", { hiss.getX(), hiss.getY() - 17.0f, 100.0f, 14.0f }, colours::textSecondary);
    drawText (g, juce::String (gateOpen ? "active  " : "gated  ") + format::percent (eff (5)),
              { hiss.getX(), hiss.getY() - 17.0f, hiss.getWidth(), 14.0f },
              fonts::mono (12.0f), gateOpen ? colours::textPrimary : colours::textTertiary, juce::Justification::centredRight);
    paintLeds (g, hiss, eff (5), 0.35f * hissGate, gateOpen);

    const auto tone = toneArea();
    drawCaps (g, "Tone", { tone.getX(), tone.getY() - 17.0f, 100.0f, 14.0f }, colours::textSecondary);
    drawText (g, format::hz (set (3)), { tone.getX(), tone.getY() - 17.0f, tone.getWidth(), 14.0f },
              fonts::mono (12.0f), colours::textPrimary, juce::Justification::centredRight);
    const auto& toneSpec = spec (3);
    auto axis = tone.withSizeKeepingCentre (tone.getWidth(), 2.0f).withY (tone.getY() + 4.0f);
    g.setColour (colours::lineStrong);
    g.fillRoundedRectangle (axis, 1.0f);
    for (const double f : { 1000.0, 2000.0, 5000.0, 10000.0 })
    {
        const float x = tone.getX() + tone.getWidth() * paramToNorm (toneSpec, static_cast<float> (f));
        g.setColour (colours::textTertiary);
        g.fillRect (juce::Rectangle<float> (x - 0.5f, axis.getY() - 3.0f, 1.0f, 8.0f));
        drawAxisLabel (g, f >= 1000.0 ? juce::String (static_cast<int> (f / 1000.0)) + "k" : juce::String (static_cast<int> (f)),
                       { x - 12.0f, axis.getBottom() + 2.0f, 24.0f, 13.0f });
    }
    const float tx = tone.getX() + tone.getWidth() * paramToNorm (toneSpec, set (3));
    g.setColour (colour.withAlpha (0.25f));
    g.fillRect (juce::Rectangle<float> (tx, axis.getY() - 1.0f, tone.getRight() - tx, 4.0f));
    if (amountReduced())
    {
        const float ex = tone.getX() + tone.getWidth() * paramToNorm (toneSpec, eff (3));
        g.setColour (colours::rose);
        g.fillRect (juce::Rectangle<float> (ex - 1.0f, axis.getY() - 5.0f, 2.0f, 10.0f));
    }
    g.setColour (colour);
    g.fillEllipse (juce::Rectangle<float> (9.0f, 9.0f).withCentre ({ tx, axis.getCentreY() }));
}

void SaturationView::mouseMove (const juce::MouseEvent& e)
{
    const int h = handleAt (e.position);
    if (h != hoverHandle)
    {
        hoverHandle = h;
        repaint();
    }
    setMouseCursor (h == topologyHandle ? juce::MouseCursor::LeftRightResizeCursor
                    : h == driveHandle  ? juce::MouseCursor::UpDownResizeCursor
                                        : juce::MouseCursor::NormalCursor);
}

void SaturationView::mouseExit (const juce::MouseEvent&)
{
    hoverHandle = -1;
    repaint();
}

void SaturationView::mouseDown (const juce::MouseEvent& e)
{
    if (locked() || slot < 0)
        return;
    const int h = handleAt (e.position);
    if (h < 0)
        return;
    activeHandle = h;
    beginEdit();
    dragStartY = e.position.y;
    if (h == topologyHandle)
    {
        dragStartValue = set (1);
        const auto puck = juce::Point<float> (xForTopology (set (1)), trackArea().getCentreY());
        if (e.position.getDistanceFrom (puck) > 12.0f)
        {
            dragStartValue = topologyForX (e.position.x);
            edit (1, dragStartValue);
        }
    }
    else
    {
        dragStartValue = set (0);
    }
    repaint();
}

void SaturationView::mouseDrag (const juce::MouseEvent& e)
{
    if (activeHandle < 0)
        return;
    const bool fine = e.mods.isShiftDown();
    if (activeHandle == topologyHandle)
    {
        const float dx = e.position.x - static_cast<float> (e.getMouseDownX());
        const auto r = trackArea().reduced (10.0f, 0.0f);
        float t = dragStartValue + dx / r.getWidth() * (fine ? 0.1f : 1.0f);
        t = std::clamp (t, 0.0f, 1.0f);
        if (! fine)
            for (const float d : { 0.0f, 0.5f, 1.0f })
                if (std::abs (t - d) <= 0.03f)
                    t = d;
        edit (1, t);
    }
    else
    {
        const float dy = dragStartY - e.position.y;
        edit (0, dragStartValue + dy * (36.0f / 160.0f) * (fine ? 0.1f : 1.0f));
    }
}

void SaturationView::mouseUp (const juce::MouseEvent&)
{
    if (activeHandle < 0)
        return;
    activeHandle = -1;
    endEdit();
    repaint();
}

void SaturationView::mouseDoubleClick (const juce::MouseEvent& e)
{
    const int h = handleAt (e.position);
    if (h == topologyHandle)
        editDiscrete (1, spec (1).neutralValue);
    else if (h == driveHandle && e.position.getDistanceFrom (driveHandlePos()) <= kHandleHit)
        editDiscrete (0, spec (0).neutralValue);
}

void SaturationView::mouseWheelMove (const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel)
{
    if (wheel.isInertial || locked() || slot < 0)
        return;
    const int h = handleAt (e.position);
    const float raw = std::abs (wheel.deltaY) > std::abs (wheel.deltaX) ? wheel.deltaY : -wheel.deltaX;
    if (h < 0 || juce::approximatelyEqual (raw, 0.0f))
        return;
    const float fine = e.mods.isShiftDown() ? 0.1f : 1.0f;
    const float step = wheel.isSmooth ? raw * fine : (raw > 0.0f ? 0.02f : -0.02f) * fine;
    if (h == topologyHandle)
        editDiscrete (1, std::clamp (set (1) + step * 0.5f, 0.0f, 1.0f));
    else
        editDiscrete (0, set (0) + step * 18.0f);
}
}
