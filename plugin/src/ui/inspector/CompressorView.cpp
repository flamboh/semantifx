#include "CompressorView.h"

#include "../../dsp/ResponseMath.h"

#include <cmath>

namespace semantifx::ui
{
namespace
{
namespace rm = semantifx::dsp::response;

constexpr double kInMin = -60.0;
constexpr double kInMax = 0.0;
constexpr double kOutMin = -60.0;
constexpr double kOutMax = 12.0;
constexpr double kMeterRange = 24.0;

juce::String minusDb (double v, int decimals = 1)
{
    if (std::abs (v) < 0.05)
        return "0.0 dB";
    return juce::String::fromUTF8 ("\xe2\x88\x92") + juce::String (std::abs (v), decimals) + " dB";
}

juce::String dbTick (double db)
{
    if (std::abs (db) < 0.01)
        return "0";
    return (db > 0.0 ? juce::String ("+") : juce::String::fromUTF8 ("\xe2\x88\x92")) + juce::String (static_cast<int> (std::abs (db)));
}
}

CompressorView::CompressorView (UiContext& context)
    : EffectView (context, 3)
{
    inputHistory.fill (-120.0f);
    grHistory.fill (0.0f);
    zoom.setCompact (true);
    zoom.setFont (fonts::ui (11.0f, fonts::Weight::medium));
    zoom.setSelected (1);
    zoom.setTitle ("Timeline zoom");
    zoom.onChange = [this] (int) { repaint(); };
    addAndMakeVisible (zoom);
}

void CompressorView::slotChanged()
{
    inputHistory.fill (-120.0f);
    grHistory.fill (0.0f);
    historyPos = 0;
    latestInputDb = -120.0f;
    latestGrDb = 0.0f;
    holdGrDb = 0.0f;
    holdTimer = 0.0;
}

void CompressorView::resized()
{
    const auto t = timelineArea();
    zoom.setBounds (juce::Rectangle<float> (t.getRight() - 72.0f, mainArea().getY() + 6.0f, 72.0f, 22.0f).toNearestInt());
}

juce::Rectangle<float> CompressorView::plotArea() const noexcept
{
    const auto m = mainArea();
    const float h = m.getHeight() - 12.0f - 22.0f;
    const float w = h * static_cast<float> ((kInMax - kInMin) / (kOutMax - kOutMin));
    return { m.getX() + 38.0f, m.getY() + 12.0f, w, h };
}

juce::Rectangle<float> CompressorView::timelineArea() const noexcept
{
    const auto m = mainArea();
    const auto p = plotArea();
    const float x = p.getRight() + 48.0f;
    return { x, p.getY(), m.getRight() - 14.0f - x, p.getHeight() };
}

juce::Rectangle<float> CompressorView::meterArea() const noexcept
{
    const auto s = sideArea();
    return { s.getX() + 22.0f, s.getY() + 30.0f, 40.0f, s.getHeight() - 30.0f - 24.0f };
}

juce::Rectangle<float> CompressorView::sketchArea() const noexcept
{
    const auto s = sideArea();
    const float x = s.getX() + 112.0f;
    return { x, s.getY() + 112.0f, s.getRight() - 16.0f - x, s.getHeight() - 112.0f - 26.0f };
}

float CompressorView::xForIn (double db) const noexcept
{
    const auto p = plotArea();
    return p.getX() + p.getWidth() * static_cast<float> ((std::clamp (db, kInMin, kInMax) - kInMin) / (kInMax - kInMin));
}

double CompressorView::inForX (float x) const noexcept
{
    const auto p = plotArea();
    return kInMin + (kInMax - kInMin) * static_cast<double> (std::clamp ((x - p.getX()) / p.getWidth(), 0.0f, 1.0f));
}

float CompressorView::yForDb (double db) const noexcept
{
    const auto p = plotArea();
    return p.getBottom() - p.getHeight() * static_cast<float> ((std::clamp (db, kOutMin - 4.0, kOutMax + 4.0) - kOutMin) / (kOutMax - kOutMin));
}

double CompressorView::ratioHandleInputDb (double thresholdDb) const noexcept
{
    return std::min (-2.0, thresholdDb + 0.5 * (-thresholdDb));
}

juce::Point<float> CompressorView::thresholdPos() const noexcept
{
    const double th = set (0);
    return { xForIn (th), yForDb (rm::compressorTransferDb (th, th, set (1), set (4), set (5))) };
}

juce::Point<float> CompressorView::ratioPos() const noexcept
{
    const double x = ratioHandleInputDb (set (0));
    return { xForIn (x), yForDb (rm::compressorTransferDb (x, set (0), set (1), set (4), set (5))) };
}

juce::Path CompressorView::buildCurve (double th, double ratio, double knee, double makeup) const
{
    juce::Path p;
    constexpr int kPoints = 140;
    for (int i = 0; i < kPoints; ++i)
    {
        const double in = kInMin + (kInMax - kInMin) * static_cast<double> (i) / static_cast<double> (kPoints - 1);
        const juce::Point<float> pt { xForIn (in), yForDb (rm::compressorTransferDb (in, th, ratio, knee, makeup)) };
        if (i == 0)
            p.startNewSubPath (pt);
        else
            p.lineTo (pt);
    }
    return p;
}

int CompressorView::handleAt (juce::Point<float> p) const noexcept
{
    const float dT = p.getDistanceFrom (thresholdPos());
    const float dR = p.getDistanceFrom (ratioPos());
    if (dT <= kHandleHit && dT <= dR)
        return thresholdHandle;
    if (dR <= kHandleHit)
        return ratioHandle;
    return -1;
}

void CompressorView::liveTick (double dtSeconds)
{
    const bool live = isInspectedLive();
    latestInputDb = live ? ctx.processor.getCompressorInputDb (slot) : -120.0f;
    latestGrDb = live ? std::abs (ctx.processor.getCompressorGainReductionDb (slot)) : 0.0f;
    inputHistory[static_cast<std::size_t> (historyPos)] = latestInputDb;
    grHistory[static_cast<std::size_t> (historyPos)] = latestGrDb;
    historyPos = (historyPos + 1) % kHistory;

    if (latestGrDb >= holdGrDb)
    {
        holdGrDb = latestGrDb;
        holdTimer = 1.0;
    }
    else if (holdTimer > 0.0)
    {
        holdTimer -= dtSeconds;
    }
    else
    {
        holdGrDb = std::max (latestGrDb, holdGrDb - static_cast<float> (20.0 * dtSeconds));
    }
    repaint();
}

void CompressorView::paint (juce::Graphics& g)
{
    drawWell (g, mainArea(), 8.0f);
    drawWell (g, sideArea(), 8.0f);
    paintPlot (g);
    paintTimeline (g);
    paintSide (g);
    drawLockedVeil (g, fullArea());
}

void CompressorView::paintPlot (juce::Graphics& g)
{
    const auto p = plotArea();
    const float hl = hairline (g);
    const auto colour = identity();

    for (double db = kOutMin; db <= kOutMax + 0.01; db += 12.0)
    {
        g.setColour (std::abs (db) < 0.01 ? colours::gridMajor.brighter (0.3f) : colours::gridMinor);
        g.fillRect (juce::Rectangle<float> (p.getX(), snapToPixel (g, yForDb (db)) - hl * 0.5f, p.getWidth(), hl));
        const float ly = db <= kOutMin + 0.01 ? yForDb (db) - 11.0f : yForDb (db) - 7.0f;
        drawAxisLabel (g, dbTick (db), { p.getX() - 34.0f, ly, 28.0f, 14.0f }, juce::Justification::centredRight);
    }
    for (double db = kInMin; db <= kInMax + 0.01; db += 12.0)
    {
        g.setColour (std::abs (db) < 0.01 ? colours::gridMajor : colours::gridMinor);
        g.fillRect (juce::Rectangle<float> (snapToPixel (g, xForIn (db)) - hl * 0.5f, p.getY(), hl, p.getHeight()));
        drawAxisLabel (g, dbTick (db), { xForIn (db) - 14.0f, p.getBottom() + 4.0f, 28.0f, 13.0f });
    }

    g.saveState();
    g.reduceClipRegion (p.toNearestInt());

    g.setColour (colours::gridMajor);
    g.drawLine ({ xForIn (kInMin), yForDb (kInMin), xForIn (kInMax), yForDb (kInMax) }, 1.0f);

    const double th = set (0);
    const double knee = set (4);
    g.setColour (colour.withAlpha (0.10f));
    g.fillRect (juce::Rectangle<float>::leftTopRightBottom (xForIn (th - 0.5 * knee), p.getY(), xForIn (th + 0.5 * knee), p.getBottom()));

    const auto setCurve = buildCurve (set (0), set (1), set (4), set (5));
    const bool reduced = amountReduced();
    juce::Path fill = reduced ? buildCurve (eff (0), eff (1), eff (4), eff (5)) : setCurve;
    fill.lineTo (p.getRight(), p.getBottom());
    fill.lineTo (p.getX(), p.getBottom());
    fill.closeSubPath();
    juce::Path ghostCurve;
    const bool hasGhost = ghostActive();
    if (hasGhost)
        ghostCurve = buildCurve (ghost (0).value_or (set (0)), ghost (1).value_or (set (1)),
                                 ghost (4).value_or (set (4)), ghost (5).value_or (set (5)));
    drawCurveLayers (g, setCurve, &fill, hasGhost ? &ghostCurve : nullptr, colour, reduced);

    if (latestInputDb > kInMin)
    {
        const double out = rm::compressorTransferDb (latestInputDb, eff (0), eff (1), eff (4), eff (5));
        const auto dot = juce::Rectangle<float> (8.0f, 8.0f).withCentre ({ xForIn (latestInputDb), yForDb (out) });
        g.setColour (colours::textPrimary);
        g.fillEllipse (dot);
        g.setColour (colour);
        g.drawEllipse (dot.expanded (2.0f), 1.5f);
    }
    g.restoreState();

    const double mk = set (5);
    if (std::abs (mk) > 0.05)
    {
        const float x = p.getRight() - 10.0f;
        const float y0 = std::clamp (yForDb (0.0), p.getY() + 2.0f, p.getBottom() - 2.0f);
        const float y1 = std::clamp (yForDb (mk), p.getY() + 2.0f, p.getBottom() - 2.0f);
        g.setColour (colour.withAlpha (0.8f));
        g.drawLine (x, y0, x, y1, 1.5f);
        g.drawLine (x - 3.0f, y0, x + 3.0f, y0, 1.0f);
        juce::Path arrow;
        const float dir = y1 < y0 ? 1.0f : -1.0f;
        arrow.addTriangle (x - 3.5f, y1 + dir * 5.0f, x + 3.5f, y1 + dir * 5.0f, x, y1);
        g.fillPath (arrow);
        const auto f = fonts::mono (11.0f, fonts::Weight::medium);
        const auto text = (mk > 0.0 ? "+" : juce::String::fromUTF8 ("\xe2\x88\x92")) + juce::String (std::abs (mk), 1);
        const float w = fonts::textWidth (f, text) + 10.0f;
        const auto pill = juce::Rectangle<float> (x - 8.0f - w, std::min (y0, y1) + 0.5f * std::abs (y1 - y0) - 8.0f, w, 16.0f);
        g.setColour (colours::well.withAlpha (0.9f));
        g.fillRoundedRectangle (pill, 8.0f);
        g.setColour (colour.withAlpha (0.5f));
        g.drawRoundedRectangle (pill.reduced (0.5f), 8.0f, 1.0f);
        drawText (g, text, pill, f, colours::textPrimary, juce::Justification::centred);
    }

    const bool hotT = activeHandle == thresholdHandle || hoverHandle == thresholdHandle;
    const bool hotR = activeHandle == ratioHandle || hoverHandle == ratioHandle;
    drawHandle (g, ratioPos(), colour, false, hotR);
    drawHandle (g, thresholdPos(), colour, false, hotT);
    if (hotT)
        drawReadout (g, "Thr " + format::db (set (0), false) + juce::String::fromUTF8 (" \xc2\xb7 knee ") + juce::String (set (4), 1),
                     thresholdPos(), mainArea());
    else if (hotR)
        drawReadout (g, juce::String (set (1), set (1) < 10.0f ? 1 : 0) + " : 1", ratioPos(), mainArea());

    drawCaps (g, "Static curve", { p.getX() + 6.0f, p.getY() + 4.0f, 120.0f, 14.0f }, colours::textTertiary);
}

void CompressorView::paintTimeline (juce::Graphics& g)
{
    const auto t = timelineArea();
    const float hl = hairline (g);
    const auto colour = identity();
    const int n = zoom.getSelected() == 0 ? 30 : 120;
    const double seconds = zoom.getSelected() == 0 ? 1.0 : 4.0;

    for (double db = kOutMin; db <= kOutMax + 0.01; db += 12.0)
    {
        g.setColour (std::abs (db) < 0.01 ? colours::gridMajor : colours::gridMinor);
        g.fillRect (juce::Rectangle<float> (t.getX(), snapToPixel (g, yForDb (db)) - hl * 0.5f, t.getWidth(), hl));
    }
    const double tickStep = seconds <= 1.0 ? 0.25 : 1.0;
    for (double s = 0.0; s <= seconds + 1.0e-6; s += tickStep)
    {
        const float x = t.getRight() - t.getWidth() * static_cast<float> (s / seconds);
        g.setColour (colours::gridMinor);
        g.fillRect (juce::Rectangle<float> (snapToPixel (g, x) - hl * 0.5f, t.getY(), hl, t.getHeight()));
        const auto label = s < 1.0e-6 ? juce::String ("now") : juce::String::fromUTF8 ("\xe2\x88\x92") + juce::String (s, s < 1.0 ? 2 : 0) + "s";
        drawAxisLabel (g, label, { x - 22.0f, t.getBottom() + 3.0f, 44.0f, 13.0f });
    }

    g.saveState();
    g.reduceClipRegion (t.toNearestInt());
    const float step = t.getWidth() / static_cast<float> (n - 1);
    auto sampleAt = [&] (int i, const std::array<float, kHistory>& buf)
    {
        const int idx = (historyPos - n + i + kHistory * 2) % kHistory;
        return buf[static_cast<std::size_t> (idx)];
    };

    juce::Path inputFill;
    juce::Path outputLine;
    juce::Path grBand;
    const float bottom = yForDb (kOutMin);
    inputFill.startNewSubPath (t.getX(), bottom);
    for (int i = 0; i < n; ++i)
    {
        const float x = t.getX() + step * static_cast<float> (i);
        const float in = std::max (static_cast<float> (kOutMin), sampleAt (i, inputHistory));
        const float out = std::max (static_cast<float> (kOutMin), in - sampleAt (i, grHistory));
        inputFill.lineTo (x, yForDb (in));
        if (i == 0)
        {
            outputLine.startNewSubPath (x, yForDb (out));
            grBand.startNewSubPath (x, yForDb (in));
        }
        else
        {
            outputLine.lineTo (x, yForDb (out));
            grBand.lineTo (x, yForDb (in));
        }
    }
    inputFill.lineTo (t.getRight(), bottom);
    inputFill.closeSubPath();
    for (int i = n - 1; i >= 0; --i)
    {
        const float x = t.getX() + step * static_cast<float> (i);
        const float in = std::max (static_cast<float> (kOutMin), sampleAt (i, inputHistory));
        grBand.lineTo (x, yForDb (std::max (static_cast<float> (kOutMin), in - sampleAt (i, grHistory))));
    }
    grBand.closeSubPath();

    g.setColour (colours::textTertiary.withAlpha (0.4f));
    g.fillPath (inputFill);
    g.setColour (colour.withAlpha (0.45f));
    g.fillPath (grBand);
    g.setColour (colour);
    g.strokePath (outputLine, juce::PathStrokeType (1.5f));

    const float thY = yForDb (set (0));
    g.setColour (colour.withAlpha (0.45f));
    g.fillRect (juce::Rectangle<float> (t.getX(), thY - 0.5f, t.getWidth(), 1.0f));
    g.restoreState();

    {
        const auto f = fonts::mono (10.0f, fonts::Weight::medium);
        const float w = fonts::textWidth (f, "THR") + 10.0f;
        const float py = std::clamp (thY - 7.0f, t.getY() + 22.0f, t.getBottom() - 16.0f);
        const auto pill = juce::Rectangle<float> (t.getX() + 6.0f, py, w, 14.0f);
        g.setColour (colours::well.withAlpha (0.92f));
        g.fillRoundedRectangle (pill, 7.0f);
        g.setColour (colour.withAlpha (0.6f));
        g.drawRoundedRectangle (pill.reduced (0.5f), 7.0f, 1.0f);
        drawText (g, "THR", pill, f, colours::textPrimary, juce::Justification::centred);
    }

    const auto capsFont = fonts::ui (11.0f, fonts::Weight::semibold).withExtraKerningFactor (0.08f);
    drawCaps (g, "Gain reduction", { t.getX() + 6.0f, t.getY() + 4.0f, 160.0f, 14.0f }, colours::textTertiary);
    {
        const auto f = fonts::ui (11.0f, fonts::Weight::medium);
        float lx = t.getX() + 6.0f + fonts::textWidth (capsFont, "GAIN REDUCTION") + 14.0f;
        const float ly = t.getY() + 11.0f;
        g.setColour (colours::textTertiary.withAlpha (0.6f));
        g.fillRoundedRectangle (juce::Rectangle<float> (lx, ly - 4.0f, 8.0f, 8.0f), 2.0f);
        drawText (g, "IN", { lx + 11.0f, ly - 7.0f, 20.0f, 14.0f }, f, colours::textSecondary);
        lx += 11.0f + fonts::textWidth (f, "IN") + 10.0f;
        g.setColour (colour.withAlpha (0.7f));
        g.fillRoundedRectangle (juce::Rectangle<float> (lx, ly - 4.0f, 8.0f, 8.0f), 2.0f);
        drawText (g, "GR", { lx + 11.0f, ly - 7.0f, 24.0f, 14.0f }, f, colours::textSecondary);
    }
}

void CompressorView::paintSide (juce::Graphics& g)
{
    const auto s = sideArea();
    const auto meter = meterArea();
    const auto colour = identity();
    const float hl = hairline (g);

    drawCaps (g, "GR", { meter.getX(), s.getY() + 10.0f, meter.getWidth(), 14.0f }, colours::textSecondary, juce::Justification::centred);
    g.setColour (colours::raised.darker (0.3f));
    g.fillRoundedRectangle (meter, 4.0f);
    g.setColour (colours::lineHair);
    g.drawRoundedRectangle (meter.reduced (0.5f), 4.0f, 1.0f);

    auto yForGr = [&] (double gr) { return meter.getY() + meter.getHeight() * static_cast<float> (std::clamp (gr, 0.0, kMeterRange) / kMeterRange); };
    for (double gr = 0.0; gr <= kMeterRange + 0.01; gr += 6.0)
    {
        const float y = yForGr (gr);
        g.setColour (colours::textTertiary.withAlpha (0.5f));
        g.fillRect (juce::Rectangle<float> (meter.getRight() + 3.0f, snapToPixel (g, y) - hl * 0.5f, 5.0f, hl));
        drawAxisLabel (g, gr < 0.01 ? juce::String ("0") : juce::String::fromUTF8 ("\xe2\x88\x92") + juce::String (static_cast<int> (gr)),
                       { meter.getRight() + 9.0f, y - 7.0f, 26.0f, 14.0f }, juce::Justification::centredLeft);
    }

    auto inner = meter.reduced (4.0f);
    const float fillH = inner.getHeight() * static_cast<float> (std::clamp (static_cast<double> (latestGrDb), 0.0, kMeterRange) / kMeterRange);
    juce::ColourGradient grad (colour, inner.getX(), inner.getY(), colour.withMultipliedBrightness (0.7f), inner.getX(), inner.getBottom(), false);
    g.setGradientFill (grad);
    g.fillRoundedRectangle (inner.withHeight (fillH), 2.0f);
    if (holdGrDb > 0.05f)
    {
        const float hy = inner.getY() + inner.getHeight() * static_cast<float> (std::clamp (static_cast<double> (holdGrDb), 0.0, kMeterRange) / kMeterRange);
        g.setColour (colours::textPrimary);
        g.fillRect (juce::Rectangle<float> (inner.getX(), hy - 1.0f, inner.getWidth(), 2.0f));
    }

    const float rx = s.getX() + 112.0f;
    drawCaps (g, "Gain reduction", { rx, s.getY() + 10.0f, s.getRight() - rx - 12.0f, 14.0f }, colours::textSecondary);
    drawText (g, minusDb (latestGrDb), { rx, s.getY() + 28.0f, s.getRight() - rx - 12.0f, 32.0f },
              fonts::mono (26.0f, fonts::Weight::medium), latestGrDb > 0.05f ? colours::textPrimary : colours::textTertiary);
    drawText (g, "peak " + minusDb (holdGrDb), { rx, s.getY() + 62.0f, s.getRight() - rx - 12.0f, 16.0f },
              fonts::mono (12.0f), colours::textTertiary);

    const auto sk = sketchArea();
    drawCaps (g, "Attack / release", { sk.getX(), sk.getY() - 20.0f, sk.getWidth(), 14.0f }, colours::textSecondary);
    g.setColour (colours::raised.darker (0.4f));
    g.fillRoundedRectangle (sk, 5.0f);

    constexpr double kMinMs = 1.0;
    constexpr double kMaxMs = 3000.0;
    auto xForMs = [&] (double ms) { return sk.getX() + 6.0f + (sk.getWidth() - 12.0f) * static_cast<float> (logNorm (std::clamp (ms, kMinMs, kMaxMs), kMinMs, kMaxMs)); };
    for (const double ms : { 1.0, 10.0, 100.0, 1000.0 })
    {
        const float x = xForMs (ms);
        g.setColour (colours::gridMinor);
        g.fillRect (juce::Rectangle<float> (snapToPixel (g, x) - hl * 0.5f, sk.getY() + 4.0f, hl, sk.getHeight() - 8.0f));
        const juce::String label = ms >= 1000.0 ? juce::String ("1 s") : ms >= 100.0 ? juce::String ("100 ms") : juce::String (static_cast<int> (ms));
        drawAxisLabel (g, label, { x - 22.0f, sk.getBottom() + 2.0f, 44.0f, 13.0f });
    }

    const double atk = set (2);
    const double rel = set (3);
    const double holdEnd = atk * 1.5 + 30.0;
    const float top = sk.getY() + 16.0f;
    const float base = sk.getBottom() - 6.0f;
    juce::Path env;
    env.startNewSubPath (xForMs (kMinMs), base);
    env.lineTo (xForMs (atk), top);
    env.lineTo (xForMs (holdEnd), top);
    env.lineTo (xForMs (holdEnd + rel), base);
    juce::Path envFill (env);
    envFill.closeSubPath();
    g.setColour (colour.withAlpha (0.18f));
    g.fillPath (envFill);
    g.setColour (colour);
    g.strokePath (env, juce::PathStrokeType (1.5f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
    drawText (g, "ATK " + format::ms (atk), { sk.getX() + 6.0f, sk.getY() + 1.0f, sk.getWidth() * 0.5f, 14.0f },
              fonts::mono (11.0f), colours::textSecondary);
    drawText (g, "REL " + format::ms (rel), { sk.getCentreX(), sk.getY() + 1.0f, sk.getWidth() * 0.5f - 6.0f, 14.0f },
              fonts::mono (11.0f), colours::textSecondary, juce::Justification::centredRight);
}

void CompressorView::mouseMove (const juce::MouseEvent& e)
{
    const int h = handleAt (e.position);
    if (h != hoverHandle)
    {
        hoverHandle = h;
        repaint();
    }
    setMouseCursor (h == thresholdHandle ? juce::MouseCursor::LeftRightResizeCursor
                    : h == ratioHandle   ? juce::MouseCursor::UpDownResizeCursor
                                         : juce::MouseCursor::NormalCursor);
}

void CompressorView::mouseExit (const juce::MouseEvent&)
{
    hoverHandle = -1;
    repaint();
}

void CompressorView::mouseDown (const juce::MouseEvent& e)
{
    if (locked() || slot < 0)
        return;
    const int h = handleAt (e.position);
    if (h < 0)
        return;
    activeHandle = h;
    beginEdit();
    dragStartValue = h == thresholdHandle ? set (0) : set (1);
    dragStartCoord = h == thresholdHandle ? e.position.x : e.position.y;
    repaint();
}

void CompressorView::mouseDrag (const juce::MouseEvent& e)
{
    if (activeHandle < 0)
        return;
    const float fine = e.mods.isShiftDown() ? 0.1f : 1.0f;
    if (activeHandle == thresholdHandle)
    {
        const auto p = plotArea();
        const float dx = e.position.x - dragStartCoord;
        edit (0, dragStartValue + dx / p.getWidth() * static_cast<float> (kInMax - kInMin) * fine);
    }
    else
    {
        const float dy = e.position.y - dragStartCoord;
        edit (1, dragStartValue * std::exp (dy * 0.02f * fine));
    }
}

void CompressorView::mouseUp (const juce::MouseEvent&)
{
    if (activeHandle < 0)
        return;
    activeHandle = -1;
    endEdit();
    repaint();
}

void CompressorView::mouseDoubleClick (const juce::MouseEvent& e)
{
    const int h = handleAt (e.position);
    if (h == thresholdHandle)
        editDiscrete (0, spec (0).neutralValue);
    else if (h == ratioHandle)
        editDiscrete (1, spec (1).neutralValue);
}

void CompressorView::mouseWheelMove (const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel)
{
    if (wheel.isInertial || locked() || slot < 0)
        return;
    const int h = handleAt (e.position);
    const float raw = std::abs (wheel.deltaY) > std::abs (wheel.deltaX) ? wheel.deltaY : -wheel.deltaX;
    if (h < 0 || juce::approximatelyEqual (raw, 0.0f))
        return;
    const float fine = e.mods.isShiftDown() ? 0.1f : 1.0f;
    const float step = wheel.isSmooth ? raw * fine : (raw > 0.0f ? 0.05f : -0.05f) * fine;
    if (h == thresholdHandle)
        editDiscrete (4, set (4) + step * 11.0f);
    else
        editDiscrete (1, set (1) * std::exp (step * 2.0f));
}
}
