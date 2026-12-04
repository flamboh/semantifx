#include "DelayView.h"

#include "../../dsp/ResponseMath.h"

#include <cmath>

namespace semantifx::ui
{
namespace
{
namespace response = semantifx::dsp::response;

constexpr int kTimeIdx = 0;
constexpr int kFeedbackIdx = 1;
constexpr int kPingPongIdx = 2;
constexpr int kDampingIdx = 3;
constexpr int kHighpassIdx = 4;

constexpr double kToneMinHz = 20.0;
constexpr double kToneMaxHz = 20000.0;
constexpr double kToneMinDb = -30.0;
constexpr double kToneMaxDb = 3.0;
constexpr float kSilentAmp = 0.001f;

struct BeatDivision
{
    const char* label;
    double beats;
};

constexpr std::array<BeatDivision, 5> kDivisions {{
    { "1/16", 0.25 },
    { "1/8", 0.5 },
    { "1/8.", 0.75 },
    { "1/4", 1.0 },
    { "1/2", 2.0 },
}};

bool paramsDiffer (const float* a, const float* b, int count) noexcept
{
    if (a == nullptr || b == nullptr)
        return false;
    for (int i = 0; i < count; ++i)
        if (std::abs (a[i] - b[i]) > 1.0e-5f)
            return true;
    return false;
}
}

DelayView::DelayView (UiContext& context)
    : EffectView (context, 5)
{
}

DelayView::TapSet DelayView::computeTaps (const float* params) const
{
    TapSet taps;
    if (params == nullptr)
        return taps;
    taps.timeMs = static_cast<double> (params[kTimeIdx]);
    response::delayTapAmplitudes (taps.timeMs,
                                  static_cast<double> (params[kFeedbackIdx]),
                                  static_cast<double> (params[kPingPongIdx]),
                                  static_cast<double> (params[kDampingIdx]),
                                  static_cast<double> (params[kHighpassIdx]),
                                  kMaxTaps, taps.left.data(), taps.right.data(), sampleRate());
    int count = 0;
    for (int i = 0; i < kMaxTaps; ++i)
    {
        const auto idx = static_cast<std::size_t> (i);
        if (std::max (taps.left[idx], taps.right[idx]) >= kSilentAmp)
            count = i + 1;
    }
    taps.count = std::max (2, count);
    taps.valid = true;
    return taps;
}

double DelayView::neededRangeSeconds() const noexcept
{
    if (! setTaps.valid)
        return 1.0;
    const double t = setTaps.timeMs * 0.001;
    const double needed = std::max (t * static_cast<double> (setTaps.count), 2.0 * t) * 1.05;
    for (const double r : { 0.5, 1.0, 2.0, 3.0 })
        if (needed <= r)
            return r;
    return 3.0;
}

void DelayView::updateRange()
{
    if (activeHandle >= 0)
        return;
    rangeSeconds = neededRangeSeconds();
}

void DelayView::recompute()
{
    const float* params = ctx.slotParams (slot);
    setTaps = computeTaps (params);
    const auto heardParams = ctx.effectiveParams (slot);
    heardTaps = params != nullptr ? computeTaps (heardParams.data()) : TapSet {};
    if (ghostActive())
    {
        ghostTaps = computeTaps (ctx.committedParams (slot));
        hasToneGhost = paramsDiffer (params, ctx.committedParams (slot), 6);
    }
    else
    {
        ghostTaps = TapSet {};
        hasToneGhost = false;
    }
    updateRange();

    if (params != nullptr && ! tonePlotArea().isEmpty())
    {
        toneSet = toneCurve (params);
        toneHeard = toneCurve (heardParams.data());
        toneGhost = hasToneGhost ? toneCurve (ctx.committedParams (slot)) : juce::Path();
    }
}

void DelayView::refreshFromState()
{
    recompute();
    repaint();
}

void DelayView::resized()
{
    recompute();
}

juce::Rectangle<float> DelayView::timelineArea() const noexcept
{
    return mainArea().withTrimmedLeft (30.0f).withTrimmedRight (16.0f).withTrimmedTop (30.0f).withTrimmedBottom (22.0f);
}

float DelayView::xForSeconds (double s) const noexcept
{
    const auto a = timelineArea();
    return a.getX() + a.getWidth() * static_cast<float> (s / std::max (rangeSeconds, 0.05));
}

double DelayView::secondsForX (float x) const noexcept
{
    const auto a = timelineArea();
    return static_cast<double> ((x - a.getX()) / std::max (1.0f, a.getWidth())) * rangeSeconds;
}

float DelayView::laneHeight() const noexcept
{
    return timelineArea().getHeight() * 0.5f - 4.0f;
}

float DelayView::yLeft (float amp) const noexcept
{
    return timelineArea().getCentreY() - 2.0f - std::clamp (amp, 0.0f, 1.0f) * laneHeight();
}

float DelayView::yRight (float amp) const noexcept
{
    return timelineArea().getCentreY() + 2.0f + std::clamp (amp, 0.0f, 1.0f) * laneHeight();
}

juce::Rectangle<float> DelayView::tonePlotArea() const noexcept
{
    auto r = sideArea().reduced (14.0f, 10.0f);
    return { r.getX() + 4.0f, r.getY() + 20.0f, r.getWidth() - 8.0f, 100.0f };
}

float DelayView::xForToneHz (double hz) const noexcept
{
    const auto a = tonePlotArea();
    return a.getX() + a.getWidth() * static_cast<float> (logNorm (std::clamp (hz, kToneMinHz, kToneMaxHz), kToneMinHz, kToneMaxHz));
}

float DelayView::yForToneDb (double db) const noexcept
{
    const auto a = tonePlotArea();
    const double t = (std::clamp (db, kToneMinDb, kToneMaxDb) - kToneMinDb) / (kToneMaxDb - kToneMinDb);
    return a.getBottom() - a.getHeight() * static_cast<float> (t);
}

juce::Rectangle<float> DelayView::pingTrackArea() const noexcept
{
    const auto tone = tonePlotArea();
    return { tone.getX() + 22.0f, tone.getBottom() + 42.0f, tone.getWidth() - 30.0f, 4.0f };
}

juce::Path DelayView::toneCurve (const float* params) const
{
    juce::Path p;
    if (params == nullptr)
        return p;
    const auto a = tonePlotArea();
    constexpr int kPoints = 120;
    for (int i = 0; i < kPoints; ++i)
    {
        const double t = static_cast<double> (i) / static_cast<double> (kPoints - 1);
        const double f = logDenorm (t, kToneMinHz, kToneMaxHz);
        const double gain = response::delayFeedbackFilterGain (static_cast<double> (params[kDampingIdx]),
                                                               static_cast<double> (params[kHighpassIdx]),
                                                               sampleRate(), f);
        const double db = 20.0 * std::log10 (std::max (gain, 1.0e-6));
        const float x = a.getX() + a.getWidth() * static_cast<float> (t);
        const float y = yForToneDb (db);
        if (i == 0)
            p.startNewSubPath (x, y);
        else
            p.lineTo (x, y);
    }
    return p;
}

float DelayView::feedbackSlope() const noexcept
{
    const float* params = ctx.slotParams (slot);
    if (params == nullptr)
        return 1.0f;
    const double pp = std::clamp (static_cast<double> (params[kPingPongIdx]), 0.0, 1.0);
    const double band = response::delayFeedbackFilterGain (static_cast<double> (params[kDampingIdx]),
                                                           static_cast<double> (params[kHighpassIdx]),
                                                           sampleRate(), 1000.0);
    return static_cast<float> (std::max (1.0e-3, band * band * (1.0 - 0.5 * pp * pp)));
}

juce::Point<float> DelayView::handlePosition (int id) const noexcept
{
    const double t = setTaps.timeMs * 0.001;
    switch (id)
    {
        case handleTime:
            return { xForSeconds (t), yLeft (setTaps.left[0]) };
        case handleFeedback:
            return { xForSeconds (2.0 * t), yLeft (setTaps.left[1]) };
        case handleHighpass:
        {
            const double hz = static_cast<double> (set (kHighpassIdx));
            return { xForToneHz (hz), yForToneDb (-6.0) };
        }
        case handleDamping:
        {
            const double hz = static_cast<double> (set (kDampingIdx));
            return { xForToneHz (hz), yForToneDb (-6.0) };
        }
        case handlePingPong:
        {
            const auto tr = pingTrackArea();
            return { tr.getX() + tr.getWidth() * set (kPingPongIdx), tr.getCentreY() };
        }
        default:
            return {};
    }
}

int DelayView::paramForHandle (int id) const noexcept
{
    switch (id)
    {
        case handleTime: return kTimeIdx;
        case handleFeedback: return kFeedbackIdx;
        case handleHighpass: return kHighpassIdx;
        case handleDamping: return kDampingIdx;
        case handlePingPong: return kPingPongIdx;
        default: return -1;
    }
}

int DelayView::hitHandle (juce::Point<float> p) const noexcept
{
    if (slot < 0 || ! setTaps.valid)
        return -1;
    int best = -1;
    float bestDist = kHandleHit;
    for (const int id : { handleFeedback, handleTime, handleHighpass, handleDamping, handlePingPong })
    {
        const float d = handlePosition (id).getDistanceFrom (p);
        if (d <= bestDist)
        {
            bestDist = d;
            best = id;
        }
    }
    if (best < 0)
    {
        const auto a = timelineArea();
        const float x1 = xForSeconds (setTaps.timeMs * 0.001);
        if (std::abs (p.x - x1) < 6.0f && p.y >= a.getY() && p.y <= a.getBottom())
            return handleTime;
    }
    return best;
}

juce::String DelayView::handleReadout (int id) const
{
    switch (id)
    {
        case handleTime: return format::ms (static_cast<double> (set (kTimeIdx)));
        case handleFeedback: return "Feedback " + format::percent (static_cast<double> (set (kFeedbackIdx)));
        case handleHighpass: return "Low cut " + format::hz (static_cast<double> (set (kHighpassIdx)));
        case handleDamping: return "Damping " + format::hz (static_cast<double> (set (kDampingIdx)));
        case handlePingPong: return "Ping-pong " + format::percent (static_cast<double> (set (kPingPongIdx)));
        default: return {};
    }
}

juce::Path DelayView::tapEnvelope (const TapSet& taps, bool leftLane) const
{
    juce::Path p;
    if (! taps.valid)
        return p;
    const double t = taps.timeMs * 0.001;
    bool started = false;
    for (int i = 0; i < taps.count; ++i)
    {
        const double ts = t * static_cast<double> (i + 1);
        if (ts > rangeSeconds)
            break;
        const auto idx = static_cast<std::size_t> (i);
        const float x = xForSeconds (ts);
        const float y = leftLane ? yLeft (taps.left[idx]) : yRight (taps.right[idx]);
        if (! started)
        {
            p.startNewSubPath (x, y);
            started = true;
        }
        else
        {
            p.lineTo (x, y);
        }
    }
    return p;
}

void DelayView::paint (juce::Graphics& g)
{
    paintTimeline (g);
    paintToneWindow (g);
}

void DelayView::paintTimeline (juce::Graphics& g)
{
    const auto main = mainArea();
    drawWell (g, main, 8.0f);
    const auto a = timelineArea();
    const float hl = hairline (g);
    const auto colour = identity();

    double step = 0.1;
    if (rangeSeconds > 1.5)
        step = 0.25;
    if (rangeSeconds > 2.5)
        step = 0.5;
    for (int k = 0; static_cast<double> (k) * step <= rangeSeconds + 1.0e-6; ++k)
    {
        const double s = static_cast<double> (k) * step;
        const float x = snapToPixel (g, xForSeconds (s));
        g.setColour (k == 0 ? colours::gridMajor : colours::gridMinor);
        g.fillRect (juce::Rectangle<float> (x - hl * 0.5f, a.getY(), hl, a.getHeight()));
        const juce::String label = k == 0 ? juce::String ("0") : format::ms (s * 1000.0);
        auto r = juce::Rectangle<float> (x - 30.0f, a.getBottom() + 4.0f, 60.0f, 14.0f);
        auto just = juce::Justification::centred;
        if (k == 0)
        {
            r.setX (x - 2.0f);
            just = juce::Justification::centredLeft;
        }
        else if (r.getRight() > a.getRight())
        {
            r = r.withRightX (a.getRight());
            just = juce::Justification::centredRight;
        }
        drawAxisLabel (g, label, r, just);
    }

    const double bpm = ctx.processor.getHostBpm();
    if (bpm > 1.0)
    {
        const double sixteenth = 60.0 / bpm * 0.25;
        const float spacing = xForSeconds (sixteenth) - xForSeconds (0.0);
        if (spacing >= 5.0f)
        {
            for (int k = 1; static_cast<double> (k) * sixteenth <= rangeSeconds; ++k)
            {
                const bool beat = k % 4 == 0;
                g.setColour (colours::info.withAlpha (beat ? 0.18f : 0.07f));
                const float x = snapToPixel (g, xForSeconds (static_cast<double> (k) * sixteenth));
                g.fillRect (juce::Rectangle<float> (x - hl * 0.5f, a.getY(), hl, a.getHeight()));
            }
        }
    }

    g.setColour (colours::gridMajor.brighter (0.3f));
    g.fillRect (juce::Rectangle<float> (a.getX(), snapToPixel (g, a.getCentreY()) - hl * 0.5f, a.getWidth(), hl));
    drawCaps (g, "L", { main.getX() + 8.0f, a.getY(), 16.0f, a.getHeight() * 0.5f }, colours::textTertiary,
              juce::Justification::centred);
    drawCaps (g, "R", { main.getX() + 8.0f, a.getCentreY(), 16.0f, a.getHeight() * 0.5f }, colours::textTertiary,
              juce::Justification::centred);

    if (setTaps.valid)
    {
        g.saveState();
        g.reduceClipRegion (a.expanded (4.0f, 2.0f).toNearestInt());
        const double t = setTaps.timeMs * 0.001;
        const bool reduced = amountReduced();

        if (reduced && heardTaps.valid)
        {
            const double th = heardTaps.timeMs * 0.001;
            for (int i = 0; i < heardTaps.count; ++i)
            {
                const double ts = th * static_cast<double> (i + 1);
                if (ts > rangeSeconds)
                    break;
                const auto idx = static_cast<std::size_t> (i);
                const float x = xForSeconds (ts);
                g.setColour (colour.withAlpha (0.24f));
                g.fillRect (juce::Rectangle<float> (x - 3.0f, yLeft (heardTaps.left[idx]), 6.0f, a.getCentreY() - 2.0f - yLeft (heardTaps.left[idx])));
                g.fillRect (juce::Rectangle<float> (x - 3.0f, a.getCentreY() + 2.0f, 6.0f, yRight (heardTaps.right[idx]) - a.getCentreY() - 2.0f));
            }
        }

        for (int i = 0; i < setTaps.count; ++i)
        {
            const double ts = t * static_cast<double> (i + 1);
            if (ts > rangeSeconds)
                break;
            const auto idx = static_cast<std::size_t> (i);
            const float x = xForSeconds (ts);
            const float alpha = std::max (0.3f, 1.0f - 0.07f * static_cast<float> (i));
            const auto barL = juce::Rectangle<float> (x - 3.0f, yLeft (setTaps.left[idx]), 6.0f,
                                                      a.getCentreY() - 2.0f - yLeft (setTaps.left[idx]));
            const auto barR = juce::Rectangle<float> (x - 3.0f, a.getCentreY() + 2.0f, 6.0f,
                                                      yRight (setTaps.right[idx]) - a.getCentreY() - 2.0f);
            if (reduced)
            {
                g.setColour (colour.withAlpha (alpha));
                g.drawRect (barL, 1.0f);
                g.drawRect (barR, 1.0f);
            }
            else
            {
                g.setColour (colour.withAlpha (alpha));
                g.fillRect (barL);
                g.fillRect (barR);
            }
        }

        g.setColour (colour.withAlpha (0.7f));
        g.strokePath (tapEnvelope (setTaps, true), juce::PathStrokeType (1.0f));
        g.strokePath (tapEnvelope (setTaps, false), juce::PathStrokeType (1.0f));

        if (ghostTaps.valid)
        {
            g.setColour (colour.withAlpha (0.55f));
            drawDashedPath (g, tapEnvelope (ghostTaps, true), 1.5f, 5.0f, 4.0f);
            drawDashedPath (g, tapEnvelope (ghostTaps, false), 1.5f, 5.0f, 4.0f);
            const float gx = xForSeconds (ghostTaps.timeMs * 0.001);
            juce::Path tick;
            tick.startNewSubPath (gx, a.getY());
            tick.lineTo (gx, a.getBottom());
            drawDashedPath (g, tick, 1.0f, 3.0f, 3.0f);
        }
        g.restoreState();

        const auto timePos = handlePosition (handleTime);
        drawText (g, format::ms (setTaps.timeMs),
                  { timePos.x - 40.0f, main.getY() + 6.0f, 80.0f, 16.0f },
                  fonts::mono (12.0f, fonts::Weight::medium), colours::textPrimary, juce::Justification::centred);

        juce::String tempo;
        if (bpm > 1.0)
        {
            const double beatMs = 60000.0 / bpm;
            tempo = juce::String (juce::roundToInt (bpm)) + " BPM";
            for (const auto& d : kDivisions)
            {
                const double divMs = d.beats * beatMs;
                if (std::abs (std::log (setTaps.timeMs / divMs)) < std::log (1.06))
                {
                    tempo = juce::String::fromUTF8 ("\xe2\x89\x88 ") + d.label + " @ " + tempo;
                    break;
                }
            }
        }
        else
        {
            tempo = "No host tempo";
        }
        drawText (g, tempo, { main.getRight() - 220.0f, main.getY() + 6.0f, 208.0f, 16.0f },
                  fonts::ui (11.0f, fonts::Weight::medium), colours::textTertiary, juce::Justification::centredRight);

        for (const int id : { handleTime, handleFeedback })
            drawHandle (g, handlePosition (id), colour, id == handleFeedback && set (kFeedbackIdx) < 0.001f,
                        id == activeHandle || id == hoverHandle);
    }

    const int shown = activeHandle >= 0 ? activeHandle : hoverHandle;
    if (shown == handleTime || shown == handleFeedback)
        drawReadout (g, handleReadout (shown), handlePosition (shown), main);

    drawLockedVeil (g, main);
}

void DelayView::paintToneWindow (juce::Graphics& g)
{
    const auto side = sideArea();
    drawWell (g, side, 8.0f);
    const auto colour = identity();
    const auto plot = tonePlotArea();
    const float hl = hairline (g);
    auto header = juce::Rectangle<float> (plot.getX(), side.getY() + 8.0f, plot.getWidth(), 16.0f);
    drawCaps (g, "Loop tone", header, colours::textSecondary);
    if (slot >= 0)
        drawText (g, format::hz (static_cast<double> (set (kHighpassIdx))) + juce::String::fromUTF8 (" \xe2\x80\x93 ")
                      + format::hz (static_cast<double> (set (kDampingIdx))),
                  header, fonts::mono (11.0f), colours::textTertiary, juce::Justification::centredRight);

    for (const double f : { 100.0, 1000.0, 10000.0 })
    {
        g.setColour (colours::gridMajor);
        g.fillRect (juce::Rectangle<float> (snapToPixel (g, xForToneHz (f)) - hl * 0.5f, plot.getY(), hl, plot.getHeight()));
    }
    for (const double db : { 0.0, -12.0, -24.0 })
    {
        g.setColour (db > -1.0 ? colours::gridMajor : colours::gridMinor);
        g.fillRect (juce::Rectangle<float> (plot.getX(), snapToPixel (g, yForToneDb (db)) - hl * 0.5f, plot.getWidth(), hl));
    }
    drawAxisLabel (g, "100", { xForToneHz (100.0) - 14.0f, plot.getBottom() + 1.0f, 28.0f, 13.0f });
    drawAxisLabel (g, "1k", { xForToneHz (1000.0) - 14.0f, plot.getBottom() + 1.0f, 28.0f, 13.0f });
    drawAxisLabel (g, "10k", { xForToneHz (10000.0) - 14.0f, plot.getBottom() + 1.0f, 28.0f, 13.0f });

    if (slot >= 0 && ! toneSet.isEmpty())
    {
        const float hpX = xForToneHz (static_cast<double> (set (kHighpassIdx)));
        const float dpX = xForToneHz (static_cast<double> (set (kDampingIdx)));
        g.setColour (colour.withAlpha (0.06f));
        g.fillRect (juce::Rectangle<float> (std::min (hpX, dpX), plot.getY(), std::abs (dpX - hpX), plot.getHeight()));

        g.saveState();
        g.reduceClipRegion (plot.toNearestInt());
        const bool reduced = amountReduced();
        juce::Path fill (reduced ? toneHeard : toneSet);
        fill.lineTo (plot.getRight(), plot.getBottom());
        fill.lineTo (plot.getX(), plot.getBottom());
        fill.closeSubPath();
        drawCurveLayers (g, toneSet, &fill, hasToneGhost ? &toneGhost : nullptr, colour, reduced);
        g.restoreState();

        for (const int id : { handleHighpass, handleDamping })
        {
            const auto pos = handlePosition (id);
            g.setColour (colour.withAlpha (0.35f));
            g.fillRect (juce::Rectangle<float> (pos.x - 0.5f, plot.getY(), 1.0f, plot.getHeight()));
            drawHandle (g, pos, colour, false, id == activeHandle || id == hoverHandle, 12.0f);
        }

        const auto track = pingTrackArea();
        const float pp = set (kPingPongIdx);
        auto label = juce::Rectangle<float> (plot.getX(), plot.getBottom() + 18.0f, plot.getWidth(), 14.0f);
        drawCaps (g, "Ping-pong", label, colours::textSecondary);
        drawText (g, format::percent (static_cast<double> (pp)), label, fonts::mono (12.0f, fonts::Weight::medium),
                  colours::textPrimary, juce::Justification::centredRight);
        g.setColour (colours::lineStrong);
        g.fillRoundedRectangle (track, 2.0f);
        g.setColour (colour);
        g.fillRoundedRectangle (track.withWidth (track.getWidth() * pp), 2.0f);
        drawAxisLabel (g, "L", { plot.getX(), track.getCentreY() - 7.0f, 14.0f, 14.0f });

        const float injR = 1.0f - 0.5f * pp;
        auto barArea = juce::Rectangle<float> (track.getX(), track.getBottom() + 8.0f, track.getWidth(), 4.0f);
        drawAxisLabel (g, "R", { plot.getX(), barArea.getY() - 3.0f, 14.0f, 14.0f });
        g.setColour (colours::lineHair);
        g.fillRoundedRectangle (barArea, 1.5f);
        g.setColour (colour.withAlpha (0.7f));
        g.fillRoundedRectangle (barArea.withWidth (barArea.getWidth() * injR), 1.5f);
        drawText (g, "R feed " + format::percent (static_cast<double> (injR)),
                  { barArea.getX(), barArea.getBottom() + 2.0f, barArea.getWidth(), 13.0f },
                  fonts::ui (11.0f), colours::textTertiary, juce::Justification::centredRight);
        drawHandle (g, handlePosition (handlePingPong), colour, false,
                    activeHandle == handlePingPong || hoverHandle == handlePingPong, 12.0f);
    }

    const int shown = activeHandle >= 0 ? activeHandle : hoverHandle;
    if (shown == handleHighpass || shown == handleDamping || shown == handlePingPong)
        drawReadout (g, handleReadout (shown), handlePosition (shown), side);

    drawLockedVeil (g, side);
}

void DelayView::mouseMove (const juce::MouseEvent& e)
{
    const int h = hitHandle (e.position);
    if (h != hoverHandle)
    {
        hoverHandle = h;
        setMouseCursor (h < 0 || locked() ? juce::MouseCursor::NormalCursor
                        : (h == handleFeedback ? juce::MouseCursor::UpDownResizeCursor
                                               : juce::MouseCursor::LeftRightResizeCursor));
        repaint();
    }
}

void DelayView::mouseExit (const juce::MouseEvent&)
{
    if (hoverHandle >= 0)
    {
        hoverHandle = -1;
        repaint();
    }
}

void DelayView::mouseDown (const juce::MouseEvent& e)
{
    if (locked() || slot < 0 || e.mods.isPopupMenu())
        return;
    const int h = hitHandle (e.position);
    if (h < 0)
        return;
    activeHandle = h;
    dragValue = set (paramForHandle (h));
    lastDragPos = e.position;
    beginEdit();
    repaint();
}

void DelayView::mouseDrag (const juce::MouseEvent& e)
{
    if (activeHandle < 0 || slot < 0)
        return;
    const float fine = e.mods.isShiftDown() ? 0.1f : 1.0f;
    const auto delta = e.position - lastDragPos;
    lastDragPos = e.position;
    const int p = paramForHandle (activeHandle);
    const auto& s = spec (p);
    float out = dragValue;

    switch (activeHandle)
    {
        case handleTime:
        {
            const auto a = timelineArea();
            dragValue = std::clamp (dragValue + delta.x / std::max (1.0f, a.getWidth())
                                                    * static_cast<float> (rangeSeconds * 1000.0) * fine,
                                    s.minimum, s.maximum);
            out = dragValue;
            const double bpm = ctx.processor.getHostBpm();
            if (e.mods.isCommandDown() && bpm > 1.0)
            {
                const double beatMs = 60000.0 / bpm;
                for (const auto& d : kDivisions)
                {
                    const double divMs = d.beats * beatMs;
                    const float dx = std::abs (xForSeconds (divMs * 0.001) - xForSeconds (static_cast<double> (dragValue) * 0.001));
                    if (dx < 12.0f && divMs >= static_cast<double> (s.minimum) && divMs <= static_cast<double> (s.maximum))
                    {
                        out = static_cast<float> (divMs);
                        break;
                    }
                }
            }
            break;
        }
        case handleFeedback:
        {
            const float slope = feedbackSlope();
            dragValue = std::clamp (dragValue - delta.y / std::max (1.0f, laneHeight()) / slope * fine,
                                    s.minimum, s.maximum);
            out = dragValue;
            break;
        }
        case handleHighpass:
        case handleDamping:
        {
            const auto plot = tonePlotArea();
            const double octaves = static_cast<double> (delta.x / std::max (1.0f, plot.getWidth()) * fine)
                                 * std::log (kToneMaxHz / kToneMinHz);
            dragValue = std::clamp (static_cast<float> (static_cast<double> (dragValue) * std::exp (octaves)),
                                    s.minimum, s.maximum);
            out = dragValue;
            break;
        }
        case handlePingPong:
        {
            const auto tr = pingTrackArea();
            dragValue = std::clamp (dragValue + delta.x / std::max (1.0f, tr.getWidth()) * fine, s.minimum, s.maximum);
            out = dragValue;
            break;
        }
        default:
            break;
    }
    edit (p, out);
}

void DelayView::mouseUp (const juce::MouseEvent&)
{
    if (activeHandle < 0)
        return;
    activeHandle = -1;
    endEdit();
    updateRange();
    repaint();
}

void DelayView::mouseDoubleClick (const juce::MouseEvent& e)
{
    if (locked() || slot < 0)
        return;
    const int h = hitHandle (e.position);
    if (h < 0)
        return;
    const int p = paramForHandle (h);
    editDiscrete (p, spec (p).neutralValue);
}
}
