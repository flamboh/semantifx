#include "DelayView.h"

namespace semantifx::ui
{
namespace
{
struct BeatDivision
{
    const char* label;
    double beats;
};

constexpr std::array<BeatDivision, 9> kDivisions {{
    { "1/32", 0.125 },
    { "1/16", 0.25 },
    { "1/16 dotted", 0.375 },
    { "1/8", 0.5 },
    { "1/8 dotted", 0.75 },
    { "1/4", 1.0 },
    { "1/4 dotted", 1.5 },
    { "1/2", 2.0 },
    { "1/2 dotted", 3.0 },
}};

constexpr float kSilentAmp = 0.004f;
}

DelayView::DelayView (UiContext& context)
    : EffectView (context, static_cast<int> (EffectKind::delay))
{
}

double DelayView::effectiveBpm (double hostBpm) noexcept
{
    return hostBpm > 1.0 ? hostBpm : 120.0;
}

float DelayView::snapToDivision (float ms, double bpm) noexcept
{
    const double beatMs = 60000.0 / effectiveBpm (bpm);
    double best = ms;
    double bestErr = 1.0e9;
    for (const auto& d : kDivisions)
    {
        const double v = d.beats * beatMs;
        if (v < 35.0 || v > 750.0)
            continue;
        const double err = std::abs (std::log (v / std::max (1.0f, ms)));
        if (err < bestErr)
        {
            bestErr = err;
            best = v;
        }
    }
    return static_cast<float> (best);
}

juce::String DelayView::divisionLabel (float ms, double bpm)
{
    const double beatMs = 60000.0 / effectiveBpm (bpm);
    for (const auto& d : kDivisions)
        if (std::abs (d.beats * beatMs - ms) < 0.6)
            return d.label;
    return format::ms (ms);
}

DelayView::Taps DelayView::computeTaps (const float* p) const noexcept
{
    Taps t;
    if (p == nullptr)
        return t;
    t.timeMs = p[0];
    const double fb = std::clamp (static_cast<double> (p[1]), 0.0, 0.82);
    const double pp = std::clamp (static_cast<double> (p[2]), 0.0, 1.0);
    const double mix = std::clamp (static_cast<double> (p[5]), 0.0, 1.0);
    const double bandGain = response::delayFeedbackFilterGain (p[3], p[4], sampleRate(), 1000.0);
    double curL = 1.0;
    double curR = 1.0 - pp;
    t.count = 1;
    for (int i = 0; i < kMaxTaps; ++i)
    {
        const double wetL = curL * bandGain;
        const double wetR = curR * bandGain;
        const auto idx = static_cast<std::size_t> (i);
        t.left[idx] = static_cast<float> (wetL * mix);
        t.right[idx] = static_cast<float> (wetR * mix);
        if (std::max (t.left[idx], t.right[idx]) >= kSilentAmp)
            t.count = i + 1;
        const double nextL = fb * ((1.0 - pp) * wetL + pp * wetR);
        const double nextR = fb * (pp * wetL + (1.0 - pp) * wetR);
        curL = nextL;
        curR = nextR;
    }
    return t;
}

double DelayView::rangeMs() const noexcept
{
    if (activeHandle == 0 && frozenRangeMs > 0.0)
        return frozenRangeMs;
    const auto t = computeTaps (ctx.slotParams (slot));
    const int shown = std::clamp (t.count, 4, kMaxTaps);
    return t.timeMs * (static_cast<double> (shown) + 0.8);
}

float DelayView::midY() const noexcept
{
    return std::round ((22.0f + static_cast<float> (getHeight()) - 36.0f) * 0.5f);
}

float DelayView::laneHeight() const noexcept
{
    return midY() - 30.0f;
}

float DelayView::xForMs (double ms) const noexcept
{
    const float x0 = kGutter;
    const float x1 = static_cast<float> (getWidth()) - kGutter;
    return x0 + (x1 - x0) * static_cast<float> (ms / std::max (1.0, rangeMs()));
}

double DelayView::msForX (float x) const noexcept
{
    const float x0 = kGutter;
    const float x1 = static_cast<float> (getWidth()) - kGutter;
    return rangeMs() * static_cast<double> ((x - x0) / std::max (1.0f, x1 - x0));
}

float DelayView::stemHeight (float amp) const noexcept
{
    if (amp < kSilentAmp)
        return 0.0f;
    return laneHeight() * std::clamp (std::pow (amp, 0.55f), 0.06f, 1.0f);
}

juce::Point<float> DelayView::tapHead (const Taps& taps, int index) const noexcept
{
    const auto i = static_cast<std::size_t> (std::clamp (index, 0, kMaxTaps - 1));
    const bool upper = taps.left[i] >= taps.right[i];
    const float h = stemHeight (upper ? taps.left[i] : taps.right[i]);
    return { xForMs (taps.timeMs * (index + 1)), upper ? midY() - h : midY() + h };
}

juce::Point<float> DelayView::handlePosition (int handle) const noexcept
{
    const auto t = computeTaps (ctx.slotParams (slot));
    return tapHead (t, handle == 0 ? 0 : 1);
}

int DelayView::handleAt (juce::Point<float> p) const noexcept
{
    for (int h = 0; h < 2; ++h)
        if (handlePosition (h).getDistanceFrom (p) < kNodeHit)
            return h;
    return -1;
}

int DelayView::selectedHandle() const noexcept
{
    if (activeHandle >= 0)
        return activeHandle;
    return slot >= 0 && ctx.focusParam[static_cast<std::size_t> (slot)] == 1 ? 1 : 0;
}

void DelayView::paint (juce::Graphics& g)
{
    const auto& c = pal();
    const float base = static_cast<float> (getHeight()) - 36.0f;
    const float w = static_cast<float> (getWidth());
    const float mid = midY();
    const float* p = ctx.slotParams (slot);
    if (p == nullptr)
        return;

    const double range = rangeMs();
    double step = 4000.0;
    for (const double s : { 50.0, 100.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0 })
        if (range / s <= 6.5)
        {
            step = s;
            break;
        }
    for (double t = step; t < range; t += step)
    {
        drawGridV (g, xForMs (t), 0.0f, base);
        const auto text = t >= 1000.0 ? format::seconds (t / 1000.0) : format::ms (t);
        drawTick (g, text, { xForMs (t) + 6.0f, base + 10.0f, 60.0f, 14.0f });
    }
    drawGridH (g, base, 0.0f, w);
    drawGridH (g, mid, 0.0f, w, true);
    const auto legend = fonts::ui (11.0f, fonts::Weight::semibold);
    drawText (g, "L", { 18.0f, mid - laneHeight() - 2.0f, 14.0f, 16.0f }, legend, c.primary);
    drawText (g, "R", { 18.0f, mid + laneHeight() - 14.0f, 14.0f, 16.0f }, legend, c.tertiary);

    const float dryMix = 1.0f - std::clamp (p[5], 0.0f, 1.0f);
    if (dryMix > 0.01f)
    {
        const float drySpan = (laneHeight() + 8.0f) * std::pow (dryMix, 0.55f);
        g.setColour (c.onSurface.withAlpha (std::clamp (0.25f + 0.75f * dryMix, 0.0f, 1.0f)));
        g.fillRoundedRectangle (juce::Rectangle<float> (kGutter - 1.25f, mid - drySpan, 2.5f, drySpan * 2.0f), 1.25f);
    }

    const auto taps = computeTaps (p);
    const float darkness = 1.0f - paramToNorm (spec (3), p[3]);
    auto drawLane = [&] (const std::array<float, kMaxTaps>& amps, bool upper, juce::Colour colour)
    {
        for (int i = 0; i < taps.count; ++i)
        {
            const float h = stemHeight (amps[static_cast<std::size_t> (i)]);
            if (h <= 0.0f)
                continue;
            const float x = xForMs (taps.timeMs * (i + 1));
            const float fade = std::clamp (darkness * static_cast<float> (i) / 6.0f, 0.0f, 0.85f);
            const auto col = colour.interpolatedWith (c.outline, fade);
            const float y0 = upper ? mid - h : mid;
            g.setColour (col);
            g.fillRect (juce::Rectangle<float> (x - 0.75f, y0, 1.5f, h));
            g.fillEllipse (juce::Rectangle<float> (6.0f, 6.0f).withCentre ({ x, upper ? mid - h : mid + h }));
        }
    };
    drawLane (taps.left, true, c.primary);
    drawLane (taps.right, false, c.tertiary);

    if (ghostActive())
        if (const float* gp = ctx.committedParams (slot))
        {
            const auto gt = computeTaps (gp);
            g.setColour (c.outline);
            for (int i = 0; i < gt.count; ++i)
            {
                const float x = xForMs (gt.timeMs * (i + 1));
                for (const bool upper : { true, false })
                {
                    const float h = stemHeight (upper ? gt.left[static_cast<std::size_t> (i)] : gt.right[static_cast<std::size_t> (i)]);
                    if (h > 0.0f)
                        g.drawEllipse (juce::Rectangle<float> (8.0f, 8.0f).withCentre ({ x, upper ? mid - h : mid + h }), 1.2f);
                }
            }
        }

    const int sel = selectedHandle();
    drawNode (g, handlePosition (1 - sel), false, hoverHandle == 1 - sel);
    drawNode (g, handlePosition (sel), true, hoverHandle == sel || activeHandle == sel);
    drawLockedVeil (g);
}

void DelayView::mouseMove (const juce::MouseEvent& e)
{
    const int h = handleAt (e.position);
    if (h != hoverHandle)
    {
        hoverHandle = h;
        setMouseCursor (h < 0 || locked() ? juce::MouseCursor::NormalCursor
                        : h == 0          ? juce::MouseCursor::LeftRightResizeCursor
                                          : juce::MouseCursor::UpDownResizeCursor);
        setTooltip (h == 0 ? "Drag to change the echo time" : h == 1 ? "Drag to change feedback" : juce::String());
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
    if (locked() || slot < 0)
        return;
    const int h = handleAt (e.position);
    if (h < 0)
        return;
    frozenRangeMs = rangeMs();
    activeHandle = h;
    dragStartFeedback = set (1);
    dragStartY = e.position.y;
    touchParam (h == 0 ? 0 : 1);
    beginEdit();
}

void DelayView::mouseDrag (const juce::MouseEvent& e)
{
    if (activeHandle < 0)
        return;
    if (activeHandle == 0)
    {
        float ms = static_cast<float> (msForX (e.position.x));
        if (ctx.delaySync[static_cast<std::size_t> (slot)])
            ms = snapToDivision (ms, ctx.processor.getHostBpm());
        edit (0, ms);
    }
    else
    {
        const float up = handlePosition (1).y < midY() ? 1.0f : -1.0f;
        const float dy = (dragStartY - e.position.y) * up;
        edit (1, dragStartFeedback + dy / std::max (1.0f, laneHeight()) * 0.82f);
    }
    repaint();
}

void DelayView::mouseUp (const juce::MouseEvent&)
{
    if (activeHandle < 0)
        return;
    activeHandle = -1;
    frozenRangeMs = 0.0;
    endEdit();
    repaint();
}

void DelayView::mouseDoubleClick (const juce::MouseEvent& e)
{
    const int h = handleAt (e.position);
    if (h < 0 || locked())
        return;
    editDiscrete (h == 0 ? 0 : 1, spec (h == 0 ? 0 : 1).defaultValue);
    repaint();
}
}
