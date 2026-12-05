#include "ShifterView.h"

#include <array>

namespace semantifx::ui
{
namespace
{
constexpr double kMaxFeedback = 0.72;
}

ShifterView::ShifterView (UiContext& context)
    : EffectView (context, static_cast<int> (EffectKind::shifter))
{
}

float ShifterView::baselineY() const noexcept
{
    return static_cast<float> (getHeight()) - 36.0f;
}

float ShifterView::topY() const noexcept
{
    return 24.0f;
}

float ShifterView::leftX() const noexcept
{
    return kGutter;
}

float ShifterView::rightX() const noexcept
{
    return static_cast<float> (getWidth()) - kGutter;
}

float ShifterView::xForHz (double hz) const noexcept
{
    return leftX() + (rightX() - leftX()) * static_cast<float> (hz / kMaxHz);
}

double ShifterView::hzForX (float x) const noexcept
{
    return kMaxHz * static_cast<double> ((x - leftX()) / std::max (1.0f, rightX() - leftX()));
}

float ShifterView::yForFeedback (double fb) const noexcept
{
    const auto t = static_cast<float> (std::clamp (fb, 0.0, kMaxFeedback) / kMaxFeedback);
    return baselineY() - 16.0f - (baselineY() - 16.0f - topY()) * t;
}

double ShifterView::feedbackForY (float y) const noexcept
{
    const float span = std::max (1.0f, baselineY() - 16.0f - topY());
    return kMaxFeedback * static_cast<double> (std::clamp ((baselineY() - 16.0f - y) / span, 0.0f, 1.0f));
}

float ShifterView::stemHeight (double amp) const noexcept
{
    if (amp < 0.004)
        return 0.0f;
    return (baselineY() - topY() - 8.0f) * std::clamp (static_cast<float> (std::pow (amp, 0.6)), 0.04f, 1.0f);
}

double ShifterView::partialAmp (int harmonic) noexcept
{
    return 1.0 / std::pow (static_cast<double> (harmonic), 0.7);
}

juce::Point<float> ShifterView::handlePosition() const noexcept
{
    const float* p = ctx.slotParams (slot);
    if (p == nullptr)
        return {};
    const double f = std::abs (kFundamentalHz + static_cast<double> (p[0]) - 0.5 * static_cast<double> (p[1]));
    return { xForHz (f), yForFeedback (p[2]) };
}

void ShifterView::paint (juce::Graphics& g)
{
    const auto& c = pal();
    const float w = static_cast<float> (getWidth());
    const float base = baselineY();

    const std::array<std::pair<double, const char*>, 4> ticks {{ { 500.0, "500" }, { 1000.0, "1k" }, { 1500.0, "1.5k" }, { 2000.0, "2k" } }};
    for (const auto& [f, text] : ticks)
    {
        drawGridV (g, xForHz (f), 0.0f, base);
        drawTick (g, text, { xForHz (f) + 6.0f, base + 10.0f, 40.0f, 14.0f });
    }
    drawGridH (g, base, 0.0f, w, true);

    const float* p = ctx.slotParams (slot);
    if (p == nullptr)
        return;
    const bool scaled = ctx.amountReduced();
    const auto eff = ctx.effectiveParams (slot);
    const float* audible = scaled ? eff.data() : p;
    const double mix = std::clamp (static_cast<double> (audible[4]), 0.0, 1.0);

    g.saveState();
    g.reduceClipRegion (juce::Rectangle<float> (leftX() - 6.0f, 0.0f, rightX() - leftX() + 12.0f, base + 1.0f).toNearestInt());

    for (int h = 1; h <= kPartials; ++h)
    {
        const float x = xForHz (kFundamentalHz * h);
        const float sh = stemHeight (partialAmp (h));
        g.setColour (c.outline.withAlpha (0.75f));
        g.fillRect (juce::Rectangle<float> (x - 0.75f, base - sh, 1.5f, sh));
        g.drawEllipse (juce::Rectangle<float> (6.0f, 6.0f).withCentre ({ x, base - sh }), 1.2f);
    }

    if (ghostActive())
        if (const float* gp = ctx.committedParams (slot))
        {
            std::array<response::ShifterLadderStem, 1> ghostStem {};
            g.setColour (c.outline);
            for (int h = 1; h <= kPartials; ++h)
            {
                response::shifterHarmonicLadder (kFundamentalHz * h, gp[0], gp[1], gp[2], gp[3], sampleRate(), 1, ghostStem.data());
                const double amp = partialAmp (h) * std::clamp (static_cast<double> (gp[4]), 0.0, 1.0);
                const float sh = stemHeight (amp * ghostStem[0].gainLeft);
                if (sh > 0.0f)
                    g.drawEllipse (juce::Rectangle<float> (9.0f, 9.0f).withCentre ({ xForHz (std::abs (ghostStem[0].freqLeftHz)), base - sh }), 1.2f);
            }
        }

    for (int step = kLadder - 1; step >= 0; --step)
    {
        for (int h = 1; h <= kPartials; ++h)
        {
            std::array<response::ShifterLadderStem, kLadder> ladder {};
            response::shifterHarmonicLadder (kFundamentalHz * h, audible[0], audible[1], audible[2], audible[3], sampleRate(), kLadder, ladder.data());
            const auto& stem = ladder[static_cast<std::size_t> (step)];
            const double amp = partialAmp (h) * mix;
            const float fade = std::clamp (static_cast<float> (step) / static_cast<float> (kLadder - 1), 0.0f, 0.85f);
            auto drawStem = [&] (double hz, double gain, juce::Colour colour)
            {
                const float sh = stemHeight (amp * gain);
                if (sh <= 0.0f)
                    return;
                const float x = xForHz (std::abs (hz));
                g.setColour (colour.interpolatedWith (c.outline, fade).withMultipliedAlpha (step == 0 ? 1.0f : 0.9f));
                g.fillRect (juce::Rectangle<float> (x - 0.75f, base - sh, 1.5f, sh));
                g.fillEllipse (juce::Rectangle<float> (6.0f, 6.0f).withCentre ({ x, base - sh }));
            };
            drawStem (stem.freqRightHz, stem.gainRight, c.tertiary);
            drawStem (stem.freqLeftHz, stem.gainLeft, c.primary);
        }
    }

    g.restoreState();

    const auto legend = fonts::ui (11.0f, fonts::Weight::semibold);
    drawText (g, "L", { 18.0f, topY() - 6.0f, 14.0f, 16.0f }, legend, c.primary);
    drawText (g, "R", { 18.0f, topY() + 12.0f, 14.0f, 16.0f }, legend, c.tertiary);

    const auto node = handlePosition();
    std::array<response::ShifterLadderStem, 1> first {};
    response::shifterHarmonicLadder (kFundamentalHz, audible[0], audible[1], audible[2], audible[3], sampleRate(), 1, first.data());
    const float headY = base - stemHeight (mix * first[0].gainLeft);
    if (node.y < headY - 8.0f)
    {
        juce::Path guide;
        guide.startNewSubPath (node.x, node.y + 8.0f);
        guide.lineTo (node.x, headY - 4.0f);
        g.setColour (c.primary.withAlpha (0.55f));
        drawDashedPath (g, guide, 1.0f, 2.0f, 3.0f);
    }
    drawNode (g, node, true, hoverHandle == 0 || activeHandle == 0);
    drawLockedVeil (g);
}

void ShifterView::mouseMove (const juce::MouseEvent& e)
{
    const int h = handlePosition().getDistanceFrom (e.position) < kNodeHit ? 0 : -1;
    if (h != hoverHandle)
    {
        hoverHandle = h;
        setMouseCursor (h >= 0 && ! locked() ? juce::MouseCursor::DraggingHandCursor : juce::MouseCursor::NormalCursor);
        setTooltip (h >= 0 ? juce::String ("Drag sideways to shift, up and down for feedback. Scroll for stereo offset.") : juce::String());
        repaint();
    }
}

void ShifterView::mouseExit (const juce::MouseEvent&)
{
    if (hoverHandle >= 0)
    {
        hoverHandle = -1;
        repaint();
    }
}

void ShifterView::mouseDown (const juce::MouseEvent& e)
{
    if (locked() || slot < 0)
        return;
    activeHandle = 0;
    dragStartShift = set (0);
    dragStartX = e.position.x;
    dragFromHandle = handlePosition().getDistanceFrom (e.position) < kNodeHit;
    touchParam (0);
    beginEdit();
    if (! dragFromHandle)
        mouseDrag (e);
}

void ShifterView::mouseDrag (const juce::MouseEvent& e)
{
    if (activeHandle != 0)
        return;
    if (dragFromHandle)
    {
        const double deltaHz = hzForX (e.position.x) - hzForX (dragStartX);
        edit (0, dragStartShift + static_cast<float> (deltaHz));
    }
    else
    {
        const double offset = 0.5 * static_cast<double> (set (1));
        edit (0, static_cast<float> (hzForX (e.position.x) - kFundamentalHz + offset));
    }
    edit (2, static_cast<float> (feedbackForY (e.position.y)));
    repaint();
}

void ShifterView::mouseUp (const juce::MouseEvent&)
{
    if (activeHandle < 0)
        return;
    activeHandle = -1;
    endEdit();
    repaint();
}

void ShifterView::mouseDoubleClick (const juce::MouseEvent& e)
{
    if (locked() || handlePosition().getDistanceFrom (e.position) >= kNodeHit)
        return;
    beginEdit();
    edit (0, spec (0).defaultValue);
    edit (2, spec (2).defaultValue);
    endEdit();
    repaint();
}

void ShifterView::mouseWheelMove (const juce::MouseEvent&, const juce::MouseWheelDetails& wheel)
{
    if (locked() || slot < 0)
        return;
    editDiscrete (1, std::clamp (set (1) + wheel.deltaY * 12.0f, -40.0f, 40.0f));
    touchParam (1);
    repaint();
}
}
