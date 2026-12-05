#include "TremoloView.h"

namespace semantifx::ui
{
namespace
{
constexpr double kMinRate = 0.25;
constexpr double kMaxRate = 18.0;
constexpr float kSplitDegrees = 24.0f;
}

TremoloView::TremoloView (UiContext& context)
    : EffectView (context, static_cast<int> (EffectKind::tremolo))
{
}

float TremoloView::baselineY() const noexcept
{
    return static_cast<float> (getHeight()) - 36.0f;
}

float TremoloView::unityY() const noexcept
{
    return 30.0f;
}

float TremoloView::leftX() const noexcept
{
    return kGutter;
}

float TremoloView::rightX() const noexcept
{
    return static_cast<float> (getWidth()) - kGutter;
}

float TremoloView::xForSeconds (double s) const noexcept
{
    return leftX() + (rightX() - leftX()) * static_cast<float> (s / kSpanSeconds);
}

float TremoloView::yForGain (double gain) const noexcept
{
    return unityY() + (baselineY() - unityY()) * static_cast<float> (1.0 - std::clamp (gain, 0.0, 1.0));
}

float TremoloView::xForRate (double rate) const noexcept
{
    return leftX() + (rightX() - leftX()) * static_cast<float> (logNorm (std::clamp (rate, kMinRate, kMaxRate), kMinRate, kMaxRate));
}

double TremoloView::rateForX (float x) const noexcept
{
    const float t = std::clamp ((x - leftX()) / std::max (1.0f, rightX() - leftX()), 0.0f, 1.0f);
    return logDenorm (t, kMinRate, kMaxRate);
}

double TremoloView::depthForY (float y) const noexcept
{
    return static_cast<double> (std::clamp ((y - unityY()) / std::max (1.0f, baselineY() - unityY()), 0.0f, 1.0f));
}

juce::Path TremoloView::gainPath (const float* p, double phaseOffset) const
{
    juce::Path path;
    const int n = std::max (400, static_cast<int> (rightX() - leftX()) * 2);
    for (int i = 0; i <= n; ++i)
    {
        const double t = kSpanSeconds * static_cast<double> (i) / static_cast<double> (n);
        const double gain = response::tremoloGain (p[0] * t + phaseOffset, p[1], p[2], p[4]);
        const juce::Point<float> pt { xForSeconds (t), yForGain (gain) };
        if (i == 0)
            path.startNewSubPath (pt);
        else
            path.lineTo (pt);
    }
    return path;
}

juce::Point<float> TremoloView::handlePosition() const noexcept
{
    const float* p = ctx.slotParams (slot);
    if (p == nullptr)
        return {};
    return { xForRate (p[0]), yForGain (1.0 - std::clamp (static_cast<double> (p[1]), 0.0, 1.0)) };
}

void TremoloView::paint (juce::Graphics& g)
{
    const auto& c = pal();
    const float w = static_cast<float> (getWidth());
    const float base = baselineY();
    const float unity = unityY();

    const std::array<std::pair<double, const char*>, 3> ticks {{ { 0.5, "0.5 s" }, { 1.0, "1 s" }, { 1.5, "1.5 s" } }};
    for (const auto& [s, text] : ticks)
    {
        drawGridV (g, xForSeconds (s), 0.0f, base);
        drawTick (g, text, { xForSeconds (s) + 6.0f, base + 10.0f, 60.0f, 14.0f });
    }
    drawGridH (g, base, 0.0f, w);
    drawGridH (g, yForGain (0.5), 0.0f, w);
    drawGridH (g, unity, 0.0f, w, true);
    const float labelX = rightX() + 6.0f;
    drawTick (g, "0 dB", { labelX, unity - 17.0f, 38.0f, 14.0f });
    drawTick (g, format::minus() + "6", { labelX, yForGain (0.5) - 17.0f, 38.0f, 14.0f });

    const float* p = ctx.slotParams (slot);
    if (p == nullptr)
        return;

    const bool scaled = ctx.amountReduced();
    const auto eff = ctx.effectiveParams (slot);
    const float* audible = scaled ? eff.data() : p;

    const float phaseDeg = std::clamp (audible[3], 0.0f, 180.0f);
    const float split = std::clamp (phaseDeg / kSplitDegrees, 0.0f, 1.0f);
    const auto left = gainPath (audible, 0.0);

    juce::Path region (left);
    region.lineTo (rightX(), unity);
    region.lineTo (leftX(), unity);
    region.closeSubPath();
    g.setColour (c.wash.withMultipliedAlpha (0.85f));
    g.fillPath (region);

    if (ghostActive())
    {
        if (const float* gp = ctx.committedParams (slot))
        {
            g.setColour (c.outline);
            drawDashedPath (g, gainPath (gp, 0.0), 1.3f, 5.0f, 4.0f);
        }
    }
    else if (scaled)
    {
        g.setColour (c.outline);
        drawDashedPath (g, gainPath (p, 0.0), 1.3f, 5.0f, 4.0f);
    }

    const auto node = handlePosition();
    g.setColour (c.primary.withAlpha (0.55f));
    g.fillRect (juce::Rectangle<float> (node.x - 0.5f, unity, 1.0f, node.y - unity));

    if (split > 0.001f)
    {
        const auto right = gainPath (audible, static_cast<double> (phaseDeg) / 360.0);
        strokeCurve (g, right, c.onSurface.interpolatedWith (c.tertiary, split), 1.7f);
    }
    strokeCurve (g, left, c.onSurface.interpolatedWith (c.primary, split), 1.8f);

    if (split > 0.001f)
    {
        const auto legend = fonts::ui (11.0f, fonts::Weight::semibold);
        drawText (g, "L", { 18.0f, unity + 8.0f, 14.0f, 16.0f }, legend, c.primary.withMultipliedAlpha (split));
        drawText (g, "R", { 18.0f, unity + 26.0f, 14.0f, 16.0f }, legend, c.tertiary.withMultipliedAlpha (split));
    }

    drawNode (g, node, true, hoverHandle == 0 || activeHandle == 0);
    drawLockedVeil (g);
}

void TremoloView::mouseMove (const juce::MouseEvent& e)
{
    const int h = handlePosition().getDistanceFrom (e.position) < kNodeHit ? 0 : -1;
    if (h != hoverHandle)
    {
        hoverHandle = h;
        setMouseCursor (h >= 0 && ! locked() ? juce::MouseCursor::DraggingHandCursor : juce::MouseCursor::NormalCursor);
        setTooltip (h >= 0 ? juce::String ("Drag sideways for rate, up and down for depth. Scroll for shape.") : juce::String());
        repaint();
    }
}

void TremoloView::mouseExit (const juce::MouseEvent&)
{
    if (hoverHandle >= 0)
    {
        hoverHandle = -1;
        repaint();
    }
}

void TremoloView::mouseDown (const juce::MouseEvent& e)
{
    if (locked() || slot < 0)
        return;
    activeHandle = 0;
    touchParam (0);
    beginEdit();
    mouseDrag (e);
}

void TremoloView::mouseDrag (const juce::MouseEvent& e)
{
    if (activeHandle != 0)
        return;
    edit (0, static_cast<float> (rateForX (e.position.x)));
    edit (1, static_cast<float> (depthForY (e.position.y)));
    repaint();
}

void TremoloView::mouseUp (const juce::MouseEvent&)
{
    if (activeHandle < 0)
        return;
    activeHandle = -1;
    endEdit();
    repaint();
}

void TremoloView::mouseDoubleClick (const juce::MouseEvent& e)
{
    if (locked() || handlePosition().getDistanceFrom (e.position) >= kNodeHit)
        return;
    beginEdit();
    edit (0, spec (0).defaultValue);
    edit (1, spec (1).defaultValue);
    endEdit();
    repaint();
}

void TremoloView::mouseWheelMove (const juce::MouseEvent&, const juce::MouseWheelDetails& wheel)
{
    if (locked() || slot < 0)
        return;
    editDiscrete (2, std::clamp (set (2) + wheel.deltaY * 0.25f, 0.0f, 1.0f));
    touchParam (2);
    repaint();
}
}
