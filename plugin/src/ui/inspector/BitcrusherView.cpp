#include "BitcrusherView.h"

namespace semantifx::ui
{
namespace
{
constexpr double kMinRate = 1.0;
constexpr double kMaxRate = 40.0;
constexpr double kMinBits = 2.0;
constexpr double kMaxBits = 16.0;
}

BitcrusherView::BitcrusherView (UiContext& context)
    : EffectView (context, static_cast<int> (EffectKind::bitcrusher))
{
}

float BitcrusherView::baselineY() const noexcept
{
    return static_cast<float> (getHeight()) - 36.0f;
}

float BitcrusherView::topY() const noexcept
{
    return 22.0f;
}

float BitcrusherView::midY() const noexcept
{
    return std::round ((topY() + baselineY()) * 0.5f);
}

float BitcrusherView::amplitude() const noexcept
{
    return (baselineY() - topY()) * 0.5f - 16.0f;
}

float BitcrusherView::padLeft() const noexcept
{
    return kGutter;
}

float BitcrusherView::padRight() const noexcept
{
    return static_cast<float> (getWidth()) - kGutter - 30.0f;
}

float BitcrusherView::xForRate (double downsample) const noexcept
{
    const auto t = static_cast<float> (logNorm (std::clamp (downsample, kMinRate, kMaxRate), kMinRate, kMaxRate));
    return padLeft() + (padRight() - padLeft()) * t;
}

double BitcrusherView::rateForX (float x) const noexcept
{
    const float t = std::clamp ((x - padLeft()) / std::max (1.0f, padRight() - padLeft()), 0.0f, 1.0f);
    return logDenorm (t, kMinRate, kMaxRate);
}

float BitcrusherView::yForBits (double bits) const noexcept
{
    const auto t = static_cast<float> ((std::clamp (bits, kMinBits, kMaxBits) - kMinBits) / (kMaxBits - kMinBits));
    return baselineY() - 10.0f - (baselineY() - topY() - 10.0f) * t;
}

double BitcrusherView::bitsForY (float y) const noexcept
{
    const float span = std::max (1.0f, baselineY() - topY() - 10.0f);
    const float t = std::clamp ((baselineY() - 10.0f - y) / span, 0.0f, 1.0f);
    return kMinBits + static_cast<double> (t) * (kMaxBits - kMinBits);
}

juce::Point<float> BitcrusherView::handlePosition() const noexcept
{
    const float* p = ctx.slotParams (slot);
    if (p == nullptr)
        return {};
    return { xForRate (p[1]), yForBits (p[0]) };
}

void BitcrusherView::computeWave (const float* p, std::vector<float>& dry, std::vector<float>& wet) const
{
    const int n = std::max (160, getWidth() / 3);
    dry.assign (static_cast<std::size_t> (n), 0.0f);
    wet.assign (static_cast<std::size_t> (n), 0.0f);
    response::bitcrusherSteppedWave (p[0], p[1], p[2], p[3], p[4], n, dry.data(), wet.data(), sampleRate());
}

juce::Path BitcrusherView::wavePath (const std::vector<float>& values) const
{
    juce::Path path;
    const float w = static_cast<float> (getWidth());
    const float mid = midY();
    const float amp = amplitude();
    const auto n = values.size();
    for (std::size_t i = 0; i < n; ++i)
    {
        const float x = w * static_cast<float> (i) / static_cast<float> (n - 1);
        const float y = mid - amp * std::clamp (values[i], -1.4f, 1.4f);
        if (i == 0)
            path.startNewSubPath (x, y);
        else
            path.lineTo (x, y);
    }
    return path;
}

void BitcrusherView::paint (juce::Graphics& g)
{
    const auto& c = pal();
    const float w = static_cast<float> (getWidth());
    const float base = baselineY();
    const float mid = midY();

    for (const double r : { 2.0, 5.0, 10.0, 20.0 })
        drawGridV (g, xForRate (r), topY() - 8.0f, base);
    drawGridH (g, base, 0.0f, w);
    drawGridH (g, mid, 0.0f, w, true);

    const std::array<std::pair<double, const char*>, 5> rateTicks {{ { 1.0, "1x" }, { 2.0, "2x" }, { 5.0, "5x" }, { 10.0, "10x" }, { 20.0, "20x" } }};
    for (const auto& [r, text] : rateTicks)
        drawTick (g, text, { xForRate (r) + 6.0f, base + 10.0f, 40.0f, 14.0f });
    const auto bitLabels = [this, &g, w]
    {
        const float labelX = w - kGutter - 38.0f;
        for (const double b : { 16.0, 8.0, 4.0 })
        {
            const juce::String text = juce::String (static_cast<int> (b)) + " bit";
            drawTick (g, text, { labelX, yForBits (b) - 16.0f, 38.0f, 14.0f }, juce::Justification::centredRight);
        }
    };

    const float* p = ctx.slotParams (slot);
    if (p == nullptr)
    {
        bitLabels();
        return;
    }

    const bool scaled = ctx.amountReduced();
    const auto eff = ctx.effectiveParams (slot);
    const float* audible = scaled ? eff.data() : p;

    std::vector<float> dry, wet;
    computeWave (audible, dry, wet);
    const auto dryPath = wavePath (dry);
    const auto wetPath = wavePath (wet);

    juce::Path region (wetPath);
    {
        const float amp = amplitude();
        const auto n = dry.size();
        for (std::size_t k = 0; k < n; ++k)
        {
            const std::size_t i = n - 1 - k;
            region.lineTo (w * static_cast<float> (i) / static_cast<float> (n - 1), mid - amp * dry[i]);
        }
        region.closeSubPath();
    }
    g.setColour (c.wash.withMultipliedAlpha (0.9f));
    g.fillPath (region);

    g.setColour (c.outline);
    drawDashedPath (g, dryPath, 1.3f, 2.5f, 4.0f);

    if (ghostActive())
    {
        if (const float* gp = ctx.committedParams (slot))
        {
            std::vector<float> gd, gw;
            computeWave (gp, gd, gw);
            g.setColour (c.outline);
            drawDashedPath (g, wavePath (gw), 1.3f, 5.0f, 4.0f);
        }
    }
    else if (scaled)
    {
        std::vector<float> fd, fw;
        computeWave (p, fd, fw);
        g.setColour (c.outline);
        drawDashedPath (g, wavePath (fw), 1.3f, 5.0f, 4.0f);
    }

    const auto node = handlePosition();
    g.setColour (c.primary.withAlpha (0.55f));
    g.fillRect (juce::Rectangle<float> (node.x - 0.5f, node.y, 1.0f, base - node.y));

    g.setColour (c.onSurface);
    g.strokePath (wetPath, juce::PathStrokeType (1.8f, juce::PathStrokeType::mitered, juce::PathStrokeType::square));

    bitLabels();
    drawNode (g, node, true, hoverHandle == 0 || activeHandle == 0);
    drawLockedVeil (g);
}

void BitcrusherView::mouseMove (const juce::MouseEvent& e)
{
    const int h = handlePosition().getDistanceFrom (e.position) < kNodeHit ? 0 : -1;
    if (h != hoverHandle)
    {
        hoverHandle = h;
        setMouseCursor (h >= 0 && ! locked() ? juce::MouseCursor::DraggingHandCursor : juce::MouseCursor::NormalCursor);
        setTooltip (h >= 0 ? juce::String ("Drag sideways for rate, up and down for bits. Scroll for jitter.") : juce::String());
        repaint();
    }
}

void BitcrusherView::mouseExit (const juce::MouseEvent&)
{
    if (hoverHandle >= 0)
    {
        hoverHandle = -1;
        repaint();
    }
}

void BitcrusherView::mouseDown (const juce::MouseEvent& e)
{
    if (locked() || slot < 0)
        return;
    activeHandle = 0;
    touchParam (0);
    beginEdit();
    mouseDrag (e);
}

void BitcrusherView::mouseDrag (const juce::MouseEvent& e)
{
    if (activeHandle != 0)
        return;
    edit (1, static_cast<float> (rateForX (e.position.x)));
    edit (0, static_cast<float> (bitsForY (e.position.y)));
    repaint();
}

void BitcrusherView::mouseUp (const juce::MouseEvent&)
{
    if (activeHandle < 0)
        return;
    activeHandle = -1;
    endEdit();
    repaint();
}

void BitcrusherView::mouseDoubleClick (const juce::MouseEvent& e)
{
    if (locked() || handlePosition().getDistanceFrom (e.position) >= kNodeHit)
        return;
    beginEdit();
    edit (0, spec (0).defaultValue);
    edit (1, spec (1).defaultValue);
    endEdit();
    repaint();
}

void BitcrusherView::mouseWheelMove (const juce::MouseEvent&, const juce::MouseWheelDetails& wheel)
{
    if (locked() || slot < 0)
        return;
    editDiscrete (2, std::clamp (set (2) + wheel.deltaY * 0.25f, 0.0f, 1.0f));
    touchParam (2);
    repaint();
}
}
