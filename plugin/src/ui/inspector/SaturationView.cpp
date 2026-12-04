#include "SaturationView.h"

namespace semantifx::ui
{
namespace
{
constexpr double kHarmonicFundamentalHz = 440.0;
constexpr double kHarmonicFloorDb = -60.0;
}

SaturationView::SaturationView (UiContext& context)
    : EffectView (context, static_cast<int> (EffectKind::saturation))
{
}

int SaturationView::topologyIndex (float topology) noexcept
{
    return std::clamp (static_cast<int> (std::lround (topology * 2.0f)), 0, 2);
}

float SaturationView::topologyValue (int index) noexcept
{
    return static_cast<float> (std::clamp (index, 0, 2)) * 0.5f;
}

void SaturationView::slotChanged()
{
    inputPeak = 0.0f;
}

void SaturationView::liveTick (double)
{
    const float peak = isInspectedLive() ? ctx.processor.getSaturationInputPeak (slot) : 0.0f;
    const float next = std::max (peak, inputPeak * 0.86f);
    if (std::abs (next - inputPeak) > 1.0e-4f)
    {
        inputPeak = next;
        repaint();
    }
}

float SaturationView::splitX() const noexcept
{
    return std::round (static_cast<float> (getWidth()) * 0.52f);
}

float SaturationView::baselineY() const noexcept
{
    return static_cast<float> (getHeight()) - 36.0f;
}

float SaturationView::pxPerDb() const noexcept
{
    return splitX() / static_cast<float> (kMaxDb - kMinDb);
}

float SaturationView::xForDb (double db) const noexcept
{
    return static_cast<float> (db - kMinDb) * pxPerDb();
}

double SaturationView::dbForX (float x) const noexcept
{
    return kMinDb + static_cast<double> (x / pxPerDb());
}

float SaturationView::yForDb (double db) const noexcept
{
    const float top = 18.0f;
    return top + (baselineY() - top) * static_cast<float> ((kMaxDb - db) / (kMaxDb - kMinDb));
}

double SaturationView::outputDb (const float* p, double inputDb) const noexcept
{
    const double x = std::pow (10.0, inputDb / 20.0);
    const double wet = response::saturationTransfer (x, p[0], p[1], p[2], 0.0);
    const double mix = std::clamp (static_cast<double> (p[6]), 0.0, 1.0);
    const double y = mix * wet + (1.0 - mix) * x;
    return 20.0 * std::log10 (std::max (std::abs (y), 1.0e-6));
}

juce::Point<float> SaturationView::driveHandle() const noexcept
{
    const float* p = ctx.slotParams (slot);
    if (p == nullptr)
        return {};
    const double in = std::clamp (-static_cast<double> (p[0]), kMinDb + 2.0, 0.0);
    return { xForDb (in), yForDb (outputDb (p, in)) };
}

std::array<float, SaturationView::kHarmonics> SaturationView::harmonicsDb (const float* p) const noexcept
{
    constexpr int kN = 128;
    const double amp = inputPeak > 0.05f ? static_cast<double> (inputPeak) : 0.5;
    const double mix = std::clamp (static_cast<double> (p[6]), 0.0, 1.0);
    std::array<double, kN> wetSamples {};
    for (int k = 0; k < kN; ++k)
    {
        const double x = amp * std::sin (juce::MathConstants<double>::twoPi * k / kN);
        wetSamples[static_cast<std::size_t> (k)] = mix * response::saturationTransfer (x, p[0], p[1], p[2], p[4]);
    }
    std::array<double, kHarmonics> mags {};
    const double dryFundIm = -(1.0 - mix) * amp * (kN * 0.5);
    for (int h = 1; h <= kHarmonics; ++h)
    {
        double re = 0.0, im = 0.0;
        for (int k = 0; k < kN; ++k)
        {
            const double w = juce::MathConstants<double>::twoPi * h * k / kN;
            re += wetSamples[static_cast<std::size_t> (k)] * std::cos (w);
            im -= wetSamples[static_cast<std::size_t> (k)] * std::sin (w);
        }
        const double f = kHarmonicFundamentalHz * h;
        const double toneGain = 1.0 / std::sqrt (1.0 + std::pow (f / std::max (1.0, static_cast<double> (p[3])), 2.0));
        re *= toneGain;
        im *= toneGain;
        if (h == 1)
            im += dryFundIm;
        mags[static_cast<std::size_t> (h - 1)] = std::sqrt (re * re + im * im);
    }
    std::array<float, kHarmonics> out {};
    const double fund = std::max (mags[0], 1.0e-12);
    for (int h = 0; h < kHarmonics; ++h)
        out[static_cast<std::size_t> (h)] = static_cast<float> (std::max (kHarmonicFloorDb, 20.0 * std::log10 (std::max (mags[static_cast<std::size_t> (h)] / fund, 1.0e-9))));
    return out;
}

void SaturationView::paint (juce::Graphics& g)
{
    const float* p = ctx.slotParams (slot);
    const float base = baselineY();
    const float w = static_cast<float> (getWidth());
    for (const double db : { -36.0, -24.0, -12.0, 0.0 })
        drawGridV (g, xForDb (db), 0.0f, base);
    drawGridH (g, base, 0.0f, w, true);
    if (p != nullptr)
        drawGridH (g, yForDb (outputDb (p, 0.0)), splitX(), w);
    for (const double db : { -36.0, -24.0, -12.0 })
        drawTick (g, format::minus() + juce::String (static_cast<int> (-db)), { xForDb (db) - 20.0f, base + 10.0f, 40.0f, 14.0f },
                  juce::Justification::centred);
    drawTick (g, "0 dB", { xForDb (0.0) - 22.0f, base + 10.0f, 44.0f, 14.0f }, juce::Justification::centred);
    if (p == nullptr)
        return;
    paintTransfer (g, p);
    paintHarmonics (g, p);
    drawLockedVeil (g);
}

void SaturationView::paintTransfer (juce::Graphics& g, const float* p)
{
    const auto& c = pal();
    const float base = baselineY();
    const float split = splitX();
    g.saveState();
    g.reduceClipRegion (juce::Rectangle<float> (0.0f, 0.0f, split, base).toNearestInt());

    juce::Path curve, unity, region;
    std::vector<juce::Point<float>> back;
    constexpr int kPoints = 220;
    for (int i = 0; i < kPoints; ++i)
    {
        const double in = kMinDb + (kMaxDb - kMinDb) * i / (kPoints - 1);
        const juce::Point<float> pc { xForDb (in), yForDb (outputDb (p, in)) };
        const juce::Point<float> pu { xForDb (in), yForDb (in) };
        if (i == 0)
        {
            curve.startNewSubPath (pc);
            unity.startNewSubPath (pu);
            region.startNewSubPath (pc);
        }
        else
        {
            curve.lineTo (pc);
            unity.lineTo (pu);
            region.lineTo (pc);
        }
        back.push_back (pu);
    }
    for (auto it = back.rbegin(); it != back.rend(); ++it)
        region.lineTo (*it);
    region.closeSubPath();

    g.setColour (c.wash.withMultipliedAlpha (0.75f));
    g.fillPath (region);
    strokeGhost (g, unity);

    if (ghostActive())
        if (const float* gp = ctx.committedParams (slot))
        {
            juce::Path ghostCurve;
            for (int i = 0; i < kPoints; ++i)
            {
                const double in = kMinDb + (kMaxDb - kMinDb) * i / (kPoints - 1);
                const juce::Point<float> pt { xForDb (in), yForDb (outputDb (gp, in)) };
                if (i == 0)
                    ghostCurve.startNewSubPath (pt);
                else
                    ghostCurve.lineTo (pt);
            }
            g.setColour (c.outline);
            drawDashedPath (g, ghostCurve, 1.3f, 5.0f, 4.0f);
        }

    const auto node = driveHandle();
    g.setColour (c.primary.withAlpha (0.55f));
    g.fillRect (juce::Rectangle<float> (node.x - 0.5f, node.y, 1.0f, base - node.y));
    strokeCurve (g, curve, c.onSurface, 1.8f);

    if (inputPeak > 0.004f)
    {
        const double inDb = std::clamp (20.0 * std::log10 (static_cast<double> (inputPeak)), kMinDb, kMaxDb);
        const juce::Point<float> ball { xForDb (inDb), yForDb (outputDb (p, inDb)) };
        g.setColour (c.onSurface.withAlpha (0.14f));
        g.fillEllipse (juce::Rectangle<float> (14.0f, 14.0f).withCentre (ball));
        g.setColour (c.onSurface);
        g.fillEllipse (juce::Rectangle<float> (5.0f, 5.0f).withCentre (ball));
    }
    g.restoreState();
    drawNode (g, node, true, hoverHandle == 0 || activeHandle == 0);
}

void SaturationView::paintHarmonics (juce::Graphics& g, const float* p)
{
    const auto& c = pal();
    const float base = baselineY();
    const float left = splitX() + 70.0f;
    const float right = static_cast<float> (getWidth()) - kGutter - 30.0f;
    const float step = (right - left) / static_cast<float> (kHarmonics - 1);
    const float top = yForDb (0.0) + 26.0f;
    const float height = base - top;
    const auto levels = harmonicsDb (p);
    for (int h = 0; h < kHarmonics; ++h)
    {
        const float x = left + step * static_cast<float> (h);
        const float db = levels[static_cast<std::size_t> (h)];
        const float t = std::clamp (1.0f + db / static_cast<float> (-kHarmonicFloorDb), 0.0f, 1.0f);
        const float stemH = std::max (2.0f, height * t);
        g.setColour (h == 0 ? c.onSurface : c.primary);
        g.fillRoundedRectangle (juce::Rectangle<float> (x - 1.25f, base - stemH, 2.5f, stemH), 1.25f);
        drawTick (g, juce::String (h + 1), { x - 14.0f, base + 10.0f, 28.0f, 14.0f }, juce::Justification::centred);
    }
}

void SaturationView::mouseMove (const juce::MouseEvent& e)
{
    const int h = driveHandle().getDistanceFrom (e.position) < kNodeHit ? 0 : -1;
    if (h != hoverHandle)
    {
        hoverHandle = h;
        setMouseCursor (h >= 0 && ! locked() ? juce::MouseCursor::LeftRightResizeCursor : juce::MouseCursor::NormalCursor);
        repaint();
    }
}

void SaturationView::mouseExit (const juce::MouseEvent&)
{
    if (hoverHandle >= 0)
    {
        hoverHandle = -1;
        repaint();
    }
}

void SaturationView::mouseDown (const juce::MouseEvent& e)
{
    if (locked() || slot < 0 || e.position.x > splitX())
        return;
    activeHandle = 0;
    touchParam (0);
    beginEdit();
    mouseDrag (e);
}

void SaturationView::mouseDrag (const juce::MouseEvent& e)
{
    if (activeHandle != 0)
        return;
    edit (0, static_cast<float> (-std::clamp (dbForX (e.position.x), -36.0, 0.0)));
    repaint();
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
    if (locked() || driveHandle().getDistanceFrom (e.position) >= kNodeHit)
        return;
    editDiscrete (0, spec (0).defaultValue);
    repaint();
}

void SaturationView::mouseWheelMove (const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel)
{
    if (locked() || e.position.x > splitX())
        return;
    editDiscrete (0, std::clamp (set (0) + wheel.deltaY * 6.0f, 0.0f, 36.0f));
    touchParam (0);
    repaint();
}
}
