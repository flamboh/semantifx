#include "CompressorView.h"

namespace semantifx::ui
{
CompressorView::CompressorView (UiContext& context)
    : EffectView (context, static_cast<int> (EffectKind::compressor))
{
}

void CompressorView::slotChanged()
{
    history.fill (0.0f);
    writeIndex = 0;
    latestInputDb = -120.0f;
    latestGrDb = 0.0f;
    shownGrDb = 0.0f;
}

void CompressorView::liveTick (double)
{
    const bool live = isInspectedLive();
    latestInputDb = live ? ctx.processor.getCompressorInputDb (slot) : -120.0f;
    latestGrDb = live ? std::abs (ctx.processor.getCompressorGainReductionDb (slot)) : 0.0f;
    history[static_cast<std::size_t> (writeIndex)] = latestGrDb;
    writeIndex = (writeIndex + 1) % kHistory;
    shownGrDb = latestGrDb > shownGrDb ? latestGrDb : shownGrDb + (latestGrDb - shownGrDb) * 0.12f;
    repaint();
}

float CompressorView::splitX() const noexcept
{
    return std::round (static_cast<float> (getWidth()) * 0.42f);
}

float CompressorView::baselineY() const noexcept
{
    return static_cast<float> (getHeight()) - 36.0f;
}

float CompressorView::xForDb (double db) const noexcept
{
    return splitX() * static_cast<float> ((db - kMinDb) / (kMaxDb - kMinDb));
}

double CompressorView::dbForX (float x) const noexcept
{
    return kMinDb + (kMaxDb - kMinDb) * static_cast<double> (x / std::max (1.0f, splitX()));
}

float CompressorView::yForDb (double db) const noexcept
{
    const float top = 14.0f;
    const float base = baselineY();
    return base - (base - top) * static_cast<float> ((db - kMinDb) / (kMaxDb - kMinDb));
}

double CompressorView::outputDb (const float* p, double inputDb) const noexcept
{
    const double wetDb = response::compressorTransferDb (inputDb, p[0], p[1], p[4], p[5]);
    const double mix = std::clamp (static_cast<double> (p[6]), 0.0, 1.0);
    const double lin = mix * std::pow (10.0, wetDb / 20.0) + (1.0 - mix) * std::pow (10.0, inputDb / 20.0);
    return 20.0 * std::log10 (std::max (lin, 1.0e-9));
}

juce::Point<float> CompressorView::thresholdHandle() const noexcept
{
    const float* p = ctx.slotParams (slot);
    if (p == nullptr)
        return {};
    return { xForDb (p[0]), yForDb (outputDb (p, p[0])) };
}

juce::Rectangle<float> CompressorView::traceArea() const noexcept
{
    const float x = splitX() + 64.0f;
    const float top = 72.0f;
    return { x, top, std::max (40.0f, static_cast<float> (getWidth()) - kGutter - x), baselineY() - top };
}

float CompressorView::yForGr (float gr) const noexcept
{
    const auto a = traceArea();
    return a.getY() + a.getHeight() * std::clamp (gr / kMaxGrDb, 0.0f, 1.0f);
}

void CompressorView::paint (juce::Graphics& g)
{
    const float* p = ctx.slotParams (slot);
    const float base = baselineY();
    const float split = splitX();
    for (const double db : { -48.0, -36.0, -24.0, -12.0, 0.0 })
    {
        drawGridV (g, xForDb (db), 0.0f, base);
        const auto text = db == 0.0 ? juce::String ("0 dB") : format::minus() + juce::String (static_cast<int> (-db));
        drawTick (g, text, { xForDb (db) - 20.0f, base + 10.0f, 40.0f, 14.0f }, juce::Justification::centred);
    }
    drawGridH (g, base, 0.0f, split, true);
    if (p != nullptr)
        paintTransfer (g, p);
    paintTrace (g);
    drawLockedVeil (g);
}

void CompressorView::paintTransfer (juce::Graphics& g, const float* p)
{
    const auto& c = pal();
    const float base = baselineY();
    const float split = splitX();
    g.saveState();
    g.reduceClipRegion (juce::Rectangle<float> (0.0f, 0.0f, split, base).toNearestInt());

    const float kx0 = xForDb (p[0] - 0.5 * p[4]);
    const float kx1 = xForDb (p[0] + 0.5 * p[4]);
    g.setColour (c.tint);
    g.fillRect (juce::Rectangle<float> (kx0, 0.0f, kx1 - kx0, base));

    juce::Path unity, curve, region;
    std::vector<juce::Point<float>> back;
    constexpr int kPoints = 200;
    for (int i = 0; i < kPoints; ++i)
    {
        const double in = kMinDb + (kMaxDb - kMinDb) * i / (kPoints - 1);
        const juce::Point<float> pc { xForDb (in), yForDb (outputDb (p, in)) };
        const juce::Point<float> pu { xForDb (in), yForDb (in) };
        if (i == 0)
        {
            unity.startNewSubPath (pu);
            curve.startNewSubPath (pc);
            region.startNewSubPath (pu);
        }
        else
        {
            unity.lineTo (pu);
            curve.lineTo (pc);
            region.lineTo (pu);
        }
        back.push_back (pc);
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

    strokeCurve (g, curve, c.onSurface, 1.8f);
    if (latestInputDb > kMinDb)
    {
        const double in = std::min (static_cast<double> (latestInputDb), kMaxDb);
        const juce::Point<float> ball { xForDb (in), yForDb (outputDb (p, in)) };
        g.setColour (c.onSurface.withAlpha (0.14f));
        g.fillEllipse (juce::Rectangle<float> (16.0f, 16.0f).withCentre (ball));
        g.setColour (c.onSurface);
        g.fillEllipse (juce::Rectangle<float> (6.0f, 6.0f).withCentre (ball));
    }
    g.restoreState();
    drawNode (g, thresholdHandle(), true, hoverHandle == 0 || activeHandle == 0);
}

void CompressorView::paintTrace (juce::Graphics& g)
{
    const auto& c = pal();
    const auto a = traceArea();
    drawTick (g, "0", { a.getX() - 40.0f, a.getY() - 7.0f, 30.0f, 14.0f }, juce::Justification::centredRight);
    for (const float gr : { 6.0f, 12.0f, 18.0f })
    {
        drawGridH (g, yForGr (gr), a.getX(), a.getRight(), gr >= 18.0f);
        drawTick (g, format::minus() + juce::String (static_cast<int> (gr)),
                  { a.getX() - 40.0f, yForGr (gr) - 7.0f, 30.0f, 14.0f }, juce::Justification::centredRight);
    }
    drawGridH (g, a.getY(), a.getX(), a.getRight(), true);

    juce::Path line, fill;
    const float step = a.getWidth() / static_cast<float> (kHistory - 1);
    fill.startNewSubPath (a.getX(), a.getY());
    for (int i = 0; i < kHistory; ++i)
    {
        const float v = history[static_cast<std::size_t> ((writeIndex + i) % kHistory)];
        const juce::Point<float> pt { a.getX() + step * static_cast<float> (i), yForGr (v) };
        if (i == 0)
            line.startNewSubPath (pt);
        else
            line.lineTo (pt);
        fill.lineTo (pt);
    }
    fill.lineTo (a.getRight(), a.getY());
    fill.closeSubPath();
    g.setColour (c.wash.withMultipliedAlpha (0.58f));
    g.fillPath (fill);
    strokeCurve (g, line, c.primary, 1.6f);

    const float liveGr = latestGrDb;
    const auto numeral = liveGr < 0.05f ? juce::String ("0.0") : format::minus() + juce::String (liveGr, 1);
    const auto big = fonts::ui (30.0f, fonts::Weight::medium);
    const float nw = fonts::textWidth (big, numeral);
    const float right = a.getRight();
    drawText (g, numeral, { right - nw - 2.0f, 10.0f, nw + 4.0f, 40.0f }, big, c.onSurface, juce::Justification::centredRight);
    drawText (g, "GR", { right - nw - 40.0f, 22.0f, 30.0f, 20.0f }, fonts::ui (12.0f, fonts::Weight::medium), c.onSurfaceVariant,
              juce::Justification::centredRight);
}

void CompressorView::mouseMove (const juce::MouseEvent& e)
{
    const int h = thresholdHandle().getDistanceFrom (e.position) < kNodeHit ? 0 : -1;
    if (h != hoverHandle)
    {
        hoverHandle = h;
        setMouseCursor (h >= 0 && ! locked() ? juce::MouseCursor::LeftRightResizeCursor : juce::MouseCursor::NormalCursor);
        repaint();
    }
}

void CompressorView::mouseExit (const juce::MouseEvent&)
{
    if (hoverHandle >= 0)
    {
        hoverHandle = -1;
        repaint();
    }
}

void CompressorView::mouseDown (const juce::MouseEvent& e)
{
    if (locked() || slot < 0 || e.position.x > splitX())
        return;
    activeHandle = 0;
    touchParam (0);
    beginEdit();
    mouseDrag (e);
}

void CompressorView::mouseDrag (const juce::MouseEvent& e)
{
    if (activeHandle != 0)
        return;
    edit (0, static_cast<float> (std::clamp (dbForX (e.position.x), -48.0, 0.0)));
    repaint();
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
    if (locked() || thresholdHandle().getDistanceFrom (e.position) >= kNodeHit)
        return;
    editDiscrete (0, spec (0).defaultValue);
    repaint();
}

void CompressorView::mouseWheelMove (const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel)
{
    if (locked() || e.position.x > splitX())
        return;
    const auto& rs = spec (1);
    editDiscrete (1, std::clamp (set (1) * std::exp (wheel.deltaY * 0.8f), rs.minimum, rs.maximum));
    touchParam (1);
    repaint();
}
}
