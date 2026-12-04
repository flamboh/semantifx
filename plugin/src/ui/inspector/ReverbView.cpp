#include "ReverbView.h"

#include "../../dsp/ResponseMath.h"

#include <cmath>

namespace semantifx::ui
{
namespace
{
namespace response = semantifx::dsp::response;

constexpr int kPredelayIdx = 0;
constexpr int kSizeIdx = 1;
constexpr int kDecayIdx = 2;
constexpr int kDampingIdx = 3;
constexpr int kWidthIdx = 4;

constexpr double kMaxSeconds = 5.0;
constexpr double kMinDb = -66.0;
constexpr double kMaxDb = 0.0;
constexpr float kMaxHalfSpread = 1.33f;

double ampToDb (double a) noexcept
{
    return a > 1.0e-6 ? std::max (kMinDb - 6.0, 20.0 * std::log10 (a)) : kMinDb - 6.0;
}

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

ReverbView::ReverbView (UiContext& context)
    : EffectView (context, 6)
{
}

juce::Rectangle<float> ReverbView::energyArea() const noexcept
{
    return mainArea().withTrimmedLeft (34.0f).withTrimmedRight (16.0f).withTrimmedTop (28.0f).withTrimmedBottom (22.0f);
}

float ReverbView::xForSeconds (double s) const noexcept
{
    const auto a = energyArea();
    return a.getX() + a.getWidth() * static_cast<float> (std::sqrt (std::clamp (s, 0.0, kMaxSeconds) / kMaxSeconds));
}

double ReverbView::secondsForX (float x) const noexcept
{
    const auto a = energyArea();
    const double t = static_cast<double> (std::clamp ((x - a.getX()) / std::max (1.0f, a.getWidth()), 0.0f, 1.0f));
    return t * t * kMaxSeconds;
}

float ReverbView::yForDb (double db) const noexcept
{
    const auto a = energyArea();
    const double t = (std::clamp (db, kMinDb - 6.0, kMaxDb) - kMinDb) / (kMaxDb - kMinDb);
    return a.getBottom() - a.getHeight() * static_cast<float> (t);
}

ReverbView::Geometry ReverbView::buildGeometry (const float* params) const
{
    Geometry geo;
    if (params == nullptr || energyArea().isEmpty())
        return geo;

    const double pd = static_cast<double> (params[kPredelayIdx]);
    const double sz = static_cast<double> (params[kSizeIdx]);
    const double dec = static_cast<double> (params[kDecayIdx]);
    const double damp = static_cast<double> (params[kDampingIdx]);
    const double wid = static_cast<double> (params[kWidthIdx]);
    geo.predelayMs = pd;

    const auto t60 = response::reverbBandT60s (dec, damp);
    for (std::size_t k = 0; k < geo.t60s.size(); ++k)
        geo.t60s[k] = t60[k];

    constexpr double kEarlyDur = 0.25;
    constexpr int kEarlyPts = 120;
    constexpr int kLatePts = 420;
    std::array<std::vector<float>, dsp::kReverbBandCount> early;
    std::array<std::vector<float>, dsp::kReverbBandCount> late;
    response::reverbBandDecayEnvelopes (pd, sz, dec, damp, wid, kEarlyDur, kEarlyPts, early);
    response::reverbBandDecayEnvelopes (pd, sz, dec, damp, wid, kMaxSeconds, kLatePts, late);

    std::vector<double> times;
    std::vector<std::array<float, dsp::kReverbBandCount>> values;
    for (int i = 0; i < kEarlyPts; ++i)
    {
        times.push_back (kEarlyDur * static_cast<double> (i) / static_cast<double> (kEarlyPts - 1));
        std::array<float, dsp::kReverbBandCount> v {};
        for (std::size_t k = 0; k < dsp::kReverbBandCount; ++k)
            v[k] = early[k][static_cast<std::size_t> (i)];
        values.push_back (v);
    }
    for (int i = 0; i < kLatePts; ++i)
    {
        const double t = kMaxSeconds * static_cast<double> (i) / static_cast<double> (kLatePts - 1);
        if (t <= kEarlyDur)
            continue;
        times.push_back (t);
        std::array<float, dsp::kReverbBandCount> v {};
        for (std::size_t k = 0; k < dsp::kReverbBandCount; ++k)
            v[k] = late[k][static_cast<std::size_t> (i)];
        values.push_back (v);
    }

    const auto a = energyArea();
    const std::size_t lastBand = dsp::kReverbBandCount - 1;
    for (std::size_t i = 0; i < times.size(); ++i)
    {
        const float x = xForSeconds (times[i]);
        const auto& v = values[i];
        const float yLow = yForDb (ampToDb (static_cast<double> (v[0])));
        const float yHigh = yForDb (ampToDb (static_cast<double> (v[lastBand])));
        double power = 0.0;
        for (const float e : v)
            power += static_cast<double> (e) * static_cast<double> (e);
        power /= static_cast<double> (dsp::kReverbBandCount);
        const float yBroad = yForDb (power > 1.0e-12 ? 10.0 * std::log10 (power) : kMinDb - 6.0);
        if (i == 0)
        {
            geo.lowBand.startNewSubPath (x, yLow);
            geo.highBand.startNewSubPath (x, yHigh);
            geo.broadband.startNewSubPath (x, yBroad);
        }
        else
        {
            geo.lowBand.lineTo (x, yLow);
            geo.highBand.lineTo (x, yHigh);
            geo.broadband.lineTo (x, yBroad);
        }
    }

    geo.fan = geo.lowBand;
    for (std::size_t i = times.size(); i-- > 0;)
        geo.fan.lineTo (xForSeconds (times[i]), yForDb (ampToDb (static_cast<double> (values[i][lastBand]))));
    geo.fan.closeSubPath();

    geo.broadbandFill = geo.broadband;
    geo.broadbandFill.lineTo (a.getRight(), a.getBottom() + 8.0f);
    geo.broadbandFill.lineTo (a.getX(), a.getBottom() + 8.0f);
    geo.broadbandFill.closeSubPath();

    const auto ers = response::reverbEarlyReflections (pd, sz, damp, wid);
    const double erSpan = (0.008 + 0.072 * std::clamp (sz, 0.1, 1.0)) * 1000.0;
    for (std::size_t i = 0; i < ers.size() && i < geo.stemTops.size(); ++i)
    {
        const auto& er = ers[i];
        const double gain = 0.5 * (std::abs (static_cast<double> (er.gainLeft)) + std::abs (static_cast<double> (er.gainRight)));
        const double db = ampToDb (gain);
        geo.stemTops[i] = { xForSeconds (static_cast<double> (er.timeMs) * 0.001), yForDb (db) };
        geo.erPan[i] = er.pan;
        geo.erTimeNorm[i] = static_cast<float> (std::clamp ((static_cast<double> (er.timeMs) - pd) / std::max (1.0, erSpan), 0.0, 1.0));
        geo.erGainDb[i] = static_cast<float> (db);
    }
    geo.valid = true;
    return geo;
}

void ReverbView::recompute()
{
    const float* params = ctx.slotParams (slot);
    setGeo = buildGeometry (params);
    const auto heard = ctx.effectiveParams (slot);
    heardDiffers = params != nullptr && paramsDiffer (params, heard.data(), 5);
    heardGeo = heardDiffers ? buildGeometry (heard.data()) : Geometry {};
    ghostGeo = ghostActive() && paramsDiffer (params, ctx.committedParams (slot), 5)
                   ? buildGeometry (ctx.committedParams (slot))
                   : Geometry {};
}

void ReverbView::refreshFromState()
{
    recompute();
    repaint();
}

void ReverbView::resized()
{
    recompute();
}

juce::Point<float> ReverbView::listenerPoint() const noexcept
{
    const auto s = sideArea();
    return { s.getCentreX(), s.getBottom() - 42.0f };
}

float ReverbView::maxArcRadius() const noexcept
{
    const auto s = sideArea();
    return std::max (20.0f, std::min (s.getHeight() - 84.0f, s.getWidth() * 0.5f - 42.0f));
}

float ReverbView::arcRadiusFor (float size) const noexcept
{
    return (0.3f + 0.7f * std::clamp (size, 0.0f, 1.0f)) * maxArcRadius();
}

float ReverbView::roomHalfWidthFor (float size) const noexcept
{
    return arcRadiusFor (size) * 1.15f + 10.0f;
}

float ReverbView::spreadFor (float width) const noexcept
{
    return std::clamp (width, 0.0f, 1.0f) * kMaxHalfSpread;
}

juce::Point<float> ReverbView::handlePosition (int id) const noexcept
{
    const auto a = energyArea();
    switch (id)
    {
        case handlePredelay:
            return { xForSeconds (static_cast<double> (set (kPredelayIdx)) * 0.001), a.getY() + 12.0f };
        case handleDecay:
            return { xForSeconds (setGeo.predelayMs * 0.001 + static_cast<double> (setGeo.t60s[0])), yForDb (-60.0) };
        case handleDamping:
            return { xForSeconds (setGeo.predelayMs * 0.001 + static_cast<double> (setGeo.t60s[7])), yForDb (-60.0) - 24.0f };
        case handleSize:
        {
            const auto lp = listenerPoint();
            const float sz = set (kSizeIdx);
            const float r = arcRadiusFor (sz);
            const float top = lp.y - r * 1.2f - 10.0f;
            return { lp.x + roomHalfWidthFor (sz) - 12.0f, 0.5f * (top + lp.y + 16.0f) };
        }
        case handleWidth:
        {
            const auto lp = listenerPoint();
            const float r = arcRadiusFor (set (kSizeIdx));
            const float half = spreadFor (set (kWidthIdx));
            return { lp.x + r * std::sin (half), lp.y - r * std::cos (half) };
        }
        default:
            return {};
    }
}

int ReverbView::paramForHandle (int id) const noexcept
{
    switch (id)
    {
        case handlePredelay: return kPredelayIdx;
        case handleDecay: return kDecayIdx;
        case handleDamping: return kDampingIdx;
        case handleSize: return kSizeIdx;
        case handleWidth: return kWidthIdx;
        default: return -1;
    }
}

int ReverbView::hitHandle (juce::Point<float> p) const noexcept
{
    if (slot < 0 || ! setGeo.valid)
        return -1;
    int best = -1;
    float bestDist = kHandleHit;
    for (const int id : { handleDamping, handleDecay, handlePredelay, handleWidth, handleSize })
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
        const auto w = handlePosition (handleWidth);
        const auto lp = listenerPoint();
        const juce::Point<float> mirrored { 2.0f * lp.x - w.x, w.y };
        if (mirrored.getDistanceFrom (p) <= kHandleHit)
            return handleWidth;
        const auto a = energyArea();
        const float px = handlePosition (handlePredelay).x;
        if (std::abs (p.x - px) < 5.0f && p.y >= a.getY() && p.y <= a.getBottom())
            return handlePredelay;
    }
    return best;
}

juce::String ReverbView::handleReadout (int id) const
{
    switch (id)
    {
        case handlePredelay: return "Pre-delay " + format::ms (static_cast<double> (set (kPredelayIdx)));
        case handleDecay: return "Decay " + format::seconds (static_cast<double> (set (kDecayIdx)));
        case handleDamping:
            return "Damping " + format::percent (static_cast<double> (set (kDampingIdx))) + juce::String::fromUTF8 (" \xc2\xb7 Hi ")
                 + format::seconds (static_cast<double> (setGeo.t60s[7]));
        case handleSize: return "Size " + format::percent (static_cast<double> (set (kSizeIdx)));
        case handleWidth: return "Width " + format::percent (static_cast<double> (set (kWidthIdx)));
        default: return {};
    }
}

void ReverbView::paint (juce::Graphics& g)
{
    paintEnergy (g);
    paintWidthField (g);
}

void ReverbView::paintEnergy (juce::Graphics& g)
{
    const auto main = mainArea();
    drawWell (g, main, 8.0f);
    const auto a = energyArea();
    const float hl = hairline (g);
    const auto colour = identity();

    for (const double db : { 0.0, -20.0, -40.0, -60.0 })
    {
        g.setColour (db > -1.0 || db < -59.0 ? colours::gridMajor : colours::gridMinor);
        g.fillRect (juce::Rectangle<float> (a.getX(), snapToPixel (g, yForDb (db)) - hl * 0.5f, a.getWidth(), hl));
        const juce::String label = db > -1.0 ? juce::String ("0") : juce::String::fromUTF8 ("\xe2\x88\x92") + juce::String (static_cast<int> (-db));
        drawAxisLabel (g, label, { main.getX() + 2.0f, yForDb (db) - 7.0f, 28.0f, 14.0f }, juce::Justification::centredRight);
    }

    const std::array<std::pair<double, const char*>, 8> ticks {{
        { 0.0, "0" }, { 0.05, "50 ms" }, { 0.2, "200 ms" }, { 0.5, "0.5 s" },
        { 1.0, "1 s" }, { 2.0, "2 s" }, { 3.0, "3 s" }, { 5.0, "5 s" },
    }};
    for (const auto& [s, text] : ticks)
    {
        const float x = snapToPixel (g, xForSeconds (s));
        g.setColour (s < 1.0e-6 ? colours::gridMajor : colours::gridMinor);
        g.fillRect (juce::Rectangle<float> (x - hl * 0.5f, a.getY(), hl, a.getHeight()));
        auto r = juce::Rectangle<float> (x - 24.0f, a.getBottom() + 4.0f, 48.0f, 14.0f);
        auto just = juce::Justification::centred;
        if (s < 1.0e-6)
        {
            r.setX (x - 2.0f);
            just = juce::Justification::centredLeft;
        }
        else if (s > 4.9)
        {
            r.setX (x - 46.0f);
            just = juce::Justification::centredRight;
        }
        drawAxisLabel (g, text, r, just);
    }

    if (setGeo.valid)
    {
        const float pdX = xForSeconds (setGeo.predelayMs * 0.001);
        g.setColour (colours::raised.withAlpha (0.55f));
        g.fillRect (juce::Rectangle<float> (a.getX(), a.getY(), std::max (0.0f, pdX - a.getX()), a.getHeight()));

        g.saveState();
        g.reduceClipRegion (a.toNearestInt());

        juce::ColourGradient grad (colour.withAlpha (0.34f), pdX, a.getY(),
                                   colour.withAlpha (0.05f), a.getRight(), a.getBottom(), false);
        g.setGradientFill (grad);
        g.fillPath (setGeo.fan);

        g.setColour (colour.withAlpha (0.55f));
        g.strokePath (setGeo.lowBand, juce::PathStrokeType (1.0f));
        g.setColour (colour.withAlpha (0.35f));
        g.strokePath (setGeo.highBand, juce::PathStrokeType (1.0f));

        for (const auto& top : setGeo.stemTops)
        {
            g.setColour (colour.withAlpha (0.85f));
            g.fillRect (juce::Rectangle<float> (top.x - 0.75f, top.y, 1.5f, std::max (0.0f, yForDb (-60.0) - top.y)));
            g.fillEllipse (juce::Rectangle<float> (3.0f, 3.0f).withCentre (top));
        }

        const bool showHeard = amountReduced() && heardGeo.valid;
        drawCurveLayers (g, setGeo.broadband, showHeard ? &heardGeo.broadbandFill : nullptr,
                         ghostGeo.valid ? &ghostGeo.broadband : nullptr, colour.brighter (0.25f), showHeard);
        g.restoreState();

        g.setColour (colour.withAlpha (0.7f));
        g.fillRect (juce::Rectangle<float> (pdX - 0.75f, a.getY(), 1.5f, a.getHeight()));
        {
            float lo = a.getX();
            float hi = pdX - 3.0f;
            if (ghostGeo.valid)
            {
                const float gx = xForSeconds (ghostGeo.predelayMs * 0.001);
                if (gx > lo + 4.0f && gx < hi - 4.0f)
                {
                    if (gx - lo >= hi - gx)
                        hi = gx - 4.0f;
                    else
                        lo = gx + 4.0f;
                }
            }
            const auto f = fonts::mono (10.0f, fonts::Weight::medium);
            const float lw = fonts::textWidth (f, "PRE") + 8.0f;
            if (hi - lo >= lw)
            {
                const auto pill = juce::Rectangle<float> (lw, 14.0f).withCentre ({ 0.5f * (lo + hi), a.getBottom() - 12.0f });
                g.setColour (colours::well.withAlpha (0.9f));
                g.fillRoundedRectangle (pill, 4.0f);
                drawText (g, "PRE", pill, f, colours::textTertiary, juce::Justification::centred);
            }
            else
            {
                drawAxisLabel (g, "PRE", { pdX + 4.0f, a.getBottom() - 16.0f, 28.0f, 14.0f }, juce::Justification::centredLeft);
            }
        }

        const auto dampPos = handlePosition (handleDamping);
        g.setColour (colour.withAlpha (0.45f));
        g.fillRect (juce::Rectangle<float> (dampPos.x - 0.5f, dampPos.y, 1.0f, yForDb (-60.0) - dampPos.y));

        for (const int id : { handlePredelay, handleDecay, handleDamping })
            drawHandle (g, handlePosition (id), id == handleDamping ? colour.withAlpha (0.8f).darker (0.15f) : colour,
                        id == handleDamping, id == activeHandle || id == hoverHandle);

        const juce::String summary = "PRE " + format::ms (setGeo.predelayMs) + juce::String::fromUTF8 ("  \xc2\xb7  RT60 ")
                                   + format::seconds (static_cast<double> (setGeo.t60s[0]))
                                   + juce::String::fromUTF8 ("  \xc2\xb7  HI ") + format::seconds (static_cast<double> (setGeo.t60s[7]));
        drawText (g, summary, { main.getRight() - 320.0f, main.getY() + 6.0f, 308.0f, 16.0f },
                  fonts::mono (12.0f, fonts::Weight::medium), colours::textSecondary, juce::Justification::centredRight);
        drawCaps (g, "Energy / time", { main.getX() + 12.0f, main.getY() + 6.0f, 160.0f, 16.0f }, colours::textTertiary);
    }

    const int shown = activeHandle >= 0 ? activeHandle : hoverHandle;
    if (shown == handlePredelay || shown == handleDecay || shown == handleDamping)
        drawReadout (g, handleReadout (shown), handlePosition (shown), main);

    drawLockedVeil (g, main);
}

void ReverbView::paintWidthField (juce::Graphics& g)
{
    const auto side = sideArea();
    drawWell (g, side, 8.0f);
    const auto colour = identity();
    drawCaps (g, "Width field", { side.getX() + 14.0f, side.getY() + 8.0f, 160.0f, 16.0f }, colours::textSecondary);
    if (slot < 0)
        return;

    const auto lp = listenerPoint();
    auto drawField = [&] (float sz, float wid, bool ghostStyle)
    {
        const float r = arcRadiusFor (sz);
        const float halfW = roomHalfWidthFor (sz);
        const float top = lp.y - r * 1.2f - 10.0f;
        const auto room = juce::Rectangle<float> (lp.x - halfW, top, 2.0f * halfW, lp.y + 16.0f - top);
        const float half = spreadFor (wid);
        juce::Path arc;
        if (half > 0.01f)
            arc.addCentredArc (lp.x, lp.y, r, r, 0.0f, -half, half, true);
        juce::Path roomPath;
        roomPath.addRoundedRectangle (room, 10.0f);
        if (ghostStyle)
        {
            g.setColour (colour.withAlpha (0.55f));
            drawDashedPath (g, roomPath, 1.0f, 4.0f, 4.0f);
            if (! arc.isEmpty())
                drawDashedPath (g, arc, 1.5f, 5.0f, 4.0f);
            return;
        }
        g.setColour (colours::raised.withAlpha (0.5f));
        g.fillPath (roomPath);
        g.setColour (colours::lineStrong);
        g.strokePath (roomPath, juce::PathStrokeType (1.0f));

        juce::Path wedge;
        wedge.startNewSubPath (lp);
        if (half > 0.01f)
            wedge.addCentredArc (lp.x, lp.y, r, r, 0.0f, -half, half, false);
        else
            wedge.lineTo (lp.x, lp.y - r);
        wedge.closeSubPath();
        g.setColour (colour.withAlpha (0.12f));
        g.fillPath (wedge);
        g.setColour (colour);
        if (! arc.isEmpty())
            g.strokePath (arc, juce::PathStrokeType (2.0f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
        else
            g.fillEllipse (juce::Rectangle<float> (5.0f, 5.0f).withCentre ({ lp.x, lp.y - r }));

        for (std::size_t i = 0; i < setGeo.erPan.size(); ++i)
        {
            const float ang = setGeo.erPan[i] * kMaxHalfSpread;
            const float dist = r * (0.55f + 0.6f * setGeo.erTimeNorm[i]);
            const juce::Point<float> pt { lp.x + dist * std::sin (ang), lp.y - dist * std::cos (ang) };
            if (! room.contains (pt))
                continue;
            const float alpha = std::clamp (0.25f + (setGeo.erGainDb[i] + 40.0f) / 40.0f, 0.2f, 0.9f);
            g.setColour (colour.withAlpha (alpha));
            g.fillEllipse (juce::Rectangle<float> (3.0f, 3.0f).withCentre (pt));
        }
    };

    if (ghostActive())
    {
        if (const auto gs = ghost (kSizeIdx))
            if (const auto gw = ghost (kWidthIdx))
                if (std::abs (*gs - set (kSizeIdx)) > 1.0e-5f || std::abs (*gw - set (kWidthIdx)) > 1.0e-5f)
                    drawField (*gs, *gw, true);
    }
    drawField (set (kSizeIdx), set (kWidthIdx), false);

    g.setColour (colours::textPrimary);
    g.fillEllipse (juce::Rectangle<float> (8.0f, 8.0f).withCentre (lp));
    g.setColour (colours::well);
    g.drawEllipse (juce::Rectangle<float> (8.0f, 8.0f).withCentre (lp), 1.0f);

    const auto wPos = handlePosition (handleWidth);
    const juce::Point<float> wMirror { 2.0f * lp.x - wPos.x, wPos.y };
    const bool widthHot = activeHandle == handleWidth || hoverHandle == handleWidth;
    drawHandle (g, wPos, colour, false, widthHot, 12.0f);
    if (wMirror.getDistanceFrom (wPos) > 2.0f)
        drawHandle (g, wMirror, colour, false, widthHot, 12.0f);
    drawHandle (g, handlePosition (handleSize), colours::textSecondary, true,
                activeHandle == handleSize || hoverHandle == handleSize, 12.0f);

    auto footer = juce::Rectangle<float> (side.getX() + 14.0f, side.getBottom() - 20.0f, side.getWidth() - 28.0f, 14.0f);
    drawText (g, "SIZE " + format::percent (static_cast<double> (set (kSizeIdx))), footer,
              fonts::mono (11.0f), colours::textTertiary, juce::Justification::centredLeft);
    drawText (g, "WIDTH " + format::percent (static_cast<double> (set (kWidthIdx))), footer,
              fonts::mono (11.0f), colours::textTertiary, juce::Justification::centredRight);

    const int shown = activeHandle >= 0 ? activeHandle : hoverHandle;
    if (shown == handleSize || shown == handleWidth)
        drawReadout (g, handleReadout (shown), handlePosition (shown), side);

    drawLockedVeil (g, side);
}

void ReverbView::mouseMove (const juce::MouseEvent& e)
{
    const int h = hitHandle (e.position);
    if (h != hoverHandle)
    {
        hoverHandle = h;
        setMouseCursor (h < 0 || locked() ? juce::MouseCursor::NormalCursor
                        : (h == handleWidth ? juce::MouseCursor::DraggingHandCursor
                                            : juce::MouseCursor::LeftRightResizeCursor));
        repaint();
    }
}

void ReverbView::mouseExit (const juce::MouseEvent&)
{
    if (hoverHandle >= 0)
    {
        hoverHandle = -1;
        repaint();
    }
}

void ReverbView::mouseDown (const juce::MouseEvent& e)
{
    if (locked() || slot < 0 || e.mods.isPopupMenu())
        return;
    const int h = hitHandle (e.position);
    if (h < 0)
        return;
    activeHandle = h;
    dragPoint = handlePosition (h);
    if (h == handleWidth && e.position.x < listenerPoint().x)
        dragPoint.x = 2.0f * listenerPoint().x - dragPoint.x;
    lastDragPos = e.position;
    beginEdit();
    repaint();
}

void ReverbView::mouseDrag (const juce::MouseEvent& e)
{
    if (activeHandle < 0 || slot < 0)
        return;
    const float fine = e.mods.isShiftDown() ? 0.1f : 1.0f;
    auto delta = (e.position - lastDragPos) * fine;
    lastDragPos = e.position;
    const auto lp = listenerPoint();
    if (activeHandle == handleWidth && e.position.x < lp.x)
        delta.x = -delta.x;
    dragPoint += delta;
    const int p = paramForHandle (activeHandle);
    const auto& s = spec (p);
    float v = set (p);

    switch (activeHandle)
    {
        case handlePredelay:
            v = static_cast<float> (secondsForX (dragPoint.x) * 1000.0);
            break;
        case handleDecay:
            v = static_cast<float> (secondsForX (dragPoint.x) - static_cast<double> (set (kPredelayIdx)) * 0.001);
            break;
        case handleDamping:
        {
            const double decay = static_cast<double> (set (kDecayIdx));
            const double target = std::max (0.05, secondsForX (dragPoint.x) - static_cast<double> (set (kPredelayIdx)) * 0.001);
            v = static_cast<float> (-std::log (std::min (1.0, target / std::max (decay, 0.05))) / 2.4);
            break;
        }
        case handleSize:
        {
            const float halfW = dragPoint.x - lp.x;
            const float r = (halfW - 10.0f) / 1.15f;
            v = (r / maxArcRadius() - 0.3f) / 0.7f;
            break;
        }
        case handleWidth:
        {
            const float ang = std::atan2 (std::abs (dragPoint.x - lp.x), lp.y - dragPoint.y);
            v = ang / kMaxHalfSpread;
            break;
        }
        default:
            break;
    }
    edit (p, std::clamp (v, s.minimum, s.maximum));
}

void ReverbView::mouseUp (const juce::MouseEvent&)
{
    if (activeHandle < 0)
        return;
    activeHandle = -1;
    endEdit();
    repaint();
}

void ReverbView::mouseDoubleClick (const juce::MouseEvent& e)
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
