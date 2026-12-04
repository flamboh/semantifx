#include "FrequencyGraph.h"

#include <cmath>

namespace semantifx::ui
{
SpectrumAnalyzer::SpectrumAnalyzer()
{
    display.fill (-120.0f);
}

double SpectrumAnalyzer::pointFrequency (int index) noexcept
{
    const double t = static_cast<double> (index) / static_cast<double> (kPoints - 1);
    return 20.0 * std::pow (1000.0, t);
}

void SpectrumAnalyzer::reset() noexcept
{
    ring.fill (0.0f);
    display.fill (-120.0f);
    writePos = 0;
    freshSamples = 0;
    seenData = false;
}

void SpectrumAnalyzer::push (const float* samples, int count) noexcept
{
    if (samples == nullptr || count <= 0)
        return;
    for (int i = 0; i < count; ++i)
    {
        ring[static_cast<std::size_t> (writePos)] = samples[i];
        writePos = (writePos + 1) & (kSize - 1);
    }
    freshSamples = std::min (kSize, freshSamples + count);
    seenData = true;
}

void SpectrumAnalyzer::process (double sampleRate, double dtSeconds)
{
    const float fall = static_cast<float> (12.0 * std::max (dtSeconds, 1.0 / 120.0));
    if (freshSamples <= 0)
    {
        for (auto& d : display)
            d = std::max (-120.0f, d - fall);
        return;
    }
    freshSamples = 0;

    for (int i = 0; i < kSize; ++i)
        work[static_cast<std::size_t> (i)] = ring[static_cast<std::size_t> ((writePos + i) & (kSize - 1))];
    std::fill (work.begin() + kSize, work.end(), 0.0f);
    window.multiplyWithWindowingTable (work.data(), static_cast<std::size_t> (kSize));
    fft.performFrequencyOnlyForwardTransform (work.data(), true);

    const double sr = std::max (sampleRate, 1.0);
    const double binHz = sr / static_cast<double> (kSize);
    const double norm = static_cast<double> (kSize) * 0.25;
    const double sixth = std::pow (2.0, 1.0 / 12.0);

    const int lastBin = kSize / 2 - 1;
    auto binDb = [&] (int b)
    {
        const double m = static_cast<double> (work[static_cast<std::size_t> (std::clamp (b, 1, lastBin))]) / norm;
        return 10.0 * std::log10 (std::max (m * m, 1.0e-14));
    };

    for (int p = 0; p < kPoints; ++p)
    {
        const double fc = pointFrequency (p);
        const double span = (fc * sixth - fc / sixth) / binHz;
        double dbValue = 0.0;
        if (span < 3.0)
        {
            const double pos = std::clamp (fc / binHz, 1.0, static_cast<double> (lastBin));
            const int i1 = static_cast<int> (std::floor (pos));
            const double t = pos - static_cast<double> (i1);
            const double y0 = binDb (i1 - 1), y1 = binDb (i1), y2 = binDb (i1 + 1), y3 = binDb (i1 + 2);
            const double cr = 0.5 * ((2.0 * y1) + (-y0 + y2) * t + (2.0 * y0 - 5.0 * y1 + 4.0 * y2 - y3) * t * t
                                     + (-y0 + 3.0 * y1 - 3.0 * y2 + y3) * t * t * t);
            dbValue = std::clamp (cr, std::min (y1, y2) - 3.0, std::max (y1, y2) + 3.0);
        }
        else
        {
            const int lo = std::max (1, static_cast<int> (std::floor (fc / sixth / binHz)));
            const int hi = std::min (lastBin, std::max (lo, static_cast<int> (std::ceil (fc * sixth / binHz))));
            double power = 0.0;
            for (int b = lo; b <= hi; ++b)
            {
                const double m = static_cast<double> (work[static_cast<std::size_t> (b)]) / norm;
                power += m * m;
            }
            power /= static_cast<double> (hi - lo + 1);
            dbValue = 10.0 * std::log10 (std::max (power, 1.0e-14));
        }
        const float db = static_cast<float> (dbValue);
        auto& d = display[static_cast<std::size_t> (p)];
        d = db >= d ? db : std::max (db, d - fall);
    }
}

FrequencyGraph::FrequencyGraph (UiContext& context, int effectTypeIndex)
    : EffectView (context, effectTypeIndex)
{
    pullBuffer.resize (static_cast<std::size_t> (engine::AudioTelemetry::kFifoCapacity));
}

void FrequencyGraph::slotChanged()
{
    preAnalyzer.reset();
    postAnalyzer.reset();
}

void FrequencyGraph::liveTick (double dtSeconds)
{
    if (ctx.spectrumMode == SpectrumMode::off)
        return;
    auto& telemetry = ctx.processor.getAudioTelemetry();
    if (telemetry.getInspectedSlotIndex() != slot)
        return;
    const int maxPull = static_cast<int> (pullBuffer.size());
    const int nPre = telemetry.pullPreSamples (pullBuffer.data(), maxPull);
    preAnalyzer.push (pullBuffer.data(), nPre);
    const int nPost = telemetry.pullPostSamples (pullBuffer.data(), maxPull);
    postAnalyzer.push (pullBuffer.data(), nPost);
    preAnalyzer.process (sampleRate(), dtSeconds);
    postAnalyzer.process (sampleRate(), dtSeconds);
    if (preAnalyzer.hasData() || postAnalyzer.hasData())
        repaint (plotArea().toNearestInt());
}

juce::Rectangle<float> FrequencyGraph::plotArea() const noexcept
{
    return fullArea().reduced (1.0f).withTrimmedLeft (34.0f).withTrimmedBottom (18.0f).withTrimmedTop (8.0f).withTrimmedRight (10.0f);
}

float FrequencyGraph::xForHz (double hz) const noexcept
{
    const auto a = plotArea();
    return a.getX() + a.getWidth() * static_cast<float> (logNorm (std::clamp (hz, kMinHz, kMaxHz), kMinHz, kMaxHz));
}

double FrequencyGraph::hzForX (float x) const noexcept
{
    const auto a = plotArea();
    return logDenorm (std::clamp ((x - a.getX()) / a.getWidth(), 0.0f, 1.0f), kMinHz, kMaxHz);
}

float FrequencyGraph::yForDb (double db) const noexcept
{
    const auto a = plotArea();
    const double t = (db - dbMin) / (dbMax - dbMin);
    return a.getBottom() - a.getHeight() * static_cast<float> (t);
}

double FrequencyGraph::dbForY (float y) const noexcept
{
    const auto a = plotArea();
    const double t = (a.getBottom() - y) / a.getHeight();
    return dbMin + t * (dbMax - dbMin);
}

void FrequencyGraph::setDbRange (double minDb, double maxDb) noexcept
{
    dbMin = minDb;
    dbMax = maxDb;
}

void FrequencyGraph::paintGrid (juce::Graphics& g, double dbStep) const
{
    const auto area = fullArea();
    drawWell (g, area, 8.0f);
    const auto a = plotArea();
    const float hl = hairline (g);

    for (double decade = 10.0; decade <= 10000.0; decade *= 10.0)
    {
        for (int m = 1; m <= 9; ++m)
        {
            const double f = decade * m;
            if (f < kMinHz || f > kMaxHz)
                continue;
            const bool major = m == 1;
            g.setColour (major ? colours::gridMajor : colours::gridMinor);
            g.fillRect (juce::Rectangle<float> (snapToPixel (g, xForHz (f)) - hl * 0.5f, a.getY(), hl, a.getHeight()));
        }
    }

    for (double db = std::ceil (dbMin / dbStep) * dbStep; db <= dbMax + 1.0e-6; db += dbStep)
    {
        const bool zero = std::abs (db) < 1.0e-6;
        g.setColour (zero ? colours::gridMajor.brighter (0.3f) : colours::gridMinor);
        g.fillRect (juce::Rectangle<float> (a.getX(), snapToPixel (g, yForDb (db)) - hl * 0.5f, a.getWidth(), zero ? hl * 2.0f : hl));
        juce::String label = zero ? "0" : (db > 0.0 ? "+" : juce::String::fromUTF8 ("\xe2\x88\x92")) + juce::String (static_cast<int> (std::abs (db)));
        drawAxisLabel (g, label, { area.getX() + 2.0f, yForDb (db) - 7.0f, 28.0f, 14.0f }, juce::Justification::centredRight);
    }

    const std::array<std::pair<double, const char*>, 10> labels {{
        { 20.0, "20" }, { 50.0, "50" }, { 100.0, "100" }, { 200.0, "200" }, { 500.0, "500" },
        { 1000.0, "1k" }, { 2000.0, "2k" }, { 5000.0, "5k" }, { 10000.0, "10k" }, { 20000.0, "20k" },
    }};
    for (const auto& [f, text] : labels)
    {
        const float x = xForHz (f);
        auto r = juce::Rectangle<float> (x - 16.0f, a.getBottom() + 2.0f, 32.0f, 14.0f);
        if (f <= 20.0)
            r.setX (x - 2.0f);
        else if (f >= 20000.0)
            r.setX (x - 30.0f);
        drawAxisLabel (g, text, r, f <= 20.0 ? juce::Justification::centredLeft
                                              : (f >= 20000.0 ? juce::Justification::centredRight : juce::Justification::centred));
    }
}

void FrequencyGraph::paintSpectrum (juce::Graphics& g) const
{
    if (ctx.spectrumMode == SpectrumMode::off)
        return;
    const auto a = plotArea();
    constexpr double kFloorDb = -96.0;
    constexpr double kTopDb = 0.0;
    auto yFor = [&] (float db)
    {
        const double t = (static_cast<double> (db) - kFloorDb) / (kTopDb - kFloorDb);
        return a.getBottom() - a.getHeight() * static_cast<float> (std::clamp (t, 0.0, 1.0));
    };

    auto build = [&] (const SpectrumAnalyzer& an, bool closed)
    {
        juce::Path p;
        const auto& lv = an.levelsDb();
        juce::Point<float> prev;
        for (int i = 0; i < SpectrumAnalyzer::kPoints; ++i)
        {
            const juce::Point<float> pt { xForHz (SpectrumAnalyzer::pointFrequency (i)), yFor (lv[static_cast<std::size_t> (i)]) };
            if (i == 0)
            {
                if (closed)
                {
                    p.startNewSubPath (pt.x, a.getBottom());
                    p.lineTo (pt);
                }
                else
                {
                    p.startNewSubPath (pt);
                }
            }
            else
            {
                const auto mid = (prev + pt) * 0.5f;
                p.quadraticTo (prev, mid);
                if (i == SpectrumAnalyzer::kPoints - 1)
                    p.lineTo (pt);
            }
            prev = pt;
        }
        if (closed)
        {
            p.lineTo (a.getRight(), a.getBottom());
            p.closeSubPath();
        }
        return p;
    };

    g.saveState();
    g.reduceClipRegion (a.toNearestInt());
    if (ctx.spectrumMode == SpectrumMode::prePost && preAnalyzer.hasData())
    {
        g.setColour (juce::Colours::white.withAlpha (0.06f));
        g.fillPath (build (preAnalyzer, true));
    }
    if (postAnalyzer.hasData())
    {
        g.setColour (identity().withAlpha (0.55f));
        g.strokePath (build (postAnalyzer, false), juce::PathStrokeType (1.0f));
    }
    g.restoreState();
}

juce::Path FrequencyGraph::buildCurve (const std::function<double (double)>& magnitudeDb, int points) const
{
    juce::Path p;
    const auto a = plotArea();
    for (int i = 0; i < points; ++i)
    {
        const double t = static_cast<double> (i) / static_cast<double> (points - 1);
        const double f = logDenorm (t, kMinHz, kMaxHz);
        const double db = std::clamp (magnitudeDb (f), dbMin - 6.0, dbMax + 6.0);
        const float x = a.getX() + a.getWidth() * static_cast<float> (t);
        const float y = yForDb (db);
        if (i == 0)
            p.startNewSubPath (x, y);
        else
            p.lineTo (x, y);
    }
    return p;
}

juce::Path FrequencyGraph::closeToBaseline (const juce::Path& curve, float baselineY) const
{
    juce::Path p (curve);
    const auto b = curve.getBounds();
    p.lineTo (b.getRight(), baselineY);
    p.lineTo (b.getX(), baselineY);
    p.closeSubPath();
    return p;
}
}
