#include "EqEffect.h"

#include "DenormalGuard.h"
#include "DspMath.h"
#include "EffectDefaults.h"
#include "FiniteAudio.h"

#include <algorithm>
#include <cmath>

namespace semantifx::dsp
{
namespace
{
struct BandLimits
{
    double minFreq;
    double maxFreq;
    double minQ;
    double maxQ;
};

constexpr std::array<BandLimits, 6> kBandLimits {{
    { 20.0, 1000.0, 0.4, 2.0 },
    { 60.0, 1500.0, 0.4, 6.0 },
    { 250.0, 4000.0, 0.4, 6.0 },
    { 1000.0, 8000.0, 0.4, 6.0 },
    { 3000.0, 16000.0, 0.4, 6.0 },
    { 2000.0, 18000.0, 0.4, 2.0 },
}};
}

EqEffect::Coefficients EqEffect::makePeaking (double sr, double freq, double q, double gainDb) noexcept
{
    const double amp = std::pow (10.0, gainDb / 40.0);
    const double w0 = kTwoPi * freq / sr;
    const double cosW0 = std::cos (w0);
    const double sinW0 = std::sin (w0);
    const double alpha = sinW0 / (2.0 * q);
    const double a0 = 1.0 + alpha / amp;
    return {
        (1.0 + alpha * amp) / a0,
        (-2.0 * cosW0) / a0,
        (1.0 - alpha * amp) / a0,
        (-2.0 * cosW0) / a0,
        (1.0 - alpha / amp) / a0
    };
}

EqEffect::Coefficients EqEffect::makeLowShelf (double sr, double freq, double q, double gainDb) noexcept
{
    const double amp = std::pow (10.0, gainDb / 40.0);
    const double w0 = kTwoPi * freq / sr;
    const double cosW0 = std::cos (w0);
    const double sinW0 = std::sin (w0);
    const double alpha = sinW0 / (2.0 * q);
    const double beta = 2.0 * std::sqrt (amp) * alpha;
    const double ap1 = amp + 1.0;
    const double am1 = amp - 1.0;
    const double a0 = ap1 + am1 * cosW0 + beta;
    return {
        amp * (ap1 - am1 * cosW0 + beta) / a0,
        2.0 * amp * (am1 - ap1 * cosW0) / a0,
        amp * (ap1 - am1 * cosW0 - beta) / a0,
        -2.0 * (am1 + ap1 * cosW0) / a0,
        (ap1 + am1 * cosW0 - beta) / a0
    };
}

EqEffect::Coefficients EqEffect::makeHighShelf (double sr, double freq, double q, double gainDb) noexcept
{
    const double amp = std::pow (10.0, gainDb / 40.0);
    const double w0 = kTwoPi * freq / sr;
    const double cosW0 = std::cos (w0);
    const double sinW0 = std::sin (w0);
    const double alpha = sinW0 / (2.0 * q);
    const double beta = 2.0 * std::sqrt (amp) * alpha;
    const double ap1 = amp + 1.0;
    const double am1 = amp - 1.0;
    const double a0 = ap1 - am1 * cosW0 + beta;
    return {
        amp * (ap1 + am1 * cosW0 + beta) / a0,
        -2.0 * amp * (am1 + ap1 * cosW0) / a0,
        amp * (ap1 + am1 * cosW0 - beta) / a0,
        2.0 * (am1 - ap1 * cosW0) / a0,
        (ap1 - am1 * cosW0 - beta) / a0
    };
}

EqEffect::EqEffect()
{
    targets = defaultsFor<parameters> ("eq");
    current = targets;
}

void EqEffect::prepare (double newSampleRate, int)
{
    sampleRate = std::max (newSampleRate, 1.0);
    smoothCoeff = smoothingAlpha (sampleRate, 0.015);
    current = targets;
    reset();
    updateCoefficients (current);
}

void EqEffect::reset()
{
    for (auto& bank : filters)
        for (auto& filter : bank)
            filter.reset();
}

void EqEffect::setTargets (const float* values)
{
    if (values == nullptr)
        return;
    std::copy (values, values + parameters, targets.begin());
}

void EqEffect::snapSmoothers()
{
    current = targets;
    updateCoefficients (current);
}

void EqEffect::updateCoefficients (const std::array<float, parameters>& values) noexcept
{
    const double maxNyquist = 0.46 * sampleRate;
    for (std::size_t band = 0; band < 6; ++band)
    {
        const auto offset = band * 3;
        const auto& lim = kBandLimits[band];
        const double gain = std::clamp (static_cast<double> (values[offset]), -18.0, 18.0);
        const double maxF = std::min (lim.maxFreq, maxNyquist);
        const double freq = std::clamp (static_cast<double> (values[offset + 1]), lim.minFreq, maxF);
        const double q = std::clamp (static_cast<double> (values[offset + 2]), lim.minQ, lim.maxQ);

        const Coefficients coeff = (band == 0)
            ? makeLowShelf (sampleRate, freq, q, gain)
            : (band == 5 ? makeHighShelf (sampleRate, freq, q, gain)
                         : makePeaking (sampleRate, freq, q, gain));

        filters[band][0].setCoefficients (coeff);
        filters[band][1].setCoefficients (coeff);
    }
}

void EqEffect::process (float* const* channels, int numChannels, int numSamples)
{
    DenormalGuard denormalGuard;
    const int channelCount = std::clamp (numChannels, 0, 2);
    sanitizeAudio (channels, channelCount, numSamples);
    if (channelCount == 0 || numSamples <= 0)
        return;

    const bool smoothing = needsSmoothing (current, targets);
    if (! smoothing)
    {
        for (int ch = 0; ch < channelCount; ++ch)
        {
            float* data = channels[ch];
            if (data == nullptr)
                continue;
            const auto c = static_cast<std::size_t> (ch);
            for (int n = 0; n < numSamples; ++n)
            {
                double v = static_cast<double> (data[n]);
                for (std::size_t band = 0; band < 6; ++band)
                    v = filters[band][c].process (v);
                data[n] = static_cast<float> (v);
            }
        }
        return;
    }

    for (int n = 0; n < numSamples; ++n)
    {
        if (smoothStep (current, targets, smoothCoeff))
            updateCoefficients (current);

        for (int ch = 0; ch < channelCount; ++ch)
        {
            float* data = channels[ch];
            if (data == nullptr)
                continue;
            const auto c = static_cast<std::size_t> (ch);
            double v = static_cast<double> (data[n]);
            for (std::size_t band = 0; band < 6; ++band)
                v = filters[band][c].process (v);
            data[n] = static_cast<float> (v);
        }
    }
}
}
