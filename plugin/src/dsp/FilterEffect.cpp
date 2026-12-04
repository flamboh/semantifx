#include "FilterEffect.h"

#include "DenormalGuard.h"
#include "DspMath.h"
#include "EffectDefaults.h"
#include "FiniteAudio.h"

#include <algorithm>
#include <cmath>

namespace semantifx::dsp
{
void FilterEffect::SvfStage::setCoefficients (double freqHz, double q, double sr) noexcept
{
    const double g = std::tan (kPi * freqHz / sr);
    k = 1.0 / q;
    a1 = 1.0 / (1.0 + g * (g + k));
    a2 = g * a1;
    a3 = g * a2;
}

double FilterEffect::SvfStage::processHighpass (double v0) noexcept
{
    const double v3 = v0 - ic2eq;
    const double v1 = a1 * ic1eq + a2 * v3;
    const double v2 = ic2eq + a2 * ic1eq + a3 * v3;
    ic1eq = 2.0 * v1 - ic1eq;
    ic2eq = 2.0 * v2 - ic2eq;
    return v0 - k * v1 - v2;
}

double FilterEffect::SvfStage::processLowpass (double v0) noexcept
{
    const double v3 = v0 - ic2eq;
    const double v1 = a1 * ic1eq + a2 * v3;
    const double v2 = ic2eq + a2 * ic1eq + a3 * v3;
    ic1eq = 2.0 * v1 - ic1eq;
    ic2eq = 2.0 * v2 - ic2eq;
    return v2;
}

FilterEffect::FilterEffect()
{
    targets = defaultsFor<parameters> ("filter");
    current = targets;
}

void FilterEffect::prepare (double newSampleRate, int)
{
    sampleRate = std::max (newSampleRate, 1.0);
    smoothCoeff = smoothingAlpha (sampleRate, 0.015);
    current = targets;
    reset();
    updateCoefficients (current);
}

void FilterEffect::reset()
{
    for (int ch = 0; ch < 2; ++ch)
    {
        hp1[static_cast<std::size_t> (ch)].reset();
        hp2[static_cast<std::size_t> (ch)].reset();
        lp1[static_cast<std::size_t> (ch)].reset();
        lp2[static_cast<std::size_t> (ch)].reset();
    }
}

void FilterEffect::setTargets (const float* values)
{
    if (values == nullptr)
        return;
    std::copy (values, values + parameters, targets.begin());
}

void FilterEffect::snapSmoothers()
{
    current = targets;
    updateCoefficients (current);
}

void FilterEffect::updateCoefficients (const std::array<float, parameters>& values) noexcept
{
    const double maxFreq = 0.46 * sampleRate;
    const double fHp = std::clamp (static_cast<double> (values[0]), 20.0, maxFreq);
    const double qHp = std::clamp (static_cast<double> (values[1]), 0.5, 4.0);
    const double lpfClamped = std::clamp (static_cast<double> (values[2]), 300.0, maxFreq);
    const double minLpf = std::min (fHp * 1.25, maxFreq);
    const double fLp = std::max (lpfClamped, minLpf);
    const double qLp = std::clamp (static_cast<double> (values[3]), 0.5, 4.0);

    for (std::size_t ch = 0; ch < 2; ++ch)
    {
        hp1[ch].setCoefficients (fHp, kButterworthQ, sampleRate);
        hp2[ch].setCoefficients (fHp, qHp, sampleRate);
        lp1[ch].setCoefficients (fLp, kButterworthQ, sampleRate);
        lp2[ch].setCoefficients (fLp, qLp, sampleRate);
    }
}

void FilterEffect::process (float* const* channels, int numChannels, int numSamples)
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
                v = hp1[c].processHighpass (v);
                v = hp2[c].processHighpass (v);
                v = lp1[c].processLowpass (v);
                v = lp2[c].processLowpass (v);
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
            v = hp1[c].processHighpass (v);
            v = hp2[c].processHighpass (v);
            v = lp1[c].processLowpass (v);
            v = lp2[c].processLowpass (v);
            data[n] = static_cast<float> (v);
        }
    }
}
}
