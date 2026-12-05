#include "ResonatorEffect.h"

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
inline constexpr std::array<double, 4> kStringRatios {{ 1.0, 2.0, 3.0, 4.0 }};
inline constexpr std::array<double, 4> kFormantRatios {{ 1.0, 2.35, 3.85, 5.10 }};
inline constexpr std::array<double, 4> kBellRatios {{ 1.0, 2.756, 5.404, 8.933 }};
inline constexpr std::array<double, 4> kModeSigns {{ -1.0, 1.0, -1.0, 1.0 }};
}

void ResonatorEffect::BandpassBiquad::setBandpass (double freqHz, double q, double sr) noexcept
{
    const double w0 = kTwoPi * freqHz / sr;
    const double cosW0 = std::cos (w0);
    const double sinW0 = std::sin (w0);
    const double alpha = sinW0 / (2.0 * q);
    const double invA0 = 1.0 / (1.0 + alpha);
    b0 = alpha * invA0;
    b2 = -b0;
    a1 = (-2.0 * cosW0) * invA0;
    a2 = (1.0 - alpha) * invA0;
}

double ResonatorEffect::BandpassBiquad::process (double x) noexcept
{
    const double y = b0 * x + s1;
    s1 = -a1 * y + s2;
    s2 = b2 * x - a2 * y;
    return y;
}

ResonatorEffect::ResonatorEffect()
{
    targets = defaultsFor<parameters> ("resonator");
    current = targets;
}

void ResonatorEffect::prepare (double newSampleRate, int)
{
    sampleRate = std::max (newSampleRate, 1.0);
    smoothCoeff = smoothingAlpha (sampleRate, 0.015);
    current = targets;
    reset();
    updateCoefficients (current);
}

void ResonatorEffect::reset()
{
    for (auto& chModes : modes)
        for (auto& m : chModes)
            m.reset();
}

void ResonatorEffect::setTargets (const float* values)
{
    if (values == nullptr)
        return;
    std::copy (values, values + parameters, targets.begin());
}

void ResonatorEffect::snapSmoothers()
{
    current = targets;
    updateCoefficients (current);
}

void ResonatorEffect::updateCoefficients (const std::array<float, parameters>& values) noexcept
{
    const double maxFreq = 0.46 * sampleRate;
    const double rootHz = std::clamp (static_cast<double> (values[0]), 55.0, 880.0);
    const double character = std::clamp (static_cast<double> (values[1]), 0.0, 1.0);
    const double decay = std::clamp (static_cast<double> (values[2]), 0.05, 0.96);
    const double brightness = std::clamp (static_cast<double> (values[3]), 0.0, 1.0);
    const double spread = std::clamp (static_cast<double> (values[4]), 0.0, 1.0);
    mixVal = std::clamp (static_cast<double> (values[5]), 0.0, 1.0);

    const double w0c = std::clamp (1.0 - 2.0 * character, 0.0, 1.0);
    const double w2c = std::clamp (2.0 * character - 1.0, 0.0, 1.0);
    const double w1c = 1.0 - w0c - w2c;
    const double qBase = 2.5 * std::pow (12.8, decay);

    std::array<double, kModeCount> rawG {};
    double sumSq = 0.0;
    for (std::size_t m = 0; m < static_cast<std::size_t> (kModeCount); ++m)
    {
        const double uM = static_cast<double> (m) / 3.0;
        const double tiltDb = (brightness - 0.5) * 24.0 * uM - 3.0 * uM;
        rawG[m] = std::pow (10.0, tiltDb / 20.0);
        sumSq += rawG[m] * rawG[m];
    }
    const double rmsG = std::sqrt (0.25 * sumSq + 1e-12);

    for (std::size_t m = 0; m < static_cast<std::size_t> (kModeCount); ++m)
    {
        const double logR = w0c * std::log (kStringRatios[m])
                          + w1c * std::log (kFormantRatios[m])
                          + w2c * std::log (kBellRatios[m]);
        const double ratio = std::exp (logR);
        const double detuneSemi = 0.35 * spread * (0.25 + 0.25 * static_cast<double> (m));
        const double detuneMul = std::pow (2.0, (kModeSigns[m] * detuneSemi) / 12.0);

        const double fL = std::clamp (rootHz * ratio * detuneMul, 20.0, maxFreq);
        const double fR = std::clamp (rootHz * ratio / detuneMul, 20.0, maxFreq);
        const double qM = std::clamp (qBase / (1.0 + 0.12 * static_cast<double> (m)), 1.0, 32.0);

        modes[0][m].setBandpass (fL, qM, sampleRate);
        modes[1][m].setBandpass (fR, qM, sampleRate);

        const double modeGain = 0.75 * rawG[m] / rmsG;
        const double panDelta = kModeSigns[m] * 0.45 * spread;
        weights[0][m] = modeGain * (1.0 + panDelta);
        weights[1][m] = modeGain * (1.0 - panDelta);
    }
}

void ResonatorEffect::process (float* const* channels, int numChannels, int numSamples)
{
    DenormalGuard denormalGuard;
    const int channelCount = std::clamp (numChannels, 0, 2);
    sanitizeAudio (channels, channelCount, numSamples);
    if (channelCount == 0 || numSamples <= 0)
        return;

    const bool smoothing = needsSmoothing (current, targets);

    for (int n = 0; n < numSamples; ++n)
    {
        if (smoothing && smoothStep (current, targets, smoothCoeff))
            updateCoefficients (current);

        const double inL = (channels[0] != nullptr) ? static_cast<double> (channels[0][n]) : 0.0;
        const double inR = (channelCount >= 2 && channels[1] != nullptr)
            ? static_cast<double> (channels[1][n])
            : inL;

        double wetL = 0.0;
        double wetR = 0.0;
        for (std::size_t m = 0; m < static_cast<std::size_t> (kModeCount); ++m)
        {
            wetL += weights[0][m] * modes[0][m].process (inL);
            wetR += weights[1][m] * modes[1][m].process (inR);
        }

        const double outL = (1.0 - mixVal) * inL + mixVal * wetL;
        const double outR = (1.0 - mixVal) * inR + mixVal * wetR;

        if (channelCount == 1)
        {
            if (channels[0] != nullptr)
                channels[0][n] = static_cast<float> (0.5 * (outL + outR));
        }
        else
        {
            if (channels[0] != nullptr)
                channels[0][n] = static_cast<float> (outL);
            if (channels[1] != nullptr)
                channels[1][n] = static_cast<float> (outR);
        }
    }
}
}
