#include "ModulationEffect.h"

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
inline double wrapTwoPi (double phase) noexcept
{
    while (phase >= kTwoPi)
        phase -= kTwoPi;
    while (phase < 0.0)
        phase += kTwoPi;
    return phase;
}
}

ModulationEffect::ModulationEffect()
{
    targets = defaultsFor<parameters> ("modulation");
    current = targets;
}

void ModulationEffect::prepare (double newSampleRate, int)
{
    sampleRate = std::max (newSampleRate, 1.0);
    smoothCoeff = smoothingAlpha (sampleRate, 0.015);
    const std::size_t minSamples = static_cast<std::size_t> (std::ceil (0.04 * sampleRate)) + 16u;
    const std::size_t bufSize = nextPow2 (std::max<std::size_t> (minSamples, 64u));
    bufferMask = bufSize - 1u;
    delayLines[0].assign (bufSize, 0.0);
    delayLines[1].assign (bufSize, 0.0);
    current = targets;
    reset();
}

void ModulationEffect::reset()
{
    for (auto& line : delayLines)
        std::fill (line.begin(), line.end(), 0.0);
    writePos = 0;
    phaseMain = 0.0;
    phaseDrift1 = 0.4;
    phaseDrift2 = 1.9;
    phaseDrift3 = 3.1;
}

void ModulationEffect::setTargets (const float* values)
{
    if (values == nullptr)
        return;
    std::copy (values, values + parameters, targets.begin());
}

void ModulationEffect::snapSmoothers()
{
    current = targets;
}

void ModulationEffect::process (float* const* channels, int numChannels, int numSamples)
{
    DenormalGuard denormalGuard;
    const int channelCount = std::clamp (numChannels, 0, 2);
    sanitizeAudio (channels, channelCount, numSamples);
    if (channelCount == 0 || numSamples <= 0 || delayLines[0].empty())
        return;

    const bool smoothing = needsSmoothing (current, targets);
    const double msToSamples = 0.001 * sampleRate;

    for (int n = 0; n < numSamples; ++n)
    {
        if (smoothing)
            smoothStep (current, targets, smoothCoeff);

        const double baseDelayMs = std::clamp (static_cast<double> (current[0]), 1.0, 18.0);
        const double rateHz = std::clamp (static_cast<double> (current[1]), 0.15, 6.0);
        const double depthCents = std::clamp (static_cast<double> (current[2]), 0.0, 45.0);
        const double drift = std::clamp (static_cast<double> (current[3]), 0.0, 1.0);
        const double stereoPhase = std::clamp (static_cast<double> (current[4]), 0.0, 1.0);
        const double mix = std::clamp (static_cast<double> (current[5]), 0.0, 1.0);

        const double pitchRatio = std::pow (2.0, depthCents / 1200.0) - 1.0;
        const double rawExcursionMs = 1000.0 * pitchRatio / (kTwoPi * rateHz);
        const double maxExcursionMs = 0.85 * baseDelayMs;
        const double excursionMs = maxExcursionMs * std::tanh (rawExcursionMs / maxExcursionMs);
        const double driftW = 0.65 * drift;

        const double inL = (channels[0] != nullptr) ? static_cast<double> (channels[0][n]) : 0.0;
        const double inR = (channelCount >= 2 && channels[1] != nullptr)
            ? static_cast<double> (channels[1][n])
            : inL;

        delayLines[0][writePos] = inL;
        delayLines[1][writePos] = inR;

        const std::array<double, 2> phis { 0.0, kPi * stereoPhase };
        const std::array<double, 2> ins { inL, inR };
        std::array<double, 2> outs {};

        for (std::size_t ch = 0; ch < 2; ++ch)
        {
            const double phi = phis[ch];
            const double sMain = std::sin (phaseMain + phi);
            const double sDrift = 0.50 * std::sin (phaseDrift1 + 0.7 * phi)
                                + 0.32 * std::sin (phaseDrift2 + 1.3 * phi)
                                + 0.18 * std::sin (phaseDrift3 + 1.7 * phi);
            const double lfo = (1.0 - driftW) * sMain + driftW * sDrift;
            const double delayMs = baseDelayMs + excursionMs * lfo;
            const double dSamples = std::max (delayMs * msToSamples, 1.0);

            const auto dInt = static_cast<std::size_t> (std::floor (dSamples));
            const double dFrac = dSamples - static_cast<double> (dInt);
            const double frac = 1.0 - dFrac;
            const double f2 = frac * frac;
            const double f3 = f2 * frac;

            const double cM1 = -0.5 * frac + f2 - 0.5 * f3;
            const double c0 = 1.0 - 2.5 * f2 + 1.5 * f3;
            const double c1 = 0.5 * frac + 2.0 * f2 - 1.5 * f3;
            const double c2 = -0.5 * f2 + 0.5 * f3;

            const auto& line = delayLines[ch];
            const double yM1 = line[(writePos - (dInt + 2u)) & bufferMask];
            const double y0 = line[(writePos - (dInt + 1u)) & bufferMask];
            const double y1 = line[(writePos - dInt) & bufferMask];
            const double y2 = line[(writePos - (dInt - 1u)) & bufferMask];

            const double wet = cM1 * yM1 + c0 * y0 + c1 * y1 + c2 * y2;
            outs[ch] = (1.0 - mix) * ins[ch] + mix * wet;
        }

        if (channelCount == 1)
        {
            if (channels[0] != nullptr)
                channels[0][n] = static_cast<float> (0.5 * (outs[0] + outs[1]));
        }
        else
        {
            if (channels[0] != nullptr)
                channels[0][n] = static_cast<float> (outs[0]);
            if (channels[1] != nullptr)
                channels[1][n] = static_cast<float> (outs[1]);
        }

        writePos = (writePos + 1u) & bufferMask;
        const double dPhase = kTwoPi * rateHz / sampleRate;
        phaseMain = wrapTwoPi (phaseMain + dPhase);
        phaseDrift1 = wrapTwoPi (phaseDrift1 + 0.37 * dPhase);
        phaseDrift2 = wrapTwoPi (phaseDrift2 + 0.71 * dPhase);
        phaseDrift3 = wrapTwoPi (phaseDrift3 + 1.13 * dPhase);
    }
}
}
