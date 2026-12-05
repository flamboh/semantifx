#include "TremoloEffect.h"

#include "DenormalGuard.h"
#include "DspMath.h"
#include "EffectDefaults.h"
#include "FiniteAudio.h"

#include <algorithm>
#include <cmath>

namespace semantifx::dsp
{
TremoloEffect::TremoloEffect()
{
    targets = defaultsFor<parameters> ("tremolo");
    current = targets;
}

void TremoloEffect::prepare (double newSampleRate, int)
{
    sampleRate = std::max (newSampleRate, 1.0);
    smoothCoeff = smoothingAlpha (sampleRate, 0.015);
    current = targets;
    reset();
}

void TremoloEffect::reset()
{
    phase = 0.0;
}

void TremoloEffect::setTargets (const float* values)
{
    if (values == nullptr)
        return;
    std::copy (values, values + parameters, targets.begin());
}

void TremoloEffect::snapSmoothers()
{
    current = targets;
}

void TremoloEffect::process (float* const* channels, int numChannels, int numSamples)
{
    DenormalGuard denormalGuard;
    const int channelCount = std::clamp (numChannels, 0, 2);
    sanitizeAudio (channels, channelCount, numSamples);
    if (channelCount == 0 || numSamples <= 0)
        return;

    const bool smoothing = needsSmoothing (current, targets);

    double rateHz = std::clamp (static_cast<double> (current[0]), 0.25, 18.0);
    double depth = std::clamp (static_cast<double> (current[1]), 0.0, 1.0);
    double shape = std::clamp (static_cast<double> (current[2]), 0.0, 1.0);
    double stereoPhase = std::clamp (static_cast<double> (current[3]), 0.0, 180.0);
    double symmetry = std::clamp (static_cast<double> (current[4]), 0.15, 0.85);

    double dPhase = rateHz / sampleRate;
    double stereoOffset = stereoPhase / 360.0;
    double oneMSym = 1.0 - symmetry;
    double k = 14.0 * shape * shape;
    double invTanhK = (k < 1e-6) ? 1.0 : (1.0 / std::tanh (k));

    auto evalGain = [&] (double u) noexcept -> double
    {
        const double w = (oneMSym * u) / (oneMSym * u + symmetry * (1.0 - u));
        const double b = std::sin (kTwoPi * w);
        const double lfo = (k < 1e-6) ? b : (std::tanh (k * b) * invTanhK);
        return 1.0 - depth * 0.5 * (1.0 - lfo);
    };

    for (int n = 0; n < numSamples; ++n)
    {
        if (smoothing && smoothStep (current, targets, smoothCoeff))
        {
            rateHz = std::clamp (static_cast<double> (current[0]), 0.25, 18.0);
            depth = std::clamp (static_cast<double> (current[1]), 0.0, 1.0);
            shape = std::clamp (static_cast<double> (current[2]), 0.0, 1.0);
            stereoPhase = std::clamp (static_cast<double> (current[3]), 0.0, 180.0);
            symmetry = std::clamp (static_cast<double> (current[4]), 0.15, 0.85);

            dPhase = rateHz / sampleRate;
            stereoOffset = stereoPhase / 360.0;
            oneMSym = 1.0 - symmetry;
            k = 14.0 * shape * shape;
            invTanhK = (k < 1e-6) ? 1.0 : (1.0 / std::tanh (k));
        }

        const double uL = phase;
        double uR = phase + stereoOffset;
        if (uR >= 1.0)
            uR -= std::floor (uR);

        const double gL = evalGain (uL);
        const double gR = evalGain (uR);

        const double inL = (channels[0] != nullptr) ? static_cast<double> (channels[0][n]) : 0.0;
        const double inR = (channelCount >= 2 && channels[1] != nullptr)
            ? static_cast<double> (channels[1][n])
            : inL;

        const double outL = inL * gL;
        const double outR = inR * gR;

        phase += dPhase;
        if (phase >= 1.0)
            phase -= std::floor (phase);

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
