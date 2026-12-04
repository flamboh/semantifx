#include "CompressorEffect.h"

#include "DenormalGuard.h"
#include "DspMath.h"
#include "EffectDefaults.h"
#include "FiniteAudio.h"

#include <algorithm>
#include <cmath>

namespace semantifx::dsp
{
CompressorEffect::CompressorEffect()
{
    targets = defaultsFor<parameters> ("compressor");
    current = targets;
}

void CompressorEffect::prepare (double newSampleRate, int)
{
    sampleRate = std::max (newSampleRate, 1.0);
    smoothCoeff = smoothingAlpha (sampleRate, 0.015);
    hopSamples = std::max (1, static_cast<int> (std::llround (sampleRate * 0.000333)));
    dtHop = static_cast<double> (hopSamples) / sampleRate;
    current = targets;
    reset();
}

void CompressorEffect::reset()
{
    hopPos = 0;
    hopPeak = 0.0;
    y1State = 0.0;
    yLState = 0.0;
    const double makeupDb = std::clamp (static_cast<double> (current[5]), -6.0, 18.0);
    const double gInit = std::pow (10.0, makeupDb / 20.0);
    gStart = gInit;
    gTarget = gInit;
    hasProcessed = false;
    lastGainReductionDb.store (0.0f, std::memory_order_relaxed);
    lastInputDb.store (-120.0f, std::memory_order_relaxed);
}

void CompressorEffect::setTargets (const float* values)
{
    if (values == nullptr)
        return;
    std::copy (values, values + parameters, targets.begin());
}

void CompressorEffect::snapSmoothers()
{
    current = targets;
    if (! hasProcessed)
    {
        const double makeupDb = std::clamp (static_cast<double> (current[5]), -6.0, 18.0);
        const double gInit = std::pow (10.0, makeupDb / 20.0);
        gStart = gInit;
        gTarget = gInit;
    }
}

void CompressorEffect::process (float* const* channels, int numChannels, int numSamples)
{
    DenormalGuard denormalGuard;
    const int channelCount = std::clamp (numChannels, 0, 2);
    sanitizeAudio (channels, channelCount, numSamples);
    if (channelCount == 0 || numSamples <= 0)
        return;

    const bool smoothing = needsSmoothing (current, targets);
    const double invHop = 1.0 / static_cast<double> (hopSamples);

    for (int n = 0; n < numSamples; ++n)
    {
        if (smoothing)
            smoothStep (current, targets, smoothCoeff);

        const double inL = (channels[0] != nullptr) ? static_cast<double> (channels[0][n]) : 0.0;
        const double inR = (channelCount >= 2 && channels[1] != nullptr)
            ? static_cast<double> (channels[1][n])
            : inL;

        const double samplePeak = std::max (std::abs (inL), std::abs (inR));
        if (samplePeak > hopPeak)
            hopPeak = samplePeak;

        const double ramp = static_cast<double> (hopPos + 1) * invHop;
        const double gSample = gStart + ramp * (gTarget - gStart);
        const double mix = std::clamp (static_cast<double> (current[6]), 0.0, 1.0);

        const double outL = (1.0 - mix) * inL + mix * (inL * gSample);
        const double outR = (1.0 - mix) * inR + mix * (inR * gSample);

        if (channels[0] != nullptr)
            channels[0][n] = static_cast<float> (outL);
        if (channelCount >= 2 && channels[1] != nullptr)
            channels[1][n] = static_cast<float> (outR);

        hasProcessed = true;
        ++hopPos;

        if (hopPos >= hopSamples)
        {
            const double thresholdDb = std::clamp (static_cast<double> (current[0]), -48.0, 0.0);
            const double ratio = std::clamp (static_cast<double> (current[1]), 1.0, 20.0);
            const double attackMs = std::clamp (static_cast<double> (current[2]), 1.0, 100.0);
            const double releaseMs = std::clamp (static_cast<double> (current[3]), 20.0, 800.0);
            const double kneeDb = std::clamp (static_cast<double> (current[4]), 1.0, 12.0);
            const double makeupDb = std::clamp (static_cast<double> (current[5]), -6.0, 18.0);

            const double xDb = 20.0 * std::log10 (std::max (hopPeak, 1e-6));
            const double slope = 1.0 - 1.0 / ratio;
            const double over = xDb - thresholdDb;
            const double halfW = 0.5 * kneeDb;

            double grRaw = 0.0;
            if (over > halfW)
                grRaw = slope * over;
            else if (over >= -halfW)
                grRaw = slope * ((over + halfW) * (over + halfW)) / (2.0 * kneeDb);

            const double alphaR = std::exp (-dtHop / (releaseMs * 0.001));
            const double alphaA = std::exp (-dtHop / (attackMs * 0.001));

            y1State = std::max (grRaw, alphaR * y1State);
            yLState = alphaA * yLState + (1.0 - alphaA) * y1State;
            lastGainReductionDb.store (static_cast<float> (yLState), std::memory_order_relaxed);
            lastInputDb.store (static_cast<float> (xDb), std::memory_order_relaxed);

            const double gHop = std::pow (10.0, (-yLState + makeupDb) / 20.0);
            gStart = gTarget;
            gTarget = gHop;

            hopPos = 0;
            hopPeak = 0.0;
        }
    }
}
}
