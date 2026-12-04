#include "DelayEffect.h"

#include "DenormalGuard.h"
#include "DspMath.h"
#include "EffectDefaults.h"
#include "FiniteAudio.h"

#include <algorithm>
#include <cmath>

namespace semantifx::dsp
{
DelayEffect::DelayEffect()
{
    targets = defaultsFor<parameters> ("delay");
    current = targets;
}

void DelayEffect::prepare (double newSampleRate, int)
{
    sampleRate = std::max (newSampleRate, 1.0);
    smoothCoeff = smoothingAlpha (sampleRate, 0.015);
    const std::size_t minSamples = static_cast<std::size_t> (std::ceil (0.76 * sampleRate)) + 16u;
    const std::size_t bufSize = nextPow2 (std::max<std::size_t> (minSamples, 256u));
    bufferMask = bufSize - 1u;
    delayLines[0].assign (bufSize, 0.0);
    delayLines[1].assign (bufSize, 0.0);
    current = targets;
    reset();
}

void DelayEffect::reset()
{
    for (auto& line : delayLines)
        std::fill (line.begin(), line.end(), 0.0);
    writePos = 0;
    lpState.fill (0.0);
    hpPrevIn.fill (0.0);
    hpPrevOut.fill (0.0);
}

void DelayEffect::setTargets (const float* values)
{
    if (values == nullptr)
        return;
    std::copy (values, values + parameters, targets.begin());
}

void DelayEffect::snapSmoothers()
{
    current = targets;
}

void DelayEffect::process (float* const* channels, int numChannels, int numSamples)
{
    DenormalGuard denormalGuard;
    const int channelCount = std::clamp (numChannels, 0, 2);
    sanitizeAudio (channels, channelCount, numSamples);
    if (channelCount == 0 || numSamples <= 0 || delayLines[0].empty())
        return;

    const bool smoothing = needsSmoothing (current, targets);
    const double maxDamp = std::min (16000.0, 0.46 * sampleRate);
    const double maxHp = std::min (1500.0, 0.46 * sampleRate);
    const double msToSamples = 0.001 * sampleRate;

    double timeMs = std::clamp (static_cast<double> (current[0]), 35.0, 750.0);
    double feedback = std::clamp (static_cast<double> (current[1]), 0.0, 0.82);
    double pingPong = std::clamp (static_cast<double> (current[2]), 0.0, 1.0);
    double dampingHz = std::clamp (static_cast<double> (current[3]), 800.0, maxDamp);
    double highpassHz = std::clamp (static_cast<double> (current[4]), 60.0, maxHp);
    double mix = std::clamp (static_cast<double> (current[5]), 0.0, 1.0);

    double dSamples = timeMs * msToSamples;
    std::size_t nInt = static_cast<std::size_t> (std::max (1.0, std::floor (dSamples) - 1.0));
    Lagrange4 lag = lagrange4Weights (dSamples - static_cast<double> (nInt));
    double aLp = std::exp (-kTwoPi * dampingHz / sampleRate);
    double aHp = std::exp (-kTwoPi * highpassHz / sampleRate);
    double hpGain = 0.5 * (1.0 + aHp);

    for (int n = 0; n < numSamples; ++n)
    {
        if (smoothing && smoothStep (current, targets, smoothCoeff))
        {
            timeMs = std::clamp (static_cast<double> (current[0]), 35.0, 750.0);
            feedback = std::clamp (static_cast<double> (current[1]), 0.0, 0.82);
            pingPong = std::clamp (static_cast<double> (current[2]), 0.0, 1.0);
            dampingHz = std::clamp (static_cast<double> (current[3]), 800.0, maxDamp);
            highpassHz = std::clamp (static_cast<double> (current[4]), 60.0, maxHp);
            mix = std::clamp (static_cast<double> (current[5]), 0.0, 1.0);

            dSamples = timeMs * msToSamples;
            nInt = static_cast<std::size_t> (std::max (1.0, std::floor (dSamples) - 1.0));
            lag = lagrange4Weights (dSamples - static_cast<double> (nInt));
            aLp = std::exp (-kTwoPi * dampingHz / sampleRate);
            aHp = std::exp (-kTwoPi * highpassHz / sampleRate);
            hpGain = 0.5 * (1.0 + aHp);
        }

        const double inL = (channels[0] != nullptr) ? static_cast<double> (channels[0][n]) : 0.0;
        const double inR = (channelCount >= 2 && channels[1] != nullptr)
            ? static_cast<double> (channels[1][n])
            : inL;

        std::array<double, 2> yWet {};
        for (std::size_t ch = 0; ch < 2; ++ch)
        {
            const auto& line = delayLines[ch];
            const double del = lag.l0 * line[(writePos - nInt) & bufferMask]
                             + lag.l1 * line[(writePos - nInt - 1u) & bufferMask]
                             + lag.l2 * line[(writePos - nInt - 2u) & bufferMask]
                             + lag.l3 * line[(writePos - nInt - 3u) & bufferMask];

            lpState[ch] = (1.0 - aLp) * del + aLp * lpState[ch];
            const double yHp = hpGain * (lpState[ch] - hpPrevIn[ch]) + aHp * hpPrevOut[ch];
            hpPrevIn[ch] = lpState[ch];
            hpPrevOut[ch] = yHp;
            yWet[ch] = yHp;
        }

        const double xInL = inL;
        const double xInR = (1.0 - 0.5 * pingPong) * inR;
        const double fbL = feedback * ((1.0 - pingPong) * yWet[0] + pingPong * yWet[1]);
        const double fbR = feedback * (pingPong * yWet[0] + (1.0 - pingPong) * yWet[1]);

        delayLines[0][writePos] = xInL + fbL;
        delayLines[1][writePos] = xInR + fbR;
        writePos = (writePos + 1u) & bufferMask;

        const double outL = (1.0 - mix) * inL + mix * yWet[0];
        const double outR = (1.0 - mix) * inR + mix * yWet[1];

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
