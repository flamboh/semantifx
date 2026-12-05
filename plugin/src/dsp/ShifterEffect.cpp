#include "ShifterEffect.h"

#include "DenormalGuard.h"
#include "DspMath.h"
#include "EffectDefaults.h"
#include "FiniteAudio.h"
#include "../generated/DspConstants.h"

#include <algorithm>
#include <cmath>

namespace semantifx::dsp
{
ShifterEffect::ShifterEffect()
{
    targets = defaultsFor<parameters> ("shifter");
    current = targets;
}

void ShifterEffect::prepare (double newSampleRate, int)
{
    sampleRate = std::max (newSampleRate, 1.0);
    smoothCoeff = smoothingAlpha (sampleRate, 0.015);
    delaySamples = static_cast<std::size_t> (std::max<long long> (1ll, std::llround (0.045 * sampleRate)));
    delayLines[0].assign (delaySamples, 0.0);
    delayLines[1].assign (delaySamples, 0.0);
    current = targets;
    reset();
}

void ShifterEffect::reset()
{
    for (auto& line : delayLines)
        std::fill (line.begin(), line.end(), 0.0);
    writePos = 0u;
    for (std::size_t ch = 0; ch < 2; ++ch)
    {
        apAW1[ch].fill (0.0);
        apAW2[ch].fill (0.0);
        apBW1[ch].fill (0.0);
        apBW2[ch].fill (0.0);
    }
    aDelay1.fill (0.0);
    lpState.fill (0.0);
    phase.fill (0.0);
}

void ShifterEffect::setTargets (const float* values)
{
    if (values == nullptr)
        return;
    std::copy (values, values + parameters, targets.begin());
}

void ShifterEffect::snapSmoothers()
{
    current = targets;
}

void ShifterEffect::process (float* const* channels, int numChannels, int numSamples)
{
    DenormalGuard denormalGuard;
    const int channelCount = std::clamp (numChannels, 0, 2);
    sanitizeAudio (channels, channelCount, numSamples);
    if (channelCount == 0 || numSamples <= 0 || delayLines[0].empty())
        return;

    const bool smoothing = needsSmoothing (current, targets);
    const double maxTone = std::min (18000.0, 0.46 * sampleRate);

    double shiftHz = std::clamp (static_cast<double> (current[0]), -500.0, 500.0);
    double stereoOffset = std::clamp (static_cast<double> (current[1]), -40.0, 40.0);
    double feedback = std::clamp (static_cast<double> (current[2]), 0.0, 0.72);
    double toneHz = std::clamp (static_cast<double> (current[3]), 1000.0, maxTone);
    double mix = std::clamp (static_cast<double> (current[4]), 0.0, 1.0);

    std::array<double, 2> dPhi {{
        kTwoPi * (shiftHz - 0.5 * stereoOffset) / sampleRate,
        kTwoPi * (shiftHz + 0.5 * stereoOffset) / sampleRate
    }};
    double aTone = std::exp (-kTwoPi * toneHz / sampleRate);

    for (int n = 0; n < numSamples; ++n)
    {
        if (smoothing && smoothStep (current, targets, smoothCoeff))
        {
            shiftHz = std::clamp (static_cast<double> (current[0]), -500.0, 500.0);
            stereoOffset = std::clamp (static_cast<double> (current[1]), -40.0, 40.0);
            feedback = std::clamp (static_cast<double> (current[2]), 0.0, 0.72);
            toneHz = std::clamp (static_cast<double> (current[3]), 1000.0, maxTone);
            mix = std::clamp (static_cast<double> (current[4]), 0.0, 1.0);
            dPhi[0] = kTwoPi * (shiftHz - 0.5 * stereoOffset) / sampleRate;
            dPhi[1] = kTwoPi * (shiftHz + 0.5 * stereoOffset) / sampleRate;
            aTone = std::exp (-kTwoPi * toneHz / sampleRate);
        }

        const double inL = (channels[0] != nullptr) ? static_cast<double> (channels[0][n]) : 0.0;
        const double inR = (channelCount >= 2 && channels[1] != nullptr)
            ? static_cast<double> (channels[1][n])
            : inL;
        const std::array<double, 2> inputs {{ inL, inR }};
        std::array<double, 2> outputs {};

        for (std::size_t ch = 0; ch < 2; ++ch)
        {
            const double fbVal = feedback * delayLines[ch][writePos];
            const double u = 1.5 * std::tanh ((inputs[ch] + fbVal) / 1.5);

            double va = u;
            for (std::size_t k = 0; k < 4; ++k)
            {
                const double c = kHilbertASq[k];
                const double yo = c * va + apAW1[ch][k];
                apAW1[ch][k] = apAW2[ch][k];
                apAW2[ch][k] = -va + c * yo;
                va = yo;
            }
            const double im = aDelay1[ch];
            aDelay1[ch] = va;

            double vb = u;
            for (std::size_t k = 0; k < 4; ++k)
            {
                const double c = kHilbertBSq[k];
                const double yo = c * vb + apBW1[ch][k];
                apBW1[ch][k] = apBW2[ch][k];
                apBW2[ch][k] = -vb + c * yo;
                vb = yo;
            }
            const double re = vb;

            const double s = re * std::cos (phase[ch]) - im * std::sin (phase[ch]);
            phase[ch] += dPhi[ch];
            if (phase[ch] >= kTwoPi)
                phase[ch] -= kTwoPi * std::floor (phase[ch] / kTwoPi);
            else if (phase[ch] < 0.0)
                phase[ch] += kTwoPi * std::ceil (-phase[ch] / kTwoPi);

            lpState[ch] = (1.0 - aTone) * s + aTone * lpState[ch];
            delayLines[ch][writePos] = lpState[ch];
            outputs[ch] = (1.0 - mix) * inputs[ch] + mix * lpState[ch];
        }

        if (++writePos >= delaySamples)
            writePos = 0u;

        if (channelCount == 1)
        {
            if (channels[0] != nullptr)
                channels[0][n] = static_cast<float> (0.5 * (outputs[0] + outputs[1]));
        }
        else
        {
            if (channels[0] != nullptr)
                channels[0][n] = static_cast<float> (outputs[0]);
            if (channels[1] != nullptr)
                channels[1][n] = static_cast<float> (outputs[1]);
        }
    }
}
}
