#include "BitcrusherEffect.h"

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
inline constexpr std::array<double, 2> kJitterFreqHz {{ 13.37, 17.91 }};
}

BitcrusherEffect::BitcrusherEffect()
{
    targets = defaultsFor<parameters> ("bitcrusher");
    current = targets;
}

void BitcrusherEffect::prepare (double newSampleRate, int)
{
    sampleRate = std::max (newSampleRate, 1.0);
    smoothCoeff = smoothingAlpha (sampleRate, 0.015);
    current = targets;
    reset();
}

void BitcrusherEffect::reset()
{
    sampleIndex = 0u;
    initialized = false;
    shPhase.fill (0.0);
    prevTick.fill (0);
    held.fill (0.0);
    lpState.fill (0.0);
}

void BitcrusherEffect::setTargets (const float* values)
{
    if (values == nullptr)
        return;
    std::copy (values, values + parameters, targets.begin());
}

void BitcrusherEffect::snapSmoothers()
{
    current = targets;
}

void BitcrusherEffect::process (float* const* channels, int numChannels, int numSamples)
{
    DenormalGuard denormalGuard;
    const int channelCount = std::clamp (numChannels, 0, 2);
    sanitizeAudio (channels, channelCount, numSamples);
    if (channelCount == 0 || numSamples <= 0)
        return;

    const bool smoothing = needsSmoothing (current, targets);
    const double maxTone = std::min (18000.0, 0.46 * sampleRate);

    double bitDepth = std::clamp (static_cast<double> (current[0]), 2.0, 16.0);
    double downsample = std::clamp (static_cast<double> (current[1]), 1.0, 40.0);
    double jitter = std::clamp (static_cast<double> (current[2]), 0.0, 1.0);
    double toneHz = std::clamp (static_cast<double> (current[3]), 800.0, maxTone);
    double mix = std::clamp (static_cast<double> (current[4]), 0.0, 1.0);

    auto computeDerived = [&] (double& twoPiL, double& fade, double& aTone) noexcept
    {
        const double levels = std::pow (2.0, bitDepth - 1.0);
        twoPiL = kTwoPi * levels;
        const double tFade = std::clamp ((bitDepth - 14.5) / 1.5, 0.0, 1.0);
        fade = 1.0 - tFade * tFade * (3.0 - 2.0 * tFade);
        aTone = std::exp (-kTwoPi * toneHz / sampleRate);
    };

    double twoPiL = 0.0;
    double fade = 0.0;
    double aTone = 0.0;
    computeDerived (twoPiL, fade, aTone);

    const std::array<double, 2> jitterInc {{ kJitterFreqHz[0] / sampleRate, kJitterFreqHz[1] / sampleRate }};

    for (int n = 0; n < numSamples; ++n)
    {
        if (smoothing && smoothStep (current, targets, smoothCoeff))
        {
            bitDepth = std::clamp (static_cast<double> (current[0]), 2.0, 16.0);
            downsample = std::clamp (static_cast<double> (current[1]), 1.0, 40.0);
            jitter = std::clamp (static_cast<double> (current[2]), 0.0, 1.0);
            toneHz = std::clamp (static_cast<double> (current[3]), 800.0, maxTone);
            mix = std::clamp (static_cast<double> (current[4]), 0.0, 1.0);
            computeDerived (twoPiL, fade, aTone);
        }

        const double inL = (channels[0] != nullptr) ? static_cast<double> (channels[0][n]) : 0.0;
        const double inR = (channelCount >= 2 && channels[1] != nullptr)
            ? static_cast<double> (channels[1][n])
            : inL;
        const std::array<double, 2> inputs {{ inL, inR }};
        std::array<double, 2> outputs {};

        for (std::size_t ch = 0; ch < 2; ++ch)
        {
            if (! initialized)
            {
                held[ch] = inputs[ch];
                shPhase[ch] = 0.0;
                prevTick[ch] = 0;
            }
            else
            {
                const double u = std::fmod (static_cast<double> (sampleIndex) * jitterInc[ch], 1.0);
                const double tri = 1.0 - 4.0 * std::abs (u - 0.5);
                const double inc = 1.0 / (downsample * (1.0 + 0.45 * jitter * tri));
                shPhase[ch] += inc;
                const auto tick = static_cast<std::int64_t> (std::floor (shPhase[ch] + 1e-9));
                if (tick > prevTick[ch])
                {
                    prevTick[ch] = tick;
                    held[ch] = inputs[ch];
                }
                if (shPhase[ch] >= 1.0e9)
                {
                    const double wrap = std::floor (shPhase[ch]);
                    shPhase[ch] -= wrap;
                    prevTick[ch] -= static_cast<std::int64_t> (wrap);
                }
            }

            const double q = std::clamp (held[ch], -1.5, 1.5);
            const double yq = q - (std::sin (twoPiL * q) / twoPiL) * fade;
            lpState[ch] = (1.0 - aTone) * yq + aTone * lpState[ch];
            outputs[ch] = (1.0 - mix) * inputs[ch] + mix * lpState[ch];
        }

        initialized = true;
        ++sampleIndex;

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
