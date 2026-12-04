#include "SaturationEffect.h"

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
constexpr double kGritStep = 0.125;
constexpr double kHissGain = 0.018;
constexpr double kHissGateFloor = 0.003;
constexpr double kFuzzSlope = 2.5;
}

void SaturationEffect::ChannelState::reset() noexcept
{
    upHistory.fill (0.0);
    downHistory.fill (0.0);
    dryDelay.fill (0.0);
    upPos = 0;
    downPos = 0;
    dryPos = 0;
    dcPrevIn = 0.0;
    dcPrevOut = 0.0;
    toneState = 0.0;
    hissLpState = 0.0;
    hissHpPrevIn = 0.0;
    hissHpPrevOut = 0.0;
}

double SaturationEffect::waveshape (double v, double wTube, double wTape, double wFuzz) noexcept
{
    const double v2 = v * v;
    const double tubeArg = 0.8 * v + 0.22 * v2 / (1.0 + std::sqrt (v2 + 0.04));
    const double yTube = std::tanh (tubeArg);
    const double yTape = std::tanh (v);
    const double yFuzz = (2.0 / kPi) * std::atan (kFuzzSlope * v);
    return wTube * yTube + wTape * yTape + wFuzz * yFuzz;
}

SaturationEffect::SaturationEffect()
{
    targets = defaultsFor<parameters> ("saturation");
    current = targets;
}

void SaturationEffect::prepare (double newSampleRate, int)
{
    sampleRate = std::max (newSampleRate, 1.0);
    smoothCoeff = smoothingAlpha (sampleRate, 0.015);
    rDc = std::exp (-kTwoPi * 20.0 / sampleRate);
    aEnv = std::exp (-kTwoPi * 4.0 / sampleRate);
    aHissLp = std::exp (-kTwoPi * 2200.0 / sampleRate);
    aHissHp = std::exp (-kTwoPi * 300.0 / sampleRate);
    current = targets;
    reset();
}

void SaturationEffect::reset()
{
    state[0].reset();
    state[1].reset();
    envState = 0.0;
    hissSampleIndex = 0;
    lastInputPeak.store (0.0f, std::memory_order_relaxed);
    lastHissGate.store (0.0f, std::memory_order_relaxed);
}

void SaturationEffect::setTargets (const float* values)
{
    if (values == nullptr)
        return;
    std::copy (values, values + parameters, targets.begin());
}

void SaturationEffect::snapSmoothers()
{
    current = targets;
}

void SaturationEffect::process (float* const* channels, int numChannels, int numSamples)
{
    DenormalGuard denormalGuard;
    const int channelCount = std::clamp (numChannels, 0, 2);
    sanitizeAudio (channels, channelCount, numSamples);
    if (channelCount == 0 || numSamples <= 0)
        return;

    const bool smoothing = needsSmoothing (current, targets);
    const double dcGain = 0.5 * (1.0 + rDc);
    const double hpGain = 0.5 * (1.0 + aHissHp);
    const double maxTone = std::min (18000.0, 0.46 * sampleRate);

    double driveDb = std::clamp (static_cast<double> (current[0]), 0.0, 36.0);
    double topology = std::clamp (static_cast<double> (current[1]), 0.0, 1.0);
    double asymmetry = std::clamp (static_cast<double> (current[2]), -0.4, 0.4);
    double toneHz = std::clamp (static_cast<double> (current[3]), 800.0, maxTone);
    double grit = std::clamp (static_cast<double> (current[4]), 0.0, 1.0);
    double hiss = std::clamp (static_cast<double> (current[5]), 0.0, 1.0);
    double mix = std::clamp (static_cast<double> (current[6]), 0.0, 1.0);

    double driveLin = std::pow (10.0, driveDb / 20.0);
    double wTube = std::clamp (1.0 - 2.0 * topology, 0.0, 1.0);
    double wFuzz = std::clamp (2.0 * topology - 1.0, 0.0, 1.0);
    double wTape = 1.0 - wTube - wFuzz;
    double asymBias = waveshape (asymmetry, wTube, wTape, wFuzz);
    double sTopo = 0.8 * wTube + 1.0 * wTape + (2.0 * kFuzzSlope / kPi) * wFuzz;
    double makeup = 1.0 / (sTopo * std::pow (1.0 + 0.35 * (driveLin - 1.0), 0.72));
    double aTone = std::exp (-kTwoPi * toneHz / sampleRate);

    auto shape2x = [&] (double x2) noexcept -> double
    {
        const double u = x2 * driveLin;
        const double yShaped = waveshape (u + asymmetry, wTube, wTape, wFuzz) - asymBias;
        const double yGrit = yShaped - grit * (kGritStep / kTwoPi) * std::sin ((kTwoPi / kGritStep) * yShaped);
        return yGrit * makeup;
    };

    double blockInputPeak = 0.0;
    double blockHissGate = 0.0;

    for (int n = 0; n < numSamples; ++n)
    {
        if (smoothing && smoothStep (current, targets, smoothCoeff))
        {
            driveDb = std::clamp (static_cast<double> (current[0]), 0.0, 36.0);
            topology = std::clamp (static_cast<double> (current[1]), 0.0, 1.0);
            asymmetry = std::clamp (static_cast<double> (current[2]), -0.4, 0.4);
            toneHz = std::clamp (static_cast<double> (current[3]), 800.0, maxTone);
            grit = std::clamp (static_cast<double> (current[4]), 0.0, 1.0);
            hiss = std::clamp (static_cast<double> (current[5]), 0.0, 1.0);
            mix = std::clamp (static_cast<double> (current[6]), 0.0, 1.0);

            driveLin = std::pow (10.0, driveDb / 20.0);
            wTube = std::clamp (1.0 - 2.0 * topology, 0.0, 1.0);
            wFuzz = std::clamp (2.0 * topology - 1.0, 0.0, 1.0);
            wTape = 1.0 - wTube - wFuzz;
            asymBias = waveshape (asymmetry, wTube, wTape, wFuzz);
            sTopo = 0.8 * wTube + 1.0 * wTape + (2.0 * kFuzzSlope / kPi) * wFuzz;
            makeup = 1.0 / (sTopo * std::pow (1.0 + 0.35 * (driveLin - 1.0), 0.72));
            aTone = std::exp (-kTwoPi * toneHz / sampleRate);
        }

        const double inL = (channels[0] != nullptr) ? static_cast<double> (channels[0][n]) : 0.0;
        const double inR = (channelCount >= 2 && channels[1] != nullptr)
            ? static_cast<double> (channels[1][n])
            : inL;

        std::array<double, 2> inputs { inL, inR };
        std::array<double, 2> dryDelayed {};
        std::array<double, 2> filtered {};

        for (std::size_t ch = 0; ch < 2; ++ch)
        {
            auto& s = state[ch];
            const double xIn = inputs[ch];

            s.dryDelay[s.dryPos] = xIn;
            dryDelayed[ch] = s.dryDelay[(s.dryPos - kHalfbandGroupDelay1x) & 15u];
            s.dryPos = (s.dryPos + 1u) & 15u;

            s.upHistory[s.upPos] = xIn;
            double upEven = 0.0;
            for (std::size_t j = 0; j < 16; ++j)
                upEven += (2.0 * kHalfbandFir31[2u * j]) * s.upHistory[(s.upPos - j) & 15u];
            const double upOdd = s.upHistory[(s.upPos - 7u) & 15u];
            s.upPos = (s.upPos + 1u) & 15u;

            const double shapedEven = shape2x (upEven);
            const double shapedOdd = shape2x (upOdd);

            s.downHistory[s.downPos] = shapedEven;
            double downSample = 0.5 * s.downHistory[(s.downPos - 15u) & 31u];
            for (std::size_t j = 0; j < 16; ++j)
                downSample += kHalfbandFir31[2u * j] * s.downHistory[(s.downPos - 2u * j) & 31u];
            s.downPos = (s.downPos + 1u) & 31u;

            s.downHistory[s.downPos] = shapedOdd;
            s.downPos = (s.downPos + 1u) & 31u;

            const double yDc = dcGain * (downSample - s.dcPrevIn) + rDc * s.dcPrevOut;
            s.dcPrevIn = downSample;
            s.dcPrevOut = yDc;

            s.toneState = (1.0 - aTone) * yDc + aTone * s.toneState;
            filtered[ch] = s.toneState;
        }

        const double absIn = std::max (std::abs (dryDelayed[0]), std::abs (dryDelayed[1]));
        if (absIn > blockInputPeak)
            blockInputPeak = absIn;
        envState = (1.0 - aEnv) * absIn + aEnv * envState;
        const double envClamped = std::max (envState, 0.0);
        const double gate = envClamped / (envClamped + kHissGateFloor);
        blockHissGate = gate;

        ++hissSampleIndex;
        const std::array<std::uint32_t, 2> seeds { kSeedSaturationHissLeft, kSeedSaturationHissRight };
        std::array<double, 2> pink {};
        for (std::size_t ch = 0; ch < 2; ++ch)
        {
            auto& s = state[ch];
            const double white = xorshift32Uniform (seeds[ch], hissSampleIndex);
            s.hissLpState = (1.0 - aHissLp) * white + aHissLp * s.hissLpState;
            const double yHp = hpGain * (s.hissLpState - s.hissHpPrevIn) + aHissHp * s.hissHpPrevOut;
            s.hissHpPrevIn = s.hissLpState;
            s.hissHpPrevOut = yHp;
            pink[ch] = yHp;
        }

        const double wetL = filtered[0] + hiss * kHissGain * gate * pink[0];
        const double wetR = filtered[1] + hiss * kHissGain * gate * pink[1];
        const double outL = (1.0 - mix) * dryDelayed[0] + mix * wetL;
        const double outR = (1.0 - mix) * dryDelayed[1] + mix * wetR;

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

    lastInputPeak.store (static_cast<float> (blockInputPeak), std::memory_order_relaxed);
    lastHissGate.store (static_cast<float> (blockHissGate), std::memory_order_relaxed);
}
}
