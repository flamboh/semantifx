#pragma once

#include "DenormalGuard.h"
#include "DspMath.h"
#include "FiniteAudio.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>

namespace semantifx::dsp
{
class TruePeakLimiter final
{
public:
    static constexpr float kDefaultCeilingDb = -1.0f;
    static constexpr double kKneeWidthDb = 1.2;
    static constexpr std::array<float, 4> kSelectableCeilingsDb {{ -0.1f, -0.3f, -1.0f, -2.0f }};

    static float sanitizeCeilingDb (float db) noexcept
    {
        float best = kSelectableCeilingsDb[2];
        float bestDist = std::abs (db - best);
        for (float option : kSelectableCeilingsDb)
        {
            const float dist = std::abs (db - option);
            if (dist < bestDist)
            {
                bestDist = dist;
                best = option;
            }
        }
        return best;
    }

    void prepare (double newSampleRate) noexcept
    {
        sampleRate = std::max (newSampleRate, 1.0);
        releaseCoeff = std::exp (-1.0 / (sampleRate * 0.06));
        bypassSmoothCoeff = smoothingAlpha (sampleRate, 0.005);
        reset();
    }

    void reset() noexcept
    {
        envGain = 1.0;
        lastGainReductionDb.store (0.0f, std::memory_order_relaxed);
        bypassMix = enabled.load (std::memory_order_relaxed) ? 1.0 : 0.0;
        for (auto& h : history)
            h.fill (0.0);
    }

    void setEnabled (bool shouldEnable) noexcept
    {
        enabled.store (shouldEnable, std::memory_order_relaxed);
    }

    bool isEnabled() const noexcept
    {
        return enabled.load (std::memory_order_relaxed);
    }

    void setCeilingDb (float newCeilingDb) noexcept
    {
        ceilingDb.store (sanitizeCeilingDb (newCeilingDb), std::memory_order_relaxed);
    }

    float getCeilingDb() const noexcept
    {
        return ceilingDb.load (std::memory_order_relaxed);
    }

    void snap() noexcept
    {
        bypassMix = enabled.load (std::memory_order_relaxed) ? 1.0 : 0.0;
    }

    float getGainReductionDb() const noexcept
    {
        return lastGainReductionDb.load (std::memory_order_relaxed);
    }

    double ceiling() const noexcept
    {
        return std::pow (10.0, static_cast<double> (ceilingDb.load (std::memory_order_relaxed)) / 20.0);
    }

    void process (float* const* channels, int numChannels, int numSamples) noexcept
    {
        DenormalGuard denormalGuard;
        const int channelCount = std::clamp (numChannels, 0, 2);
        sanitizeAudio (channels, channelCount, numSamples);
        if (channelCount == 0 || numSamples <= 0)
            return;

        const bool isOn = enabled.load (std::memory_order_relaxed);
        const double targetMix = isOn ? 1.0 : 0.0;
        if (! isOn && bypassMix <= 1e-6)
        {
            bypassMix = 0.0;
            lastGainReductionDb.store (0.0f, std::memory_order_relaxed);
            return;
        }

        const double cDb = static_cast<double> (ceilingDb.load (std::memory_order_relaxed));
        const double ceilingLin = std::pow (10.0, cDb / 20.0);
        const double kneeStartLin = std::pow (10.0, (cDb - kKneeWidthDb) / 20.0);
        double maxGrDb = 0.0;

        for (int n = 0; n < numSamples; ++n)
        {
            bypassMix += bypassSmoothCoeff * (targetMix - bypassMix);
            if (std::abs (targetMix - bypassMix) <= 1e-6)
                bypassMix = targetMix;

            const double inL = (channels[0] != nullptr) ? static_cast<double> (channels[0][n]) : 0.0;
            const double inR = (channelCount >= 2 && channels[1] != nullptr)
                ? static_cast<double> (channels[1][n])
                : inL;

            const double tpL = estimateTruePeak (0, inL);
            const double tpR = estimateTruePeak (1, inR);
            const double instPeak = std::max (std::abs (inL), std::abs (inR));
            const double detectPeak = std::max ({ instPeak, tpL, tpR });

            const double targetGain = softGain (detectPeak, ceilingLin, kneeStartLin);
            if (targetGain < envGain)
                envGain = targetGain;
            else
                envGain = releaseCoeff * envGain + (1.0 - releaseCoeff) * targetGain;

            const double hardCapGain = softGain (instPeak, ceilingLin, kneeStartLin);
            const double appliedGain = std::min (envGain, hardCapGain);
            const double effectiveGain = 1.0 + bypassMix * (appliedGain - 1.0);

            const double grDb = std::max (0.0, -20.0 * std::log10 (std::max (effectiveGain, 1e-6)));
            if (grDb > maxGrDb)
                maxGrDb = grDb;

            if (channels[0] != nullptr)
                channels[0][n] = static_cast<float> (inL * effectiveGain);
            if (channelCount >= 2 && channels[1] != nullptr)
                channels[1][n] = static_cast<float> (inR * effectiveGain);
        }

        lastGainReductionDb.store (static_cast<float> (maxGrDb), std::memory_order_relaxed);
    }

private:
    static double softGain (double peak, double ceilingLin, double kneeStartLin) noexcept
    {
        if (peak <= kneeStartLin)
            return 1.0;
        const double headroom = std::max (ceilingLin - kneeStartLin, 1e-9);
        const double shaped = kneeStartLin
                            + headroom * std::tanh ((peak - kneeStartLin) / headroom);
        return shaped / peak;
    }

    double estimateTruePeak (std::size_t ch, double x) noexcept
    {
        auto& h = history[ch];
        const double mid = -0.0625 * h[2] + 0.5625 * h[1] + 0.5625 * h[0] - 0.0625 * x;
        h[2] = h[1];
        h[1] = h[0];
        h[0] = x;
        return std::max (std::abs (x), std::abs (mid));
    }

    double sampleRate { 48000.0 };
    double releaseCoeff { 0.999 };
    double bypassSmoothCoeff { 0.01 };
    double envGain { 1.0 };
    double bypassMix { 1.0 };
    std::atomic<bool> enabled { true };
    std::atomic<float> ceilingDb { kDefaultCeilingDb };
    std::atomic<float> lastGainReductionDb { 0.0f };
    std::array<std::array<double, 3>, 2> history {};
};
}
