#pragma once

#include "../generated/DspConstants.h"
#include "../generated/EffectParameters.h"

#include <algorithm>
#include <array>
#include <cstddef>

namespace semantifx::dsp
{
inline constexpr int kConstantChainLatencySamples =
    static_cast<int> (protocol::kMaxInstancesPerType * kHalfbandGroupDelay1x);

class ConstantLatencyPad final
{
public:
    static constexpr std::size_t kBufferSize = 64;
    static constexpr std::size_t kBufferMask = kBufferSize - 1u;
    static constexpr int kCrossfadeSamples = 64;

    void reset() noexcept
    {
        buffer[0].fill (0.0f);
        buffer[1].fill (0.0f);
        writePos = 0;
        activeDelay = targetDelay;
        previousDelay = targetDelay;
        crossfadePos = kCrossfadeSamples;
    }

    void setTargetDelay (int delaySamples) noexcept
    {
        const int clamped = std::clamp (delaySamples, 0, kConstantChainLatencySamples);
        if (clamped == targetDelay)
            return;
        previousDelay = activeDelay;
        targetDelay = clamped;
        activeDelay = clamped;
        crossfadePos = 0;
    }

    void snap() noexcept
    {
        activeDelay = targetDelay;
        previousDelay = targetDelay;
        crossfadePos = kCrossfadeSamples;
    }

    int getTargetDelay() const noexcept { return targetDelay; }

    void process (float* const* channels, int numChannels, int numSamples) noexcept
    {
        const int channelCount = std::clamp (numChannels, 0, 2);
        if (channels == nullptr || channelCount == 0 || numSamples <= 0)
            return;

        for (int n = 0; n < numSamples; ++n)
        {
            const bool fading = crossfadePos < kCrossfadeSamples;
            const float fade = fading
                ? static_cast<float> (crossfadePos + 1) / static_cast<float> (kCrossfadeSamples)
                : 1.0f;

            for (int ch = 0; ch < channelCount; ++ch)
            {
                if (channels[ch] == nullptr)
                    continue;
                auto& line = buffer[static_cast<std::size_t> (ch)];
                line[writePos] = channels[ch][n];

                const float targetSample = line[(writePos - static_cast<std::size_t> (activeDelay)) & kBufferMask];
                if (fading)
                {
                    const float prevSample = line[(writePos - static_cast<std::size_t> (previousDelay)) & kBufferMask];
                    channels[ch][n] = prevSample + fade * (targetSample - prevSample);
                }
                else
                {
                    channels[ch][n] = targetSample;
                }
            }

            writePos = (writePos + 1u) & kBufferMask;
            if (fading)
                ++crossfadePos;
        }
    }

private:
    std::array<std::array<float, kBufferSize>, 2> buffer {};
    std::size_t writePos {};
    int activeDelay { kConstantChainLatencySamples };
    int previousDelay { kConstantChainLatencySamples };
    int targetDelay { kConstantChainLatencySamples };
    int crossfadePos { kCrossfadeSamples };
};
}
