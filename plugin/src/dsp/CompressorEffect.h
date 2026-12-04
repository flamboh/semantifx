#pragma once

#include "Effect.h"

#include <array>
#include <atomic>

namespace semantifx::dsp
{
class CompressorEffect final : public Effect
{
public:
    static constexpr int parameters = 7;

    CompressorEffect();

    void prepare (double sampleRate, int maxBlockSize) override;
    void reset() override;
    void setTargets (const float* values) override;
    void snapSmoothers() override;
    void process (float* const* channels, int numChannels, int numSamples) override;
    int parameterCount() const override { return parameters; }

    float getGainReductionDb() const noexcept
    {
        return lastGainReductionDb.load (std::memory_order_relaxed);
    }

    float getInputDb() const noexcept
    {
        return lastInputDb.load (std::memory_order_relaxed);
    }

private:
    double sampleRate { 48000.0 };
    double smoothCoeff { 1.0 };
    int hopSamples { 16 };
    double dtHop {};
    int hopPos {};
    double hopPeak {};
    double y1State {};
    double yLState {};
    double gStart { 1.0 };
    double gTarget { 1.0 };
    bool hasProcessed {};
    std::atomic<float> lastGainReductionDb { 0.0f };
    std::atomic<float> lastInputDb { -120.0f };
    std::array<float, parameters> targets {};
    std::array<float, parameters> current {};
};
}
