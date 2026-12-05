#pragma once

#include "Effect.h"

#include <array>
#include <cstdint>

namespace semantifx::dsp
{
class BitcrusherEffect final : public Effect
{
public:
    static constexpr int parameters = 5;

    BitcrusherEffect();

    void prepare (double sampleRate, int maxBlockSize) override;
    void reset() override;
    void setTargets (const float* values) override;
    void snapSmoothers() override;
    void process (float* const* channels, int numChannels, int numSamples) override;
    int parameterCount() const override { return parameters; }

private:
    double sampleRate { 48000.0 };
    double smoothCoeff { 1.0 };
    std::uint64_t sampleIndex {};
    bool initialized {};
    std::array<double, 2> shPhase {};
    std::array<std::int64_t, 2> prevTick {};
    std::array<double, 2> held {};
    std::array<double, 2> lpState {};
    std::array<float, parameters> targets {};
    std::array<float, parameters> current {};
};
}
