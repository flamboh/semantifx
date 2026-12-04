#pragma once

#include "Effect.h"

#include <array>
#include <cstddef>
#include <vector>

namespace semantifx::dsp
{
class DelayEffect final : public Effect
{
public:
    static constexpr int parameters = 6;

    DelayEffect();

    void prepare (double sampleRate, int maxBlockSize) override;
    void reset() override;
    void setTargets (const float* values) override;
    void snapSmoothers() override;
    void process (float* const* channels, int numChannels, int numSamples) override;
    int parameterCount() const override { return parameters; }

private:
    double sampleRate { 48000.0 };
    double smoothCoeff { 1.0 };
    std::size_t bufferMask {};
    std::size_t writePos {};
    std::array<double, 2> lpState {};
    std::array<double, 2> hpPrevIn {};
    std::array<double, 2> hpPrevOut {};
    std::array<float, parameters> targets {};
    std::array<float, parameters> current {};
    std::array<std::vector<double>, 2> delayLines;
};
}
