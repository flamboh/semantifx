#pragma once

#include "Effect.h"

#include <array>
#include <cstddef>
#include <vector>

namespace semantifx::dsp
{
class ShifterEffect final : public Effect
{
public:
    static constexpr int parameters = 5;

    ShifterEffect();

    void prepare (double sampleRate, int maxBlockSize) override;
    void reset() override;
    void setTargets (const float* values) override;
    void snapSmoothers() override;
    void process (float* const* channels, int numChannels, int numSamples) override;
    int parameterCount() const override { return parameters; }

private:
    double sampleRate { 48000.0 };
    double smoothCoeff { 1.0 };
    std::size_t delaySamples { 2160u };
    std::size_t writePos {};
    std::array<std::array<double, 4>, 2> apAW1 {};
    std::array<std::array<double, 4>, 2> apAW2 {};
    std::array<std::array<double, 4>, 2> apBW1 {};
    std::array<std::array<double, 4>, 2> apBW2 {};
    std::array<double, 2> aDelay1 {};
    std::array<double, 2> lpState {};
    std::array<double, 2> phase {};
    std::array<std::vector<double>, 2> delayLines;
    std::array<float, parameters> targets {};
    std::array<float, parameters> current {};
};
}
