#pragma once

#include "Effect.h"

#include <array>

namespace semantifx::dsp
{
class TremoloEffect final : public Effect
{
public:
    static constexpr int parameters = 5;

    TremoloEffect();

    void prepare (double sampleRate, int maxBlockSize) override;
    void reset() override;
    void setTargets (const float* values) override;
    void snapSmoothers() override;
    void process (float* const* channels, int numChannels, int numSamples) override;
    int parameterCount() const override { return parameters; }

private:
    double sampleRate { 48000.0 };
    double smoothCoeff { 1.0 };
    double phase {};
    std::array<float, parameters> targets {};
    std::array<float, parameters> current {};
};
}
