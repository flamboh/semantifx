#pragma once

#include "Effect.h"

#include <array>

namespace semantifx::dsp
{
class ResonatorEffect final : public Effect
{
public:
    static constexpr int parameters = 6;
    static constexpr int kModeCount = 4;

    ResonatorEffect();

    void prepare (double sampleRate, int maxBlockSize) override;
    void reset() override;
    void setTargets (const float* values) override;
    void snapSmoothers() override;
    void process (float* const* channels, int numChannels, int numSamples) override;
    int parameterCount() const override { return parameters; }

private:
    struct BandpassBiquad
    {
        double b0 {};
        double b2 {};
        double a1 {};
        double a2 {};
        double s1 {};
        double s2 {};

        void reset() noexcept
        {
            s1 = 0.0;
            s2 = 0.0;
        }

        void setBandpass (double freqHz, double q, double sr) noexcept;
        double process (double x) noexcept;
    };

    void updateCoefficients (const std::array<float, parameters>& values) noexcept;

    double sampleRate { 48000.0 };
    double smoothCoeff { 1.0 };
    double mixVal { 0.55 };
    std::array<std::array<BandpassBiquad, kModeCount>, 2> modes {};
    std::array<std::array<double, kModeCount>, 2> weights {};
    std::array<float, parameters> targets {};
    std::array<float, parameters> current {};
};
}
