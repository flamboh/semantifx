#pragma once

#include "Effect.h"

#include <array>

namespace semantifx::dsp
{
class FilterEffect final : public Effect
{
public:
    static constexpr int parameters = 4;

    FilterEffect();

    void prepare (double sampleRate, int maxBlockSize) override;
    void reset() override;
    void setTargets (const float* values) override;
    void snapSmoothers() override;
    void process (float* const* channels, int numChannels, int numSamples) override;
    int parameterCount() const override { return parameters; }

private:
    struct SvfStage
    {
        double a1 {};
        double a2 {};
        double a3 {};
        double k {};
        double ic1eq {};
        double ic2eq {};

        void setCoefficients (double freqHz, double q, double sr) noexcept;
        void reset() noexcept
        {
            ic1eq = 0.0;
            ic2eq = 0.0;
        }
        double processHighpass (double v0) noexcept;
        double processLowpass (double v0) noexcept;
    };

    void updateCoefficients (const std::array<float, parameters>& values) noexcept;

    double sampleRate { 48000.0 };
    double smoothCoeff { 1.0 };
    std::array<float, parameters> targets {};
    std::array<float, parameters> current {};
    std::array<SvfStage, 2> hp1 {};
    std::array<SvfStage, 2> hp2 {};
    std::array<SvfStage, 2> lp1 {};
    std::array<SvfStage, 2> lp2 {};
};
}
