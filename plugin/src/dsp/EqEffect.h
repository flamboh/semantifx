#pragma once

#include "Effect.h"

#include <array>

namespace semantifx::dsp
{
class EqEffect final : public Effect
{
public:
    static constexpr int parameters = 18;

    EqEffect();

    void prepare (double sampleRate, int maxBlockSize) override;
    void reset() override;
    void setTargets (const float* values) override;
    void snapSmoothers() override;
    void process (float* const* channels, int numChannels, int numSamples) override;
    int parameterCount() const override { return parameters; }

private:
    struct Coefficients
    {
        double b0 { 1.0 };
        double b1 {};
        double b2 {};
        double a1 {};
        double a2 {};
    };

    class Biquad
    {
    public:
        void setCoefficients (const Coefficients& next) noexcept { coeff = next; }
        void reset() noexcept
        {
            z1 = 0.0;
            z2 = 0.0;
        }

        double process (double input) noexcept
        {
            const double output = coeff.b0 * input + z1;
            z1 = coeff.b1 * input - coeff.a1 * output + z2;
            z2 = coeff.b2 * input - coeff.a2 * output;
            return output;
        }

    private:
        Coefficients coeff;
        double z1 {};
        double z2 {};
    };

    static Coefficients makePeaking (double sr, double freq, double q, double gainDb) noexcept;
    static Coefficients makeLowShelf (double sr, double freq, double q, double gainDb) noexcept;
    static Coefficients makeHighShelf (double sr, double freq, double q, double gainDb) noexcept;

    void updateCoefficients (const std::array<float, parameters>& values) noexcept;

    double sampleRate { 48000.0 };
    double smoothCoeff { 1.0 };
    std::array<float, parameters> targets {};
    std::array<float, parameters> current {};
    std::array<std::array<Biquad, 2>, 6> filters {};
};
}
