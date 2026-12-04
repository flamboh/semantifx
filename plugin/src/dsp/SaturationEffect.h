#pragma once

#include "Effect.h"
#include "../generated/DspConstants.h"

#include <array>
#include <atomic>
#include <cstdint>

namespace semantifx::dsp
{
class SaturationEffect final : public Effect
{
public:
    static constexpr int parameters = 7;

    SaturationEffect();

    void prepare (double sampleRate, int maxBlockSize) override;
    void reset() override;
    void setTargets (const float* values) override;
    void snapSmoothers() override;
    void process (float* const* channels, int numChannels, int numSamples) override;
    int parameterCount() const override { return parameters; }
    int latencySamples() const noexcept override { return static_cast<int> (kHalfbandGroupDelay1x); }

    float getInputPeak() const noexcept { return lastInputPeak.load (std::memory_order_relaxed); }
    float getHissGate() const noexcept { return lastHissGate.load (std::memory_order_relaxed); }

private:
    struct ChannelState
    {
        std::array<double, 16> upHistory {};
        std::array<double, 32> downHistory {};
        std::array<double, 16> dryDelay {};
        std::size_t upPos {};
        std::size_t downPos {};
        std::size_t dryPos {};
        double dcPrevIn {};
        double dcPrevOut {};
        double toneState {};
        double hissLpState {};
        double hissHpPrevIn {};
        double hissHpPrevOut {};

        void reset() noexcept;
    };

    static double waveshape (double v, double wTube, double wTape, double wFuzz) noexcept;

    double sampleRate { 48000.0 };
    double smoothCoeff { 1.0 };
    double rDc {};
    double aEnv {};
    double aHissLp {};
    double aHissHp {};
    double envState {};
    std::uint32_t hissSampleIndex {};
    std::array<float, parameters> targets {};
    std::array<float, parameters> current {};
    std::array<ChannelState, 2> state {};
    std::atomic<float> lastInputPeak { 0.0f };
    std::atomic<float> lastHissGate { 0.0f };
};
}
