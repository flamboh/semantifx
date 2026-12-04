#pragma once

#include "Effect.h"
#include "../generated/DspConstants.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <functional>
#include <memory>
#include <vector>

namespace semantifx::dsp
{
class Convolver
{
public:
    virtual ~Convolver() = default;
    virtual void prepare (double sampleRate, int maxBlock, int numChannels) = 0;
    virtual void setImpulseResponse (const float* const* irChannels, int irLength) = 0;
    virtual void reset() = 0;
    virtual void process (float* const* channels, int numChannels, int numSamples) = 0;
};

struct ReverbResources
{
    const char* noiseTablePath {};
    std::function<std::unique_ptr<Convolver>()> convolverFactory;
};

struct ReverbBasis
{
    double sampleRate {};
    int irLength {};
    std::array<std::array<std::vector<float>, 2>, kReverbBandCount> bands;
};

class PartitionedFftConvolver final : public Convolver
{
public:
    PartitionedFftConvolver();
    ~PartitionedFftConvolver() override;

    void prepare (double sampleRate, int maxBlock, int numChannels) override;
    void setImpulseResponse (const float* const* irChannels, int irLength) override;
    void reset() override;
    void process (float* const* channels, int numChannels, int numSamples) override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

class ReverbEffect final : public Effect
{
public:
    static constexpr int parameters = 6;
    static constexpr int kNumChannels = 2;

    explicit ReverbEffect (std::unique_ptr<Convolver> convolver = nullptr);

    static std::shared_ptr<const ReverbBasis> getOrCreateBasis (double sampleRate);
    static void synthesizeImpulseResponse (const ReverbBasis& basis,
                                           const std::array<float, 5>& irParams,
                                           std::array<std::vector<float>, 2>& outIr);

    bool impulseResponseDirty() const noexcept { return dirty.load (std::memory_order_acquire); }
    void syncAtomicIrTargets (const float* values) noexcept;
    void rebuildImpulseResponse();

    void prepare (double sampleRate, int maxBlockSize) override;
    void reset() override;
    void setTargets (const float* values) override;
    void snapSmoothers() override;
    void process (float* const* channels, int numChannels, int numSamples) override;
    int parameterCount() const override { return parameters; }

private:
    std::atomic<double> sampleRate { 48000.0 };
    double smoothCoeff { 1.0 };
    int maxBlockSize { 512 };
    std::shared_ptr<const ReverbBasis> basis;
    std::array<float, parameters> targets {};
    std::array<float, parameters> current {};
    std::array<std::atomic<float>, parameters> targetValues {};
    std::array<std::atomic<float>, 5> lastBuiltIrParams {};
    std::array<std::vector<float>, 2> impulse;
    std::array<std::vector<float>, 2> dryBuffer;
    std::array<std::vector<float>, 2> wetBuffer;
    std::unique_ptr<Convolver> convolver;
    std::atomic<bool> dirty { false };
    std::atomic<bool> impulseReady { false };
    std::atomic<bool> hasBuiltIr { false };
};
}
