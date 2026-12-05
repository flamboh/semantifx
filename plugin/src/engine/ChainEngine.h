#pragma once

#include "../SlotPool.h"
#include "../dsp/ConstantLatencyPad.h"
#include "../dsp/Effect.h"
#include "../dsp/EffectFactory.h"
#include "../dsp/ReverbEffect.h"
#include "../dsp/TruePeakLimiter.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>

namespace semantifx::engine
{
struct SlotTap
{
    int inspectedSlotIndex { -1 };
    void* context { nullptr };
    void (*onPre) (void*, const float* const*, int, int) noexcept { nullptr };
    void (*onPost) (void*, const float* const*, int, int) noexcept { nullptr };
};

class ChainEngine final
{
public:
    static constexpr int kMaxParamsPerSlot = 18;

    explicit ChainEngine (const dsp::ReverbResources& reverbResources = {});

    void prepare (double sampleRate, int maxBlockSize);
    void reset();

    void setComposition (const slots::Composition& composition) noexcept;
    slots::Composition getComposition() const;
    slots::PackedComposition getPackedComposition() const noexcept;

    void setSlotRawParameters (int slotIndex, const float* values) noexcept;
    void setSlotRawParameter (int slotIndex, int paramIndex, float value) noexcept;
    float getSlotRawParameter (int slotIndex, int paramIndex) const noexcept;

    void setSlotBypassed (int slotIndex, bool bypassed) noexcept;
    bool isSlotBypassed (int slotIndex) const noexcept;

    void setAmount (float newAmount) noexcept;
    float getAmount() const noexcept;

    void setLimiterEnabled (bool enabled) noexcept;
    bool isLimiterEnabled() const noexcept;
    void setLimiterCeilingDb (float ceilingDb) noexcept;
    float getLimiterCeilingDb() const noexcept;
    float getLimiterGainReductionDb() const noexcept;

    void setConstantLatencyEnabled (bool enabled) noexcept;
    bool isConstantLatencyEnabled() const noexcept;
    int getReportedLatencySamples() const noexcept;

    void snapAll();
    void rebuildDirtyReverbs();

    void process (float* const* channels, int numChannels, int numSamples,
                  const SlotTap* tap = nullptr);

    dsp::Effect* getEffect (int slotIndex) noexcept;
    const dsp::Effect* getEffect (int slotIndex) const noexcept;

private:
    std::array<std::unique_ptr<dsp::Effect>, slots::kSlotCount> effects;
    slots::AtomicComposition atomicComposition;
    std::array<std::array<std::atomic<float>, kMaxParamsPerSlot>, slots::kSlotCount> rawParams {};
    std::array<std::atomic<bool>, slots::kSlotCount> bypassed {};
    std::atomic<float> amount { 1.0f };
    std::atomic<bool> constantLatencyEnabled { true };

    dsp::ConstantLatencyPad latencyPad;
    dsp::TruePeakLimiter limiter;

    slots::PackedComposition previousPacked {};
    std::array<bool, slots::kSlotCount> previousActive {};
    double currentSampleRate { 48000.0 };
    int currentMaxBlockSize { 512 };
};
}
