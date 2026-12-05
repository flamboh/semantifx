#include "ChainEngine.h"

#include "../dsp/DenormalGuard.h"
#include "../dsp/FiniteAudio.h"

#include <algorithm>

namespace semantifx::engine
{
ChainEngine::ChainEngine (const dsp::ReverbResources& reverbResources)
{
    for (int slotIdx = 0; slotIdx < slots::kSlotCount; ++slotIdx)
    {
        const auto slot = slots::slotAt (slotIdx);
        const auto& typeSpec = protocol::effectTypes[static_cast<std::size_t> (slot.typeIndex)];
        effects[static_cast<std::size_t> (slotIdx)] = dsp::makeEffect (typeSpec.name, reverbResources);
        for (std::size_t p = 0; p < typeSpec.parameterCount; ++p)
        {
            const float defVal = protocol::parameters[typeSpec.firstParameter + p].defaultValue;
            rawParams[static_cast<std::size_t> (slotIdx)][p].store (defVal, std::memory_order_relaxed);
        }
        bypassed[static_cast<std::size_t> (slotIdx)].store (false, std::memory_order_relaxed);
    }
}

void ChainEngine::prepare (double sampleRate, int maxBlockSize)
{
    currentSampleRate = std::max (sampleRate, 1.0);
    currentMaxBlockSize = std::max (maxBlockSize, 1);
    for (auto& effect : effects)
        if (effect)
            effect->prepare (currentSampleRate, currentMaxBlockSize);
    limiter.prepare (currentSampleRate);
    latencyPad.reset();
    previousPacked = {};
    previousActive.fill (false);
    snapAll();
}

void ChainEngine::reset()
{
    for (auto& effect : effects)
        if (effect)
            effect->reset();
    limiter.reset();
    latencyPad.reset();
    previousActive.fill (false);
}

void ChainEngine::setComposition (const slots::Composition& composition) noexcept
{
    atomicComposition.store (composition);
}

slots::Composition ChainEngine::getComposition() const
{
    return atomicComposition.load();
}

slots::PackedComposition ChainEngine::getPackedComposition() const noexcept
{
    return atomicComposition.loadPacked();
}

void ChainEngine::setSlotRawParameters (int slotIndex, const float* values) noexcept
{
    if (slotIndex < 0 || slotIndex >= slots::kSlotCount || values == nullptr)
        return;
    const auto slot = slots::slotAt (slotIndex);
    const auto& typeSpec = protocol::effectTypes[static_cast<std::size_t> (slot.typeIndex)];
    for (std::size_t p = 0; p < typeSpec.parameterCount; ++p)
        rawParams[static_cast<std::size_t> (slotIndex)][p].store (values[p], std::memory_order_release);
}

void ChainEngine::setSlotRawParameter (int slotIndex, int paramIndex, float value) noexcept
{
    if (slotIndex < 0 || slotIndex >= slots::kSlotCount)
        return;
    const auto slot = slots::slotAt (slotIndex);
    const auto& typeSpec = protocol::effectTypes[static_cast<std::size_t> (slot.typeIndex)];
    if (paramIndex < 0 || paramIndex >= static_cast<int> (typeSpec.parameterCount))
        return;
    rawParams[static_cast<std::size_t> (slotIndex)][static_cast<std::size_t> (paramIndex)].store (
        value, std::memory_order_release);
}

float ChainEngine::getSlotRawParameter (int slotIndex, int paramIndex) const noexcept
{
    if (slotIndex < 0 || slotIndex >= slots::kSlotCount)
        return 0.0f;
    const auto slot = slots::slotAt (slotIndex);
    const auto& typeSpec = protocol::effectTypes[static_cast<std::size_t> (slot.typeIndex)];
    if (paramIndex < 0 || paramIndex >= static_cast<int> (typeSpec.parameterCount))
        return 0.0f;
    return rawParams[static_cast<std::size_t> (slotIndex)][static_cast<std::size_t> (paramIndex)].load (
        std::memory_order_acquire);
}

void ChainEngine::setSlotBypassed (int slotIndex, bool shouldBypass) noexcept
{
    if (slotIndex < 0 || slotIndex >= slots::kSlotCount)
        return;
    bypassed[static_cast<std::size_t> (slotIndex)].store (shouldBypass, std::memory_order_release);
}

bool ChainEngine::isSlotBypassed (int slotIndex) const noexcept
{
    if (slotIndex < 0 || slotIndex >= slots::kSlotCount)
        return false;
    return bypassed[static_cast<std::size_t> (slotIndex)].load (std::memory_order_acquire);
}

void ChainEngine::setAmount (float newAmount) noexcept
{
    amount.store (std::clamp (newAmount, 0.0f, 1.0f), std::memory_order_release);
}

float ChainEngine::getAmount() const noexcept
{
    return amount.load (std::memory_order_acquire);
}

void ChainEngine::setLimiterEnabled (bool enabled) noexcept
{
    limiter.setEnabled (enabled);
}

bool ChainEngine::isLimiterEnabled() const noexcept
{
    return limiter.isEnabled();
}

void ChainEngine::setLimiterCeilingDb (float ceilingDb) noexcept
{
    limiter.setCeilingDb (ceilingDb);
}

float ChainEngine::getLimiterCeilingDb() const noexcept
{
    return limiter.getCeilingDb();
}

float ChainEngine::getLimiterGainReductionDb() const noexcept
{
    return limiter.getGainReductionDb();
}

void ChainEngine::setConstantLatencyEnabled (bool enabled) noexcept
{
    constantLatencyEnabled.store (enabled, std::memory_order_release);
}

bool ChainEngine::isConstantLatencyEnabled() const noexcept
{
    return constantLatencyEnabled.load (std::memory_order_acquire);
}

int ChainEngine::getReportedLatencySamples() const noexcept
{
    return constantLatencyEnabled.load (std::memory_order_acquire)
        ? dsp::kConstantChainLatencySamples
        : 0;
}

void ChainEngine::snapAll()
{
    const float amt = amount.load (std::memory_order_acquire);
    std::array<float, kMaxParamsPerSlot> rawCopy {};
    std::array<float, kMaxParamsPerSlot> morphed {};

    for (int slotIdx = 0; slotIdx < slots::kSlotCount; ++slotIdx)
    {
        auto* effect = effects[static_cast<std::size_t> (slotIdx)].get();
        if (effect == nullptr)
            continue;
        const auto slot = slots::slotAt (slotIdx);
        const auto& typeSpec = protocol::effectTypes[static_cast<std::size_t> (slot.typeIndex)];
        for (std::size_t p = 0; p < typeSpec.parameterCount; ++p)
            rawCopy[p] = rawParams[static_cast<std::size_t> (slotIdx)][p].load (std::memory_order_acquire);
        slots::morphSlotParameters (slot.typeIndex, rawCopy.data(), morphed.data(), amt);
        effect->setTargets (morphed.data());
        effect->snapSmoothers();
    }

    const auto packed = atomicComposition.loadPacked();
    previousPacked = packed;
    std::array<int, slots::kMaxChainLength> chainSlots {};
    const int chainLen = slots::unpackSlotIndices (packed, chainSlots);
    int activeLatency = 0;
    for (int i = 0; i < chainLen; ++i)
    {
        const int slotIdx = chainSlots[static_cast<std::size_t> (i)];
        if (! bypassed[static_cast<std::size_t> (slotIdx)].load (std::memory_order_acquire))
            activeLatency += effects[static_cast<std::size_t> (slotIdx)]->latencySamples();
    }
    latencyPad.setTargetDelay (dsp::kConstantChainLatencySamples - activeLatency);
    latencyPad.snap();
    limiter.snap();
}

void ChainEngine::rebuildDirtyReverbs()
{
    const float amt = amount.load (std::memory_order_acquire);
    std::array<float, kMaxParamsPerSlot> rawCopy {};
    std::array<float, kMaxParamsPerSlot> morphed {};

    for (int slotIdx = 0; slotIdx < slots::kSlotCount; ++slotIdx)
    {
        auto* reverb = dynamic_cast<dsp::ReverbEffect*> (effects[static_cast<std::size_t> (slotIdx)].get());
        if (reverb == nullptr)
            continue;
        const auto slot = slots::slotAt (slotIdx);
        const auto& typeSpec = protocol::effectTypes[static_cast<std::size_t> (slot.typeIndex)];
        for (std::size_t p = 0; p < typeSpec.parameterCount; ++p)
            rawCopy[p] = rawParams[static_cast<std::size_t> (slotIdx)][p].load (std::memory_order_acquire);
        slots::morphSlotParameters (slot.typeIndex, rawCopy.data(), morphed.data(), amt);
        reverb->syncAtomicIrTargets (morphed.data());
        if (reverb->impulseResponseDirty())
            reverb->rebuildImpulseResponse();
    }
}

void ChainEngine::process (float* const* channels, int numChannels, int numSamples,
                           const SlotTap* tap)
{
    dsp::DenormalGuard denormalGuard;
    const int channelCount = std::clamp (numChannels, 0, 2);
    dsp::sanitizeAudio (channels, channelCount, numSamples);
    if (channelCount == 0 || numSamples <= 0)
        return;

    slots::PackedComposition packed = previousPacked;
    atomicComposition.tryLoadPacked (packed);
    std::array<int, slots::kMaxChainLength> chainSlots {};
    const int chainLen = slots::unpackSlotIndices (packed, chainSlots);
    const float amt = amount.load (std::memory_order_acquire);

    std::array<bool, slots::kSlotCount> nowActive {};
    for (int i = 0; i < chainLen; ++i)
    {
        const int slotIdx = chainSlots[static_cast<std::size_t> (i)];
        if (! bypassed[static_cast<std::size_t> (slotIdx)].load (std::memory_order_acquire))
            nowActive[static_cast<std::size_t> (slotIdx)] = true;
    }

    int activeLatency = 0;
    std::array<float, kMaxParamsPerSlot> rawCopy {};
    std::array<float, kMaxParamsPerSlot> morphed {};
    const int inspectedSlot = (tap != nullptr) ? tap->inspectedSlotIndex : -1;
    bool tappedInspected = false;

    for (int i = 0; i < chainLen; ++i)
    {
        const int slotIdx = chainSlots[static_cast<std::size_t> (i)];
        const bool isInspected = (slotIdx == inspectedSlot);
        if (isInspected && tap != nullptr && tap->onPre != nullptr)
        {
            tap->onPre (tap->context, channels, channelCount, numSamples);
            tappedInspected = true;
        }

        if (nowActive[static_cast<std::size_t> (slotIdx)])
        {
            auto* effect = effects[static_cast<std::size_t> (slotIdx)].get();
            if (effect != nullptr)
            {
                const auto slot = slots::slotAt (slotIdx);
                const auto& typeSpec = protocol::effectTypes[static_cast<std::size_t> (slot.typeIndex)];
                for (std::size_t p = 0; p < typeSpec.parameterCount; ++p)
                    rawCopy[p] = rawParams[static_cast<std::size_t> (slotIdx)][p].load (std::memory_order_acquire);

                slots::morphSlotParameters (slot.typeIndex, rawCopy.data(), morphed.data(), amt);
                effect->setTargets (morphed.data());

                if (! previousActive[static_cast<std::size_t> (slotIdx)])
                {
                    effect->reset();
                    effect->snapSmoothers();
                }

                effect->process (channels, channelCount, numSamples);
                activeLatency += effect->latencySamples();
            }
        }

        if (isInspected && tap != nullptr && tap->onPost != nullptr)
            tap->onPost (tap->context, channels, channelCount, numSamples);
    }

    if (! tappedInspected && inspectedSlot < 0 && tap != nullptr)
    {
        if (tap->onPost != nullptr)
            tap->onPost (tap->context, channels, channelCount, numSamples);
    }

    previousPacked = packed;
    previousActive = nowActive;

    if (constantLatencyEnabled.load (std::memory_order_acquire))
    {
        latencyPad.setTargetDelay (dsp::kConstantChainLatencySamples - activeLatency);
        latencyPad.process (channels, channelCount, numSamples);
    }

    limiter.process (channels, channelCount, numSamples);
    dsp::sanitizeAudio (channels, channelCount, numSamples);
}

dsp::Effect* ChainEngine::getEffect (int slotIndex) noexcept
{
    if (slotIndex < 0 || slotIndex >= slots::kSlotCount)
        return nullptr;
    return effects[static_cast<std::size_t> (slotIndex)].get();
}

const dsp::Effect* ChainEngine::getEffect (int slotIndex) const noexcept
{
    if (slotIndex < 0 || slotIndex >= slots::kSlotCount)
        return nullptr;
    return effects[static_cast<std::size_t> (slotIndex)].get();
}
}
