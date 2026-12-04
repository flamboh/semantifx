#pragma once

#include "dsp/DenormalGuard.h"
#include "dsp/ReverbEffect.h"

#include <juce_dsp/juce_dsp.h>

#include <algorithm>
#include <atomic>
#include <utility>

namespace semantifx::dsp
{
class JuceConvolver final : public Convolver
{
public:
    explicit JuceConvolver (juce::dsp::ConvolutionMessageQueue& sharedQueue)
        : convolution (sharedQueue)
    {
    }

    ~JuceConvolver() override
    {
        drainMailbox();
    }

    void prepare (double sampleRate, int maxBlock, int numChannels) override
    {
        drainMailbox();
        resetRequested.store (false, std::memory_order_release);
        configuredSampleRate = std::max (sampleRate, 1.0);
        configuredChannels = std::clamp (numChannels, 1, ReverbEffect::kNumChannels);
        const juce::dsp::ProcessSpec spec {
            configuredSampleRate,
            static_cast<juce::uint32> (std::max (1, maxBlock)),
            static_cast<juce::uint32> (configuredChannels)
        };
        convolution.prepare (spec);
    }

    void setImpulseResponse (const float* const* irChannels, int irLength) override
    {
        reclaimShells();
        if (irChannels == nullptr || irLength <= 0)
        {
            if (auto* stale = pending.exchange (nullptr, std::memory_order_acq_rel))
                delete stale;
            resetRequested.store (true, std::memory_order_release);
            return;
        }

        auto* fresh = new Pending {};
        fresh->buffer.setSize (ReverbEffect::kNumChannels, irLength);
        for (int channel = 0; channel < ReverbEffect::kNumChannels; ++channel)
        {
            auto* destination = fresh->buffer.getWritePointer (channel);
            if (irChannels[channel] != nullptr)
                std::copy_n (irChannels[channel], irLength, destination);
            else
                std::fill_n (destination, irLength, 0.0f);
        }
        fresh->sampleRate = configuredSampleRate;

        if (auto* superseded = pending.exchange (fresh, std::memory_order_acq_rel))
            delete superseded;
    }

    void reset() override
    {
        convolution.reset();
    }

    void process (float* const* channels, int numChannels, int numSamples) override
    {
        if (resetRequested.exchange (false, std::memory_order_acq_rel))
            convolution.reset();
        returnSpare();
        if (auto* box = pending.exchange (nullptr, std::memory_order_acq_rel))
        {
            convolution.loadImpulseResponse (std::move (box->buffer), box->sampleRate,
                                             juce::dsp::Convolution::Stereo::yes,
                                             juce::dsp::Convolution::Trim::no,
                                             juce::dsp::Convolution::Normalise::no);
            parkShell (box);
        }

        DenormalGuard denormalGuard;
        const auto channelCount = std::clamp (std::min (numChannels, configuredChannels),
                                              0, ReverbEffect::kNumChannels);
        if (channels == nullptr || channelCount == 0 || numSamples <= 0)
            return;
        juce::dsp::AudioBlock<float> block (channels,
                                            static_cast<std::size_t> (channelCount),
                                            static_cast<std::size_t> (numSamples));
        juce::dsp::ProcessContextReplacing<float> context (block);
        convolution.process (context);
    }

private:
    struct Pending
    {
        juce::AudioBuffer<float> buffer;
        double sampleRate { 48000.0 };
    };

    void parkShell (Pending* shell) noexcept
    {
        auto* expected = static_cast<Pending*> (nullptr);
        if (shells.compare_exchange_strong (expected, shell,
                                            std::memory_order_acq_rel,
                                            std::memory_order_acquire))
            return;
        jassert (spare == nullptr);
        spare = shell;
    }

    void returnSpare() noexcept
    {
        if (spare == nullptr)
            return;
        auto* expected = static_cast<Pending*> (nullptr);
        if (shells.compare_exchange_strong (expected, spare,
                                            std::memory_order_acq_rel,
                                            std::memory_order_acquire))
            spare = nullptr;
    }

    void reclaimShells()
    {
        if (auto* shell = shells.exchange (nullptr, std::memory_order_acq_rel))
            delete shell;
    }

    void drainMailbox()
    {
        reclaimShells();
        if (auto* box = pending.exchange (nullptr, std::memory_order_acq_rel))
            delete box;
        if (spare != nullptr)
        {
            delete spare;
            spare = nullptr;
        }
    }

    juce::dsp::Convolution convolution;
    double configuredSampleRate { 48000.0 };
    int configuredChannels { ReverbEffect::kNumChannels };
    std::atomic<Pending*> pending { nullptr };
    std::atomic<Pending*> shells { nullptr };
    std::atomic<bool> resetRequested { false };
    Pending* spare { nullptr };
};
}
