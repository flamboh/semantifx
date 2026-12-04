#pragma once

#include "../CaptureBuffer.h"

#include <BinaryData.h>
#include <juce_audio_basics/juce_audio_basics.h>
#include <juce_audio_formats/juce_audio_formats.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace semantifx::engine
{
class AuditionPlayer final
{
public:
    static constexpr int kBuiltinLoopCount = 3;
    static constexpr int kUserLoopSlot = 3;

    struct LoopData
    {
        std::string name;
        double sourceSampleRate { 48000.0 };
        double preparedSampleRate { 48000.0 };
        std::vector<float> sourceLeft;
        std::vector<float> sourceRight;
        std::vector<float> playbackLeft;
        std::vector<float> playbackRight;
    };

    AuditionPlayer()
    {
        formatManager.registerBasicFormats();
        loadBuiltinFromMemory (0, "Guitar", BinaryData::dry_guitar_wav, BinaryData::dry_guitar_wavSize);
        loadBuiltinFromMemory (1, "Drums", BinaryData::dry_drums_wav, BinaryData::dry_drums_wavSize);
        loadBuiltinFromMemory (2, "Piano", BinaryData::dry_piano_wav, BinaryData::dry_piano_wavSize);
        prepare (48000.0);
    }

    void prepare (double newSampleRate)
    {
        const double sr = std::max (newSampleRate, 1.0);
        std::lock_guard<std::mutex> lock (loadMutex);
        hostSampleRate = sr;

        for (int i = 0; i < kBuiltinLoopCount; ++i)
        {
            if (auto src = builtinLoops[static_cast<std::size_t> (i)])
            {
                auto resampled = makeResampledCopy (*src, sr);
                builtinLoops[static_cast<std::size_t> (i)] = resampled;
            }
        }
        if (userLoop)
            userLoop = makeResampledCopy (*userLoop, sr);

        publishActiveBufferLocked();
    }

    void selectBuiltinLoop (int index)
    {
        const int clamped = std::clamp (index, 0, kBuiltinLoopCount - 1);
        std::lock_guard<std::mutex> lock (loadMutex);
        selectedLoopIndex.store (clamped, std::memory_order_release);
        publishActiveBufferLocked();
        playhead.store (0, std::memory_order_release);
    }

    bool loadUserFile (const juce::File& file, std::string* errorOut = nullptr)
    {
        if (! file.existsAsFile())
        {
            if (errorOut != nullptr)
                *errorOut = "Audio file not found";
            return false;
        }

        std::unique_ptr<juce::AudioFormatReader> reader (formatManager.createReaderFor (file));
        if (! reader || reader->lengthInSamples <= 0)
        {
            if (errorOut != nullptr)
                *errorOut = "Unsupported or empty audio file";
            return false;
        }

        const int maxSamples = static_cast<int> (std::min<juce::int64> (
            reader->lengthInSamples,
            static_cast<juce::int64> (std::max (1.0, reader->sampleRate) * 60.0)));
        juce::AudioBuffer<float> temp (static_cast<int> (std::max<unsigned int> (1u, reader->numChannels)),
                                       maxSamples);
        reader->read (&temp, 0, maxSamples, 0, true, true);

        auto loop = std::make_shared<LoopData>();
        loop->name = file.getFileNameWithoutExtension().toStdString();
        loop->sourceSampleRate = std::max (reader->sampleRate, 1.0);
        loop->sourceLeft.assign (temp.getReadPointer (0), temp.getReadPointer (0) + maxSamples);
        if (temp.getNumChannels() >= 2)
            loop->sourceRight.assign (temp.getReadPointer (1), temp.getReadPointer (1) + maxSamples);
        else
            loop->sourceRight = loop->sourceLeft;

        std::lock_guard<std::mutex> lock (loadMutex);
        userLoop = makeResampledCopy (*loop, hostSampleRate);
        selectedLoopIndex.store (kUserLoopSlot, std::memory_order_release);
        publishActiveBufferLocked();
        playhead.store (0, std::memory_order_release);
        return true;
    }

    void setPlaying (bool shouldPlay) noexcept
    {
        playing.store (shouldPlay, std::memory_order_release);
    }

    bool isPlaying() const noexcept
    {
        return playing.load (std::memory_order_acquire);
    }

    void togglePlaying() noexcept
    {
        const bool wasPlaying = playing.load (std::memory_order_acquire);
        playing.store (! wasPlaying, std::memory_order_release);
    }

    void setLiveMicEnabled (bool shouldEnable) noexcept
    {
        liveMicEnabled.store (shouldEnable, std::memory_order_release);
    }

    bool isLiveMicEnabled() const noexcept
    {
        return liveMicEnabled.load (std::memory_order_acquire);
    }

    void setGainDb (float db) noexcept
    {
        const float clamped = std::clamp (db, -36.0f, 12.0f);
        gainLinear.store (std::pow (10.0f, clamped / 20.0f), std::memory_order_release);
    }

    float getGainDb() const noexcept
    {
        const float lin = gainLinear.load (std::memory_order_acquire);
        return (lin > 1e-6f) ? 20.0f * std::log10 (lin) : -120.0f;
    }

    int getSelectedLoopIndex() const noexcept
    {
        return selectedLoopIndex.load (std::memory_order_acquire);
    }

    std::string getCurrentLoopName() const
    {
        std::lock_guard<std::mutex> lock (loadMutex);
        const int idx = selectedLoopIndex.load (std::memory_order_acquire);
        if (idx == kUserLoopSlot && userLoop)
            return userLoop->name;
        if (idx >= 0 && idx < kBuiltinLoopCount && builtinLoops[static_cast<std::size_t> (idx)])
            return builtinLoops[static_cast<std::size_t> (idx)]->name;
        return "Guitar";
    }

    float getLoopPositionNormalized() const noexcept
    {
        const int slot = activeAudioSlot.load (std::memory_order_acquire);
        const auto* data = audioSlots[static_cast<std::size_t> (slot)].get();
        if (data == nullptr || data->playbackLeft.empty())
            return 0.0f;
        const float seek = pendingSeek.load (std::memory_order_acquire);
        if (seek >= 0.0f)
            return seek;
        const auto pos = playhead.load (std::memory_order_relaxed);
        return static_cast<float> (pos % data->playbackLeft.size())
             / static_cast<float> (data->playbackLeft.size());
    }

    void seekNormalized (float position) noexcept
    {
        pendingSeek.store (std::clamp (position, 0.0f, 1.0f), std::memory_order_release);
    }

    double getLoopDurationSeconds() const noexcept
    {
        const int slot = activeAudioSlot.load (std::memory_order_acquire);
        const auto* data = audioSlots[static_cast<std::size_t> (slot)].get();
        if (data == nullptr || data->preparedSampleRate <= 0.0)
            return 0.0;
        return static_cast<double> (data->playbackLeft.size()) / data->preparedSampleRate;
    }

    void process (float* const* channels, int numChannels, int numSamples, bool overwrite = true) noexcept
    {
        if (channels == nullptr || numChannels <= 0 || numSamples <= 0)
            return;

        if (overwrite)
        {
            for (int ch = 0; ch < numChannels; ++ch)
                if (channels[ch] != nullptr)
                    std::fill_n (channels[ch], numSamples, 0.0f);
        }

        if (! playing.load (std::memory_order_acquire))
            return;

        const int slot = activeAudioSlot.load (std::memory_order_acquire);
        const auto* data = audioSlots[static_cast<std::size_t> (slot)].get();
        if (data == nullptr || data->playbackLeft.empty())
            return;

        const std::size_t len = data->playbackLeft.size();
        const float gain = gainLinear.load (std::memory_order_acquire);
        std::size_t pos = playhead.load (std::memory_order_relaxed) % len;
        const float seek = pendingSeek.exchange (-1.0f, std::memory_order_acq_rel);
        if (seek >= 0.0f)
            pos = std::min (len - 1u, static_cast<std::size_t> (static_cast<double> (seek) * static_cast<double> (len)));

        for (int n = 0; n < numSamples; ++n)
        {
            const float l = data->playbackLeft[pos] * gain;
            const float r = data->playbackRight[pos] * gain;
            if (numChannels == 1)
            {
                if (channels[0] != nullptr)
                    channels[0][n] = overwrite ? (0.5f * (l + r)) : (channels[0][n] + 0.5f * (l + r));
            }
            else
            {
                if (channels[0] != nullptr)
                    channels[0][n] = overwrite ? l : (channels[0][n] + l);
                if (channels[1] != nullptr)
                    channels[1][n] = overwrite ? r : (channels[1][n] + r);
            }
            pos = (pos + 1u) % len;
        }

        playhead.store (pos, std::memory_order_relaxed);
    }

    bool populateCaptureFromCurrentLoop (CaptureBuffer& capture) const
    {
        std::shared_ptr<const LoopData> loop;
        {
            std::lock_guard<std::mutex> lock (loadMutex);
            const int idx = selectedLoopIndex.load (std::memory_order_acquire);
            if (idx == kUserLoopSlot && userLoop)
                loop = userLoop;
            else if (idx >= 0 && idx < kBuiltinLoopCount)
                loop = builtinLoops[static_cast<std::size_t> (idx)];
        }

        if (! loop || loop->playbackLeft.empty())
            return false;

        const std::size_t total = loop->playbackLeft.size();
        const std::size_t maxSamples = std::min<std::size_t> (
            total,
            static_cast<std::size_t> (std::max<long long> (1ll, std::llround (loop->preparedSampleRate * 8.0))));

        constexpr std::size_t kChunk = 512u;
        for (std::size_t off = 0; off < maxSamples; off += kChunk)
        {
            const int count = static_cast<int> (std::min (kChunk, maxSamples - off));
            const std::array<const float*, 2> ptrs {
                loop->playbackLeft.data() + off,
                loop->playbackRight.data() + off
            };
            capture.push (ptrs.data(), 2, count);
        }
        return true;
    }

private:
    void loadBuiltinFromMemory (int index, const char* name, const void* data, int dataSize)
    {
        if (data == nullptr || dataSize <= 0)
            return;
        auto stream = std::make_unique<juce::MemoryInputStream> (data, static_cast<std::size_t> (dataSize), false);
        std::unique_ptr<juce::AudioFormatReader> reader (formatManager.createReaderFor (std::move (stream)));
        if (! reader || reader->lengthInSamples <= 0)
            return;

        const int numSamples = static_cast<int> (reader->lengthInSamples);
        juce::AudioBuffer<float> temp (static_cast<int> (std::max<unsigned int> (1u, reader->numChannels)),
                                       numSamples);
        reader->read (&temp, 0, numSamples, 0, true, true);

        auto loop = std::make_shared<LoopData>();
        loop->name = name;
        loop->sourceSampleRate = std::max (reader->sampleRate, 1.0);
        loop->sourceLeft.assign (temp.getReadPointer (0), temp.getReadPointer (0) + numSamples);
        if (temp.getNumChannels() >= 2)
            loop->sourceRight.assign (temp.getReadPointer (1), temp.getReadPointer (1) + numSamples);
        else
            loop->sourceRight = loop->sourceLeft;
        loop->preparedSampleRate = loop->sourceSampleRate;
        loop->playbackLeft = loop->sourceLeft;
        loop->playbackRight = loop->sourceRight;

        builtinLoops[static_cast<std::size_t> (index)] = std::move (loop);
    }

    static std::shared_ptr<LoopData> makeResampledCopy (const LoopData& src, double targetSr)
    {
        auto dst = std::make_shared<LoopData>();
        dst->name = src.name;
        dst->sourceSampleRate = src.sourceSampleRate;
        dst->preparedSampleRate = targetSr;
        dst->sourceLeft = src.sourceLeft;
        dst->sourceRight = src.sourceRight;

        if (src.sourceLeft.empty())
            return dst;

        if (std::abs (src.sourceSampleRate - targetSr) < 0.5)
        {
            dst->playbackLeft = src.sourceLeft;
            dst->playbackRight = src.sourceRight;
            return dst;
        }

        const double ratio = src.sourceSampleRate / targetSr;
        const std::size_t outLen = std::max<std::size_t> (
            1u,
            static_cast<std::size_t> (std::llround (static_cast<double> (src.sourceLeft.size()) / ratio)));
        dst->playbackLeft.resize (outLen, 0.0f);
        dst->playbackRight.resize (outLen, 0.0f);

        juce::LagrangeInterpolator interpL;
        juce::LagrangeInterpolator interpR;
        interpL.reset();
        interpR.reset();
        interpL.process (ratio, src.sourceLeft.data(), dst->playbackLeft.data(), static_cast<int> (outLen));
        interpR.process (ratio, src.sourceRight.data(), dst->playbackRight.data(), static_cast<int> (outLen));
        return dst;
    }

    void publishActiveBufferLocked()
    {
        const int idx = selectedLoopIndex.load (std::memory_order_acquire);
        std::shared_ptr<LoopData> chosen;
        if (idx == kUserLoopSlot && userLoop)
            chosen = userLoop;
        else if (idx >= 0 && idx < kBuiltinLoopCount)
            chosen = builtinLoops[static_cast<std::size_t> (idx)];

        const int nextSlot = (activeAudioSlot.load (std::memory_order_acquire) + 1) % kRingSlots;
        audioSlots[static_cast<std::size_t> (nextSlot)] = std::move (chosen);
        activeAudioSlot.store (nextSlot, std::memory_order_release);
    }

    static constexpr int kRingSlots = 4;

    juce::AudioFormatManager formatManager;
    mutable std::mutex loadMutex;
    double hostSampleRate { 48000.0 };
    std::array<std::shared_ptr<LoopData>, kBuiltinLoopCount> builtinLoops {};
    std::shared_ptr<LoopData> userLoop;
    std::array<std::shared_ptr<LoopData>, kRingSlots> audioSlots {};
    std::atomic<int> activeAudioSlot { 0 };
    std::atomic<int> selectedLoopIndex { 0 };
    std::atomic<std::size_t> playhead { 0 };
    std::atomic<bool> playing { false };
    std::atomic<bool> liveMicEnabled { false };
    std::atomic<float> gainLinear { 1.0f };
    std::atomic<float> pendingSeek { -1.0f };
};
}
