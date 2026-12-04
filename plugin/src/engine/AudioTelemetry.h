#pragma once

#include "ChainEngine.h"

#include <juce_core/juce_core.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>

namespace semantifx::engine
{
class AudioTelemetry final
{
public:
    static constexpr int kFftSize = 4096;
    static constexpr int kFifoCapacity = 8192;

    struct MeterSnapshot
    {
        std::array<float, 2> inputRmsDb {{ -120.0f, -120.0f }};
        std::array<float, 2> inputPeakDb {{ -120.0f, -120.0f }};
        std::array<float, 2> inputPeakHoldDb {{ -120.0f, -120.0f }};
        std::array<bool, 2> inputClipped {{ false, false }};

        std::array<float, 2> outputRmsDb {{ -120.0f, -120.0f }};
        std::array<float, 2> outputPeakDb {{ -120.0f, -120.0f }};
        std::array<float, 2> outputPeakHoldDb {{ -120.0f, -120.0f }};
        std::array<bool, 2> outputClipped {{ false, false }};

        float shortTermLoudnessDb { -120.0f };
    };

    AudioTelemetry()
        : preFifo (kFifoCapacity),
          postFifo (kFifoCapacity)
    {
        reset();
    }

    void reset() noexcept
    {
        preFifo.reset();
        postFifo.reset();
        preBuffer.fill (0.0f);
        postBuffer.fill (0.0f);
        for (std::size_t ch = 0; ch < 2; ++ch)
        {
            inRmsDb[ch].store (-120.0f, std::memory_order_relaxed);
            inPeakDb[ch].store (-120.0f, std::memory_order_relaxed);
            inPeakHoldDb[ch].store (-120.0f, std::memory_order_relaxed);
            inClip[ch].store (false, std::memory_order_relaxed);
            outRmsDb[ch].store (-120.0f, std::memory_order_relaxed);
            outPeakDb[ch].store (-120.0f, std::memory_order_relaxed);
            outPeakHoldDb[ch].store (-120.0f, std::memory_order_relaxed);
            outClip[ch].store (false, std::memory_order_relaxed);
            inHoldCounter[ch] = 0;
            outHoldCounter[ch] = 0;
            inHoldStateDb[ch] = -120.0f;
            outHoldStateDb[ch] = -120.0f;
        }
        shortTermPower = 0.0;
        shortTermLoudnessDb.store (-120.0f, std::memory_order_relaxed);
    }

    void setInspectedSlotIndex (int slotIndex) noexcept
    {
        const int prev = inspectedSlotIndex.exchange (slotIndex, std::memory_order_relaxed);
        if (prev != slotIndex)
        {
            preFifo.reset();
            postFifo.reset();
        }
    }

    int getInspectedSlotIndex() const noexcept
    {
        return inspectedSlotIndex.load (std::memory_order_relaxed);
    }

    SlotTap makeSlotTap() noexcept
    {
        SlotTap tap;
        tap.inspectedSlotIndex = inspectedSlotIndex.load (std::memory_order_relaxed);
        tap.context = this;
        tap.onPre = &AudioTelemetry::onPreTap;
        tap.onPost = &AudioTelemetry::onPostTap;
        return tap;
    }

    void pushPreSlot (const float* const* channels, int numChannels, int numSamples) noexcept
    {
        pushMonoToFifo (preFifo, preBuffer, channels, numChannels, numSamples);
    }

    void pushPostSlot (const float* const* channels, int numChannels, int numSamples) noexcept
    {
        pushMonoToFifo (postFifo, postBuffer, channels, numChannels, numSamples);
    }

    int pullPreSamples (float* dest, int maxSamples) noexcept
    {
        return pullFromFifo (preFifo, preBuffer, dest, maxSamples);
    }

    int pullPostSamples (float* dest, int maxSamples) noexcept
    {
        return pullFromFifo (postFifo, postBuffer, dest, maxSamples);
    }

    void pushInputBlock (const float* const* channels, int numChannels,
                         int numSamples, double sampleRate) noexcept
    {
        updateStereoMeters (channels, numChannels, numSamples, sampleRate,
                            inRmsDb, inPeakDb, inPeakHoldDb, inClip,
                            inHoldStateDb, inHoldCounter, false);
    }

    void pushOutputBlock (const float* const* channels, int numChannels,
                          int numSamples, double sampleRate) noexcept
    {
        updateStereoMeters (channels, numChannels, numSamples, sampleRate,
                            outRmsDb, outPeakDb, outPeakHoldDb, outClip,
                            outHoldStateDb, outHoldCounter, true);
    }

    MeterSnapshot getMeters() const noexcept
    {
        MeterSnapshot snap;
        for (std::size_t ch = 0; ch < 2; ++ch)
        {
            snap.inputRmsDb[ch] = inRmsDb[ch].load (std::memory_order_relaxed);
            snap.inputPeakDb[ch] = inPeakDb[ch].load (std::memory_order_relaxed);
            snap.inputPeakHoldDb[ch] = inPeakHoldDb[ch].load (std::memory_order_relaxed);
            snap.inputClipped[ch] = inClip[ch].load (std::memory_order_relaxed);

            snap.outputRmsDb[ch] = outRmsDb[ch].load (std::memory_order_relaxed);
            snap.outputPeakDb[ch] = outPeakDb[ch].load (std::memory_order_relaxed);
            snap.outputPeakHoldDb[ch] = outPeakHoldDb[ch].load (std::memory_order_relaxed);
            snap.outputClipped[ch] = outClip[ch].load (std::memory_order_relaxed);
        }
        snap.shortTermLoudnessDb = shortTermLoudnessDb.load (std::memory_order_relaxed);
        return snap;
    }

    void clearClips() noexcept
    {
        for (std::size_t ch = 0; ch < 2; ++ch)
        {
            inClip[ch].store (false, std::memory_order_relaxed);
            outClip[ch].store (false, std::memory_order_relaxed);
        }
        clearHoldRequested.store (true, std::memory_order_relaxed);
    }

private:
    static void onPreTap (void* ctx, const float* const* channels,
                          int numChannels, int numSamples) noexcept
    {
        if (ctx != nullptr)
            static_cast<AudioTelemetry*> (ctx)->pushPreSlot (channels, numChannels, numSamples);
    }

    static void onPostTap (void* ctx, const float* const* channels,
                           int numChannels, int numSamples) noexcept
    {
        if (ctx != nullptr)
            static_cast<AudioTelemetry*> (ctx)->pushPostSlot (channels, numChannels, numSamples);
    }

    static float linearToDb (double lin) noexcept
    {
        if (lin <= 1e-6)
            return -120.0f;
        return static_cast<float> (std::max (-120.0, 20.0 * std::log10 (lin)));
    }

    static void pushMonoToFifo (juce::AbstractFifo& fifo,
                                std::array<float, kFifoCapacity>& buffer,
                                const float* const* channels,
                                int numChannels,
                                int numSamples) noexcept
    {
        if (channels == nullptr || numChannels <= 0 || numSamples <= 0 || channels[0] == nullptr)
            return;

        const int freeSpace = fifo.getFreeSpace();
        if (freeSpace < numSamples)
            fifo.finishedRead (std::min (fifo.getNumReady(), numSamples - freeSpace));

        const int toWrite = std::min (numSamples, fifo.getFreeSpace());
        if (toWrite <= 0)
            return;

        int start1 = 0, size1 = 0, start2 = 0, size2 = 0;
        fifo.prepareToWrite (toWrite, start1, size1, start2, size2);

        const float* inL = channels[0];
        const float* inR = (numChannels >= 2 && channels[1] != nullptr) ? channels[1] : inL;
        const int srcOffset = numSamples - toWrite;

        for (int i = 0; i < size1; ++i)
        {
            const float l = inL[srcOffset + i];
            const float r = inR[srcOffset + i];
            buffer[static_cast<std::size_t> (start1 + i)] = 0.5f * (l + r);
        }
        for (int i = 0; i < size2; ++i)
        {
            const float l = inL[srcOffset + size1 + i];
            const float r = inR[srcOffset + size1 + i];
            buffer[static_cast<std::size_t> (start2 + i)] = 0.5f * (l + r);
        }
        fifo.finishedWrite (size1 + size2);
    }

    static int pullFromFifo (juce::AbstractFifo& fifo,
                             const std::array<float, kFifoCapacity>& buffer,
                             float* dest,
                             int maxSamples) noexcept
    {
        if (dest == nullptr || maxSamples <= 0)
            return 0;
        const int available = std::min (fifo.getNumReady(), maxSamples);
        if (available <= 0)
            return 0;

        int start1 = 0, size1 = 0, start2 = 0, size2 = 0;
        fifo.prepareToRead (available, start1, size1, start2, size2);
        if (size1 > 0)
            std::copy_n (buffer.data() + start1, static_cast<std::size_t> (size1), dest);
        if (size2 > 0)
            std::copy_n (buffer.data() + start2, static_cast<std::size_t> (size2), dest + size1);
        fifo.finishedRead (size1 + size2);
        return size1 + size2;
    }

    void updateStereoMeters (const float* const* channels,
                             int numChannels,
                             int numSamples,
                             double sampleRate,
                             std::array<std::atomic<float>, 2>& rmsAtom,
                             std::array<std::atomic<float>, 2>& peakAtom,
                             std::array<std::atomic<float>, 2>& holdAtom,
                             std::array<std::atomic<bool>, 2>& clipAtom,
                             std::array<float, 2>& holdStateDb,
                             std::array<int, 2>& holdCounter,
                             bool updateLoudness) noexcept
    {
        if (channels == nullptr || numChannels <= 0 || numSamples <= 0 || channels[0] == nullptr)
            return;

        if (clearHoldRequested.exchange (false, std::memory_order_relaxed))
        {
            inHoldStateDb.fill (-120.0f);
            outHoldStateDb.fill (-120.0f);
            inHoldCounter.fill (0);
            outHoldCounter.fill (0);
        }

        const double sr = std::max (sampleRate, 1.0);
        const int holdSamples = static_cast<int> (sr * 1.5);
        const float decayDb = static_cast<float> (18.0 * (static_cast<double> (numSamples) / sr));

        double totalPowerSum = 0.0;

        for (int ch = 0; ch < 2; ++ch)
        {
            const float* src = (ch < numChannels && channels[ch] != nullptr) ? channels[ch] : channels[0];
            double sqSum = 0.0;
            double peak = 0.0;
            bool clipped = false;
            for (int n = 0; n < numSamples; ++n)
            {
                const float s = std::isfinite (src[n]) ? src[n] : 0.0f;
                const double a = std::abs (static_cast<double> (s));
                sqSum += a * a;
                if (a > peak)
                    peak = a;
                if (a >= 0.9999)
                    clipped = true;
            }
            totalPowerSum += sqSum;

            const double rms = std::sqrt (sqSum / static_cast<double> (numSamples));
            const float rmsDb = linearToDb (rms);
            const float pkDb = linearToDb (peak);
            const auto c = static_cast<std::size_t> (ch);

            if (pkDb >= holdStateDb[c])
            {
                holdStateDb[c] = pkDb;
                holdCounter[c] = holdSamples;
            }
            else if (holdCounter[c] > numSamples)
            {
                holdCounter[c] -= numSamples;
            }
            else
            {
                holdCounter[c] = 0;
                holdStateDb[c] = std::max (pkDb, holdStateDb[c] - decayDb);
            }

            rmsAtom[c].store (rmsDb, std::memory_order_relaxed);
            peakAtom[c].store (pkDb, std::memory_order_relaxed);
            holdAtom[c].store (holdStateDb[c], std::memory_order_relaxed);
            if (clipped)
                clipAtom[c].store (true, std::memory_order_relaxed);
        }

        if (updateLoudness)
        {
            const double blockMeanPower = totalPowerSum / static_cast<double> (2 * numSamples);
            const double alpha = 1.0 - std::exp (-static_cast<double> (numSamples) / (sr * 3.0));
            shortTermPower += alpha * (blockMeanPower - shortTermPower);
            const float lufsApprox = (shortTermPower > 1e-12)
                ? static_cast<float> (std::max (-120.0, 10.0 * std::log10 (shortTermPower) - 0.691))
                : -120.0f;
            shortTermLoudnessDb.store (lufsApprox, std::memory_order_relaxed);
        }
    }

    std::atomic<int> inspectedSlotIndex { -1 };
    juce::AbstractFifo preFifo;
    juce::AbstractFifo postFifo;
    std::array<float, kFifoCapacity> preBuffer {};
    std::array<float, kFifoCapacity> postBuffer {};

    std::array<std::atomic<float>, 2> inRmsDb {};
    std::array<std::atomic<float>, 2> inPeakDb {};
    std::array<std::atomic<float>, 2> inPeakHoldDb {};
    std::array<std::atomic<bool>, 2> inClip {};

    std::array<std::atomic<float>, 2> outRmsDb {};
    std::array<std::atomic<float>, 2> outPeakDb {};
    std::array<std::atomic<float>, 2> outPeakHoldDb {};
    std::array<std::atomic<bool>, 2> outClip {};

    std::array<float, 2> inHoldStateDb {{ -120.0f, -120.0f }};
    std::array<float, 2> outHoldStateDb {{ -120.0f, -120.0f }};
    std::array<int, 2> inHoldCounter {{ 0, 0 }};
    std::array<int, 2> outHoldCounter {{ 0, 0 }};
    std::atomic<bool> clearHoldRequested { false };

    double shortTermPower { 0.0 };
    std::atomic<float> shortTermLoudnessDb { -120.0f };
};
}
