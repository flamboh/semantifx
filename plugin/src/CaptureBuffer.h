#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace semantifx
{
struct CaptureSnapshot
{
    std::uint64_t snapshotId {};
    std::uint64_t captureId {};
    double sampleRate {};
    int numChannels {};
    int numSamples {};
    std::vector<float> left;
    std::vector<float> right;
    float rmsLinear {};
    float peakLinear {};

    const float* channelData (int channel) const noexcept
    {
        if (channel == 0)
            return left.data();
        if (channel == 1)
            return right.data();
        return nullptr;
    }

    double durationSeconds() const noexcept
    {
        return (sampleRate > 0.0) ? static_cast<double> (numSamples) / sampleRate : 0.0;
    }
};

class CaptureBuffer
{
public:
    enum class State { unavailable, idle, capturing, ready };

    static constexpr double kDefaultWindowSeconds = 8.0;
    static constexpr double kDefaultSilenceFreezeSeconds = 1.5;
    static constexpr float kSilenceThresholdLinear = 0.001f;
    static constexpr std::size_t kWaveformBuckets = 1000u;

    struct WaveformSummary
    {
        std::array<float, kWaveformBuckets> minPeak {};
        std::array<float, kWaveformBuckets> maxPeak {};
        std::size_t validBuckets {};
        std::size_t lastActiveBucket {};
        float rmsDb { -120.0f };
        bool hasActiveAudio { false };
        bool frozen { false };
        bool pinned { false };
        double windowSeconds { kDefaultWindowSeconds };
        double activeSeconds { 0.0 };
    };

    static std::uint64_t nextGlobalSnapshotId() noexcept
    {
        static std::atomic<std::uint64_t> globalSnapshotCounter { 1ull };
        return globalSnapshotCounter.fetch_add (1ull, std::memory_order_relaxed);
    }

    void prepare (double newSampleRate,
                  int newChannels = 2,
                  double windowSeconds = kDefaultWindowSeconds,
                  double silenceFreezeSeconds = kDefaultSilenceFreezeSeconds)
    {
        prepared.store (false, std::memory_order_release);
        std::lock_guard<std::mutex> structLock (structureMutex);

        sampleRate = std::max (newSampleRate, 1.0);
        channels = std::clamp (newChannels, 1, 2);
        configuredWindowSeconds = std::max (windowSeconds, 0.1);
        windowCapacity = static_cast<std::size_t> (
            std::max<long long> (1ll, std::llround (sampleRate * configuredWindowSeconds)));
        ringCapacity = windowCapacity * 3u;
        silenceHoldSamples = static_cast<std::uint64_t> (
            std::max<long long> (1ll, std::llround (sampleRate * std::max (silenceFreezeSeconds, 0.05))));
        samplesPerBucket = std::max<std::size_t> (1u, windowCapacity / kWaveformBuckets);

        ringLeft.assign (ringCapacity, 0.0f);
        ringRight.assign (ringCapacity, 0.0f);

        {
            std::lock_guard<std::mutex> lock (pinMutex);
            pinnedSnapshot.reset();
            pinnedWaveform = WaveformSummary {};
        }
        pinned.store (false, std::memory_order_release);

        writeCursor = 0;
        segmentStartCursor = 0;
        lastActiveCursor = 0;
        consecutiveSilentSamples = 0;
        hasActiveAudio = false;
        frozen = false;

        resetWaveformAtomics();

        metaSequence.store (0, std::memory_order_relaxed);
        metaWriteCursor.store (0, std::memory_order_relaxed);
        metaWindowStart.store (0, std::memory_order_relaxed);
        metaWindowEnd.store (0, std::memory_order_relaxed);
        metaCaptureId.store (0, std::memory_order_relaxed);
        metaFrozen.store (false, std::memory_order_relaxed);
        metaHasAudio.store (false, std::memory_order_relaxed);
        clearEpochTarget.store (0, std::memory_order_relaxed);
        clearEpochObserved = 0;
        prepared.store (true, std::memory_order_release);
    }

    void clear()
    {
        unpin();
        clearEpochTarget.fetch_add (1, std::memory_order_acq_rel);
        metaHasAudio.store (false, std::memory_order_release);
        metaFrozen.store (false, std::memory_order_release);
        wfHasActiveAudio.store (false, std::memory_order_release);
        wfRmsDb.store (-120.0f, std::memory_order_release);
    }

    void push (const float* const* input, int inputChannels, int numSamples) noexcept
    {
        if (! prepared.load (std::memory_order_acquire) || input == nullptr
            || inputChannels <= 0 || numSamples <= 0 || ringCapacity == 0)
            return;

        const auto targetEpoch = clearEpochTarget.load (std::memory_order_acquire);
        if (targetEpoch != clearEpochObserved)
        {
            clearEpochObserved = targetEpoch;
            metaSequence.fetch_add (1, std::memory_order_release);
            segmentStartCursor = writeCursor;
            lastActiveCursor = writeCursor;
            consecutiveSilentSamples = 0;
            hasActiveAudio = false;
            frozen = false;
            resetWaveformAtomics();
            metaWriteCursor.store (writeCursor, std::memory_order_relaxed);
            metaWindowStart.store (writeCursor, std::memory_order_relaxed);
            metaWindowEnd.store (writeCursor, std::memory_order_relaxed);
            metaFrozen.store (false, std::memory_order_relaxed);
            metaHasAudio.store (false, std::memory_order_relaxed);
            metaSequence.fetch_add (1, std::memory_order_release);
        }

        const float* inL = input[0];
        const float* inR = (inputChannels >= 2 && input[1] != nullptr) ? input[1] : inL;
        if (inL == nullptr)
            return;

        double blockSqSum = 0.0;
        bool blockAnyActive = false;
        for (int i = 0; i < numSamples; ++i)
        {
            const float l = std::isfinite (inL[i]) ? inL[i] : 0.0f;
            const float r = std::isfinite (inR[i]) ? inR[i] : 0.0f;
            blockSqSum += static_cast<double> (l) * static_cast<double> (l)
                        + static_cast<double> (r) * static_cast<double> (r);
            if (std::max (std::abs (l), std::abs (r)) >= kSilenceThresholdLinear)
                blockAnyActive = true;
        }
        const double blockRms = std::sqrt (blockSqSum / static_cast<double> (2 * numSamples));
        const float blockRmsDb = (blockRms > 1e-6)
            ? static_cast<float> (20.0 * std::log10 (blockRms))
            : -120.0f;
        wfRmsDb.store (blockRmsDb, std::memory_order_relaxed);

        if (frozen && ! blockAnyActive)
        {
            wfHasActiveAudio.store (false, std::memory_order_relaxed);
            return;
        }

        metaSequence.fetch_add (1, std::memory_order_release);

        for (int i = 0; i < numSamples; ++i)
        {
            const float l = std::isfinite (inL[i]) ? inL[i] : 0.0f;
            const float r = std::isfinite (inR[i]) ? inR[i] : 0.0f;
            const float peak = std::max (std::abs (l), std::abs (r));

            if (peak >= kSilenceThresholdLinear)
            {
                if (frozen || ! hasActiveAudio)
                {
                    frozen = false;
                    hasActiveAudio = true;
                    segmentStartCursor = writeCursor;
                    ++captureIdCounter;
                    resetWaveformAtomics();
                }
                const auto idx = static_cast<std::size_t> (writeCursor % ringCapacity);
                ringLeft[idx] = l;
                ringRight[idx] = r;
                ++writeCursor;
                lastActiveCursor = writeCursor;
                consecutiveSilentSamples = 0;
                pushWaveformSample (l, r, true);
            }
            else if (hasActiveAudio && ! frozen)
            {
                const auto idx = static_cast<std::size_t> (writeCursor % ringCapacity);
                ringLeft[idx] = l;
                ringRight[idx] = r;
                ++writeCursor;
                ++consecutiveSilentSamples;
                pushWaveformSample (l, r, false);
                if (consecutiveSilentSamples >= silenceHoldSamples)
                    frozen = true;
            }
        }

        const std::uint64_t winEnd = frozen ? lastActiveCursor : writeCursor;
        const std::uint64_t available = (winEnd > segmentStartCursor) ? (winEnd - segmentStartCursor) : 0ull;
        const std::uint64_t winLen = std::min<std::uint64_t> (available, windowCapacity);
        const std::uint64_t winStart = winEnd - winLen;

        metaWriteCursor.store (writeCursor, std::memory_order_relaxed);
        metaWindowStart.store (winStart, std::memory_order_relaxed);
        metaWindowEnd.store (winEnd, std::memory_order_relaxed);
        metaCaptureId.store (captureIdCounter, std::memory_order_relaxed);
        metaFrozen.store (frozen, std::memory_order_relaxed);
        metaHasAudio.store (hasActiveAudio && winLen > 0, std::memory_order_relaxed);
        wfHasActiveAudio.store (blockAnyActive, std::memory_order_relaxed);

        metaSequence.fetch_add (1, std::memory_order_release);
    }

    std::shared_ptr<const CaptureSnapshot> captureSnapshot() const
    {
        if (pinned.load (std::memory_order_acquire))
        {
            std::lock_guard<std::mutex> lock (pinMutex);
            if (pinnedSnapshot)
                return pinnedSnapshot;
        }
        return readLiveSnapshot();
    }

    std::shared_ptr<const CaptureSnapshot> pin()
    {
        auto snap = readLiveSnapshot();
        if (! snap)
            return nullptr;
        pin (snap);
        return snap;
    }

    void pin (std::shared_ptr<const CaptureSnapshot> snap)
    {
        if (! snap)
        {
            unpin();
            return;
        }
        WaveformSummary wf = buildWaveformFromSnapshot (*snap);
        {
            std::lock_guard<std::mutex> lock (pinMutex);
            pinnedSnapshot = std::move (snap);
            pinnedWaveform = wf;
        }
        pinned.store (true, std::memory_order_release);
    }

    void unpin()
    {
        pinned.store (false, std::memory_order_release);
        std::lock_guard<std::mutex> lock (pinMutex);
        pinnedSnapshot.reset();
        pinnedWaveform = WaveformSummary {};
    }

    bool isPinned() const noexcept { return pinned.load (std::memory_order_acquire); }
    bool isFrozen() const noexcept { return metaFrozen.load (std::memory_order_acquire); }
    bool hasActiveSignal() const noexcept { return wfHasActiveAudio.load (std::memory_order_relaxed); }
    float getLiveRmsDb() const noexcept { return wfRmsDb.load (std::memory_order_relaxed); }

    bool hasAudio() const noexcept
    {
        if (pinned.load (std::memory_order_acquire))
            return true;
        return metaHasAudio.load (std::memory_order_acquire);
    }

    std::size_t getActiveSampleCount() const noexcept
    {
        if (pinned.load (std::memory_order_acquire))
        {
            std::lock_guard<std::mutex> lock (pinMutex);
            if (pinnedSnapshot)
                return static_cast<std::size_t> (pinnedSnapshot->numSamples);
        }
        if (! metaHasAudio.load (std::memory_order_acquire))
            return 0u;
        const auto start = metaWindowStart.load (std::memory_order_acquire);
        const auto end = metaWindowEnd.load (std::memory_order_acquire);
        return (end > start) ? static_cast<std::size_t> (end - start) : 0u;
    }

    std::size_t getWindowCapacitySamples() const noexcept { return windowCapacity; }
    int getNumChannels() const noexcept { return channels; }
    double getSampleRate() const noexcept { return sampleRate; }

    State getState() const noexcept
    {
        if (! prepared.load (std::memory_order_acquire))
            return State::unavailable;
        if (! hasAudio())
            return State::idle;
        const auto active = getActiveSampleCount();
        const auto minReady = static_cast<std::size_t> (std::max (1.0, sampleRate * 0.25));
        if (isFrozen() || isPinned() || active >= minReady)
            return State::ready;
        return State::capturing;
    }

    float getProgress() const noexcept
    {
        if (windowCapacity == 0)
            return 0.0f;
        return std::clamp (static_cast<float> (getActiveSampleCount())
                               / static_cast<float> (windowCapacity),
                           0.0f, 1.0f);
    }

    void readWaveformSummary (WaveformSummary& out) const noexcept
    {
        if (pinned.load (std::memory_order_acquire))
        {
            std::lock_guard<std::mutex> lock (pinMutex);
            if (pinnedSnapshot)
            {
                out = pinnedWaveform;
                out.pinned = true;
                out.hasActiveAudio = wfHasActiveAudio.load (std::memory_order_relaxed);
                out.rmsDb = wfRmsDb.load (std::memory_order_relaxed);
                return;
            }
        }

        const auto totalBuckets = wfTotalBucketsWritten.load (std::memory_order_acquire);
        const std::size_t valid = static_cast<std::size_t> (
            std::min<std::uint64_t> (totalBuckets, kWaveformBuckets));
        const std::uint64_t startBucket = (totalBuckets > valid) ? (totalBuckets - valid) : 0ull;

        for (std::size_t i = 0; i < valid; ++i)
        {
            const std::size_t ringIdx = static_cast<std::size_t> ((startBucket + i) % kWaveformBuckets);
            out.minPeak[i] = wfBucketMin[ringIdx].load (std::memory_order_relaxed);
            out.maxPeak[i] = wfBucketMax[ringIdx].load (std::memory_order_relaxed);
        }
        for (std::size_t i = valid; i < kWaveformBuckets; ++i)
        {
            out.minPeak[i] = 0.0f;
            out.maxPeak[i] = 0.0f;
        }

        out.validBuckets = valid;
        const auto lastActAbs = wfLastActiveBucketAbs.load (std::memory_order_relaxed);
        if (valid > 0 && lastActAbs >= startBucket && lastActAbs < totalBuckets)
            out.lastActiveBucket = static_cast<std::size_t> (lastActAbs - startBucket);
        else
            out.lastActiveBucket = (valid > 0) ? (valid - 1u) : 0u;

        out.rmsDb = wfRmsDb.load (std::memory_order_relaxed);
        out.hasActiveAudio = wfHasActiveAudio.load (std::memory_order_relaxed);
        out.frozen = metaFrozen.load (std::memory_order_acquire);
        out.pinned = false;
        out.windowSeconds = configuredWindowSeconds;
        out.activeSeconds = (sampleRate > 0.0)
            ? static_cast<double> (getActiveSampleCount()) / sampleRate
            : 0.0;
    }

private:
    void resetWaveformAtomics() noexcept
    {
        for (std::size_t i = 0; i < kWaveformBuckets; ++i)
        {
            wfBucketMin[i].store (0.0f, std::memory_order_relaxed);
            wfBucketMax[i].store (0.0f, std::memory_order_relaxed);
        }
        wfTotalBucketsWritten.store (0ull, std::memory_order_release);
        wfLastActiveBucketAbs.store (0ull, std::memory_order_relaxed);
        wfAccumCount = 0;
        wfAccumMin = 0.0f;
        wfAccumMax = 0.0f;
        wfAccumHadActive = false;
    }

    void pushWaveformSample (float l, float r, bool active) noexcept
    {
        const float mono = 0.5f * (l + r);
        const float lo = std::min ({ mono, l, r });
        const float hi = std::max ({ mono, l, r });
        if (wfAccumCount == 0)
        {
            wfAccumMin = lo;
            wfAccumMax = hi;
            wfAccumHadActive = active;
        }
        else
        {
            wfAccumMin = std::min (wfAccumMin, lo);
            wfAccumMax = std::max (wfAccumMax, hi);
            wfAccumHadActive = wfAccumHadActive || active;
        }
        ++wfAccumCount;

        if (wfAccumCount >= samplesPerBucket)
        {
            const std::uint64_t bucketAbs = wfTotalBucketsWritten.load (std::memory_order_relaxed);
            const std::size_t ringIdx = static_cast<std::size_t> (bucketAbs % kWaveformBuckets);
            wfBucketMin[ringIdx].store (wfAccumMin, std::memory_order_relaxed);
            wfBucketMax[ringIdx].store (wfAccumMax, std::memory_order_relaxed);
            if (wfAccumHadActive)
                wfLastActiveBucketAbs.store (bucketAbs, std::memory_order_relaxed);
            wfTotalBucketsWritten.store (bucketAbs + 1ull, std::memory_order_release);
            wfAccumCount = 0;
            wfAccumMin = 0.0f;
            wfAccumMax = 0.0f;
            wfAccumHadActive = false;
        }
    }

    static WaveformSummary buildWaveformFromSnapshot (const CaptureSnapshot& snap) noexcept
    {
        WaveformSummary out;
        out.pinned = true;
        out.frozen = true;
        out.windowSeconds = snap.durationSeconds();
        out.activeSeconds = snap.durationSeconds();
        out.rmsDb = (snap.rmsLinear > 1e-6f)
            ? static_cast<float> (20.0 * std::log10 (static_cast<double> (snap.rmsLinear)))
            : -120.0f;
        if (snap.numSamples <= 0)
            return out;

        const std::size_t total = static_cast<std::size_t> (snap.numSamples);
        const std::size_t buckets = std::min<std::size_t> (kWaveformBuckets, total);
        out.validBuckets = buckets;
        out.lastActiveBucket = (buckets > 0) ? (buckets - 1u) : 0u;

        for (std::size_t b = 0; b < buckets; ++b)
        {
            const std::size_t i0 = (b * total) / buckets;
            const std::size_t i1 = std::max (i0 + 1u, ((b + 1u) * total) / buckets);
            float lo = 0.0f;
            float hi = 0.0f;
            for (std::size_t i = i0; i < i1 && i < total; ++i)
            {
                const float l = snap.left[i];
                const float r = (i < snap.right.size()) ? snap.right[i] : l;
                lo = std::min ({ lo, l, r });
                hi = std::max ({ hi, l, r });
            }
            out.minPeak[b] = lo;
            out.maxPeak[b] = hi;
        }
        return out;
    }

    std::shared_ptr<const CaptureSnapshot> readLiveSnapshot() const
    {
        std::lock_guard<std::mutex> structLock (structureMutex);
        if (! prepared.load (std::memory_order_acquire) || ringCapacity == 0)
            return nullptr;

        for (int attempt = 0; attempt < 8; ++attempt)
        {
            const auto seq1 = metaSequence.load (std::memory_order_acquire);
            if ((seq1 & 1ull) != 0ull)
                continue;

            const bool available = metaHasAudio.load (std::memory_order_relaxed);
            const auto winStart = metaWindowStart.load (std::memory_order_relaxed);
            const auto winEnd = metaWindowEnd.load (std::memory_order_relaxed);
            const auto curWrite = metaWriteCursor.load (std::memory_order_relaxed);
            const auto capId = metaCaptureId.load (std::memory_order_relaxed);

            if (! available || winEnd <= winStart)
                return nullptr;
            if (curWrite > winStart && (curWrite - winStart) > ringCapacity)
                continue;

            const auto count = static_cast<std::size_t> (winEnd - winStart);
            auto snap = std::make_shared<CaptureSnapshot>();
            snap->snapshotId = nextGlobalSnapshotId();
            snap->captureId = capId;
            snap->sampleRate = sampleRate;
            snap->numChannels = channels;
            snap->numSamples = static_cast<int> (count);
            snap->left.resize (count);
            snap->right.resize (count);

            const auto firstIdx = static_cast<std::size_t> (winStart % ringCapacity);
            const auto firstChunk = std::min (count, ringCapacity - firstIdx);
            const auto secondChunk = count - firstChunk;

            std::copy_n (ringLeft.data() + firstIdx, firstChunk, snap->left.data());
            std::copy_n (ringRight.data() + firstIdx, firstChunk, snap->right.data());
            if (secondChunk > 0)
            {
                std::copy_n (ringLeft.data(), secondChunk, snap->left.data() + firstChunk);
                std::copy_n (ringRight.data(), secondChunk, snap->right.data() + firstChunk);
            }

            std::atomic_thread_fence (std::memory_order_acquire);
            const auto seq2 = metaSequence.load (std::memory_order_acquire);
            if (seq1 != seq2)
                continue;

            double sumSq = 0.0;
            float peak = 0.0f;
            for (std::size_t i = 0; i < count; ++i)
            {
                const float l = snap->left[i];
                const float r = snap->right[i];
                peak = std::max ({ peak, std::abs (l), std::abs (r) });
                sumSq += static_cast<double> (l) * static_cast<double> (l)
                       + static_cast<double> (r) * static_cast<double> (r);
            }
            snap->peakLinear = peak;
            snap->rmsLinear = count > 0
                ? static_cast<float> (std::sqrt (sumSq / static_cast<double> (2u * count)))
                : 0.0f;
            return snap;
        }
        return nullptr;
    }

    mutable std::mutex structureMutex;
    std::vector<float> ringLeft;
    std::vector<float> ringRight;
    double sampleRate { 48000.0 };
    double configuredWindowSeconds { kDefaultWindowSeconds };
    int channels { 2 };
    std::size_t windowCapacity {};
    std::size_t ringCapacity {};
    std::size_t samplesPerBucket { 384u };
    std::uint64_t silenceHoldSamples {};

    std::uint64_t writeCursor {};
    std::uint64_t segmentStartCursor {};
    std::uint64_t lastActiveCursor {};
    std::uint64_t consecutiveSilentSamples {};
    std::uint64_t captureIdCounter {};
    std::uint64_t clearEpochObserved {};
    bool hasActiveAudio {};
    bool frozen {};

    std::size_t wfAccumCount {};
    float wfAccumMin {};
    float wfAccumMax {};
    bool wfAccumHadActive {};

    std::array<std::atomic<float>, kWaveformBuckets> wfBucketMin {};
    std::array<std::atomic<float>, kWaveformBuckets> wfBucketMax {};
    std::atomic<std::uint64_t> wfTotalBucketsWritten { 0 };
    std::atomic<std::uint64_t> wfLastActiveBucketAbs { 0 };
    std::atomic<float> wfRmsDb { -120.0f };
    std::atomic<bool> wfHasActiveAudio { false };

    std::atomic<bool> prepared { false };
    std::atomic<std::uint64_t> clearEpochTarget { 0 };
    std::atomic<std::uint64_t> metaSequence { 0 };
    std::atomic<std::uint64_t> metaWriteCursor { 0 };
    std::atomic<std::uint64_t> metaWindowStart { 0 };
    std::atomic<std::uint64_t> metaWindowEnd { 0 };
    std::atomic<std::uint64_t> metaCaptureId { 0 };
    std::atomic<bool> metaFrozen { false };
    std::atomic<bool> metaHasAudio { false };

    mutable std::mutex pinMutex;
    std::shared_ptr<const CaptureSnapshot> pinnedSnapshot;
    WaveformSummary pinnedWaveform {};
    std::atomic<bool> pinned { false };
};
}
