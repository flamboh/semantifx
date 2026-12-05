#include "CaptureBuffer.h"
#include "SlotPool.h"
#include "dsp/ConstantLatencyPad.h"
#include "dsp/EffectFactory.h"
#include "dsp/TruePeakLimiter.h"
#include "engine/ChainEngine.h"
#include "generated/EffectParameters.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <thread>
#include <vector>

namespace
{
void testSlotPool22SlotSeqLockPacking()
{
    static_assert (std::atomic<std::uint64_t>::is_always_lock_free);
    static_assert (semantifx::slots::AtomicComposition::isAlwaysLockFree);
    static_assert (semantifx::slots::kEffectTypeCount == 11);
    static_assert (semantifx::slots::kSlotCount == 22);
    static_assert (semantifx::slots::kMaxChainLength == 22);

    semantifx::slots::Composition full;
    for (int i = 0; i < semantifx::slots::kSlotCount; ++i)
        full.items.push_back (semantifx::slots::slotAt (semantifx::slots::kSlotCount - 1 - i));

    assert (semantifx::slots::isValidComposition (full));
    const semantifx::slots::PackedComposition packed = semantifx::slots::packComposition (full);
    assert (packed.lo != 0ull && packed.hi != 0ull);
    const auto unpacked = semantifx::slots::unpackComposition (packed);
    assert (unpacked == full);

    semantifx::slots::AtomicComposition atomicComp;
    atomicComp.store (full);
    assert (atomicComp.load() == full);
    semantifx::slots::PackedComposition tryOut {};
    assert (atomicComp.tryLoadPacked (tryOut));
    assert (tryOut == packed);

    const std::string serialized = semantifx::slots::serializeComposition (full);
    const auto reparsed = semantifx::slots::parseComposition (serialized);
    assert (reparsed.has_value());
    assert (*reparsed == full);

    assert (! semantifx::slots::parseComposition ("filter-1,filter-1").has_value());
    assert (! semantifx::slots::parseComposition ("filter-3").has_value());
    assert (! semantifx::slots::parseComposition ("unknown-1").has_value());
    assert (semantifx::slots::parseComposition ("bitcrusher-1,tremolo-2,resonator-1,shifter-2").has_value());

    semantifx::slots::Composition twoFilters;
    twoFilters.items = { { 0, 1 }, { 0, 2 } };
    assert (! semantifx::slots::freeSlotFor (0, twoFilters).has_value());
    assert (semantifx::slots::freeSlotFor (1, twoFilters) == (semantifx::slots::Slot { 1, 1 }));

    semantifx::slots::Composition duplicate = twoFilters;
    duplicate.items.push_back ({ 0, 1 });
    assert (! semantifx::slots::isValidComposition (duplicate));
}

void testAtomicCompositionSeqLockStress()
{
    semantifx::slots::Composition compA;
    semantifx::slots::Composition compB;
    for (int i = 0; i < semantifx::slots::kSlotCount; ++i)
    {
        compA.items.push_back (semantifx::slots::slotAt (i));
        compB.items.push_back (semantifx::slots::slotAt (semantifx::slots::kSlotCount - 1 - i));
    }
    const auto packedA = semantifx::slots::packComposition (compA);
    const auto packedB = semantifx::slots::packComposition (compB);
    assert (packedA.lo != packedB.lo && packedA.hi != packedB.hi);

    semantifx::slots::AtomicComposition atomicComp;
    atomicComp.storePacked (packedA);

    std::atomic<bool> done { false };
    std::atomic<std::uint64_t> successfulReads { 0ull };
    std::atomic<std::uint64_t> skippedReads { 0ull };
    std::atomic<std::uint64_t> tornReads { 0ull };

    std::thread writer ([&]
    {
        for (int iter = 0; iter < 250000; ++iter)
            atomicComp.storePacked ((iter & 1) == 0 ? packedA : packedB);
        done.store (true, std::memory_order_release);
    });

    std::thread reader ([&]
    {
        semantifx::slots::PackedComposition cached = packedA;
        std::uint64_t spinNoise = 0;
        while (! done.load (std::memory_order_acquire))
        {
            semantifx::slots::PackedComposition next {};
            if (atomicComp.tryLoadPacked (next))
            {
                if (next != packedA && next != packedB)
                    tornReads.fetch_add (1ull, std::memory_order_relaxed);
                cached = next;
                successfulReads.fetch_add (1ull, std::memory_order_relaxed);
            }
            else
            {
                if (cached != packedA && cached != packedB)
                    tornReads.fetch_add (1ull, std::memory_order_relaxed);
                skippedReads.fetch_add (1ull, std::memory_order_relaxed);
            }
            if ((++spinNoise & 63u) == 0u)
                std::this_thread::yield();
        }
    });

    writer.join();
    reader.join();

    assert (tornReads.load() == 0ull);
    assert (successfulReads.load() > 0ull);
    const auto finalPacked = atomicComp.loadPacked();
    assert (finalPacked == packedA || finalPacked == packedB);
}

void testAmountMorphTransparencyAndNonMutation()
{
    constexpr double sr = 48000.0;
    constexpr int numSamples = 4096;

    semantifx::engine::ChainEngine engine;
    engine.setConstantLatencyEnabled (false);
    engine.setLimiterEnabled (false);

    semantifx::slots::Composition transparentComp;
    for (int typeIdx = 1; typeIdx < semantifx::slots::kEffectTypeCount; ++typeIdx)
    {
        const semantifx::slots::Slot slot { typeIdx, 1 };
        const int slotIdx = semantifx::slots::slotIndex (slot);
        transparentComp.items.push_back (slot);

        const auto& typeSpec = semantifx::protocol::effectTypes[static_cast<std::size_t> (typeIdx)];
        for (std::size_t p = 0; p < typeSpec.parameterCount; ++p)
        {
            const auto& pSpec = semantifx::protocol::parameters[typeSpec.firstParameter + p];
            const float targetVal = 0.5f * (pSpec.minimum + pSpec.maximum);
            engine.setSlotRawParameter (slotIdx, static_cast<int> (p), targetVal);
        }
    }

    const auto& filterSpec = semantifx::protocol::effectTypes[0];
    for (std::size_t p = 0; p < filterSpec.parameterCount; ++p)
    {
        const auto& pSpec = semantifx::protocol::parameters[filterSpec.firstParameter + p];
        engine.setSlotRawParameter (0, static_cast<int> (p), 0.5f * (pSpec.minimum + pSpec.maximum));
    }

    engine.setComposition (transparentComp);
    engine.setAmount (0.0f);
    engine.prepare (sr, 512);
    engine.snapAll();
    engine.rebuildDirtyReverbs();

    std::vector<float> dryL (numSamples), dryR (numSamples);
    for (int i = 0; i < numSamples; ++i)
    {
        const double t = static_cast<double> (i) / sr;
        dryL[static_cast<std::size_t> (i)] = static_cast<float> (0.4 * std::sin (2.0 * 3.14159265358979323846 * 440.0 * t));
        dryR[static_cast<std::size_t> (i)] = static_cast<float> (0.3 * std::sin (2.0 * 3.14159265358979323846 * 660.0 * t));
    }

    std::vector<float> wetL = dryL;
    std::vector<float> wetR = dryR;
    for (int off = 0; off < numSamples; off += 256)
    {
        std::array<float*, 2> ptrs { wetL.data() + off, wetR.data() + off };
        engine.process (ptrs.data(), 2, 256);
    }

    const int satDelay = static_cast<int> (semantifx::dsp::kHalfbandGroupDelay1x);
    double errSq = 0.0;
    double refSq = 0.0;
    for (int i = 1024; i < numSamples; ++i)
    {
        const double dL = static_cast<double> (wetL[static_cast<std::size_t> (i)])
                        - static_cast<double> (dryL[static_cast<std::size_t> (i - satDelay)]);
        const double dR = static_cast<double> (wetR[static_cast<std::size_t> (i)])
                        - static_cast<double> (dryR[static_cast<std::size_t> (i - satDelay)]);
        errSq += dL * dL + dR * dR;
        refSq += static_cast<double> (dryL[static_cast<std::size_t> (i - satDelay)])
                   * static_cast<double> (dryL[static_cast<std::size_t> (i - satDelay)])
               + static_cast<double> (dryR[static_cast<std::size_t> (i - satDelay)])
                   * static_cast<double> (dryR[static_cast<std::size_t> (i - satDelay)]);
    }
    const double relDb = (errSq <= 1e-24) ? -200.0
        : 20.0 * std::log10 (std::sqrt (errSq / std::max (refSq, 1e-12)));
    assert (relDb < -120.0);

    semantifx::slots::Composition filterOnly;
    filterOnly.items = { { 0, 1 } };
    engine.setComposition (filterOnly);
    engine.setAmount (0.0f);
    engine.snapAll();
    std::vector<float> filtL = dryL;
    std::vector<float> filtR = dryR;
    for (int off = 0; off < numSamples; off += 256)
    {
        std::array<float*, 2> ptrs { filtL.data() + off, filtR.data() + off };
        engine.process (ptrs.data(), 2, 256);
    }
    double filtSq = 0.0;
    double drySq = 0.0;
    for (int i = 1024; i < numSamples; ++i)
    {
        filtSq += static_cast<double> (filtL[static_cast<std::size_t> (i)]) * static_cast<double> (filtL[static_cast<std::size_t> (i)])
                + static_cast<double> (filtR[static_cast<std::size_t> (i)]) * static_cast<double> (filtR[static_cast<std::size_t> (i)]);
        drySq += static_cast<double> (dryL[static_cast<std::size_t> (i)]) * static_cast<double> (dryL[static_cast<std::size_t> (i)])
               + static_cast<double> (dryR[static_cast<std::size_t> (i)]) * static_cast<double> (dryR[static_cast<std::size_t> (i)]);
    }
    const double gainDiffDb = std::abs (10.0 * std::log10 (filtSq / std::max (drySq, 1e-12)));
    assert (gainDiffDb < 0.05);

    const auto& hpfSpec = semantifx::protocol::parameters[0];
    assert (std::abs (semantifx::slots::morphParameterValue (hpfSpec, 2000.0f, 0.0f) - 20.0f) < 1e-5f);
    assert (std::abs (semantifx::slots::morphParameterValue (hpfSpec, 2000.0f, 0.5f) - 200.0f) < 1e-3f);
    assert (std::abs (semantifx::slots::morphParameterValue (hpfSpec, 2000.0f, 1.0f) - 2000.0f) < 1e-5f);

    const auto& lowShelfGainSpec = semantifx::protocol::parameters[4];
    assert (std::abs (semantifx::slots::morphParameterValue (lowShelfGainSpec, 12.0f, 0.5f) - 6.0f) < 1e-5f);

    const auto& lowShelfFreqSpec = semantifx::protocol::parameters[5];
    assert (std::abs (semantifx::slots::morphParameterValue (lowShelfFreqSpec, 500.0f, 0.0f) - 500.0f) < 1e-5f);

    for (int typeIdx = 0; typeIdx < semantifx::slots::kEffectTypeCount; ++typeIdx)
    {
        const int slotIdx = semantifx::slots::slotIndex ({ typeIdx, 1 });
        const auto& typeSpec = semantifx::protocol::effectTypes[static_cast<std::size_t> (typeIdx)];
        for (std::size_t p = 0; p < typeSpec.parameterCount; ++p)
        {
            const auto& pSpec = semantifx::protocol::parameters[typeSpec.firstParameter + p];
            const float expected = 0.5f * (pSpec.minimum + pSpec.maximum);
            const float actual = engine.getSlotRawParameter (slotIdx, static_cast<int> (p));
            assert (std::abs (actual - expected) < 1e-6f);
        }
    }
}

void testConstantLatency30Samples()
{
    constexpr double sr = 48000.0;
    constexpr int numSamples = 256;
    constexpr int impulseIndex = 20;

    auto measureImpulsePeakIndex = [&] (const semantifx::slots::Composition& comp,
                                        const std::vector<int>& bypassedSlots) -> int
    {
        semantifx::engine::ChainEngine engine;
        engine.setConstantLatencyEnabled (true);
        engine.setLimiterEnabled (false);
        engine.setComposition (comp);

        for (int s : bypassedSlots)
            engine.setSlotBypassed (s, true);

        for (int ord = 1; ord <= 2; ++ord)
        {
            const int satIdx = semantifx::slots::slotIndex ({ 2, ord });
            const std::array<float, 7> drySat {{ 0.0f, 0.5f, 0.0f, 18000.0f, 0.0f, 0.0f, 0.0f }};
            engine.setSlotRawParameters (satIdx, drySat.data());
        }

        engine.prepare (sr, 64);
        engine.snapAll();
        assert (engine.getReportedLatencySamples() == 30);

        std::vector<float> bufL (numSamples, 0.0f);
        std::vector<float> bufR (numSamples, 0.0f);
        bufL[impulseIndex] = 0.8f;
        bufR[impulseIndex] = 0.8f;

        for (int off = 0; off < numSamples; off += 32)
        {
            std::array<float*, 2> ptrs { bufL.data() + off, bufR.data() + off };
            engine.process (ptrs.data(), 2, 32);
        }

        int peakIdx = -1;
        float peakVal = 0.0f;
        for (int i = 0; i < numSamples; ++i)
        {
            if (std::abs (bufL[static_cast<std::size_t> (i)]) > peakVal)
            {
                peakVal = std::abs (bufL[static_cast<std::size_t> (i)]);
                peakIdx = i;
            }
        }
        assert (peakVal > 0.7f);
        return peakIdx - impulseIndex;
    };

    semantifx::slots::Composition zeroSat;
    zeroSat.items = { { 1, 1 } };
    assert (measureImpulsePeakIndex (zeroSat, {}) == 30);

    semantifx::slots::Composition oneSat;
    oneSat.items = { { 2, 1 } };
    assert (measureImpulsePeakIndex (oneSat, {}) == 30);
    assert (measureImpulsePeakIndex (oneSat, { semantifx::slots::slotIndex ({ 2, 1 }) }) == 30);

    semantifx::slots::Composition twoSat;
    twoSat.items = { { 2, 1 }, { 1, 1 }, { 2, 2 } };
    assert (measureImpulsePeakIndex (twoSat, {}) == 30);
    assert (measureImpulsePeakIndex (twoSat, { semantifx::slots::slotIndex ({ 2, 1 }) }) == 30);
    assert (measureImpulsePeakIndex (twoSat, { semantifx::slots::slotIndex ({ 2, 1 }),
                                               semantifx::slots::slotIndex ({ 2, 2 }) }) == 30);
}

void testCaptureBufferSilenceFreezeAndPin()
{
    constexpr double sr = 1000.0;
    semantifx::CaptureBuffer capture;
    capture.prepare (sr, 2, 8.0, 1.5);
    assert (capture.getWindowCapacitySamples() == 8000);
    assert (! capture.hasAudio());

    auto pushBlock = [&] (int count, float valueL, float valueR)
    {
        std::vector<float> l (static_cast<std::size_t> (count), valueL);
        std::vector<float> r (static_cast<std::size_t> (count), valueR);
        std::array<const float*, 2> ptrs { l.data(), r.data() };
        capture.push (ptrs.data(), 2, count);
    };

    pushBlock (1000, 0.0f, 0.0f);
    assert (! capture.hasAudio());

    pushBlock (2000, 0.25f, -0.25f);
    pushBlock (500, 0.0f, 0.0f);
    pushBlock (1500, 0.5f, 0.5f);
    assert (! capture.isFrozen());

    auto liveSnap = capture.captureSnapshot();
    assert (liveSnap != nullptr);
    assert (liveSnap->numSamples == 4000);
    assert (std::abs (liveSnap->left[0] - 0.25f) < 1e-6f);
    assert (std::abs (liveSnap->left[2250] - 0.0f) < 1e-6f);
    assert (std::abs (liveSnap->left[3999] - 0.5f) < 1e-6f);

    pushBlock (5000, 0.0f, 0.0f);
    assert (capture.isFrozen());

    auto frozenSnap = capture.captureSnapshot();
    assert (frozenSnap != nullptr);
    assert (frozenSnap->numSamples == 4000);
    assert (std::abs (frozenSnap->left[0] - 0.25f) < 1e-6f);
    assert (std::abs (frozenSnap->left[2250] - 0.0f) < 1e-6f);
    assert (std::abs (frozenSnap->left[3999] - 0.5f) < 1e-6f);

    auto pinnedSnap = capture.pin();
    assert (capture.isPinned());
    assert (pinnedSnap != nullptr);
    assert (pinnedSnap->numSamples == 4000);

    pushBlock (3000, 0.8f, 0.8f);
    auto duringPin = capture.captureSnapshot();
    assert (duringPin == pinnedSnap);
    assert (duringPin->numSamples == 4000);
    assert (std::abs (duringPin->left[0] - 0.25f) < 1e-6f);

    capture.unpin();
    assert (! capture.isPinned());
    auto afterUnpin = capture.captureSnapshot();
    assert (afterUnpin != nullptr);
    assert (afterUnpin->numSamples == 3000);
    assert (std::abs (afterUnpin->left[0] - 0.8f) < 1e-6f);

    pushBlock (10000, 0.3f, -0.3f);
    auto rolled = capture.captureSnapshot();
    assert (rolled != nullptr);
    assert (rolled->numSamples == 8000);
    assert (std::abs (rolled->left[7999] - 0.3f) < 1e-6f);
}

void testTruePeakLimiter()
{
    constexpr double sr = 48000.0;
    semantifx::dsp::TruePeakLimiter limiter;
    limiter.prepare (sr);
    limiter.setEnabled (true);
    limiter.snap();

    const double ceiling = limiter.ceiling();
    std::vector<float> l (2048), r (2048);
    for (int i = 0; i < 2048; ++i)
    {
        const double t = static_cast<double> (i) / sr;
        l[static_cast<std::size_t> (i)] = static_cast<float> (4.0 * std::sin (2.0 * 3.14159265358979323846 * 1000.0 * t));
        r[static_cast<std::size_t> (i)] = static_cast<float> (4.0 * std::cos (2.0 * 3.14159265358979323846 * 1000.0 * t));
    }
    std::array<float*, 2> ptrs { l.data(), r.data() };
    limiter.process (ptrs.data(), 2, 2048);

    float maxOut = 0.0f;
    for (int i = 0; i < 2048; ++i)
        maxOut = std::max ({ maxOut, std::abs (l[static_cast<std::size_t> (i)]), std::abs (r[static_cast<std::size_t> (i)]) });
    assert (maxOut <= static_cast<float> (ceiling + 1e-5));
    assert (limiter.getGainReductionDb() > 6.0f);

    limiter.reset();
    std::vector<float> quietL (512, 0.2f), quietR (512, -0.2f);
    std::array<float*, 2> qPtrs { quietL.data(), quietR.data() };
    limiter.process (qPtrs.data(), 2, 512);
    for (int i = 0; i < 512; ++i)
        assert (std::abs (quietL[static_cast<std::size_t> (i)] - 0.2f) < 1e-6f);
}

void testNanInfDenormalAndSmoothTransitions()
{
    constexpr double sr = 48000.0;
    for (const auto& typeSpec : semantifx::protocol::effectTypes)
    {
        auto effect = semantifx::dsp::makeEffect (typeSpec.name);
        effect->prepare (sr, 256);

        std::vector<float> l (256, 0.0f);
        std::vector<float> r (256, 0.0f);
        l[0] = std::numeric_limits<float>::quiet_NaN();
        r[1] = std::numeric_limits<float>::infinity();
        l[2] = -std::numeric_limits<float>::infinity();
        r[3] = std::numeric_limits<float>::denorm_min();
        l[4] = 0.5f;
        r[4] = -0.5f;

        std::array<float*, 2> ptrs { l.data(), r.data() };
        effect->process (ptrs.data(), 2, 256);

        for (int i = 0; i < 256; ++i)
        {
            assert (std::isfinite (l[static_cast<std::size_t> (i)]));
            assert (std::isfinite (r[static_cast<std::size_t> (i)]));
        }

        std::array<float, 18> moved {};
        for (std::size_t p = 0; p < typeSpec.parameterCount; ++p)
        {
            const auto& pSpec = semantifx::protocol::parameters[typeSpec.firstParameter + p];
            moved[p] = 0.25f * pSpec.minimum + 0.75f * pSpec.maximum;
        }
        effect->setTargets (moved.data());
        std::fill (l.begin(), l.end(), 0.2f);
        std::fill (r.begin(), r.end(), -0.2f);
        effect->process (ptrs.data(), 2, 256);

        float maxStep = 0.0f;
        for (int i = 1; i < 256; ++i)
        {
            assert (std::isfinite (l[static_cast<std::size_t> (i)]));
            assert (std::isfinite (r[static_cast<std::size_t> (i)]));
            maxStep = std::max (maxStep, std::abs (l[static_cast<std::size_t> (i)] - l[static_cast<std::size_t> (i - 1)]));
        }
        assert (maxStep < 2.0f);
    }
}
}

int main()
{
    testSlotPool22SlotSeqLockPacking();
    testAtomicCompositionSeqLockStress();
    testAmountMorphTransparencyAndNonMutation();
    testConstantLatency30Samples();
    testCaptureBufferSilenceFreezeAndPin();
    testTruePeakLimiter();
    testNanInfDenormalAndSmoothTransitions();
    std::cout << "ALL SlotPoolV2, SeqLock, CaptureBuffer, LatencyPad, Limiter & Safety tests PASSED\n";
    return 0;
}
