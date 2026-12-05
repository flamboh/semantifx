#include "PluginProcessor.h"
#include "dsp/BitcrusherEffect.h"
#include "dsp/CompressorEffect.h"
#include "dsp/DelayEffect.h"
#include "dsp/EqEffect.h"
#include "dsp/FilterEffect.h"
#include "dsp/ResonatorEffect.h"
#include "dsp/ResponseMath.h"
#include "dsp/SaturationEffect.h"
#include "dsp/ShifterEffect.h"
#include "dsp/TremoloEffect.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

namespace
{
void testAll14SlotsSaveReloadAndOfflineBounce()
{
    {
        semantifx::SemantiFXAudioProcessor proc;
        proc.prepareToPlay (48000.0, 256);

        auto state = semantifx::engine::ChainState::makeDefault();
        const semantifx::slots::Slot eq2 { 1, 2 };
        const int eq2Idx = semantifx::slots::slotIndex (eq2);
        state.composition.items = { eq2 };
        state.params[static_cast<std::size_t> (eq2Idx)][0] = 6.5f;
        state.params[static_cast<std::size_t> (eq2Idx)][1] = 180.0f;
        state.amount = 0.75f;
        state.abMakeupDb = -2.25f;

        proc.setStateInformation (nullptr, 0);
        juce::MemoryBlock saved;
        proc.applyModelChainState (state, false);
        proc.setAbDry (true);
        proc.setLimiterEnabled (false);
        proc.setLimiterCeilingDb (-2.0f);

        semantifx::SemantiFXAudioProcessor writer;
        writer.prepareToPlay (48000.0, 256);
        writer.setAbDry (true);
        writer.setLimiterEnabled (true);
        writer.setLimiterCeilingDb (-0.3f);

        auto addedEq1 = writer.addSlot (1);
        auto addedEq2 = writer.addSlot (1);
        assert (addedEq1.has_value() && addedEq2.has_value());
        assert (writer.removeSlot (semantifx::slots::slotIndex (*addedEq1)));
        assert (writer.setSlotParameter (eq2Idx, 0, 7.2f));
        assert (writer.setAmount (0.82f));

        writer.getStateInformation (saved);

        semantifx::SemantiFXAudioProcessor reader;
        reader.prepareToPlay (48000.0, 256);
        reader.setStateInformation (saved.getData(), static_cast<int> (saved.getSize()));

        const auto restored = reader.getAudibleChainState();
        assert (restored.composition.items.size() == 1u);
        assert (restored.composition.items[0] == eq2);
        assert (std::abs (restored.params[static_cast<std::size_t> (eq2Idx)][0] - 7.2f) < 1e-4f);
        assert (std::abs (restored.amount - 0.82f) < 1e-4f);
        assert (! reader.isAbDry());
        assert (reader.isLimiterEnabled());
        assert (std::abs (reader.getLimiterCeilingDb() - (-0.3f)) < 0.05f);
    }

    {
        semantifx::SemantiFXAudioProcessor writer;
        writer.prepareToPlay (48000.0, 256);

        for (int t = 0; t < semantifx::slots::kEffectTypeCount; ++t)
        {
            assert (writer.addSlot (t).has_value());
            assert (writer.addSlot (t).has_value());
        }
        assert (writer.getAudibleChainState().composition.items.size() == 22u);
        assert (writer.toggleSlotBypass (0));
        assert (writer.setSlotParameter (21, 0, 125.0f));
        writer.setAbDry (true);

        juce::MemoryBlock saved;
        writer.getStateInformation (saved);

        semantifx::SemantiFXAudioProcessor reader;
        reader.prepareToPlay (48000.0, 256);
        reader.setStateInformation (saved.getData(), static_cast<int> (saved.getSize()));

        const auto restored = reader.getAudibleChainState();
        assert (restored.composition.items.size() == 22u);
        assert (restored.bypassed[0]);
        assert (! restored.bypassed[21]);
        assert (std::abs (restored.params[21][0] - 125.0f) < 1e-4f);
        assert (! reader.isAbDry());
    }

    {
        semantifx::SemantiFXAudioProcessor proc;
        proc.prepareToPlay (48000.0, 256);
        auto eqSlot = proc.addSlot (1);
        assert (eqSlot.has_value());
        const int eqIdx = semantifx::slots::slotIndex (*eqSlot);
        proc.setSlotParameter (eqIdx, 0, -12.0f);
        proc.setSlotParameter (eqIdx, 1, 800.0f);
        proc.setAbDry (true);
        proc.setNonRealtime (true);
        proc.snapAudioEngineForTesting();

        juce::AudioBuffer<float> buf (2, 1024);
        for (int i = 0; i < 1024; ++i)
        {
            const float s = static_cast<float> (0.3 * std::sin (2.0 * semantifx::dsp::kPi * 100.0 * i / 48000.0));
            buf.setSample (0, i, s);
            buf.setSample (1, i, s);
        }
        juce::MidiBuffer midi;
        proc.processBlock (buf, midi);

        double outSq = 0.0;
        for (int i = 512; i < 1024; ++i)
            outSq += static_cast<double> (buf.getSample (0, i)) * static_cast<double> (buf.getSample (0, i));
        const double outRms = std::sqrt (outSq / 512.0);
        const double dryRms = 0.3 / std::sqrt (2.0);
        assert (outRms < dryRms * 0.45);
    }
}

int measureProcessorImpulseDelay (semantifx::SemantiFXAudioProcessor& proc)
{
    constexpr int totalSamples = 256;
    constexpr int impulsePos = 20;
    proc.snapAudioEngineForTesting();

    juce::AudioBuffer<float> buf (2, totalSamples);
    buf.clear();
    buf.setSample (0, impulsePos, 0.5f);
    buf.setSample (1, impulsePos, 0.5f);

    juce::MidiBuffer midi;
    proc.processBlock (buf, midi);

    int peakIdx = -1;
    float peakVal = 0.0f;
    for (int i = 0; i < totalSamples; ++i)
    {
        const float v = std::abs (buf.getSample (0, i));
        if (v > peakVal)
        {
            peakVal = v;
            peakIdx = i;
        }
    }
    assert (peakVal > 0.35f);
    return peakIdx - impulsePos;
}

void test30SampleImpulseAlignmentAcrossSaturatorsAndAbDry()
{
    semantifx::SemantiFXAudioProcessor proc;
    proc.prepareToPlay (48000.0, 256);
    proc.setLimiterEnabled (false);
    assert (proc.getLatencySamples() == 30);

    proc.setAbDry (true);
    assert (measureProcessorImpulseDelay (proc) == 30);

    proc.setAbDry (false);
    proc.clearChain();
    assert (proc.addSlot (1).has_value());
    proc.prepareToPlay (48000.0, 256);
    assert (measureProcessorImpulseDelay (proc) == 30);

    proc.clearChain();
    auto sat1 = proc.addSlot (2);
    assert (sat1.has_value());
    proc.setSlotParameter (semantifx::slots::slotIndex (*sat1), 6, 0.0f);
    proc.prepareToPlay (48000.0, 256);
    assert (measureProcessorImpulseDelay (proc) == 30);

    auto sat2 = proc.addSlot (2);
    assert (sat2.has_value());
    proc.setSlotParameter (semantifx::slots::slotIndex (*sat2), 6, 0.0f);
    proc.prepareToPlay (48000.0, 256);
    assert (measureProcessorImpulseDelay (proc) == 30);

    proc.setAbDry (true);
    proc.prepareToPlay (48000.0, 256);
    assert (measureProcessorImpulseDelay (proc) == 30);
}

void testAbMakeupDbSignAndLoudnessMatch()
{
    semantifx::SemantiFXAudioProcessor proc;
    proc.prepareToPlay (48000.0, 2048);
    proc.setLimiterEnabled (false);
    proc.setAbDry (false);
    proc.setAbMakeupDb (6.0206f);
    proc.snapAudioEngineForTesting();

    constexpr int n = 2048;
    juce::AudioBuffer<float> buf (2, n);
    for (int i = 0; i < n; ++i)
    {
        const float s = static_cast<float> (0.15 * std::sin (2.0 * semantifx::dsp::kPi * 440.0 * i / 48000.0));
        buf.setSample (0, i, s);
        buf.setSample (1, i, s);
    }

    juce::MidiBuffer midi;
    proc.processBlock (buf, midi);

    double wetSq = 0.0;
    for (int i = 512; i < n; ++i)
        wetSq += static_cast<double> (buf.getSample (0, i)) * static_cast<double> (buf.getSample (0, i));
    const double wetRms = std::sqrt (wetSq / static_cast<double> (n - 512));
    const double dryRms = 0.15 / std::sqrt (2.0);
    const double ratioDb = 20.0 * std::log10 (wetRms / dryRms);
    assert (std::abs (ratioDb - 6.0206) < 0.15);

    semantifx::SemantiFXAudioProcessor compProc;
    compProc.prepareToPlay (48000.0, 2048);
    compProc.setLimiterEnabled (false);
    auto compSlot = compProc.addSlot (3);
    assert (compSlot.has_value());
    const int compIdx = semantifx::slots::slotIndex (*compSlot);
    compProc.setSlotParameter (compIdx, 0, 0.0f);
    compProc.setSlotParameter (compIdx, 1, 1.0f);
    compProc.setSlotParameter (compIdx, 5, -6.0f);
    compProc.setSlotParameter (compIdx, 6, 1.0f);
    compProc.setAbMakeupDb (6.0f);
    compProc.snapAudioEngineForTesting();

    juce::AudioBuffer<float> matchBuf (2, n);
    for (int i = 0; i < n; ++i)
    {
        const float s = static_cast<float> (0.15 * std::sin (2.0 * semantifx::dsp::kPi * 440.0 * i / 48000.0));
        matchBuf.setSample (0, i, s);
        matchBuf.setSample (1, i, s);
    }
    compProc.processBlock (matchBuf, midi);

    double matchedSq = 0.0;
    for (int i = 512; i < n; ++i)
        matchedSq += static_cast<double> (matchBuf.getSample (0, i)) * static_cast<double> (matchBuf.getSample (0, i));
    const double matchedRms = std::sqrt (matchedSq / static_cast<double> (n - 512));
    const double diffDb = std::abs (20.0 * std::log10 (matchedRms / dryRms));
    assert (diffDb < 0.15);
}

void testEditorModelStateMachineAndStaleRejection()
{
    semantifx::engine::EditorModel model;
    assert (! model.isPreviewActive());
    assert (model.getUploadConsent() == false);
    assert (model.getFallbackToLocal() == true);

    auto addedEq = model.addSlot (1);
    assert (addedEq.has_value());
    const int eq1Idx = semantifx::slots::slotIndex (*addedEq);
    model.setSlotParameter (eq1Idx, 0, 2.0f);

    const auto req1 = model.beginRequest ("vintage radio", "shape", 101ull, "Local");
    auto previewChain = semantifx::engine::ChainState::makeDefault();
    previewChain.composition.items = { { 0, 1 }, { 1, 1 } };
    previewChain.params[static_cast<std::size_t> (eq1Idx)][0] = -4.0f;
    previewChain.abMakeupDb = 1.5f;

    semantifx::engine::PreviewMeta meta;
    meta.engineerNote = "Shaped radio curve";
    meta.qwenIntent = "Band-limited radio";
    meta.latencyMs = 42.0f;

    assert (! model.acceptPreview (req1.attemptId + 1, req1.requestId, 101ull, req1.baseRevision, previewChain, meta));
    assert (! model.acceptPreview (req1.attemptId, "req-wrong", 101ull, req1.baseRevision, previewChain, meta));
    assert (! model.acceptPreview (req1.attemptId, req1.requestId, 999ull, req1.baseRevision, previewChain, meta));
    assert (! model.acceptPreview (req1.attemptId, req1.requestId, 101ull, req1.baseRevision + 1, previewChain, meta));

    assert (model.acceptPreview (req1.attemptId, req1.requestId, 101ull, req1.baseRevision, previewChain, meta));
    assert (model.isPreviewActive());
    assert (model.audibleState().composition.items.size() == 2u);

    auto finalChain = previewChain;
    finalChain.params[static_cast<std::size_t> (eq1Idx)][0] = -5.5f;
    assert (model.acceptFinal (req1.attemptId, req1.requestId, 101ull, req1.baseRevision, finalChain, meta, 1700000000000ll));
    assert (model.isPreviewActive());
    assert (model.getHistory().size() == 1u);
    assert (model.getLatencyHistoryMs().size() == 1u);

    model.setSelectedSlotIndex (eq1Idx);
    assert (model.isPreviewActive());
    assert (model.toggleSlotBypass (0));
    assert (model.isPreviewActive());
    assert (model.audibleState().bypassed[0]);
    assert (model.revertSlotToCommitted (eq1Idx));
    assert (model.isPreviewActive());
    assert (std::abs (model.audibleState().params[static_cast<std::size_t> (eq1Idx)][0] - 2.0f) < 1e-5f);

    const auto refineReq = model.beginRequest ("warmer", "refine", 102ull, "Local");
    assert (refineReq.baseChain.composition.items.size() == 2u);
    model.cancelRequest();

    assert (model.acceptPreview (req1.attemptId, req1.requestId, 101ull, req1.baseRevision, previewChain, meta) == false);

    const auto req2 = model.beginRequest ("cathedral", "shape", 103ull, "Server+Qwen");
    assert (model.acceptFinal (req2.attemptId, req2.requestId, 103ull, req2.baseRevision, finalChain, meta, 1700000001000ll));
    assert (model.isPreviewActive());

    assert (model.setSlotParameter (eq1Idx, 0, 9.0f, true));
    assert (! model.isPreviewActive());
    assert (std::abs (model.committedState().params[static_cast<std::size_t> (eq1Idx)][0] - 9.0f) < 1e-5f);
    assert (model.getHistory()[0].edited);

    assert (model.undo());
    assert (std::abs (model.committedState().params[static_cast<std::size_t> (eq1Idx)][0] - (-5.5f)) < 1e-5f);
    assert (model.undo());
    assert (std::abs (model.committedState().params[static_cast<std::size_t> (eq1Idx)][0] - 2.0f) < 1e-5f);
    assert (model.redo());
    assert (std::abs (model.committedState().params[static_cast<std::size_t> (eq1Idx)][0] - (-5.5f)) < 1e-5f);

    assert (model.recallHistoryEntry (0));
    assert (std::abs (model.committedState().params[static_cast<std::size_t> (eq1Idx)][0] - (-5.5f)) < 1e-5f);
}

void testCaptureBufferMonotonicIdAndAuditionPlayer()
{
    semantifx::CaptureBuffer cap;
    cap.prepare (48000.0, 2, 8.0, 1.5);

    semantifx::engine::AuditionPlayer player;
    assert (! player.isLiveMicEnabled());
    player.prepare (44100.0);
    player.selectBuiltinLoop (0);
    assert (player.getCurrentLoopName() == "Guitar");
    player.selectBuiltinLoop (1);
    assert (player.getCurrentLoopName() == "Drums");
    player.selectBuiltinLoop (2);
    assert (player.getCurrentLoopName() == "Piano");

    player.prepare (48000.0);
    assert (player.populateCaptureFromCurrentLoop (cap));
    assert (cap.hasAudio());

    auto snap1 = cap.captureSnapshot();
    auto snap2 = cap.captureSnapshot();
    assert (snap1 != nullptr && snap2 != nullptr);
    assert (snap2->snapshotId > snap1->snapshotId);

    cap.pin (snap1);
    assert (cap.isPinned());
    assert (cap.captureSnapshot()->snapshotId == snap1->snapshotId);

    semantifx::CaptureBuffer::WaveformSummary wf;
    cap.readWaveformSummary (wf);
    assert (wf.pinned);
    assert (wf.validBuckets > 100u);

    cap.unpin();
    assert (! cap.isPinned());
    cap.readWaveformSummary (wf);
    assert (! wf.pinned);
    assert (wf.validBuckets > 100u);
}

double measureSineGainDb (semantifx::dsp::Effect& effect, double sr, double freqHz)
{
    constexpr int n = 8192;
    effect.reset();
    std::vector<float> l (n), r (n);
    for (int i = 0; i < n; ++i)
    {
        const float s = static_cast<float> (0.25 * std::sin (2.0 * semantifx::dsp::kPi * freqHz * i / sr));
        l[static_cast<std::size_t> (i)] = s;
        r[static_cast<std::size_t> (i)] = s;
    }
    std::array<float*, 2> ptrs { l.data(), r.data() };
    effect.process (ptrs.data(), 2, n);

    double outSq = 0.0;
    for (int i = 4096; i < n; ++i)
        outSq += static_cast<double> (l[static_cast<std::size_t> (i)]) * static_cast<double> (l[static_cast<std::size_t> (i)]);
    const double outRms = std::sqrt (outSq / 4096.0);
    const double inRms = 0.25 / std::sqrt (2.0);
    return 20.0 * std::log10 (std::max (outRms, 1e-12) / inRms);
}

void testResponseMathAccuracyAgainstDsp()
{
    constexpr double sr = 48000.0;

    {
        assert (std::abs (semantifx::dsp::response::effectiveFilterLpfHz (1000.0, 500.0, sr) - 1250.0) < 1e-6);
        assert (std::abs (semantifx::dsp::response::effectiveFilterLpfHz (20000.0, 20000.0, 44100.0) - (0.46 * 44100.0)) < 1e-4);

        semantifx::dsp::FilterEffect flt;
        const std::array<float, 4> params {{ 240.0f, 1.4f, 3200.0f, 1.2f }};
        flt.setTargets (params.data());
        flt.prepare (sr, 512);
        flt.snapSmoothers();

        for (double f : { 120.0, 240.0, 1000.0, 3200.0, 6400.0 })
        {
            const double dspDb = measureSineGainDb (flt, sr, f);
            const double mathDb = semantifx::dsp::response::filterMagnitudeDb (
                params[0], params[1], params[2], params[3], sr, f);
            assert (std::abs (dspDb - mathDb) < 0.15);
        }
    }

    {
        semantifx::dsp::EqEffect eq;
        std::array<float, 18> params {{
            4.5f, 120.0f, 0.7071f,
            -3.0f, 350.0f, 1.5f,
            5.0f, 1200.0f, 2.0f,
            -4.0f, 3500.0f, 1.2f,
            2.5f, 7500.0f, 1.0f,
            3.5f, 11000.0f, 0.7071f
        }};
        eq.setTargets (params.data());
        eq.prepare (sr, 512);
        eq.snapSmoothers();

        for (double f : { 80.0, 350.0, 1200.0, 3500.0, 12000.0 })
        {
            const double dspDb = measureSineGainDb (eq, sr, f);
            const double mathDb = semantifx::dsp::response::eqTotalMagnitudeDb (params.data(), sr, f);
            assert (std::abs (dspDb - mathDb) < 0.15);
        }
    }

    {
        const double yZero = semantifx::dsp::response::saturationTransfer (0.0, 18.0, 0.25, 0.2, 0.3);
        assert (std::abs (yZero) < 1e-12);
        std::array<float, 8> harms {};
        semantifx::dsp::response::saturationHarmonicsDb (0.5, 18.0, 0.1, 0.2, 0.2, harms);
        assert (harms[0] > -40.0f);
        assert (harms[1] > -40.0f);
        std::array<float, 8> silentHarms {};
        semantifx::dsp::response::saturationHarmonicsDb (0.0, 18.0, 0.1, 0.2, 0.2, silentHarms);
        assert (silentHarms[0] <= -95.0f);
    }

    {
        semantifx::dsp::CompressorEffect comp;
        const std::array<float, 7> params {{ -24.0f, 6.0f, 2.0f, 40.0f, 6.0f, 3.0f, 1.0f }};
        comp.setTargets (params.data());
        comp.prepare (sr, 512);
        comp.snapSmoothers();

        constexpr int n = 8192;
        std::vector<float> l (n, 0.5f), r (n, 0.5f);
        std::array<float*, 2> ptrs { l.data(), r.data() };
        comp.process (ptrs.data(), 2, n);

        const double inDb = 20.0 * std::log10 (0.5);
        const double dspOutDb = 20.0 * std::log10 (std::abs (static_cast<double> (l.back())));
        const double mathOutDb = semantifx::dsp::response::compressorTransferDb (
            inDb, params[0], params[1], params[4], params[5]);
        assert (std::abs (dspOutDb - mathOutDb) < 0.2);
    }

    {
        const double effCents = semantifx::dsp::response::modulationEffectiveCents (10.0, 1.0, 15.0);
        assert (effCents > 10.0 && effCents <= 15.1);
        const double dMs = semantifx::dsp::response::modulationDelayMs (0.0, 0.0, 0.0, 0.0, 10.0, 1.0, 15.0, 0.0);
        assert (std::abs (dMs - 10.0) < 1e-6);
    }

    {
        std::array<float, 6> tapsL {}, tapsR {};
        semantifx::dsp::response::delayTapAmplitudes (250.0, 0.5, 1.0, 4500.0, 180.0, 6, tapsL.data(), tapsR.data(), sr);
        assert (tapsL[0] > tapsR[0]);
        assert (tapsR[1] > tapsL[1]);
        assert (tapsL[2] > tapsR[2]);
    }

    {
        const auto t60s = semantifx::dsp::response::reverbBandT60s (2.0, 0.5);
        assert (t60s[0] > t60s[7]);
        const auto ers = semantifx::dsp::response::reverbEarlyReflections (20.0, 0.6, 0.3, 0.85);
        assert (ers[0].timeMs >= 20.0f);
        assert (ers[11].timeMs > ers[0].timeMs);
        std::array<std::vector<float>, semantifx::dsp::kReverbBandCount> envs;
        semantifx::dsp::response::reverbBandDecayEnvelopes (20.0, 0.6, 2.0, 0.5, 0.85, 2.5, 64, envs);
        assert (envs[0].size() == 64u);
        assert (envs[0][0] == 0.0f);
        assert (envs[0][63] < envs[0][8]);
    }

    {
        std::array<float, 64> dry {}, wet {};
        semantifx::dsp::response::bitcrusherSteppedWave (4.0, 8.0, 0.2, 9000.0, 1.0, 64, dry.data(), wet.data(), sr);
        assert (std::abs (semantifx::dsp::response::bitcrusherQuantize (0.5, 16.0) - 0.5) < 1e-9);
        assert (std::isfinite (wet[32]));
    }

    {
        const double g0 = semantifx::dsp::response::tremoloGain (0.0, 0.8, 0.0, 0.5);
        const double gQuarter = semantifx::dsp::response::tremoloGain (0.25, 0.8, 0.0, 0.5);
        const double gThreeQ = semantifx::dsp::response::tremoloGain (0.75, 0.8, 0.0, 0.5);
        assert (std::abs (g0 - 0.6) < 1e-6);
        assert (std::abs (gQuarter - 1.0) < 1e-6);
        assert (std::abs (gThreeQ - 0.2) < 1e-6);
    }

    {
        semantifx::dsp::ResonatorEffect res;
        const std::array<float, 6> params {{ 220.0f, 0.5f, 0.55f, 0.6f, 0.35f, 0.8f }};
        res.setTargets (params.data());
        res.prepare (sr, 512);
        res.snapSmoothers();

        for (double f : { 120.0, 220.0, 517.0, 1200.0 })
        {
            const double dspDb = measureSineGainDb (res, sr, f);
            const double mathDb = semantifx::dsp::response::resonatorMagnitudeDb (
                params[0], params[1], params[2], params[3], params[4], params[5], sr, f, 0);
            assert (std::abs (dspDb - mathDb) < 0.25);
        }
    }

    {
        std::array<semantifx::dsp::response::ShifterLadderStem, 4> stems {};
        semantifx::dsp::response::shifterHarmonicLadder (440.0, 100.0, 10.0, 0.5, 10000.0, sr, 4, stems.data());
        assert (std::abs (stems[0].freqLeftHz - 535.0f) < 1e-3f);
        assert (std::abs (stems[0].freqRightHz - 545.0f) < 1e-3f);
        assert (stems[1].gainLeft < stems[0].gainLeft);
        assert (stems[2].gainLeft < stems[1].gainLeft);
    }
}
}

int main()
{
    testAll14SlotsSaveReloadAndOfflineBounce();
    test30SampleImpulseAlignmentAcrossSaturatorsAndAbDry();
    testAbMakeupDbSignAndLoudnessMatch();
    testEditorModelStateMachineAndStaleRejection();
    testCaptureBufferMonotonicIdAndAuditionPlayer();
    testResponseMathAccuracyAgainstDsp();
    std::cout << "ALL ProcessorV2, StateMachine, Latency, Makeup, Audition & ResponseMath tests PASSED\n";
    return 0;
}
