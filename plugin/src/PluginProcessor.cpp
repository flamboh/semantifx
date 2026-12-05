#include "PluginProcessor.h"
#include "PluginEditor.h"

#include "dsp/CompressorEffect.h"
#include "dsp/DspMath.h"
#include "dsp/FiniteAudio.h"
#include "dsp/SaturationEffect.h"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace semantifx
{
namespace
{
juce::NormalisableRange<float> makeParameterRange (const protocol::ParameterSpec& spec)
{
    juce::NormalisableRange<float> range (spec.minimum, spec.maximum, spec.step);
    if (spec.logarithmic && spec.minimum > 0.0f && spec.maximum > spec.minimum)
    {
        const float geomMid = std::sqrt (spec.minimum * spec.maximum);
        range.setSkewForCentre (geomMid);
    }
    return range;
}

std::int64_t currentEpochMillis() noexcept
{
    return std::chrono::duration_cast<std::chrono::milliseconds> (
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

void writeChainToValueTree (juce::ValueTree& parent, const engine::ChainState& state)
{
    parent.setProperty ("composition", juce::String (slots::serializeComposition (state.composition)), nullptr);
    parent.setProperty ("amount", state.amount, nullptr);
    parent.setProperty ("ab_makeup_db", state.abMakeupDb, nullptr);

    juce::ValueTree slotsTree ("Slots");
    for (int slotIdx = 0; slotIdx < slots::kSlotCount; ++slotIdx)
    {
        const auto slot = slots::slotAt (slotIdx);
        const auto& typeSpec = protocol::effectTypes[static_cast<std::size_t> (slot.typeIndex)];
        juce::ValueTree slotNode ("Slot");
        slotNode.setProperty ("index", slotIdx, nullptr);
        slotNode.setProperty ("id", juce::String (slots::slotName (slot)), nullptr);
        slotNode.setProperty ("bypassed", state.bypassed[static_cast<std::size_t> (slotIdx)], nullptr);
        for (std::size_t p = 0; p < typeSpec.parameterCount; ++p)
        {
            const auto& pSpec = protocol::parameters[typeSpec.firstParameter + p];
            slotNode.setProperty (juce::Identifier (pSpec.name),
                                  state.params[static_cast<std::size_t> (slotIdx)][p],
                                  nullptr);
        }
        slotsTree.appendChild (slotNode, nullptr);
    }
    parent.appendChild (slotsTree, nullptr);
}

engine::ChainState readChainFromValueTree (const juce::ValueTree& parent)
{
    engine::ChainState state = engine::ChainState::makeDefault();
    const auto compStr = parent.getProperty ("composition", "").toString().toStdString();
    if (auto parsed = slots::parseComposition (compStr))
        state.composition = *parsed;

    state.amount = std::clamp (static_cast<float> (parent.getProperty ("amount", 1.0f)), 0.0f, 1.0f);
    state.abMakeupDb = std::clamp (static_cast<float> (parent.getProperty ("ab_makeup_db", 0.0f)), -18.0f, 18.0f);

    const auto slotsTree = parent.getChildWithName ("Slots");
    if (slotsTree.isValid())
    {
        for (int i = 0; i < slotsTree.getNumChildren(); ++i)
        {
            const auto slotNode = slotsTree.getChild (i);
            int slotIdx = static_cast<int> (slotNode.getProperty ("index", -1));
            if (slotIdx < 0 || slotIdx >= slots::kSlotCount)
            {
                if (auto parsed = slots::parseSlotName (slotNode.getProperty ("id", "").toString().toStdString()))
                    slotIdx = slots::slotIndex (*parsed);
            }
            if (slotIdx < 0 || slotIdx >= slots::kSlotCount)
                continue;

            state.bypassed[static_cast<std::size_t> (slotIdx)] =
                static_cast<bool> (slotNode.getProperty ("bypassed", false));
            const auto slot = slots::slotAt (slotIdx);
            const auto& typeSpec = protocol::effectTypes[static_cast<std::size_t> (slot.typeIndex)];
            for (std::size_t p = 0; p < typeSpec.parameterCount; ++p)
            {
                const auto& pSpec = protocol::parameters[typeSpec.firstParameter + p];
                const juce::Identifier propId (pSpec.name);
                if (slotNode.hasProperty (propId))
                {
                    const float val = static_cast<float> (slotNode.getProperty (propId));
                    state.params[static_cast<std::size_t> (slotIdx)][p] =
                        std::clamp (val, pSpec.minimum, pSpec.maximum);
                }
            }
        }
    }
    return state;
}
}

SemantiFXAudioProcessor::ReverbBuilderThread::ReverbBuilderThread (SemantiFXAudioProcessor& ownerProcessor)
    : juce::Thread ("SemantifxReverbBuilder"),
      owner (ownerProcessor)
{
}

void SemantiFXAudioProcessor::ReverbBuilderThread::run()
{
    while (! threadShouldExit())
    {
        owner.rebuildReverbsNow();
        wait (40);
    }
}

float SemantiFXAudioProcessor::ceilingChoiceToDb (int choiceIndex) noexcept
{
    const int idx = std::clamp (choiceIndex, 0, static_cast<int> (dsp::TruePeakLimiter::kSelectableCeilingsDb.size()) - 1);
    return dsp::TruePeakLimiter::kSelectableCeilingsDb[static_cast<std::size_t> (idx)];
}

int SemantiFXAudioProcessor::ceilingDbToChoice (float db) noexcept
{
    const float snapped = dsp::TruePeakLimiter::sanitizeCeilingDb (db);
    for (std::size_t i = 0; i < dsp::TruePeakLimiter::kSelectableCeilingsDb.size(); ++i)
    {
        if (std::abs (dsp::TruePeakLimiter::kSelectableCeilingsDb[i] - snapped) < 0.05f)
            return static_cast<int> (i);
    }
    return 2;
}

juce::AudioProcessorValueTreeState::ParameterLayout SemantiFXAudioProcessor::createParameterLayout()
{
    std::vector<std::unique_ptr<juce::RangedAudioParameter>> params;
    params.reserve (140);

    for (int slotIdx = 0; slotIdx < slots::kSlotCount; ++slotIdx)
    {
        const auto slot = slots::slotAt (slotIdx);
        const auto& typeSpec = protocol::effectTypes[static_cast<std::size_t> (slot.typeIndex)];
        const juce::String title = juce::String (slots::slotTitle (slot));

        params.push_back (std::make_unique<juce::AudioParameterBool> (
            juce::ParameterID (slots::bypassId (slot), 1),
            title + " Bypass",
            false));

        for (std::size_t p = 0; p < typeSpec.parameterCount; ++p)
        {
            const auto& pSpec = protocol::parameters[typeSpec.firstParameter + p];
            params.push_back (std::make_unique<juce::AudioParameterFloat> (
                juce::ParameterID (slots::parameterId (slot, static_cast<int> (p)), 1),
                title + " " + juce::String (pSpec.displayName),
                makeParameterRange (pSpec),
                pSpec.defaultValue));
        }
    }

    params.push_back (std::make_unique<juce::AudioParameterFloat> (
        juce::ParameterID (paramIds::kAmount, 1),
        "Amount",
        juce::NormalisableRange<float> (0.0f, 1.0f, 0.001f),
        1.0f));

    params.push_back (std::make_unique<juce::AudioParameterBool> (
        juce::ParameterID (paramIds::kLimiterEnabled, 1),
        "True-Peak Limiter",
        true));

    params.push_back (std::make_unique<juce::AudioParameterChoice> (
        juce::ParameterID (paramIds::kLimiterCeiling, 1),
        "Limiter Ceiling",
        juce::StringArray { "-0.1 dBTP", "-0.3 dBTP", "-1.0 dBTP", "-2.0 dBTP" },
        2));

    params.push_back (std::make_unique<juce::AudioParameterBool> (
        juce::ParameterID (paramIds::kAbDry, 1),
        "A/B Dry",
        false));

    return { params.begin(), params.end() };
}

SemantiFXAudioProcessor::SemantiFXAudioProcessor()
    : AudioProcessor (BusesProperties()
                          .withInput ("Input", juce::AudioChannelSet::stereo(), true)
                          .withOutput ("Output", juce::AudioChannelSet::stereo(), true)),
      apvts (*this, nullptr, "SemantifxParamsV2", createParameterLayout())
{
    dsp::ReverbResources reverbResources;
    reverbResources.convolverFactory = [this]() -> std::unique_ptr<dsp::Convolver>
    {
        return std::make_unique<dsp::JuceConvolver> (convolutionQueue);
    };

    for (std::size_t i = 0; i < 2; ++i)
    {
        engines[i] = std::make_unique<engine::ChainEngine> (reverbResources);
        engines[i]->setLimiterEnabled (false);
        engines[i]->setConstantLatencyEnabled (true);
        engineTargetMakeupDb[i].store (0.0f, std::memory_order_relaxed);
        engineNeedsSnap[i].store (true, std::memory_order_relaxed);
    }

    masterLimiter.setEnabled (true);
    masterLimiter.setCeilingDb (dsp::TruePeakLimiter::kDefaultCeilingDb);
    dryLatencyPad.setTargetDelay (dsp::kConstantChainLatencySamples);
    dryLatencyPad.snap();
    setLatencySamples (dsp::kConstantChainLatencySamples);

    const auto initState = engine::ChainState::makeDefault();
    for (int slotIdx = 0; slotIdx < slots::kSlotCount; ++slotIdx)
    {
        const auto slot = slots::slotAt (slotIdx);
        const auto& typeSpec = protocol::effectTypes[static_cast<std::size_t> (slot.typeIndex)];
        apvtsShadowBypass[static_cast<std::size_t> (slotIdx)].store (false, std::memory_order_relaxed);
        apvts.addParameterListener (slots::bypassId (slot), this);
        for (std::size_t p = 0; p < typeSpec.parameterCount; ++p)
        {
            apvtsShadowParams[static_cast<std::size_t> (slotIdx)][p].store (
                initState.params[static_cast<std::size_t> (slotIdx)][p],
                std::memory_order_relaxed);
            apvts.addParameterListener (slots::parameterId (slot, static_cast<int> (p)), this);
        }
    }
    apvts.addParameterListener (paramIds::kAmount, this);
    apvts.addParameterListener (paramIds::kLimiterEnabled, this);
    apvts.addParameterListener (paramIds::kLimiterCeiling, this);
    apvts.addParameterListener (paramIds::kAbDry, this);

    stageEngineState (0, initState, true);
    stageEngineState (1, initState, true);

    tasteShared->loggingEnabled.store (engine::TasteTracker::loadGlobalTasteLoggingEnabled(), std::memory_order_release);

    reverbThread = std::make_unique<ReverbBuilderThread> (*this);
    reverbThread->startThread (juce::Thread::Priority::normal);

    if (juce::MessageManager::getInstanceWithoutCreating() != nullptr)
        startTimerHz (20);
}

SemantiFXAudioProcessor::~SemantiFXAudioProcessor()
{
    aliveFlag->store (false, std::memory_order_release);
    stopTimer();
    engineClient.cancelAll();
    if (reverbThread)
        reverbThread->stopThread (2000);

    for (int slotIdx = 0; slotIdx < slots::kSlotCount; ++slotIdx)
    {
        const auto slot = slots::slotAt (slotIdx);
        const auto& typeSpec = protocol::effectTypes[static_cast<std::size_t> (slot.typeIndex)];
        apvts.removeParameterListener (slots::bypassId (slot), this);
        for (std::size_t p = 0; p < typeSpec.parameterCount; ++p)
            apvts.removeParameterListener (slots::parameterId (slot, static_cast<int> (p)), this);
    }
    apvts.removeParameterListener (paramIds::kAmount, this);
    apvts.removeParameterListener (paramIds::kLimiterEnabled, this);
    apvts.removeParameterListener (paramIds::kLimiterCeiling, this);
    apvts.removeParameterListener (paramIds::kAbDry, this);
}

bool SemantiFXAudioProcessor::isBusesLayoutSupported (const BusesLayout& layouts) const
{
    const auto mainOut = layouts.getMainOutputChannelSet();
    if (mainOut != juce::AudioChannelSet::mono() && mainOut != juce::AudioChannelSet::stereo())
        return false;
    const auto mainIn = layouts.getMainInputChannelSet();
    if (! mainIn.isDisabled() && mainIn != mainOut && mainIn != juce::AudioChannelSet::mono()
        && mainIn != juce::AudioChannelSet::stereo())
        return false;
    return true;
}

void SemantiFXAudioProcessor::prepareToPlay (double sampleRate, int samplesPerBlock)
{
    currentSampleRate = std::max (sampleRate, 1.0);
    currentMaxBlockSize = std::max (samplesPerBlock, 1);

    fadeLengthSamples = std::max (1, static_cast<int> (std::llround (currentSampleRate * 0.080)));
    abSmoothCoeff = dsp::smoothingAlpha (currentSampleRate, 0.015);
    makeupSmoothCoeff = dsp::smoothingAlpha (currentSampleRate, 0.015);

    dryScratch.setSize (2, currentMaxBlockSize, false, true, true);
    wetScratchA.setSize (2, currentMaxBlockSize, false, true, true);
    wetScratchB.setSize (2, currentMaxBlockSize, false, true, true);

    for (auto& eng : engines)
    {
        eng->prepare (currentSampleRate, currentMaxBlockSize);
        eng->snapAll();
    }

    dryLatencyPad.setTargetDelay (dsp::kConstantChainLatencySamples);
    dryLatencyPad.reset();
    dryLatencyPad.snap();

    masterLimiter.prepare (currentSampleRate);
    masterLimiter.snap();

    captureBuffer.prepare (currentSampleRate, 2);
    auditionPlayer.prepare (currentSampleRate);
    telemetry.reset();

    audioCurrentEngineIdx = desiredEngineIdx.load (std::memory_order_acquire);
    audioObservedSerial = transitionSerial.load (std::memory_order_acquire);
    crossfading = false;
    fadePos = 0;

    for (std::size_t i = 0; i < 2; ++i)
    {
        const double db = static_cast<double> (engineTargetMakeupDb[i].load (std::memory_order_acquire));
        smoothedMakeupLin[i] = std::pow (10.0, db / 20.0);
    }
    currentAbMix = (isNonRealtime() || ! abDryTarget.load (std::memory_order_acquire)) ? 0.0 : 1.0;
    audioInitialized = true;

    setLatencySamples (dsp::kConstantChainLatencySamples);
}

void SemantiFXAudioProcessor::releaseResources()
{
}

void SemantiFXAudioProcessor::processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer&)
{
    juce::ScopedNoDenormals noDenormals;

    const int totalIn = getTotalNumInputChannels();
    const int totalOut = getTotalNumOutputChannels();
    for (int ch = totalIn; ch < totalOut; ++ch)
        buffer.clear (ch, 0, buffer.getNumSamples());

    const int numSamples = buffer.getNumSamples();
    const int numChannels = std::min (buffer.getNumChannels(), 2);
    if (numChannels <= 0 || numSamples <= 0)
        return;

    if (! audioInitialized || dryScratch.getNumSamples() < numSamples)
    {
        dryScratch.setSize (2, std::max (numSamples, currentMaxBlockSize), false, false, true);
        wetScratchA.setSize (2, std::max (numSamples, currentMaxBlockSize), false, false, true);
        wetScratchB.setSize (2, std::max (numSamples, currentMaxBlockSize), false, false, true);
    }

    if (isStandaloneMode() && ! auditionPlayer.isLiveMicEnabled())
    {
        std::array<float*, 2> outPtrs {
            buffer.getWritePointer (0),
            numChannels >= 2 ? buffer.getWritePointer (1) : nullptr
        };
        auditionPlayer.process (outPtrs.data(), numChannels, numSamples, true);
    }

    if (auto* playHead = getPlayHead())
        if (const auto position = playHead->getPosition())
            hostBpm.store (position->getBpm().orFallback (0.0), std::memory_order_relaxed);

    const float* inL = buffer.getReadPointer (0);
    const float* inR = (numChannels >= 2) ? buffer.getReadPointer (1) : inL;
    std::array<const float*, 2> inPtrs { inL, inR };

    captureBuffer.push (inPtrs.data(), 2, numSamples);
    telemetry.pushInputBlock (inPtrs.data(), 2, numSamples, currentSampleRate);

    float* dryL = dryScratch.getWritePointer (0);
    float* dryR = dryScratch.getWritePointer (1);
    std::copy_n (inL, numSamples, dryL);
    std::copy_n (inR, numSamples, dryR);
    std::array<float*, 2> dryPtrs { dryL, dryR };
    dryLatencyPad.process (dryPtrs.data(), 2, numSamples);

    const std::uint64_t latestSerial = transitionSerial.load (std::memory_order_acquire);
    if (latestSerial != audioObservedSerial)
    {
        const int targetIdx = desiredEngineIdx.load (std::memory_order_acquire);
        audioObservedSerial = latestSerial;
        if (targetIdx != audioCurrentEngineIdx)
        {
            fadeFromIdx = audioCurrentEngineIdx;
            fadeToIdx = targetIdx;
            fadePos = 0;
            crossfading = true;
            if (engineNeedsSnap[static_cast<std::size_t> (fadeToIdx)].exchange (false, std::memory_order_acq_rel))
            {
                engines[static_cast<std::size_t> (fadeToIdx)]->reset();
                engines[static_cast<std::size_t> (fadeToIdx)]->snapAll();
            }
            const double targetDb = static_cast<double> (
                engineTargetMakeupDb[static_cast<std::size_t> (fadeToIdx)].load (std::memory_order_acquire));
            smoothedMakeupLin[static_cast<std::size_t> (fadeToIdx)] = std::pow (10.0, targetDb / 20.0);
        }
        else if (engineNeedsSnap[static_cast<std::size_t> (audioCurrentEngineIdx)].exchange (false, std::memory_order_acq_rel))
        {
            engines[static_cast<std::size_t> (audioCurrentEngineIdx)]->snapAll();
        }
    }

    float* wetAL = wetScratchA.getWritePointer (0);
    float* wetAR = wetScratchA.getWritePointer (1);
    std::copy_n (inL, numSamples, wetAL);
    std::copy_n (inR, numSamples, wetAR);
    std::array<float*, 2> wetAPtrs { wetAL, wetAR };

    const auto slotTap = telemetry.makeSlotTap();

    if (crossfading)
    {
        float* wetBL = wetScratchB.getWritePointer (0);
        float* wetBR = wetScratchB.getWritePointer (1);
        std::copy_n (inL, numSamples, wetBL);
        std::copy_n (inR, numSamples, wetBR);
        std::array<float*, 2> wetBPtrs { wetBL, wetBR };

        engines[static_cast<std::size_t> (fadeFromIdx)]->process (wetAPtrs.data(), 2, numSamples, nullptr);
        engines[static_cast<std::size_t> (fadeToIdx)]->process (wetBPtrs.data(), 2, numSamples, &slotTap);

        const double targetLinA = std::pow (
            10.0,
            static_cast<double> (engineTargetMakeupDb[static_cast<std::size_t> (fadeFromIdx)].load (std::memory_order_acquire)) / 20.0);
        const double targetLinB = std::pow (
            10.0,
            static_cast<double> (engineTargetMakeupDb[static_cast<std::size_t> (fadeToIdx)].load (std::memory_order_acquire)) / 20.0);

        auto& smA = smoothedMakeupLin[static_cast<std::size_t> (fadeFromIdx)];
        auto& smB = smoothedMakeupLin[static_cast<std::size_t> (fadeToIdx)];

        for (int n = 0; n < numSamples; ++n)
        {
            smA += makeupSmoothCoeff * (targetLinA - smA);
            smB += makeupSmoothCoeff * (targetLinB - smB);

            const double t = std::clamp (static_cast<double> (fadePos) / static_cast<double> (fadeLengthSamples), 0.0, 1.0);
            const double wA = std::cos (0.5 * dsp::kPi * t);
            const double wB = std::sin (0.5 * dsp::kPi * t);

            wetAL[n] = static_cast<float> (wA * (static_cast<double> (wetAL[n]) * smA)
                                         + wB * (static_cast<double> (wetBL[n]) * smB));
            wetAR[n] = static_cast<float> (wA * (static_cast<double> (wetAR[n]) * smA)
                                         + wB * (static_cast<double> (wetBR[n]) * smB));

            if (fadePos < fadeLengthSamples)
                ++fadePos;
        }

        if (fadePos >= fadeLengthSamples)
        {
            audioCurrentEngineIdx = fadeToIdx;
            crossfading = false;
        }
    }
    else
    {
        engines[static_cast<std::size_t> (audioCurrentEngineIdx)]->process (wetAPtrs.data(), 2, numSamples, &slotTap);

        const double targetLin = std::pow (
            10.0,
            static_cast<double> (engineTargetMakeupDb[static_cast<std::size_t> (audioCurrentEngineIdx)].load (std::memory_order_acquire)) / 20.0);
        auto& sm = smoothedMakeupLin[static_cast<std::size_t> (audioCurrentEngineIdx)];

        if (isNonRealtime())
            sm = targetLin;

        for (int n = 0; n < numSamples; ++n)
        {
            sm += makeupSmoothCoeff * (targetLin - sm);
            wetAL[n] = static_cast<float> (static_cast<double> (wetAL[n]) * sm);
            wetAR[n] = static_cast<float> (static_cast<double> (wetAR[n]) * sm);
        }
    }

    masterLimiter.process (wetAPtrs.data(), 2, numSamples);
    dsp::sanitizeAudio (wetAPtrs.data(), 2, numSamples);

    const bool drySelected = (! isNonRealtime()) && abDryTarget.load (std::memory_order_acquire);
    const double targetAb = drySelected ? 1.0 : 0.0;
    if (isNonRealtime())
        currentAbMix = 0.0;

    float* outL = buffer.getWritePointer (0);
    float* outR = (numChannels >= 2) ? buffer.getWritePointer (1) : nullptr;

    float blockPeak = 0.0f;
    for (int n = 0; n < numSamples; ++n)
    {
        currentAbMix += abSmoothCoeff * (targetAb - currentAbMix);
        if (std::abs (targetAb - currentAbMix) < 1e-6)
            currentAbMix = targetAb;

        const double dryW = currentAbMix;
        const double wetW = 1.0 - dryW;
        const float finalL = static_cast<float> (wetW * static_cast<double> (wetAL[n])
                                               + dryW * static_cast<double> (dryL[n]));
        const float finalR = static_cast<float> (wetW * static_cast<double> (wetAR[n])
                                               + dryW * static_cast<double> (dryR[n]));
        blockPeak = std::max (blockPeak, std::max (std::abs (finalL), std::abs (finalR)));

        if (numChannels == 1)
        {
            outL[n] = 0.5f * (finalL + finalR);
        }
        else
        {
            outL[n] = finalL;
            outR[n] = finalR;
        }
    }

    lastBlockWetActive.store (blockPeak > 1.0e-3f, std::memory_order_relaxed);
    audioBlockCounter.fetch_add (1ull, std::memory_order_release);

    std::array<const float*, 2> finalOutPtrs { outL, (numChannels >= 2) ? outR : outL };
    telemetry.pushOutputBlock (finalOutPtrs.data(), 2, numSamples, currentSampleRate);
}

juce::AudioProcessorEditor* SemantiFXAudioProcessor::createEditor()
{
    return new SemantiFXAudioProcessorEditor (*this);
}

void SemantiFXAudioProcessor::getStateInformation (juce::MemoryBlock& destData)
{
    juce::ValueTree root ("SemantifxStateV2");
    root.setProperty ("version", 2, nullptr);

    engine::ChainState audible;
    std::vector<engine::HistoryEntry> histCopy;
    engine::EngineMode modeCopy;
    std::string serverUrlCopy;
    bool consentCopy = false;
    bool fallbackCopy = true;
    {
        std::lock_guard<std::mutex> lock (modelMutex);
        audible = editorModel.audibleState();
        histCopy = editorModel.getHistory();
        modeCopy = editorModel.getEngineMode();
        serverUrlCopy = editorModel.getServerUrl();
        consentCopy = editorModel.getUploadConsent();
        fallbackCopy = editorModel.getFallbackToLocal();
        if (auto ev = tasteTracker.onStateSaved (currentEpochMillis()))
            pendingTasteEvents.push_back (std::move (*ev));
    }

    writeChainToValueTree (root, audible);
    root.setProperty ("limiter_enabled", masterLimiter.isEnabled(), nullptr);
    root.setProperty ("limiter_ceiling_db", masterLimiter.getCeilingDb(), nullptr);
    root.setProperty ("engine_mode", modeCopy == engine::EngineMode::Server ? "server" : "local", nullptr);
    root.setProperty ("server_url", juce::String (serverUrlCopy), nullptr);
    root.setProperty ("upload_consent", consentCopy, nullptr);
    root.setProperty ("fallback_to_local", fallbackCopy, nullptr);
    root.setProperty ("explore", getExplore(), nullptr);
    root.setProperty ("deep_polish", getDeepPolish(), nullptr);

    juce::ValueTree historyTree ("History");
    for (const auto& entry : histCopy)
    {
        juce::ValueTree item ("Entry");
        item.setProperty ("id", static_cast<juce::int64> (entry.id), nullptr);
        item.setProperty ("prompt", juce::String (entry.prompt), nullptr);
        item.setProperty ("mode", juce::String (entry.mode), nullptr);
        item.setProperty ("engine_badge", juce::String (entry.engineBadge), nullptr);
        item.setProperty ("timestamp_ms", static_cast<juce::int64> (entry.timestampMs), nullptr);
        item.setProperty ("engineer_note", juce::String (entry.engineerNote), nullptr);
        item.setProperty ("qwen_intent", juce::String (entry.qwenIntent), nullptr);
        item.setProperty ("analyzed_window_start_s", entry.analyzedWindowStartS, nullptr);
        item.setProperty ("analyzed_window_end_s", entry.analyzedWindowEndS, nullptr);
        item.setProperty ("edited", entry.edited, nullptr);
        writeChainToValueTree (item, entry.chain);
        historyTree.appendChild (item, nullptr);
    }
    root.appendChild (historyTree, nullptr);

    std::unique_ptr<juce::XmlElement> xml (root.createXml());
    if (xml)
        copyXmlToBinary (*xml, destData);
}

void SemantiFXAudioProcessor::setStateInformation (const void* data, int sizeInBytes)
{
    if (data == nullptr || sizeInBytes <= 0)
        return;

    std::unique_ptr<juce::XmlElement> xml (getXmlFromBinary (data, sizeInBytes));
    if (! xml)
        return;

    const auto root = juce::ValueTree::fromXml (*xml);
    if (! root.isValid() || ! root.hasType ("SemantifxStateV2"))
        return;

    const engine::ChainState restored = readChainFromValueTree (root);
    const bool limOn = static_cast<bool> (root.getProperty ("limiter_enabled", true));
    const float limCeilDb = static_cast<float> (
        root.getProperty ("limiter_ceiling_db", dsp::TruePeakLimiter::kDefaultCeilingDb));

    const auto modeStr = root.getProperty ("engine_mode", "local").toString().toStdString();
    const auto srvUrl = root.getProperty ("server_url", "http://127.0.0.1:8420").toString().toStdString();
    const bool consent = static_cast<bool> (root.getProperty ("upload_consent", false));
    const bool fallback = static_cast<bool> (root.getProperty ("fallback_to_local", true));
    setExplore (static_cast<float> (root.getProperty ("explore", 0.0f)));
    setDeepPolish (static_cast<bool> (root.getProperty ("deep_polish", true)));

    std::vector<engine::HistoryEntry> restoredHistory;
    const auto historyTree = root.getChildWithName ("History");
    if (historyTree.isValid())
    {
        for (int i = 0; i < historyTree.getNumChildren(); ++i)
        {
            const auto item = historyTree.getChild (i);
            engine::HistoryEntry entry;
            entry.id = static_cast<std::uint64_t> (static_cast<juce::int64> (item.getProperty ("id", i + 1)));
            entry.prompt = item.getProperty ("prompt", "").toString().toStdString();
            entry.mode = item.getProperty ("mode", "shape").toString().toStdString();
            entry.engineBadge = item.getProperty ("engine_badge", "Local").toString().toStdString();
            entry.timestampMs = static_cast<std::int64_t> (item.getProperty ("timestamp_ms", 0));
            entry.engineerNote = item.getProperty ("engineer_note", "").toString().toStdString();
            entry.qwenIntent = item.getProperty ("qwen_intent", "").toString().toStdString();
            entry.analyzedWindowStartS = static_cast<float> (item.getProperty ("analyzed_window_start_s", 0.0f));
            entry.analyzedWindowEndS = static_cast<float> (item.getProperty ("analyzed_window_end_s", 0.0f));
            entry.edited = static_cast<bool> (item.getProperty ("edited", false));
            entry.chain = readChainFromValueTree (item);
            entry.abMakeupDb = entry.chain.abMakeupDb;
            restoredHistory.push_back (std::move (entry));
        }
    }

    {
        std::lock_guard<std::mutex> lock (modelMutex);
        editorModel.loadRestoredState (restored);
        editorModel.setHistory (std::move (restoredHistory));
        editorModel.setEngineMode (modeStr == "server" ? engine::EngineMode::Server : engine::EngineMode::Local);
        editorModel.setServerUrl (srvUrl);
        editorModel.setUploadConsent (consent);
        editorModel.setFallbackToLocal (fallback);
        tasteTracker.reset();
        pendingTasteEvents.clear();
    }

    auditionPlayer.setLiveMicEnabled (false);
    setAbDry (false);
    setLimiterEnabled (limOn);
    setLimiterCeilingDb (limCeilDb);

    applyModelChainState (restored, false);
    syncApvtsFromAudibleState (restored);
    telemetry.setInspectedSlotIndex (getSelectedSlotIndex());
    notifyUiChanged();
}

void SemantiFXAudioProcessor::stageEngineState (int engineIdx, const engine::ChainState& state, bool requestSnap)
{
    auto& eng = *engines[static_cast<std::size_t> (engineIdx)];
    for (int slotIdx = 0; slotIdx < slots::kSlotCount; ++slotIdx)
    {
        eng.setSlotRawParameters (slotIdx, state.params[static_cast<std::size_t> (slotIdx)].data());
        eng.setSlotBypassed (slotIdx, state.bypassed[static_cast<std::size_t> (slotIdx)]);
    }
    eng.setAmount (state.amount);
    eng.setComposition (state.composition);
    engineTargetMakeupDb[static_cast<std::size_t> (engineIdx)].store (state.abMakeupDb, std::memory_order_release);
    if (requestSnap)
        engineNeedsSnap[static_cast<std::size_t> (engineIdx)].store (true, std::memory_order_release);
    if (reverbThread)
        reverbThread->notify();
}

void SemantiFXAudioProcessor::applyModelChainState (const engine::ChainState& state, bool crossfade)
{
    const int curIdx = desiredEngineIdx.load (std::memory_order_acquire);
    if (crossfade)
    {
        const int nextIdx = 1 - curIdx;
        stageEngineState (nextIdx, state, true);
        desiredEngineIdx.store (nextIdx, std::memory_order_release);
        transitionSerial.fetch_add (1ull, std::memory_order_acq_rel);
    }
    else
    {
        stageEngineState (curIdx, state, false);
    }
}

void SemantiFXAudioProcessor::syncApvtsFromAudibleState (const engine::ChainState& state)
{
    suppressApvtsListener.store (true, std::memory_order_release);
    for (int slotIdx = 0; slotIdx < slots::kSlotCount; ++slotIdx)
    {
        const auto slot = slots::slotAt (slotIdx);
        const auto& typeSpec = protocol::effectTypes[static_cast<std::size_t> (slot.typeIndex)];
        const bool byp = state.bypassed[static_cast<std::size_t> (slotIdx)];
        apvtsShadowBypass[static_cast<std::size_t> (slotIdx)].store (byp, std::memory_order_relaxed);
        if (auto* bp = apvts.getParameter (slots::bypassId (slot)))
            bp->setValueNotifyingHost (byp ? 1.0f : 0.0f);

        for (std::size_t p = 0; p < typeSpec.parameterCount; ++p)
        {
            const float v = state.params[static_cast<std::size_t> (slotIdx)][p];
            apvtsShadowParams[static_cast<std::size_t> (slotIdx)][p].store (v, std::memory_order_relaxed);
            if (auto* param = apvts.getParameter (slots::parameterId (slot, static_cast<int> (p))))
                param->setValueNotifyingHost (param->convertTo0to1 (v));
        }
    }
    apvtsShadowAmount.store (state.amount, std::memory_order_relaxed);
    if (auto* amtParam = apvts.getParameter (paramIds::kAmount))
        amtParam->setValueNotifyingHost (amtParam->convertTo0to1 (state.amount));
    suppressApvtsListener.store (false, std::memory_order_release);
}

void SemantiFXAudioProcessor::parameterChanged (const juce::String& parameterID, float newValue)
{
    if (suppressApvtsListener.load (std::memory_order_acquire))
        return;

    const int activeIdx = desiredEngineIdx.load (std::memory_order_acquire);

    if (parameterID == paramIds::kAbDry)
    {
        abDryTarget.store (newValue >= 0.5f, std::memory_order_release);
        uiRevision.fetch_add (1ull, std::memory_order_release);
        return;
    }
    if (parameterID == paramIds::kLimiterEnabled)
    {
        masterLimiter.setEnabled (newValue >= 0.5f);
        uiRevision.fetch_add (1ull, std::memory_order_release);
        return;
    }
    if (parameterID == paramIds::kLimiterCeiling)
    {
        masterLimiter.setCeilingDb (ceilingChoiceToDb (static_cast<int> (std::llround (newValue))));
        uiRevision.fetch_add (1ull, std::memory_order_release);
        return;
    }
    if (parameterID == paramIds::kAmount)
    {
        const float clamped = std::clamp (newValue, 0.0f, 1.0f);
        apvtsShadowAmount.store (clamped, std::memory_order_relaxed);
        engines[static_cast<std::size_t> (activeIdx)]->setAmount (clamped);
        externalApvtsDirty.store (true, std::memory_order_release);
        return;
    }

    const std::string idStr = parameterID.toStdString();
    for (int slotIdx = 0; slotIdx < slots::kSlotCount; ++slotIdx)
    {
        const auto slot = slots::slotAt (slotIdx);
        if (idStr == slots::bypassId (slot))
        {
            const bool byp = newValue >= 0.5f;
            apvtsShadowBypass[static_cast<std::size_t> (slotIdx)].store (byp, std::memory_order_relaxed);
            engines[static_cast<std::size_t> (activeIdx)]->setSlotBypassed (slotIdx, byp);
            externalApvtsDirty.store (true, std::memory_order_release);
            return;
        }
        const auto& typeSpec = protocol::effectTypes[static_cast<std::size_t> (slot.typeIndex)];
        const std::string prefix = std::string { typeSpec.name } + std::to_string (slot.ordinal) + "_";
        if (idStr.rfind (prefix, 0) == 0)
        {
            const std::string suffix = idStr.substr (prefix.size());
            for (std::size_t p = 0; p < typeSpec.parameterCount; ++p)
            {
                const auto& pSpec = protocol::parameters[typeSpec.firstParameter + p];
                if (suffix == pSpec.name)
                {
                    const float clamped = std::clamp (newValue, pSpec.minimum, pSpec.maximum);
                    apvtsShadowParams[static_cast<std::size_t> (slotIdx)][p].store (clamped, std::memory_order_relaxed);
                    engines[static_cast<std::size_t> (activeIdx)]->setSlotRawParameter (slotIdx, static_cast<int> (p), clamped);
                    if (slot.typeIndex == 6 && reverbThread)
                        reverbThread->notify();
                    externalApvtsDirty.store (true, std::memory_order_release);
                    return;
                }
            }
        }
    }
}

void SemantiFXAudioProcessor::syncModelFromExternalApvts()
{
    if (! externalApvtsDirty.exchange (false, std::memory_order_acq_rel))
        return;

    bool changed = false;
    {
        std::lock_guard<std::mutex> lock (modelMutex);
        const float amt = apvtsShadowAmount.load (std::memory_order_relaxed);
        if (std::abs (editorModel.audibleState().amount - amt) > 1e-5f)
            changed = editorModel.setAmount (amt, false) || changed;

        for (int slotIdx = 0; slotIdx < slots::kSlotCount; ++slotIdx)
        {
            const auto slot = slots::slotAt (slotIdx);
            const auto& typeSpec = protocol::effectTypes[static_cast<std::size_t> (slot.typeIndex)];
            const bool byp = apvtsShadowBypass[static_cast<std::size_t> (slotIdx)].load (std::memory_order_relaxed);
            if (editorModel.audibleState().bypassed[static_cast<std::size_t> (slotIdx)] != byp)
                changed = editorModel.toggleSlotBypass (slotIdx) || changed;

            for (std::size_t p = 0; p < typeSpec.parameterCount; ++p)
            {
                const float v = apvtsShadowParams[static_cast<std::size_t> (slotIdx)][p].load (std::memory_order_relaxed);
                if (std::abs (editorModel.audibleState().params[static_cast<std::size_t> (slotIdx)][p] - v) > 1e-5f)
                    changed = editorModel.setSlotParameter (slotIdx, static_cast<int> (p), v, false) || changed;
            }
        }
        if (changed)
            tasteTracker.onEdit (editorModel.audibleState(), engine::EditOrigin::HostAutomation, currentEpochMillis());
    }
    if (changed)
        notifyUiChanged();
}

void SemantiFXAudioProcessor::dispatchTasteEvent (const engine::TasteEvent& event)
{
    if (! tasteShared->loggingEnabled.load (std::memory_order_acquire))
        return;
    if (event.feedbackToken.empty() || ! engine::TasteTracker::isLoopbackUrl (event.targetUrl))
        return;
    const std::string body = engine::TasteTracker::serializeFeedbackJson (event);
    auto shared = tasteShared;
    engineClient.postTasteFeedback (event.targetUrl, body, [shared] (const engine::TasteStatsInfo& info)
    {
        if (! info.ok)
            return;
        shared->editsCollected.store (info.editsCollected, std::memory_order_relaxed);
        shared->editsTrained.store (info.editsTrained, std::memory_order_relaxed);
        shared->adapterActive.store (info.adapterActive, std::memory_order_relaxed);
        shared->loggingEnabled.store (info.loggingEnabled, std::memory_order_relaxed);
        shared->dirty.store (true, std::memory_order_release);
    });
}

void SemantiFXAudioProcessor::timerCallback()
{
    syncModelFromExternalApvts();

    const std::int64_t nowMs = currentEpochMillis();
    const std::int64_t dtMs = (lastTimerTickMs > 0) ? (nowMs - lastTimerTickMs) : 50;
    lastTimerTickMs = nowMs;

    const std::uint64_t curBlock = audioBlockCounter.load (std::memory_order_acquire);
    const bool blocksAdvanced = (curBlock != lastObservedAudioBlock);
    lastObservedAudioBlock = curBlock;
    const bool wetActive = lastBlockWetActive.load (std::memory_order_relaxed);

    std::vector<engine::TasteEvent> toDispatch;
    {
        std::lock_guard<std::mutex> lock (modelMutex);
        if (auto ev = tasteTracker.onAudioActivityTick (
                blocksAdvanced, wetActive, isAbDry(), isNonRealtime(), dtMs, nowMs))
        {
            toDispatch.push_back (std::move (*ev));
        }
        if (! pendingTasteEvents.empty())
        {
            for (auto& ev : pendingTasteEvents)
                toDispatch.push_back (std::move (ev));
            pendingTasteEvents.clear();
        }
    }

    for (const auto& ev : toDispatch)
        dispatchTasteEvent (ev);

    if (tasteShared->dirty.exchange (false, std::memory_order_acq_rel))
        notifyUiChanged();
}

void SemantiFXAudioProcessor::notifyUiChanged()
{
    uiRevision.fetch_add (1ull, std::memory_order_release);
    if (juce::MessageManager::getInstanceWithoutCreating() != nullptr)
        sendChangeMessage();
}

engine::ChainState SemantiFXAudioProcessor::getAudibleChainState() const
{
    std::lock_guard<std::mutex> lock (modelMutex);
    return editorModel.audibleState();
}

engine::ChainState SemantiFXAudioProcessor::getCommittedChainState() const
{
    std::lock_guard<std::mutex> lock (modelMutex);
    return editorModel.committedState();
}

bool SemantiFXAudioProcessor::isPreviewActive() const
{
    std::lock_guard<std::mutex> lock (modelMutex);
    return editorModel.isPreviewActive();
}

engine::PreviewMeta SemantiFXAudioProcessor::getPreviewMeta() const
{
    std::lock_guard<std::mutex> lock (modelMutex);
    return editorModel.getPreviewMeta();
}

engine::ActiveRequest SemantiFXAudioProcessor::getActiveRequest() const
{
    std::lock_guard<std::mutex> lock (modelMutex);
    return editorModel.getActiveRequest();
}

std::vector<engine::HistoryEntry> SemantiFXAudioProcessor::getHistorySnapshot() const
{
    std::lock_guard<std::mutex> lock (modelMutex);
    return editorModel.getHistory();
}

std::vector<float> SemantiFXAudioProcessor::getLatencyHistorySnapshot() const
{
    std::lock_guard<std::mutex> lock (modelMutex);
    return editorModel.getLatencyHistoryMs();
}

int SemantiFXAudioProcessor::getSelectedSlotIndex() const
{
    std::lock_guard<std::mutex> lock (modelMutex);
    return editorModel.getSelectedSlotIndex();
}

void SemantiFXAudioProcessor::setSelectedSlotIndex (int slotIndex)
{
    {
        std::lock_guard<std::mutex> lock (modelMutex);
        editorModel.setSelectedSlotIndex (slotIndex);
    }
    telemetry.setInspectedSlotIndex (slotIndex);
    notifyUiChanged();
}

bool SemantiFXAudioProcessor::canUndo() const
{
    std::lock_guard<std::mutex> lock (modelMutex);
    return editorModel.canUndo() || editorModel.isPreviewActive();
}

bool SemantiFXAudioProcessor::canRedo() const
{
    std::lock_guard<std::mutex> lock (modelMutex);
    return editorModel.canRedo();
}

bool SemantiFXAudioProcessor::undo()
{
    engine::ChainState next;
    bool ok = false;
    std::optional<engine::TasteEvent> pendingEv;
    {
        std::lock_guard<std::mutex> lock (modelMutex);
        const bool wasFinalPreview = editorModel.isPreviewActive() && editorModel.getPreviewMeta().isFinal;
        ok = editorModel.undo();
        if (ok)
        {
            next = editorModel.audibleState();
            const auto nowMs = currentEpochMillis();
            if (wasFinalPreview)
                pendingEv = tasteTracker.onPreviewRejected (nowMs);
            else
                tasteTracker.onEdit (next, engine::EditOrigin::User, nowMs);
        }
    }
    if (pendingEv.has_value())
        dispatchTasteEvent (*pendingEv);
    if (! ok)
        return false;
    applyModelChainState (next, true);
    syncApvtsFromAudibleState (next);
    notifyUiChanged();
    return true;
}

bool SemantiFXAudioProcessor::redo()
{
    engine::ChainState next;
    bool ok = false;
    {
        std::lock_guard<std::mutex> lock (modelMutex);
        ok = editorModel.redo();
        if (ok)
        {
            next = editorModel.audibleState();
            tasteTracker.onEdit (next, engine::EditOrigin::User, currentEpochMillis());
        }
    }
    if (! ok)
        return false;
    applyModelChainState (next, true);
    syncApvtsFromAudibleState (next);
    notifyUiChanged();
    return true;
}

bool SemantiFXAudioProcessor::commitPreview()
{
    engine::ChainState next;
    bool ok = false;
    {
        std::lock_guard<std::mutex> lock (modelMutex);
        const bool wasFinal = editorModel.getPreviewMeta().isFinal;
        ok = editorModel.commitPreview();
        if (ok)
        {
            next = editorModel.audibleState();
            if (wasFinal)
                tasteTracker.onPreviewAccepted (currentEpochMillis());
        }
    }
    if (! ok)
        return false;
    applyModelChainState (next, false);
    syncApvtsFromAudibleState (next);
    notifyUiChanged();
    return true;
}

bool SemantiFXAudioProcessor::discardPreview()
{
    engine::ChainState next;
    bool ok = false;
    std::uint64_t cancelId = 0;
    std::optional<engine::TasteEvent> pendingEv;
    {
        std::lock_guard<std::mutex> lock (modelMutex);
        if (editorModel.getActiveRequest().active)
            cancelId = editorModel.getActiveRequest().attemptId;
        const bool wasFinal = editorModel.getPreviewMeta().isFinal;
        ok = editorModel.discardPreview();
        if (ok)
        {
            next = editorModel.audibleState();
            if (wasFinal)
                pendingEv = tasteTracker.onPreviewRejected (currentEpochMillis());
        }
    }
    if (cancelId != 0)
        engineClient.cancelAnalysis (cancelId);
    if (pendingEv.has_value())
        dispatchTasteEvent (*pendingEv);
    if (! ok)
        return false;
    applyModelChainState (next, true);
    syncApvtsFromAudibleState (next);
    notifyUiChanged();
    return true;
}

bool SemantiFXAudioProcessor::recallHistoryEntry (std::size_t index)
{
    engine::ChainState next;
    bool ok = false;
    {
        std::lock_guard<std::mutex> lock (modelMutex);
        ok = editorModel.recallHistoryEntry (index);
        if (ok)
        {
            next = editorModel.audibleState();
            tasteTracker.reset();
        }
    }
    if (! ok)
        return false;
    applyModelChainState (next, true);
    syncApvtsFromAudibleState (next);
    notifyUiChanged();
    return true;
}

void SemantiFXAudioProcessor::beginEditGesture()
{
    std::lock_guard<std::mutex> lock (modelMutex);
    const bool wasFinalPreview = editorModel.isPreviewActive() && editorModel.getPreviewMeta().isFinal;
    editorModel.beginEditGesture();
    if (wasFinalPreview)
        tasteTracker.onPreviewAccepted (currentEpochMillis());
}

void SemantiFXAudioProcessor::endEditGesture()
{
    std::lock_guard<std::mutex> lock (modelMutex);
    editorModel.endEditGesture();
}

bool SemantiFXAudioProcessor::setSlotParameter (int slotIndex, int paramIndex, float value, bool pushUndo)
{
    engine::ChainState next;
    bool ok = false;
    {
        std::lock_guard<std::mutex> lock (modelMutex);
        ok = editorModel.setSlotParameter (slotIndex, paramIndex, value, pushUndo);
        if (ok)
        {
            next = editorModel.audibleState();
            tasteTracker.onEdit (next, engine::EditOrigin::User, currentEpochMillis());
        }
    }
    if (! ok)
        return false;
    applyModelChainState (next, false);
    syncApvtsFromAudibleState (next);
    notifyUiChanged();
    return true;
}

bool SemantiFXAudioProcessor::setAmount (float value, bool pushUndo)
{
    engine::ChainState next;
    bool ok = false;
    {
        std::lock_guard<std::mutex> lock (modelMutex);
        ok = editorModel.setAmount (value, pushUndo);
        if (ok)
        {
            next = editorModel.audibleState();
            tasteTracker.onEdit (next, engine::EditOrigin::User, currentEpochMillis());
        }
    }
    if (! ok)
        return false;
    applyModelChainState (next, false);
    syncApvtsFromAudibleState (next);
    notifyUiChanged();
    return true;
}

std::optional<slots::Slot> SemantiFXAudioProcessor::addSlot (int typeIndex)
{
    std::optional<slots::Slot> added;
    engine::ChainState next;
    {
        std::lock_guard<std::mutex> lock (modelMutex);
        added = editorModel.addSlot (typeIndex);
        if (added.has_value())
        {
            next = editorModel.audibleState();
            tasteTracker.onEdit (next, engine::EditOrigin::User, currentEpochMillis());
        }
    }
    if (! added.has_value())
        return std::nullopt;
    applyModelChainState (next, true);
    syncApvtsFromAudibleState (next);
    telemetry.setInspectedSlotIndex (slots::slotIndex (*added));
    notifyUiChanged();
    return added;
}

bool SemantiFXAudioProcessor::removeSlot (int slotIndex)
{
    engine::ChainState next;
    int newSel = -1;
    bool ok = false;
    {
        std::lock_guard<std::mutex> lock (modelMutex);
        ok = editorModel.removeSlot (slotIndex);
        if (ok)
        {
            next = editorModel.audibleState();
            newSel = editorModel.getSelectedSlotIndex();
            tasteTracker.onEdit (next, engine::EditOrigin::User, currentEpochMillis());
        }
    }
    if (! ok)
        return false;
    applyModelChainState (next, true);
    syncApvtsFromAudibleState (next);
    telemetry.setInspectedSlotIndex (newSel);
    notifyUiChanged();
    return true;
}

bool SemantiFXAudioProcessor::moveSlot (int fromIndex, int toIndex)
{
    engine::ChainState next;
    bool ok = false;
    {
        std::lock_guard<std::mutex> lock (modelMutex);
        ok = editorModel.moveSlot (fromIndex, toIndex);
        if (ok)
        {
            next = editorModel.audibleState();
            tasteTracker.onEdit (next, engine::EditOrigin::User, currentEpochMillis());
        }
    }
    if (! ok)
        return false;
    applyModelChainState (next, true);
    syncApvtsFromAudibleState (next);
    notifyUiChanged();
    return true;
}

bool SemantiFXAudioProcessor::toggleSlotBypass (int slotIndex)
{
    engine::ChainState next;
    bool ok = false;
    {
        std::lock_guard<std::mutex> lock (modelMutex);
        ok = editorModel.toggleSlotBypass (slotIndex);
        if (ok)
        {
            next = editorModel.audibleState();
            tasteTracker.onEdit (next, engine::EditOrigin::User, currentEpochMillis());
        }
    }
    if (! ok)
        return false;
    applyModelChainState (next, true);
    syncApvtsFromAudibleState (next);
    notifyUiChanged();
    return true;
}

bool SemantiFXAudioProcessor::revertSlotToCommitted (int slotIndex)
{
    engine::ChainState next;
    bool ok = false;
    {
        std::lock_guard<std::mutex> lock (modelMutex);
        ok = editorModel.revertSlotToCommitted (slotIndex);
        if (ok)
        {
            next = editorModel.audibleState();
            tasteTracker.onEdit (next, engine::EditOrigin::User, currentEpochMillis());
        }
    }
    if (! ok)
        return false;
    applyModelChainState (next, false);
    syncApvtsFromAudibleState (next);
    notifyUiChanged();
    return true;
}

void SemantiFXAudioProcessor::clearChain()
{
    engine::ChainState next;
    {
        std::lock_guard<std::mutex> lock (modelMutex);
        editorModel.clearChain();
        next = editorModel.audibleState();
        tasteTracker.reset();
    }
    applyModelChainState (next, true);
    syncApvtsFromAudibleState (next);
    telemetry.setInspectedSlotIndex (-1);
    notifyUiChanged();
}

void SemantiFXAudioProcessor::setAbMakeupDb (float db)
{
    const float clamped = std::clamp (db, -18.0f, 18.0f);
    engine::ChainState next;
    {
        std::lock_guard<std::mutex> lock (modelMutex);
        auto st = editorModel.audibleState();
        st.abMakeupDb = clamped;
        editorModel.loadRestoredState (st);
        next = editorModel.audibleState();
    }
    applyModelChainState (next, false);
    notifyUiChanged();
}

void SemantiFXAudioProcessor::setAbDry (bool dry)
{
    abDryTarget.store (dry, std::memory_order_release);
    suppressApvtsListener.store (true, std::memory_order_release);
    if (auto* p = apvts.getParameter (paramIds::kAbDry))
        p->setValueNotifyingHost (dry ? 1.0f : 0.0f);
    suppressApvtsListener.store (false, std::memory_order_release);
    notifyUiChanged();
}

bool SemantiFXAudioProcessor::isAbDry() const noexcept
{
    return abDryTarget.load (std::memory_order_acquire);
}

void SemantiFXAudioProcessor::setLimiterEnabled (bool enabled)
{
    masterLimiter.setEnabled (enabled);
    suppressApvtsListener.store (true, std::memory_order_release);
    if (auto* p = apvts.getParameter (paramIds::kLimiterEnabled))
        p->setValueNotifyingHost (enabled ? 1.0f : 0.0f);
    suppressApvtsListener.store (false, std::memory_order_release);
    notifyUiChanged();
}

bool SemantiFXAudioProcessor::isLimiterEnabled() const noexcept
{
    return masterLimiter.isEnabled();
}

void SemantiFXAudioProcessor::setLimiterCeilingDb (float db)
{
    masterLimiter.setCeilingDb (db);
    const int choice = ceilingDbToChoice (db);
    suppressApvtsListener.store (true, std::memory_order_release);
    if (auto* p = apvts.getParameter (paramIds::kLimiterCeiling))
        p->setValueNotifyingHost (p->convertTo0to1 (static_cast<float> (choice)));
    suppressApvtsListener.store (false, std::memory_order_release);
    notifyUiChanged();
}

float SemantiFXAudioProcessor::getLimiterCeilingDb() const noexcept
{
    return masterLimiter.getCeilingDb();
}

engine::EngineMode SemantiFXAudioProcessor::getEngineMode() const
{
    std::lock_guard<std::mutex> lock (modelMutex);
    return editorModel.getEngineMode();
}

void SemantiFXAudioProcessor::setEngineMode (engine::EngineMode mode)
{
    {
        std::lock_guard<std::mutex> lock (modelMutex);
        editorModel.setEngineMode (mode);
    }
    notifyUiChanged();
    checkEngineHealth();
}

std::string SemantiFXAudioProcessor::getServerUrl() const
{
    std::lock_guard<std::mutex> lock (modelMutex);
    return editorModel.getServerUrl();
}

void SemantiFXAudioProcessor::setServerUrl (const std::string& url)
{
    {
        std::lock_guard<std::mutex> lock (modelMutex);
        editorModel.setServerUrl (url);
    }
    notifyUiChanged();
}

std::string SemantiFXAudioProcessor::getLocalUrl() const
{
    std::lock_guard<std::mutex> lock (modelMutex);
    return editorModel.getLocalUrl();
}

void SemantiFXAudioProcessor::setLocalUrl (const std::string& url)
{
    {
        std::lock_guard<std::mutex> lock (modelMutex);
        editorModel.setLocalUrl (url);
    }
    notifyUiChanged();
}

bool SemantiFXAudioProcessor::getUploadConsent() const
{
    std::lock_guard<std::mutex> lock (modelMutex);
    return editorModel.getUploadConsent();
}

void SemantiFXAudioProcessor::setUploadConsent (bool consent)
{
    {
        std::lock_guard<std::mutex> lock (modelMutex);
        editorModel.setUploadConsent (consent);
    }
    notifyUiChanged();
}

bool SemantiFXAudioProcessor::getFallbackToLocal() const
{
    std::lock_guard<std::mutex> lock (modelMutex);
    return editorModel.getFallbackToLocal();
}

void SemantiFXAudioProcessor::setFallbackToLocal (bool fallback)
{
    {
        std::lock_guard<std::mutex> lock (modelMutex);
        editorModel.setFallbackToLocal (fallback);
    }
    notifyUiChanged();
}

bool SemantiFXAudioProcessor::isTasteLoggingEnabled() const noexcept
{
    return tasteShared->loggingEnabled.load (std::memory_order_acquire);
}

void SemantiFXAudioProcessor::setTasteLoggingEnabled (bool enabled)
{
    tasteShared->loggingEnabled.store (enabled, std::memory_order_release);
    engine::TasteTracker::saveGlobalTasteLoggingEnabled (enabled);
    std::string localTarget;
    {
        std::lock_guard<std::mutex> lock (modelMutex);
        localTarget = editorModel.getLocalUrl();
        if (! enabled)
            pendingTasteEvents.clear();
    }
    if (engine::TasteTracker::isLoopbackUrl (localTarget))
    {
        auto shared = tasteShared;
        engineClient.putTastePreferences (localTarget, enabled, [shared] (const engine::TasteStatsInfo& info)
        {
            if (! info.ok)
                return;
            shared->editsCollected.store (info.editsCollected, std::memory_order_relaxed);
            shared->editsTrained.store (info.editsTrained, std::memory_order_relaxed);
            shared->adapterActive.store (info.adapterActive, std::memory_order_relaxed);
            shared->loggingEnabled.store (info.loggingEnabled, std::memory_order_relaxed);
            shared->dirty.store (true, std::memory_order_release);
        });
    }
    notifyUiChanged();
}

int SemantiFXAudioProcessor::getTasteEditsCollected() const noexcept
{
    return tasteShared->editsCollected.load (std::memory_order_relaxed);
}

int SemantiFXAudioProcessor::getTasteEditsTrained() const noexcept
{
    return tasteShared->editsTrained.load (std::memory_order_relaxed);
}

bool SemantiFXAudioProcessor::isTasteAdapterActive() const noexcept
{
    return tasteShared->adapterActive.load (std::memory_order_relaxed);
}

void SemantiFXAudioProcessor::refreshTasteStats()
{
    std::string localTarget;
    {
        std::lock_guard<std::mutex> lock (modelMutex);
        localTarget = editorModel.getLocalUrl();
    }
    if (! engine::TasteTracker::isLoopbackUrl (localTarget))
        return;
    auto shared = tasteShared;
    engineClient.getTasteStats (localTarget, [shared] (const engine::TasteStatsInfo& info)
    {
        if (! info.ok)
            return;
        shared->editsCollected.store (info.editsCollected, std::memory_order_relaxed);
        shared->editsTrained.store (info.editsTrained, std::memory_order_relaxed);
        shared->adapterActive.store (info.adapterActive, std::memory_order_relaxed);
        shared->loggingEnabled.store (info.loggingEnabled, std::memory_order_relaxed);
        shared->dirty.store (true, std::memory_order_release);
    });
}

void SemantiFXAudioProcessor::resetTasteLog()
{
    std::string localTarget;
    {
        std::lock_guard<std::mutex> lock (modelMutex);
        localTarget = editorModel.getLocalUrl();
        tasteTracker.reset();
        pendingTasteEvents.clear();
    }
    tasteShared->editsCollected.store (0, std::memory_order_relaxed);
    tasteShared->editsTrained.store (0, std::memory_order_relaxed);
    tasteShared->adapterActive.store (false, std::memory_order_relaxed);
    if (engine::TasteTracker::isLoopbackUrl (localTarget))
    {
        auto shared = tasteShared;
        engineClient.deleteTasteLog (localTarget, [shared] (const engine::TasteStatsInfo& info)
        {
            if (! info.ok)
                return;
            shared->editsCollected.store (info.editsCollected, std::memory_order_relaxed);
            shared->editsTrained.store (info.editsTrained, std::memory_order_relaxed);
            shared->adapterActive.store (info.adapterActive, std::memory_order_relaxed);
            shared->dirty.store (true, std::memory_order_release);
        });
    }
    notifyUiChanged();
}

engine::EngineStatus SemantiFXAudioProcessor::getEngineStatus() const
{
    std::lock_guard<std::mutex> lock (modelMutex);
    return editorModel.getEngineStatus();
}

std::string SemantiFXAudioProcessor::getStatusDetail() const
{
    std::lock_guard<std::mutex> lock (modelMutex);
    return editorModel.getStatusDetail();
}

std::string SemantiFXAudioProcessor::getLastError() const
{
    std::lock_guard<std::mutex> lock (modelMutex);
    return editorModel.getLastError();
}

engine::HealthInfo SemantiFXAudioProcessor::getLastHealthInfo() const
{
    std::lock_guard<std::mutex> lock (modelMutex);
    return lastHealth;
}

std::shared_ptr<const CaptureSnapshot> SemantiFXAudioProcessor::pinCurrentCapture()
{
    auto snap = captureBuffer.pin();
    captureSourceEpoch.fetch_add (1, std::memory_order_acq_rel);
    notifyUiChanged();
    return snap;
}

void SemantiFXAudioProcessor::pinSnapshot (std::shared_ptr<const CaptureSnapshot> snap)
{
    captureBuffer.pin (std::move (snap));
    captureSourceEpoch.fetch_add (1, std::memory_order_acq_rel);
    notifyUiChanged();
}

void SemantiFXAudioProcessor::unpinCapture()
{
    captureBuffer.unpin();
    captureSourceEpoch.fetch_add (1, std::memory_order_acq_rel);
    notifyUiChanged();
}

void SemantiFXAudioProcessor::clearCapture()
{
    captureBuffer.clear();
    captureSourceEpoch.fetch_add (1, std::memory_order_acq_rel);
    notifyUiChanged();
}

bool SemantiFXAudioProcessor::ensureCaptureReadyForStandalone()
{
    if (captureBuffer.hasAudio())
        return true;
    if (! isStandaloneMode())
        return false;
    const bool populated = auditionPlayer.populateCaptureFromCurrentLoop (captureBuffer);
    if (populated)
        notifyUiChanged();
    return populated;
}

std::string SemantiFXAudioProcessor::encodeSnapshotToWavBase64 (const CaptureSnapshot& snap)
{
    if (snap.numSamples <= 0 || snap.left.empty())
        return {};

    juce::AudioBuffer<float> buf (2, snap.numSamples);
    std::copy_n (snap.left.data(), snap.numSamples, buf.getWritePointer (0));
    if (snap.right.size() >= static_cast<std::size_t> (snap.numSamples))
        std::copy_n (snap.right.data(), snap.numSamples, buf.getWritePointer (1));
    else
        std::copy_n (snap.left.data(), snap.numSamples, buf.getWritePointer (1));

    juce::MemoryBlock wavBytes;
    {
        auto memStream = std::make_unique<juce::MemoryOutputStream> (wavBytes, false);
        juce::WavAudioFormat wavFormat;
        auto* rawStream = memStream.release();
        std::unique_ptr<juce::AudioFormatWriter> writer (
            wavFormat.createWriterFor (rawStream, snap.sampleRate, 2u, 32, {}, 0));
        if (! writer)
        {
            delete rawStream;
            return {};
        }
        writer->writeFromAudioSampleBuffer (buf, 0, snap.numSamples);
    }

    return juce::Base64::toBase64 (wavBytes.getData(), wavBytes.getSize()).toStdString();
}

void SemantiFXAudioProcessor::checkEngineHealth()
{
    std::string targetUrl;
    {
        std::lock_guard<std::mutex> lock (modelMutex);
        targetUrl = (editorModel.getEngineMode() == engine::EngineMode::Server)
            ? editorModel.getServerUrl()
            : editorModel.getLocalUrl();
        editorModel.setEngineStatus (engine::EngineStatus::Connecting, targetUrl);
    }
    notifyUiChanged();

    auto alive = aliveFlag;
    engineClient.checkHealth (targetUrl, [this, alive] (const engine::HealthInfo& info)
    {
        if (! alive->load (std::memory_order_acquire))
            return;
        {
            std::lock_guard<std::mutex> lock (modelMutex);
            lastHealth = info;
            if (info.reachable && info.ready)
                editorModel.setEngineStatus (engine::EngineStatus::Ready, info.mode);
            else if (info.reachable)
                editorModel.setEngineStatus (engine::EngineStatus::Loading, info.status);
            else
                editorModel.setEngineStatus (engine::EngineStatus::Offline, info.error);
        }
        notifyUiChanged();
    });
}

void SemantiFXAudioProcessor::setExplore (float amount)
{
    const float clamped = std::isfinite (amount) ? std::clamp (amount, 0.0f, 1.0f) : 0.0f;
    if (std::abs (exploreAmount.exchange (clamped, std::memory_order_relaxed) - clamped) > 1.0e-6f)
        notifyUiChanged();
}

void SemantiFXAudioProcessor::setDeepPolish (bool enabled)
{
    if (deepPolishEnabled.exchange (enabled, std::memory_order_relaxed) != enabled)
        notifyUiChanged();
}

bool SemantiFXAudioProcessor::requestShape (const std::string& prompt, std::vector<engine::ChainState> avoidChains)
{
    engine::AnalyzeRequest options;
    options.explore = getExplore();
    options.deepPolish = getDeepPolish();
    if (avoidChains.size() > engine::AnalyzeRequest::kMaxAvoidChains)
        avoidChains.erase (avoidChains.begin(),
                           avoidChains.end() - static_cast<std::ptrdiff_t> (engine::AnalyzeRequest::kMaxAvoidChains));
    options.avoidChains = std::move (avoidChains);
    return launchAnalysisRequest (prompt, "shape", std::move (options));
}

bool SemantiFXAudioProcessor::requestRefine (const std::string& prompt)
{
    engine::AnalyzeRequest options;
    options.explore = getExplore();
    options.deepPolish = getDeepPolish();
    return launchAnalysisRequest (prompt, "refine", std::move (options));
}

bool SemantiFXAudioProcessor::launchAnalysisRequest (const std::string& prompt, const std::string& mode,
                                                     engine::AnalyzeRequest options)
{
    if (prompt.empty())
        return false;

    if (! captureBuffer.hasAudio() && isStandaloneMode())
        auditionPlayer.populateCaptureFromCurrentLoop (captureBuffer);

    auto snap = captureBuffer.captureSnapshot();
    if (! snap || snap->numSamples <= 0)
    {
        std::lock_guard<std::mutex> lock (modelMutex);
        editorModel.setEngineStatus (engine::EngineStatus::Error, "No captured audio");
        notifyUiChanged();
        return false;
    }

    const std::string wavB64 = encodeSnapshotToWavBase64 (*snap);
    if (wavB64.empty())
        return false;

    engine::ActiveRequest req;
    std::string targetUrl;
    bool allowFallback = false;
    std::uint64_t previousAttempt = 0;
    std::optional<engine::TasteEvent> pendingTasteEv;

    {
        std::lock_guard<std::mutex> lock (modelMutex);
        pendingTasteEv = tasteTracker.onNewPromptSubmitted (prompt, mode, currentEpochMillis());
        if (editorModel.getActiveRequest().active)
            previousAttempt = editorModel.getActiveRequest().attemptId;

        const bool wantServer = (editorModel.getEngineMode() == engine::EngineMode::Server);
        const bool hasConsent = editorModel.getUploadConsent();
        const bool canFallback = editorModel.getFallbackToLocal();

        if (wantServer && ! hasConsent)
        {
            if (! canFallback)
            {
                editorModel.setEngineStatus (engine::EngineStatus::Error,
                                             "Enable audio upload consent for Studio Server");
                notifyUiChanged();
                return false;
            }
            targetUrl = editorModel.getLocalUrl();
            editorModel.setEngineStatus (engine::EngineStatus::FallbackActive, "Local fallback (no upload consent)");
            req = editorModel.beginRequest (prompt, mode, snap->snapshotId, "Local");
        }
        else if (wantServer)
        {
            targetUrl = editorModel.getServerUrl();
            allowFallback = canFallback;
            editorModel.setEngineStatus (engine::EngineStatus::Connecting, targetUrl);
            req = editorModel.beginRequest (prompt, mode, snap->snapshotId, "Server");
        }
        else
        {
            targetUrl = editorModel.getLocalUrl();
            editorModel.setEngineStatus (engine::EngineStatus::Connecting, targetUrl);
            req = editorModel.beginRequest (prompt, mode, snap->snapshotId, "Local");
        }
        activeRequestTargetUrl = targetUrl;
    }

    if (pendingTasteEv.has_value())
        dispatchTasteEvent (*pendingTasteEv);

    if (previousAttempt != 0)
        engineClient.cancelAnalysis (previousAttempt);

    if (targetUrl == getLocalUrl())
        engineClient.ensureLocalWorkerRunning (targetUrl);

    notifyUiChanged();
    dispatchToEndpoint (req, options, wavB64, static_cast<int> (std::llround (snap->sampleRate)), 2, targetUrl, allowFallback);
    return true;
}

void SemantiFXAudioProcessor::dispatchToEndpoint (const engine::ActiveRequest& req,
                                                  const engine::AnalyzeRequest& options,
                                                  const std::string& audioB64,
                                                  int sampleRate,
                                                  int channels,
                                                  const std::string& targetUrl,
                                                  bool allowFallbackRetry)
{
    const std::string reqJson = engine::EngineClient::appendAnalyzeOptions (
        engine::EditorModel::buildAnalyzeRequestJson (req, audioB64, sampleRate, channels, true, 0), options);
    auto alive = aliveFlag;
    auto baseChainCopy = req.baseChain;

    engine::StreamCallbacks cbs;
    cbs.onStage = [this, alive] (std::uint64_t attemptId, const std::string& reqId, const std::string& stage)
    {
        if (! alive->load (std::memory_order_acquire))
            return;
        bool accepted = false;
        {
            std::lock_guard<std::mutex> lock (modelMutex);
            accepted = editorModel.acceptStage (attemptId, reqId, stage);
        }
        if (accepted)
            notifyUiChanged();
    };

    cbs.onProgress = [this, alive] (std::uint64_t attemptId, int step, int total, float frac, float score)
    {
        if (! alive->load (std::memory_order_acquire))
            return;
        bool accepted = false;
        {
            std::lock_guard<std::mutex> lock (modelMutex);
            accepted = editorModel.acceptProgress (attemptId, {}, step, total, frac, score);
        }
        if (accepted)
            notifyUiChanged();
    };

    cbs.onPreview = [this, alive, baseChainCopy] (std::uint64_t attemptId, const std::string& payload)
    {
        if (! alive->load (std::memory_order_acquire))
            return;
        const auto parsed = engine::EditorModel::parseAnalyzeResponseJson (payload, baseChainCopy);
        if (! parsed.valid)
            return;
        bool accepted = false;
        engine::ChainState audible;
        {
            std::lock_guard<std::mutex> lock (modelMutex);
            accepted = editorModel.acceptPreview (attemptId, parsed.requestId, parsed.captureId,
                                                  parsed.baseRevision, parsed.chain, parsed.meta);
            if (accepted)
                audible = editorModel.audibleState();
        }
        if (accepted)
        {
            applyModelChainState (audible, true);
            syncApvtsFromAudibleState (audible);
            notifyUiChanged();
        }
    };

    const bool exploreActive = options.explore > 0.05f;
    cbs.onFinal = [this, alive, baseChainCopy, targetUrl, exploreActive] (std::uint64_t attemptId, const std::string& payload)
    {
        if (! alive->load (std::memory_order_acquire))
            return;
        const auto parsed = engine::EditorModel::parseAnalyzeResponseJson (payload, baseChainCopy);
        if (! parsed.valid)
            return;
        bool accepted = false;
        engine::ChainState audible;
        {
            std::lock_guard<std::mutex> lock (modelMutex);
            auto meta = parsed.meta;
            if (meta.qwenUsed)
                meta.engineBadge = "Server+Qwen";
            const auto preSuggestion = editorModel.committedState();
            const auto nowMs = currentEpochMillis();
            accepted = editorModel.acceptFinal (attemptId, parsed.requestId, parsed.captureId,
                                                parsed.baseRevision, parsed.chain, meta,
                                                nowMs);
            if (accepted)
            {
                editorModel.setEngineStatus (engine::EngineStatus::Ready, meta.source);
                audible = editorModel.audibleState();
                tasteTracker.onPreviewFinalArrived (
                    parsed.requestId,
                    parsed.captureId,
                    meta.feedbackToken,
                    targetUrl,
                    editorModel.getPreviewMeta().prompt,
                    editorModel.getPreviewMeta().mode,
                    exploreActive,
                    preSuggestion,
                    parsed.chain,
                    nowMs);
            }
        }
        if (accepted)
        {
            applyModelChainState (audible, true);
            syncApvtsFromAudibleState (audible);
            notifyUiChanged();
        }
    };

    cbs.onError = [this, alive, req, options, audioB64, sampleRate, channels, allowFallbackRetry] (
                      std::uint64_t attemptId, const std::string& reqId, const std::string& err)
    {
        if (! alive->load (std::memory_order_acquire))
            return;

        if (allowFallbackRetry)
        {
            std::string localTarget;
            bool shouldRetry = false;
            {
                std::lock_guard<std::mutex> lock (modelMutex);
                const auto& act = editorModel.getActiveRequest();
                if (act.active && act.attemptId == attemptId && ! act.hasPreview)
                {
                    localTarget = editorModel.getLocalUrl();
                    editorModel.setEngineStatus (engine::EngineStatus::FallbackActive, "Server unreachable, using Local");
                    shouldRetry = true;
                }
            }
            if (shouldRetry)
            {
                engineClient.ensureLocalWorkerRunning (localTarget);
                notifyUiChanged();
                dispatchToEndpoint (req, options, audioB64, sampleRate, channels, localTarget, false);
                return;
            }
        }

        bool accepted = false;
        {
            std::lock_guard<std::mutex> lock (modelMutex);
            accepted = editorModel.acceptError (attemptId, reqId, err);
            if (accepted)
                editorModel.setEngineStatus (engine::EngineStatus::Error, err);
        }
        if (accepted)
            notifyUiChanged();
    };

    engineClient.startAnalysis (req.attemptId, req.requestId, targetUrl, reqJson, std::move (cbs));
}

void SemantiFXAudioProcessor::cancelActiveRequest()
{
    std::uint64_t activeAttempt = 0;
    engine::ChainState audible;
    {
        std::lock_guard<std::mutex> lock (modelMutex);
        if (editorModel.getActiveRequest().active)
            activeAttempt = editorModel.getActiveRequest().attemptId;
        editorModel.cancelRequest();
        audible = editorModel.audibleState();
    }
    if (activeAttempt != 0)
        engineClient.cancelAnalysis (activeAttempt);
    applyModelChainState (audible, true);
    syncApvtsFromAudibleState (audible);
    notifyUiChanged();
}

float SemantiFXAudioProcessor::getCompressorGainReductionDb (int slotIndex) const noexcept
{
    const int idx = desiredEngineIdx.load (std::memory_order_acquire);
    if (auto* comp = dynamic_cast<const dsp::CompressorEffect*> (engines[static_cast<std::size_t> (idx)]->getEffect (slotIndex)))
        return comp->getGainReductionDb();
    return 0.0f;
}

float SemantiFXAudioProcessor::getCompressorInputDb (int slotIndex) const noexcept
{
    const int idx = desiredEngineIdx.load (std::memory_order_acquire);
    if (auto* comp = dynamic_cast<const dsp::CompressorEffect*> (engines[static_cast<std::size_t> (idx)]->getEffect (slotIndex)))
        return comp->getInputDb();
    return -120.0f;
}

float SemantiFXAudioProcessor::getSaturationInputPeak (int slotIndex) const noexcept
{
    const int idx = desiredEngineIdx.load (std::memory_order_acquire);
    if (auto* sat = dynamic_cast<const dsp::SaturationEffect*> (engines[static_cast<std::size_t> (idx)]->getEffect (slotIndex)))
        return sat->getInputPeak();
    return 0.0f;
}

float SemantiFXAudioProcessor::getSaturationHissGate (int slotIndex) const noexcept
{
    const int idx = desiredEngineIdx.load (std::memory_order_acquire);
    if (auto* sat = dynamic_cast<const dsp::SaturationEffect*> (engines[static_cast<std::size_t> (idx)]->getEffect (slotIndex)))
        return sat->getHissGate();
    return 0.0f;
}

float SemantiFXAudioProcessor::getLimiterGainReductionDb() const noexcept
{
    return masterLimiter.getGainReductionDb();
}

bool SemantiFXAudioProcessor::injectPreviewForTesting (const engine::ChainState& chain,
                                                       const engine::PreviewMeta& meta,
                                                       bool final)
{
    engine::ChainState next;
    bool ok = false;
    {
        std::lock_guard<std::mutex> lock (modelMutex);
        const auto req = editorModel.beginRequest (meta.prompt, meta.mode, 1ull, meta.engineBadge);
        ok = final ? editorModel.acceptFinal (req.attemptId, req.requestId, req.captureId, req.baseRevision,
                                              chain, meta, juce::Time::currentTimeMillis())
                   : editorModel.acceptPreview (req.attemptId, req.requestId, req.captureId, req.baseRevision,
                                                chain, meta);
        if (ok)
            next = editorModel.audibleState();
    }
    if (! ok)
        return false;
    applyModelChainState (next, false);
    notifyUiChanged();
    return true;
}

void SemantiFXAudioProcessor::injectEngineStatusForTesting (engine::EngineStatus status,
                                                            const std::string& detail,
                                                            float latencyMs)
{
    {
        std::lock_guard<std::mutex> lock (modelMutex);
        editorModel.setEngineStatus (status, detail);
        if (latencyMs > 0.0f)
            editorModel.recordLatencyMs (latencyMs);
    }
    notifyUiChanged();
}

void SemantiFXAudioProcessor::injectProgressForTesting (const std::string& stage, int step, int total, float fraction)
{
    {
        std::lock_guard<std::mutex> lock (modelMutex);
        const auto& req = editorModel.getActiveRequest();
        if (req.active)
        {
            editorModel.acceptStage (req.attemptId, req.requestId, stage);
            editorModel.acceptProgress (req.attemptId, req.requestId, step, total, fraction, 0.0f);
        }
    }
    notifyUiChanged();
}

void SemantiFXAudioProcessor::rebuildReverbsNow()
{
    for (auto& eng : engines)
        if (eng)
            eng->rebuildDirtyReverbs();
}

void SemantiFXAudioProcessor::snapAudioEngineForTesting()
{
    const int targetIdx = desiredEngineIdx.load (std::memory_order_acquire);
    audioCurrentEngineIdx = targetIdx;
    audioObservedSerial = transitionSerial.load (std::memory_order_acquire);
    crossfading = false;
    fadePos = 0;
    for (std::size_t i = 0; i < 2; ++i)
    {
        engineNeedsSnap[i].store (false, std::memory_order_release);
        engines[i]->snapAll();
        const double db = static_cast<double> (engineTargetMakeupDb[i].load (std::memory_order_acquire));
        smoothedMakeupLin[i] = std::pow (10.0, db / 20.0);
    }
    dryLatencyPad.snap();
    masterLimiter.snap();
    currentAbMix = abDryTarget.load (std::memory_order_acquire) ? 1.0 : 0.0;
}
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new semantifx::SemantiFXAudioProcessor();
}
