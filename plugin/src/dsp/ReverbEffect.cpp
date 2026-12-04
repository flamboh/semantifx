#include "ReverbEffect.h"

#include "DenormalGuard.h"
#include "DspMath.h"
#include "EffectDefaults.h"
#include "Fft.h"
#include "FiniteAudio.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <map>
#include <mutex>

namespace semantifx::dsp
{
namespace
{
constexpr double kLn1000 = 6.90775527898213705205;
constexpr double kErGainScale = 0.35;
constexpr double kLateNormWindowSec = 0.08;
constexpr double kOctaveHalfWidth = 0.25;
constexpr std::size_t kHeadLen = 512;
constexpr std::size_t kTier1Block = 512;
constexpr std::size_t kTier1Partitions = 3;
constexpr std::size_t kTier2Block = 2048;

struct PartitionedStage
{
    std::size_t blockSize {};
    std::size_t numBins {};
    std::size_t numPartitions {};
    std::size_t pos {};
    std::size_t fdlPos {};
    Radix2Fft fft;
    std::vector<double> inputBuf;
    std::vector<double> outputBlock;
    std::vector<double> timeScratch;
    std::vector<std::complex<double>> fftScratch;
    std::vector<std::complex<double>> accSpec;
    std::vector<std::vector<std::complex<double>>> fdl;
    std::vector<std::vector<std::complex<double>>> irParts;

    void configure (std::size_t block, const float* ir, std::size_t irLen,
                    std::size_t startOffset, std::size_t maxPartitions)
    {
        blockSize = block;
        const std::size_t fftSize = 2u * blockSize;
        numBins = blockSize + 1u;
        fft.prepare (fftSize);
        inputBuf.assign (fftSize, 0.0);
        outputBlock.assign (blockSize, 0.0);
        timeScratch.assign (fftSize, 0.0);
        fftScratch.assign (fftSize, { 0.0, 0.0 });
        accSpec.assign (numBins, { 0.0, 0.0 });

        if (ir == nullptr || irLen <= startOffset)
        {
            numPartitions = 0;
            fdl.clear();
            irParts.clear();
            pos = 0;
            fdlPos = 0;
            return;
        }

        const std::size_t remaining = irLen - startOffset;
        std::size_t parts = (remaining + blockSize - 1u) / blockSize;
        if (maxPartitions > 0 && parts > maxPartitions)
            parts = maxPartitions;
        numPartitions = parts;

        irParts.assign (numPartitions, std::vector<std::complex<double>> (numBins, { 0.0, 0.0 }));
        fdl.assign (numPartitions, std::vector<std::complex<double>> (numBins, { 0.0, 0.0 }));

        std::vector<double> partTime (fftSize, 0.0);
        for (std::size_t p = 0; p < numPartitions; ++p)
        {
            std::fill (partTime.begin(), partTime.end(), 0.0);
            const std::size_t offset = startOffset + p * blockSize;
            const std::size_t count = std::min (blockSize, irLen - offset);
            for (std::size_t i = 0; i < count; ++i)
                partTime[i] = static_cast<double> (ir[offset + i]);
            fft.rfft (partTime.data(), irParts[p].data(), fftScratch);
        }

        pos = 0;
        fdlPos = 0;
    }

    void reset() noexcept
    {
        std::fill (inputBuf.begin(), inputBuf.end(), 0.0);
        std::fill (outputBlock.begin(), outputBlock.end(), 0.0);
        for (auto& slot : fdl)
            std::fill (slot.begin(), slot.end(), std::complex<double> { 0.0, 0.0 });
        pos = 0;
        fdlPos = 0;
    }

    double processSample (double x) noexcept
    {
        if (numPartitions == 0)
            return 0.0;

        const double out = outputBlock[pos];
        inputBuf[blockSize + pos] = x;
        ++pos;

        if (pos >= blockSize)
        {
            fft.rfft (inputBuf.data(), fdl[fdlPos].data(), fftScratch);

            std::fill (accSpec.begin(), accSpec.end(), std::complex<double> { 0.0, 0.0 });
            for (std::size_t p = 0; p < numPartitions; ++p)
            {
                const std::size_t slot = (fdlPos + numPartitions - p) % numPartitions;
                const auto& xSpec = fdl[slot];
                const auto& hSpec = irParts[p];
                for (std::size_t k = 0; k < numBins; ++k)
                    accSpec[k] += xSpec[k] * hSpec[k];
            }

            fft.irfft (accSpec.data(), timeScratch.data(), fftScratch);
            for (std::size_t i = 0; i < blockSize; ++i)
                outputBlock[i] = timeScratch[blockSize + i];

            fdlPos = (fdlPos + 1u) % numPartitions;
            for (std::size_t i = 0; i < blockSize; ++i)
                inputBuf[i] = inputBuf[blockSize + i];
            pos = 0;
        }

        return out;
    }
};

struct ChannelConvolver
{
    std::array<double, kHeadLen> headIr {};
    std::array<double, kHeadLen> headHist {};
    std::size_t headLen {};
    std::size_t headPos {};
    PartitionedStage tier1;
    PartitionedStage tier2;

    void setImpulse (const float* ir, std::size_t irLen)
    {
        headIr.fill (0.0);
        headHist.fill (0.0);
        headPos = 0;
        headLen = (ir != nullptr) ? std::min (irLen, kHeadLen) : 0u;
        for (std::size_t i = 0; i < headLen; ++i)
            headIr[i] = static_cast<double> (ir[i]);

        tier1.configure (kTier1Block, ir, irLen, kHeadLen, kTier1Partitions);
        tier2.configure (kTier2Block, ir, irLen, kHeadLen + kTier1Partitions * kTier1Block, 0u);
    }

    void reset() noexcept
    {
        headHist.fill (0.0);
        headPos = 0;
        tier1.reset();
        tier2.reset();
    }

    double processSample (double x) noexcept
    {
        headHist[headPos] = x;
        double acc = 0.0;
        for (std::size_t k = 0; k < headLen; ++k)
            acc += headIr[k] * headHist[(headPos - k) & (kHeadLen - 1u)];
        headPos = (headPos + 1u) & (kHeadLen - 1u);

        acc += tier1.processSample (x);
        acc += tier2.processSample (x);
        return acc;
    }
};
}

struct PartitionedFftConvolver::Impl
{
    int configuredChannels { 2 };
    std::array<ChannelConvolver, 2> channels;
};

PartitionedFftConvolver::PartitionedFftConvolver()
    : impl (std::make_unique<Impl>())
{
}

PartitionedFftConvolver::~PartitionedFftConvolver() = default;

void PartitionedFftConvolver::prepare (double, int, int numChannels)
{
    impl->configuredChannels = std::clamp (numChannels, 1, 2);
    reset();
}

void PartitionedFftConvolver::setImpulseResponse (const float* const* irChannels, int irLength)
{
    const auto len = (irChannels != nullptr && irLength > 0)
        ? static_cast<std::size_t> (irLength)
        : 0u;
    for (std::size_t ch = 0; ch < 2; ++ch)
    {
        const float* ptr = (irChannels != nullptr) ? irChannels[ch] : nullptr;
        impl->channels[ch].setImpulse (ptr, len);
    }
}

void PartitionedFftConvolver::reset()
{
    impl->channels[0].reset();
    impl->channels[1].reset();
}

void PartitionedFftConvolver::process (float* const* channels, int numChannels, int numSamples)
{
    const int channelCount = std::clamp (std::min (numChannels, impl->configuredChannels), 0, 2);
    if (channels == nullptr || channelCount == 0 || numSamples <= 0)
        return;

    for (int ch = 0; ch < channelCount; ++ch)
    {
        float* data = channels[ch];
        if (data == nullptr)
            continue;
        auto& conv = impl->channels[static_cast<std::size_t> (ch)];
        for (int n = 0; n < numSamples; ++n)
            data[n] = static_cast<float> (conv.processSample (static_cast<double> (data[n])));
    }
}

std::shared_ptr<const ReverbBasis> ReverbEffect::getOrCreateBasis (double sr)
{
    static std::mutex cacheMutex;
    static std::map<long long, std::shared_ptr<const ReverbBasis>> cache;

    const double safeSr = std::max (sr, 1.0);
    const auto key = static_cast<long long> (std::llround (safeSr * 100.0));
    {
        std::lock_guard<std::mutex> lock (cacheMutex);
        auto it = cache.find (key);
        if (it != cache.end())
            return it->second;
    }

    auto created = std::make_shared<ReverbBasis>();
    created->sampleRate = safeSr;
    const auto nIr = static_cast<std::size_t> (std::llround (kReverbIrDurationSec * safeSr));
    created->irLength = static_cast<int> (nIr);

    const std::size_t numBins = nIr / 2u + 1u;
    std::array<std::vector<double>, kReverbBandCount> masks;
    for (auto& m : masks)
        m.resize (numBins);

    for (std::size_t b = 0; b < numBins; ++b)
    {
        const double freq = static_cast<double> (b) * safeSr / static_cast<double> (nIr);
        const double logF = std::log2 (std::max (freq, 1.0));
        std::array<double, 7> steps {};
        for (std::size_t i = 0; i < 7; ++i)
        {
            const double c = std::log2 (kReverbOctaveEdgesHz[i]);
            const double u = std::clamp ((logF - (c - kOctaveHalfWidth)) / (2.0 * kOctaveHalfWidth), 0.0, 1.0);
            const double s = std::sin (0.5 * kPi * u);
            steps[i] = s * s;
        }

        const double uLo = std::clamp ((freq - 20.0) / 25.0, 0.0, 1.0);
        const double sLo = std::sin (0.5 * kPi * uLo);
        const double hpfDc = sLo * sLo;

        const double uHi = std::clamp ((freq - 15000.0) / 4000.0, 0.0, 1.0);
        const double cHi = std::cos (0.5 * kPi * uHi);
        const double lpfAir = cHi * cHi;

        const double ratio = freq / 4200.0;
        const double airTilt = 1.0 / std::sqrt (1.0 + ratio * ratio);
        const double shapeMask = hpfDc * lpfAir * airTilt;

        masks[0][b] = (1.0 - steps[0]) * shapeMask;
        for (std::size_t i = 1; i < 7; ++i)
            masks[i][b] = (steps[i - 1u] - steps[i]) * shapeMask;
        masks[7][b] = steps[6] * shapeMask;
    }

    BluesteinFft bluestein (nIr);
    const std::array<std::uint32_t, 2> seeds { kSeedReverbLeft, kSeedReverbRight };
    std::vector<double> white (nIr);
    std::vector<std::complex<double>> spec (numBins);
    std::vector<std::complex<double>> maskedSpec (numBins);
    std::vector<double> bandTime (nIr);

    for (std::size_t ch = 0; ch < 2; ++ch)
    {
        for (std::size_t n = 0; n < nIr; ++n)
            white[n] = xorshift32GaussianClt12 (seeds[ch], static_cast<std::uint32_t> (n + 1u));
        bluestein.rfft (white.data(), spec.data());

        for (std::size_t band = 0; band < kReverbBandCount; ++band)
        {
            for (std::size_t b = 0; b < numBins; ++b)
                maskedSpec[b] = spec[b] * masks[band][b];
            bluestein.irfft (maskedSpec.data(), bandTime.data());

            auto& dst = created->bands[band][ch];
            dst.resize (nIr);
            for (std::size_t n = 0; n < nIr; ++n)
                dst[n] = static_cast<float> (bandTime[n]);
        }
    }

    std::shared_ptr<const ReverbBasis> result = created;
    {
        std::lock_guard<std::mutex> lock (cacheMutex);
        auto [it, inserted] = cache.emplace (key, result);
        return it->second;
    }
}

void ReverbEffect::synthesizeImpulseResponse (const ReverbBasis& b,
                                              const std::array<float, 5>& irParams,
                                              std::array<std::vector<float>, 2>& outIr)
{
    const double sr = b.sampleRate;
    const auto nIr = static_cast<std::size_t> (b.irLength);

    const double predelayMs = std::clamp (static_cast<double> (irParams[0]), 0.0, 120.0);
    const double size = std::clamp (static_cast<double> (irParams[1]), 0.1, 1.0);
    const double decayS = std::clamp (static_cast<double> (irParams[2]), 0.2, 4.5);
    const double damping = std::clamp (static_cast<double> (irParams[3]), 0.0, 1.0);
    const double width = std::clamp (static_cast<double> (irParams[4]), 0.0, 1.0);

    const double predelayS = predelayMs * 0.001;
    const double tAttack = 0.012 + 0.048 * size;
    const double scaleLate = 1.0 / std::sqrt (11120.0 * kLateNormWindowSec);

    std::array<double, kReverbBandCount> decayRate {};
    std::array<double, kReverbBandCount> decayStep {};
    for (std::size_t k = 0; k < kReverbBandCount; ++k)
    {
        const double bandU = static_cast<double> (k) / 7.0;
        const double dampScale = std::exp (-2.4 * damping * std::pow (bandU, 1.35));
        const double t60 = std::max (decayS * dampScale, 0.05);
        decayRate[k] = kLn1000 / t60;
        decayStep[k] = std::exp (-decayRate[k] / sr);
    }

    const double attackStep = std::exp (-1.0 / (sr * tAttack));

    std::vector<double> irL (nIr, 0.0);
    std::vector<double> irR (nIr, 0.0);

    std::array<double, kReverbBandCount> decayEnv {};
    decayEnv.fill (1.0);
    double attackDecay = 1.0;

    const std::size_t predelayIdx = static_cast<std::size_t> (std::ceil (predelayS * sr));
    const double invSr = 1.0 / sr;

    for (std::size_t n = 0; n < nIr; ++n)
    {
        if (n < predelayIdx)
            continue;

        const double tRel = std::max (static_cast<double> (n) * invSr - predelayS, 0.0);
        if (n == predelayIdx || ((n - predelayIdx) & 1023u) == 0u)
        {
            attackDecay = std::exp (-tRel / tAttack);
            for (std::size_t k = 0; k < kReverbBandCount; ++k)
                decayEnv[k] = std::exp (-decayRate[k] * tRel);
        }
        else
        {
            attackDecay *= attackStep;
            for (std::size_t k = 0; k < kReverbBandCount; ++k)
                decayEnv[k] *= decayStep[k];
        }

        const double attackEnv = (1.0 - attackDecay) * scaleLate;
        double sumL = 0.0;
        double sumR = 0.0;
        for (std::size_t k = 0; k < kReverbBandCount; ++k)
        {
            const double env = attackEnv * decayEnv[k];
            sumL += env * static_cast<double> (b.bands[k][0][n]);
            sumR += env * static_cast<double> (b.bands[k][1][n]);
        }
        irL[n] = sumL;
        irR[n] = sumR;
    }

    const double erSpan = 0.008 + 0.072 * size;
    for (const auto& er : kReverbEarlyReflections)
    {
        const double erDSamples = (predelayS + erSpan * er.delayNorm) * sr;
        const auto rawIdx = static_cast<long long> (std::floor (erDSamples)) - 1ll;
        const auto idx = static_cast<std::size_t> (
            std::clamp<long long> (rawIdx, 0ll, static_cast<long long> (nIr) - 4ll));
        const double mu = erDSamples - static_cast<double> (idx);
        const auto lag = lagrange4Weights (mu);

        const double gR = kErGainScale * er.gain * (1.0 - 0.35 * damping * er.delayNorm);
        const double panAngle = (0.25 * kPi) * (1.0 + er.pan);
        const double gL = gR * std::cos (panAngle);
        const double gRight = gR * std::sin (panAngle);

        const std::array<double, 4> w { lag.l0, lag.l1, lag.l2, lag.l3 };
        for (std::size_t o = 0; o < 4; ++o)
        {
            irL[idx + o] += gL * w[o];
            irR[idx + o] += gRight * w[o];
        }
    }

    double energy = 0.0;
    for (std::size_t n = 0; n < nIr; ++n)
    {
        const double mid = 0.5 * (irL[n] + irR[n]);
        const double side = 0.5 * (irL[n] - irR[n]);
        const double l = mid + width * side;
        const double r = mid - width * side;
        irL[n] = l;
        irR[n] = r;
        energy += l * l + r * r;
    }

    const double invNorm = 1.0 / std::sqrt (std::max (0.5 * energy, 1e-12));
    outIr[0].resize (nIr);
    outIr[1].resize (nIr);
    for (std::size_t n = 0; n < nIr; ++n)
    {
        outIr[0][n] = static_cast<float> (irL[n] * invNorm);
        outIr[1][n] = static_cast<float> (irR[n] * invNorm);
    }
}

ReverbEffect::ReverbEffect (std::unique_ptr<Convolver> customConvolver)
    : convolver (customConvolver != nullptr ? std::move (customConvolver)
                                            : std::make_unique<PartitionedFftConvolver>())
{
    targets = defaultsFor<parameters> ("reverb");
    current = targets;
    for (std::size_t i = 0; i < parameters; ++i)
        targetValues[i].store (targets[i], std::memory_order_relaxed);
    for (std::size_t i = 0; i < 5; ++i)
        lastBuiltIrParams[i].store (targets[i], std::memory_order_relaxed);
}

void ReverbEffect::prepare (double newSampleRate, int newMaxBlockSize)
{
    const double sr = std::max (newSampleRate, 1.0);
    sampleRate.store (sr, std::memory_order_release);
    smoothCoeff = smoothingAlpha (sr, 0.015);
    maxBlockSize = std::max (newMaxBlockSize, 1);
    current = targets;

    dryBuffer[0].assign (static_cast<std::size_t> (maxBlockSize), 0.0f);
    dryBuffer[1].assign (static_cast<std::size_t> (maxBlockSize), 0.0f);
    wetBuffer[0].assign (static_cast<std::size_t> (maxBlockSize), 0.0f);
    wetBuffer[1].assign (static_cast<std::size_t> (maxBlockSize), 0.0f);

    basis = getOrCreateBasis (sr);
    convolver->prepare (sr, maxBlockSize, kNumChannels);
    hasBuiltIr.store (false, std::memory_order_release);
    dirty.store (true, std::memory_order_release);
    rebuildImpulseResponse();
    reset();
}

void ReverbEffect::reset()
{
    convolver->reset();
}

void ReverbEffect::syncAtomicIrTargets (const float* values) noexcept
{
    if (values == nullptr)
        return;

    bool irChanged = ! hasBuiltIr.load (std::memory_order_acquire);
    for (std::size_t i = 0; i < 5; ++i)
    {
        targetValues[i].store (values[i], std::memory_order_release);
        const float prev = lastBuiltIrParams[i].load (std::memory_order_acquire);
        if (std::abs (values[i] - prev) > 1e-5f)
            irChanged = true;
    }

    if (irChanged)
        dirty.store (true, std::memory_order_release);
}

void ReverbEffect::setTargets (const float* values)
{
    if (values == nullptr)
        return;

    bool irChanged = ! hasBuiltIr.load (std::memory_order_acquire);
    for (std::size_t i = 0; i < parameters; ++i)
    {
        targets[i] = values[i];
        targetValues[i].store (values[i], std::memory_order_release);
        if (i < 5)
        {
            const float prev = lastBuiltIrParams[i].load (std::memory_order_acquire);
            if (std::abs (values[i] - prev) > 1e-5f)
                irChanged = true;
        }
    }

    if (irChanged)
        dirty.store (true, std::memory_order_release);
}

void ReverbEffect::snapSmoothers()
{
    current = targets;
}

void ReverbEffect::rebuildImpulseResponse()
{
    if (! basis)
        basis = getOrCreateBasis (sampleRate.load (std::memory_order_acquire));

    std::array<float, 5> paramsSnapshot {};
    for (std::size_t i = 0; i < 5; ++i)
        paramsSnapshot[i] = targetValues[i].load (std::memory_order_acquire);

    dirty.store (false, std::memory_order_release);
    synthesizeImpulseResponse (*basis, paramsSnapshot, impulse);

    const std::array<const float*, 2> irPtrs { impulse[0].data(), impulse[1].data() };
    convolver->setImpulseResponse (irPtrs.data(), basis->irLength);

    for (std::size_t i = 0; i < 5; ++i)
        lastBuiltIrParams[i].store (paramsSnapshot[i], std::memory_order_release);
    hasBuiltIr.store (true, std::memory_order_release);
    impulseReady.store (true, std::memory_order_release);

    for (std::size_t i = 0; i < 5; ++i)
    {
        if (std::abs (targetValues[i].load (std::memory_order_acquire) - paramsSnapshot[i]) > 1e-5f)
        {
            dirty.store (true, std::memory_order_release);
            break;
        }
    }
}

void ReverbEffect::process (float* const* channels, int numChannels, int numSamples)
{
    DenormalGuard denormalGuard;
    const int channelCount = std::clamp (numChannels, 0, 2);
    sanitizeAudio (channels, channelCount, numSamples);
    if (channelCount == 0 || numSamples <= 0 || maxBlockSize <= 0)
        return;

    const bool ready = impulseReady.load (std::memory_order_acquire);
    const bool smoothing = needsSmoothing (current, targets);

    int offset = 0;
    while (offset < numSamples)
    {
        const int chunk = std::min (maxBlockSize, numSamples - offset);

        for (int n = 0; n < chunk; ++n)
        {
            const float inL = (channels[0] != nullptr) ? channels[0][offset + n] : 0.0f;
            const float inR = (channelCount >= 2 && channels[1] != nullptr)
                ? channels[1][offset + n]
                : inL;
            dryBuffer[0][static_cast<std::size_t> (n)] = inL;
            dryBuffer[1][static_cast<std::size_t> (n)] = inR;
            wetBuffer[0][static_cast<std::size_t> (n)] = inL;
            wetBuffer[1][static_cast<std::size_t> (n)] = inR;
        }

        if (ready)
        {
            std::array<float*, 2> wetPtrs { wetBuffer[0].data(), wetBuffer[1].data() };
            convolver->process (wetPtrs.data(), 2, chunk);
        }
        else
        {
            std::fill_n (wetBuffer[0].data(), chunk, 0.0f);
            std::fill_n (wetBuffer[1].data(), chunk, 0.0f);
        }

        for (int n = 0; n < chunk; ++n)
        {
            if (smoothing)
                smoothStep (current, targets, smoothCoeff);

            const double mix = std::clamp (static_cast<double> (current[5]), 0.0, 1.0);
            const double dryGain = std::cos (0.5 * kPi * mix);
            const double wetGain = std::sin (0.5 * kPi * mix);

            const double outL = dryGain * static_cast<double> (dryBuffer[0][static_cast<std::size_t> (n)])
                              + wetGain * static_cast<double> (wetBuffer[0][static_cast<std::size_t> (n)]);
            const double outR = dryGain * static_cast<double> (dryBuffer[1][static_cast<std::size_t> (n)])
                              + wetGain * static_cast<double> (wetBuffer[1][static_cast<std::size_t> (n)]);

            if (channelCount == 1)
            {
                if (channels[0] != nullptr)
                    channels[0][offset + n] = static_cast<float> (0.5 * (outL + outR));
            }
            else
            {
                if (channels[0] != nullptr)
                    channels[0][offset + n] = static_cast<float> (outL);
                if (channels[1] != nullptr)
                    channels[1][offset + n] = static_cast<float> (outR);
            }
        }

        offset += chunk;
    }
}
}
