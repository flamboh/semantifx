#pragma once

#include "DspMath.h"
#include "../generated/DspConstants.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <vector>

namespace semantifx::dsp::response
{
inline double effectiveFilterHpfHz (double hpfHz, double sampleRate) noexcept
{
    const double sr = std::max (sampleRate, 1.0);
    const double maxFreq = 0.46 * sr;
    return std::clamp (hpfHz, 20.0, maxFreq);
}

inline double effectiveFilterLpfHz (double hpfHz, double lpfHz, double sampleRate) noexcept
{
    const double sr = std::max (sampleRate, 1.0);
    const double maxFreq = 0.46 * sr;
    const double fHp = std::clamp (hpfHz, 20.0, maxFreq);
    const double lpfClamped = std::clamp (lpfHz, 300.0, maxFreq);
    const double minLpf = std::min (fHp * 1.25, maxFreq);
    return std::max (lpfClamped, minLpf);
}

inline double svfStageMagnitudeSquared (double cutoffHz, double q, double sampleRate,
                                        double evalFreqHz, bool highpass) noexcept
{
    const double sr = std::max (sampleRate, 1.0);
    const double f = std::clamp (evalFreqHz, 1.0, 0.499 * sr);
    const double g = std::tan (kPi * cutoffHz / sr);
    const double omega = std::tan (kPi * f / sr);
    const double u = omega / std::max (g, 1e-12);
    const double u2 = u * u;
    const double k = 1.0 / std::max (q, 1e-6);
    const double realDen = 1.0 - u2;
    const double imagDen = k * u;
    const double denSq = realDen * realDen + imagDen * imagDen;
    const double numSq = highpass ? (u2 * u2) : 1.0;
    return numSq / std::max (denSq, 1e-24);
}

inline double filterMagnitudeDb (double hpfHz, double hpfQ,
                                 double lpfHz, double lpfQ,
                                 double sampleRate, double freqHz) noexcept
{
    const double sr = std::max (sampleRate, 1.0);
    const double fHp = effectiveFilterHpfHz (hpfHz, sr);
    const double fLp = effectiveFilterLpfHz (hpfHz, lpfHz, sr);
    const double qHp = std::clamp (hpfQ, 0.5, 4.0);
    const double qLp = std::clamp (lpfQ, 0.5, 4.0);

    const double magSq = svfStageMagnitudeSquared (fHp, kButterworthQ, sr, freqHz, true)
                       * svfStageMagnitudeSquared (fHp, qHp, sr, freqHz, true)
                       * svfStageMagnitudeSquared (fLp, kButterworthQ, sr, freqHz, false)
                       * svfStageMagnitudeSquared (fLp, qLp, sr, freqHz, false);

    return 10.0 * std::log10 (std::max (magSq, 1e-12));
}

struct BiquadCoeffs
{
    double b0 { 1.0 };
    double b1 {};
    double b2 {};
    double a1 {};
    double a2 {};
};

struct EqBandLimits
{
    double minFreq;
    double maxFreq;
    double minQ;
    double maxQ;
};

inline constexpr std::array<EqBandLimits, 6> kEqBandLimits {{
    { 20.0, 1000.0, 0.4, 2.0 },
    { 60.0, 1500.0, 0.4, 6.0 },
    { 250.0, 4000.0, 0.4, 6.0 },
    { 1000.0, 8000.0, 0.4, 6.0 },
    { 3000.0, 16000.0, 0.4, 6.0 },
    { 2000.0, 18000.0, 0.4, 2.0 },
}};

inline BiquadCoeffs makeEqBandCoeffs (int bandIndex, double gainDb, double freqHz,
                                      double q, double sampleRate) noexcept
{
    const double sr = std::max (sampleRate, 1.0);
    const int idx = std::clamp (bandIndex, 0, 5);
    const auto& lim = kEqBandLimits[static_cast<std::size_t> (idx)];
    const double maxNyquist = 0.46 * sr;
    const double g = std::clamp (gainDb, -18.0, 18.0);
    const double f = std::clamp (freqHz, lim.minFreq, std::min (lim.maxFreq, maxNyquist));
    const double qClamped = std::clamp (q, lim.minQ, lim.maxQ);

    const double amp = std::pow (10.0, g / 40.0);
    const double w0 = kTwoPi * f / sr;
    const double cosW0 = std::cos (w0);
    const double sinW0 = std::sin (w0);
    const double alpha = sinW0 / (2.0 * qClamped);

    if (idx == 0)
    {
        const double beta = 2.0 * std::sqrt (amp) * alpha;
        const double ap1 = amp + 1.0;
        const double am1 = amp - 1.0;
        const double a0 = ap1 + am1 * cosW0 + beta;
        return {
            amp * (ap1 - am1 * cosW0 + beta) / a0,
            2.0 * amp * (am1 - ap1 * cosW0) / a0,
            amp * (ap1 - am1 * cosW0 - beta) / a0,
            -2.0 * (am1 + ap1 * cosW0) / a0,
            (ap1 + am1 * cosW0 - beta) / a0
        };
    }

    if (idx == 5)
    {
        const double beta = 2.0 * std::sqrt (amp) * alpha;
        const double ap1 = amp + 1.0;
        const double am1 = amp - 1.0;
        const double a0 = ap1 - am1 * cosW0 + beta;
        return {
            amp * (ap1 + am1 * cosW0 + beta) / a0,
            -2.0 * amp * (am1 + ap1 * cosW0) / a0,
            amp * (ap1 + am1 * cosW0 - beta) / a0,
            2.0 * (am1 - ap1 * cosW0) / a0,
            (ap1 - am1 * cosW0 - beta) / a0
        };
    }

    const double a0 = 1.0 + alpha / amp;
    return {
        (1.0 + alpha * amp) / a0,
        (-2.0 * cosW0) / a0,
        (1.0 - alpha * amp) / a0,
        (-2.0 * cosW0) / a0,
        (1.0 - alpha / amp) / a0
    };
}

inline double biquadMagnitudeSquared (const BiquadCoeffs& c, double sampleRate, double evalFreqHz) noexcept
{
    const double sr = std::max (sampleRate, 1.0);
    const double f = std::clamp (evalFreqHz, 1.0, 0.499 * sr);
    const double w = kTwoPi * f / sr;
    const double cw1 = std::cos (w);
    const double sw1 = -std::sin (w);
    const double cw2 = std::cos (2.0 * w);
    const double sw2 = -std::sin (2.0 * w);

    const double numR = c.b0 + c.b1 * cw1 + c.b2 * cw2;
    const double numI = c.b1 * sw1 + c.b2 * sw2;
    const double denR = 1.0 + c.a1 * cw1 + c.a2 * cw2;
    const double denI = c.a1 * sw1 + c.a2 * sw2;
    const double numSq = numR * numR + numI * numI;
    const double denSq = denR * denR + denI * denI;
    return numSq / std::max (denSq, 1e-24);
}

inline double eqBandMagnitudeDb (int bandIndex, double gainDb, double freqHz,
                                 double q, double sampleRate, double evalFreqHz) noexcept
{
    const auto coeffs = makeEqBandCoeffs (bandIndex, gainDb, freqHz, q, sampleRate);
    return 10.0 * std::log10 (std::max (biquadMagnitudeSquared (coeffs, sampleRate, evalFreqHz), 1e-12));
}

inline double eqTotalMagnitudeDb (const float* eqParams18, double sampleRate, double evalFreqHz) noexcept
{
    if (eqParams18 == nullptr)
        return 0.0;
    double totalMagSq = 1.0;
    for (int band = 0; band < 6; ++band)
    {
        const int off = band * 3;
        const auto coeffs = makeEqBandCoeffs (band,
                                              static_cast<double> (eqParams18[off]),
                                              static_cast<double> (eqParams18[off + 1]),
                                              static_cast<double> (eqParams18[off + 2]),
                                              sampleRate);
        totalMagSq *= biquadMagnitudeSquared (coeffs, sampleRate, evalFreqHz);
    }
    return 10.0 * std::log10 (std::max (totalMagSq, 1e-12));
}

inline double saturationWaveshapeCore (double v, double wTube, double wTape, double wFuzz) noexcept
{
    constexpr double kFuzzSlope = 2.5;
    const double v2 = v * v;
    const double tubeArg = 0.8 * v + 0.22 * v2 / (1.0 + std::sqrt (v2 + 0.04));
    const double yTube = std::tanh (tubeArg);
    const double yTape = std::tanh (v);
    const double yFuzz = (2.0 / kPi) * std::atan (kFuzzSlope * v);
    return wTube * yTube + wTape * yTape + wFuzz * yFuzz;
}

inline double saturationTransfer (double inputLinear, double driveDb, double topology,
                                  double asymmetry, double grit) noexcept
{
    constexpr double kGritStep = 0.125;
    constexpr double kFuzzSlope = 2.5;
    const double dDb = std::clamp (driveDb, 0.0, 36.0);
    const double topo = std::clamp (topology, 0.0, 1.0);
    const double asym = std::clamp (asymmetry, -0.4, 0.4);
    const double g = std::clamp (grit, 0.0, 1.0);

    const double driveLin = std::pow (10.0, dDb / 20.0);
    const double wTube = std::clamp (1.0 - 2.0 * topo, 0.0, 1.0);
    const double wFuzz = std::clamp (2.0 * topo - 1.0, 0.0, 1.0);
    const double wTape = 1.0 - wTube - wFuzz;
    const double asymBias = saturationWaveshapeCore (asym, wTube, wTape, wFuzz);
    const double sTopo = 0.8 * wTube + 1.0 * wTape + (2.0 * kFuzzSlope / kPi) * wFuzz;
    const double makeup = 1.0 / (sTopo * std::pow (1.0 + 0.35 * (driveLin - 1.0), 0.72));

    const double u = inputLinear * driveLin;
    const double yShaped = saturationWaveshapeCore (u + asym, wTube, wTape, wFuzz) - asymBias;
    const double yGrit = yShaped - g * (kGritStep / kTwoPi) * std::sin ((kTwoPi / kGritStep) * yShaped);
    return yGrit * makeup;
}

inline void saturationHarmonicsDb (double inputPeakLinear, double driveDb, double topology,
                                   double asymmetry, double grit,
                                   std::array<float, 8>& outH2toH9Db,
                                   float* outFundamentalDb = nullptr) noexcept
{
    constexpr int kN = 64;
    const double amp = std::max (inputPeakLinear, 0.0);
    if (amp <= 1e-7)
    {
        outH2toH9Db.fill (-96.0f);
        if (outFundamentalDb != nullptr)
            *outFundamentalDb = -96.0f;
        return;
    }

    std::array<double, kN> y {};
    for (int k = 0; k < kN; ++k)
    {
        const double x = amp * std::sin (kTwoPi * static_cast<double> (k) / static_cast<double> (kN));
        y[static_cast<std::size_t> (k)] = saturationTransfer (x, driveDb, topology, asymmetry, grit);
    }

    auto binMag = [&] (int harmonic) noexcept -> double
    {
        double re = 0.0;
        double im = 0.0;
        const double step = kTwoPi * static_cast<double> (harmonic) / static_cast<double> (kN);
        for (int k = 0; k < kN; ++k)
        {
            const double angle = step * static_cast<double> (k);
            const double sample = y[static_cast<std::size_t> (k)];
            re += sample * std::cos (angle);
            im -= sample * std::sin (angle);
        }
        return (2.0 / static_cast<double> (kN)) * std::sqrt (re * re + im * im);
    };

    const double fund = std::max (binMag (1), 1e-12);
    if (outFundamentalDb != nullptr)
        *outFundamentalDb = static_cast<float> (std::clamp (20.0 * std::log10 (fund), -96.0, 24.0));

    for (int h = 2; h <= 9; ++h)
    {
        const double mag = binMag (h);
        const double relDb = (mag > 1e-12)
            ? 20.0 * std::log10 (mag / fund)
            : -96.0;
        outH2toH9Db[static_cast<std::size_t> (h - 2)] = static_cast<float> (std::clamp (relDb, -96.0, 12.0));
    }
}

inline double compressorGainReductionDb (double inputDb, double thresholdDb, double ratio,
                                         double kneeDb) noexcept
{
    const double th = std::clamp (thresholdDb, -48.0, 0.0);
    const double r = std::clamp (ratio, 1.0, 20.0);
    const double kn = std::clamp (kneeDb, 1.0, 12.0);
    const double slope = 1.0 - 1.0 / r;
    const double over = inputDb - th;
    const double halfW = 0.5 * kn;

    if (over > halfW)
        return slope * over;
    if (over >= -halfW)
        return slope * ((over + halfW) * (over + halfW)) / (2.0 * kn);
    return 0.0;
}

inline double compressorTransferDb (double inputDb, double thresholdDb, double ratio,
                                    double kneeDb, double makeupDb) noexcept
{
    const double mk = std::clamp (makeupDb, -6.0, 18.0);
    const double gr = compressorGainReductionDb (inputDb, thresholdDb, ratio, kneeDb);
    return inputDb - gr + mk;
}

inline double modulationExcursionMs (double baseDelayMs, double rateHz, double depthCents) noexcept
{
    const double base = std::clamp (baseDelayMs, 1.0, 18.0);
    const double rate = std::clamp (rateHz, 0.15, 6.0);
    const double depth = std::clamp (depthCents, 0.0, 45.0);
    const double pitchRatio = std::pow (2.0, depth / 1200.0) - 1.0;
    const double rawExcursionMs = 1000.0 * pitchRatio / (kTwoPi * rate);
    const double maxExcursionMs = 0.85 * base;
    return maxExcursionMs * std::tanh (rawExcursionMs / maxExcursionMs);
}

inline double modulationEffectiveCents (double baseDelayMs, double rateHz, double depthCents) noexcept
{
    const double rate = std::clamp (rateHz, 0.15, 6.0);
    const double excursionMs = modulationExcursionMs (baseDelayMs, rate, depthCents);
    const double effectivePitchRatio = (excursionMs * kTwoPi * rate) / 1000.0;
    return 1200.0 * std::log2 (1.0 + std::max (effectivePitchRatio, 0.0));
}

inline double modulationDelayMs (double phaseRad, double driftPhase1, double driftPhase2,
                                 double driftPhase3, double baseDelayMs, double rateHz,
                                 double depthCents, double drift,
                                 double channelPhiRad = 0.0) noexcept
{
    const double base = std::clamp (baseDelayMs, 1.0, 18.0);
    const double dr = std::clamp (drift, 0.0, 1.0);
    const double excursionMs = modulationExcursionMs (base, rateHz, depthCents);
    const double driftW = 0.65 * dr;
    const double sMain = std::sin (phaseRad + channelPhiRad);
    const double sDrift = 0.50 * std::sin (driftPhase1 + 0.7 * channelPhiRad)
                        + 0.32 * std::sin (driftPhase2 + 1.3 * channelPhiRad)
                        + 0.18 * std::sin (driftPhase3 + 1.7 * channelPhiRad);
    const double lfo = (1.0 - driftW) * sMain + driftW * sDrift;
    return base + excursionMs * lfo;
}

inline double delayFeedbackFilterGain (double dampingHz, double highpassHz,
                                       double sampleRate, double evalFreqHz) noexcept
{
    const double sr = std::max (sampleRate, 1.0);
    const double maxDamp = std::min (16000.0, 0.46 * sr);
    const double maxHp = std::min (1500.0, 0.46 * sr);
    const double damp = std::clamp (dampingHz, 800.0, maxDamp);
    const double hp = std::clamp (highpassHz, 60.0, maxHp);
    const double f = std::clamp (evalFreqHz, 1.0, 0.499 * sr);

    const double aLp = std::exp (-kTwoPi * damp / sr);
    const double aHp = std::exp (-kTwoPi * hp / sr);
    const double hpGain = 0.5 * (1.0 + aHp);
    const double w = kTwoPi * f / sr;
    const std::complex<double> zInv (std::cos (w), -std::sin (w));

    const std::complex<double> hLp = (1.0 - aLp) / (1.0 - aLp * zInv);
    const std::complex<double> hHp = (hpGain * (1.0 - zInv)) / (1.0 - aHp * zInv);
    return std::abs (hLp * hHp);
}

inline void delayTapAmplitudes (double timeMs, double feedback, double pingPong,
                                double dampingHz, double highpassHz,
                                int numTaps, float* outLeft, float* outRight,
                                double sampleRate = 48000.0) noexcept
{
    if (numTaps <= 0 || outLeft == nullptr || outRight == nullptr)
        return;
    (void) timeMs;
    const double fb = std::clamp (feedback, 0.0, 0.82);
    const double pp = std::clamp (pingPong, 0.0, 1.0);
    const double bandGain = delayFeedbackFilterGain (dampingHz, highpassHz, sampleRate, 1000.0);

    double curL = 1.0;
    double curR = 1.0 - 0.5 * pp;

    for (int tap = 0; tap < numTaps; ++tap)
    {
        const double wetL = curL * bandGain;
        const double wetR = curR * bandGain;
        outLeft[tap] = static_cast<float> (wetL);
        outRight[tap] = static_cast<float> (wetR);

        const double nextL = fb * ((1.0 - pp) * wetL + pp * wetR);
        const double nextR = fb * (pp * wetL + (1.0 - pp) * wetR);
        curL = nextL;
        curR = nextR;
    }
}

struct ReverbEarlyReflectionTap
{
    float timeMs {};
    float gainLeft {};
    float gainRight {};
    float pan {};
};

inline std::array<float, kReverbBandCount> reverbBandT60s (double decayS, double damping) noexcept
{
    const double dec = std::clamp (decayS, 0.2, 4.5);
    const double damp = std::clamp (damping, 0.0, 1.0);
    std::array<float, kReverbBandCount> out {};
    for (std::size_t k = 0; k < kReverbBandCount; ++k)
    {
        const double bandU = static_cast<double> (k) / 7.0;
        const double dampScale = std::exp (-2.4 * damp * std::pow (bandU, 1.35));
        out[k] = static_cast<float> (std::max (dec * dampScale, 0.05));
    }
    return out;
}

inline std::array<ReverbEarlyReflectionTap, kReverbEarlyReflectionCount>
reverbEarlyReflections (double predelayMs, double size, double damping, double width) noexcept
{
    constexpr double kErGainScale = 0.35;
    const double pdMs = std::clamp (predelayMs, 0.0, 120.0);
    const double sz = std::clamp (size, 0.1, 1.0);
    const double damp = std::clamp (damping, 0.0, 1.0);
    const double w = std::clamp (width, 0.0, 1.0);
    const double erSpanMs = (0.008 + 0.072 * sz) * 1000.0;

    std::array<ReverbEarlyReflectionTap, kReverbEarlyReflectionCount> taps {};
    for (std::size_t i = 0; i < kReverbEarlyReflectionCount; ++i)
    {
        const auto& er = kReverbEarlyReflections[i];
        const double gR = kErGainScale * er.gain * (1.0 - 0.35 * damp * er.delayNorm);
        const double panAngle = (0.25 * kPi) * (1.0 + er.pan);
        const double rawL = gR * std::cos (panAngle);
        const double rawR = gR * std::sin (panAngle);
        const double mid = 0.5 * (rawL + rawR);
        const double side = 0.5 * (rawL - rawR);
        taps[i].timeMs = static_cast<float> (pdMs + erSpanMs * er.delayNorm);
        taps[i].gainLeft = static_cast<float> (mid + w * side);
        taps[i].gainRight = static_cast<float> (mid - w * side);
        taps[i].pan = static_cast<float> (er.pan * w);
    }
    return taps;
}

inline void reverbBandDecayEnvelopes (double predelayMs, double size, double decayS,
                                      double damping, double width,
                                      double durationS, int numPoints,
                                      std::array<std::vector<float>, kReverbBandCount>& outEnvelopes)
{
    (void) width;
    constexpr double kLn1000 = 6.90775527898213705205;
    const double pdS = std::clamp (predelayMs, 0.0, 120.0) * 0.001;
    const double sz = std::clamp (size, 0.1, 1.0);
    const double tAttack = 0.012 + 0.048 * sz;
    const auto t60s = reverbBandT60s (decayS, damping);
    const int pts = std::max (1, numPoints);
    const double dur = std::max (durationS, 0.05);

    for (std::size_t k = 0; k < kReverbBandCount; ++k)
    {
        outEnvelopes[k].resize (static_cast<std::size_t> (pts));
        const double rate = kLn1000 / static_cast<double> (t60s[k]);
        for (int i = 0; i < pts; ++i)
        {
            const double t = (pts > 1)
                ? (dur * static_cast<double> (i) / static_cast<double> (pts - 1))
                : 0.0;
            if (t < pdS)
            {
                outEnvelopes[k][static_cast<std::size_t> (i)] = 0.0f;
            }
            else
            {
                const double tRel = t - pdS;
                const double env = (1.0 - std::exp (-tRel / tAttack)) * std::exp (-rate * tRel);
                outEnvelopes[k][static_cast<std::size_t> (i)] = static_cast<float> (env);
            }
        }
    }
}

inline double bitcrusherQuantize (double x, double bitDepth) noexcept
{
    const double bd = std::clamp (bitDepth, 2.0, 16.0);
    const double levels = std::pow (2.0, bd - 1.0);
    const double twoPiL = kTwoPi * levels;
    const double tFade = std::clamp ((bd - 14.5) / 1.5, 0.0, 1.0);
    const double fade = 1.0 - tFade * tFade * (3.0 - 2.0 * tFade);
    const double q = std::clamp (x, -1.5, 1.5);
    return q - (std::sin (twoPiL * q) / twoPiL) * fade;
}

inline void bitcrusherSteppedWave (double bitDepth, double downsample, double jitter,
                                   double toneHz, double mix,
                                   int numPoints, float* outDry, float* outWet,
                                   double sampleRate = 48000.0) noexcept
{
    if (numPoints <= 0 || outDry == nullptr || outWet == nullptr)
        return;
    const double sr = std::max (sampleRate, 1.0);
    const double ds = std::clamp (downsample, 1.0, 40.0);
    const double jit = std::clamp (jitter, 0.0, 1.0);
    const double tone = std::clamp (toneHz, 800.0, std::min (18000.0, 0.46 * sr));
    const double m = std::clamp (mix, 0.0, 1.0);
    const double aTone = std::exp (-kTwoPi * tone / sr);

    double shPhase = 0.0;
    std::int64_t prevTick = 0;
    double held = 0.0;
    double lp = 0.0;
    const double cycles = 2.0;

    for (int i = 0; i < numPoints; ++i)
    {
        const double dry = std::sin (kTwoPi * cycles * static_cast<double> (i) / static_cast<double> (numPoints));
        if (i == 0)
        {
            held = dry;
        }
        else
        {
            const double u = std::fmod (static_cast<double> (i) * (13.37 / sr), 1.0);
            const double tri = 1.0 - 4.0 * std::abs (u - 0.5);
            const double inc = 1.0 / (ds * (1.0 + 0.45 * jit * tri));
            shPhase += inc;
            const auto tick = static_cast<std::int64_t> (std::floor (shPhase + 1e-9));
            if (tick > prevTick)
            {
                prevTick = tick;
                held = dry;
            }
        }
        const double yq = bitcrusherQuantize (held, bitDepth);
        lp = (1.0 - aTone) * yq + aTone * lp;
        outDry[i] = static_cast<float> (dry);
        outWet[i] = static_cast<float> ((1.0 - m) * dry + m * lp);
    }
}

inline double tremoloWarp (double phaseNorm, double symmetry) noexcept
{
    double u = phaseNorm - std::floor (phaseNorm);
    if (u < 0.0)
        u += 1.0;
    const double sym = std::clamp (symmetry, 0.15, 0.85);
    const double oneMSym = 1.0 - sym;
    return (oneMSym * u) / (oneMSym * u + sym * (1.0 - u));
}

inline double tremoloLfo (double phaseNorm, double shape, double symmetry) noexcept
{
    const double w = tremoloWarp (phaseNorm, symmetry);
    const double b = std::sin (kTwoPi * w);
    const double sh = std::clamp (shape, 0.0, 1.0);
    const double k = 14.0 * sh * sh;
    return (k < 1e-6) ? b : (std::tanh (k * b) / std::tanh (k));
}

inline double tremoloGain (double phaseNorm, double depth, double shape, double symmetry) noexcept
{
    const double d = std::clamp (depth, 0.0, 1.0);
    const double lfo = tremoloLfo (phaseNorm, shape, symmetry);
    return 1.0 - d * 0.5 * (1.0 - lfo);
}

inline std::array<double, 4> resonatorModeRatios (double character) noexcept
{
    constexpr std::array<double, 4> kStr {{ 1.0, 2.0, 3.0, 4.0 }};
    constexpr std::array<double, 4> kFmt {{ 1.0, 2.35, 3.85, 5.10 }};
    constexpr std::array<double, 4> kBll {{ 1.0, 2.756, 5.404, 8.933 }};
    const double c = std::clamp (character, 0.0, 1.0);
    const double w0 = std::clamp (1.0 - 2.0 * c, 0.0, 1.0);
    const double w2 = std::clamp (2.0 * c - 1.0, 0.0, 1.0);
    const double w1 = 1.0 - w0 - w2;
    std::array<double, 4> out {};
    for (std::size_t m = 0; m < 4; ++m)
        out[m] = std::exp (w0 * std::log (kStr[m]) + w1 * std::log (kFmt[m]) + w2 * std::log (kBll[m]));
    return out;
}

inline double resonatorModeQ (int modeIndex, double decay) noexcept
{
    const double dec = std::clamp (decay, 0.05, 0.96);
    const int m = std::clamp (modeIndex, 0, 3);
    return std::clamp ((2.5 * std::pow (12.8, dec)) / (1.0 + 0.12 * static_cast<double> (m)), 1.0, 32.0);
}

inline double resonatorMagnitudeDb (double rootHz, double character, double decay,
                                    double brightness, double stereoSpread, double mix,
                                    double sampleRate, double evalFreqHz, int channel = 0) noexcept
{
    constexpr std::array<double, 4> kSigns {{ -1.0, 1.0, -1.0, 1.0 }};
    const double sr = std::max (sampleRate, 1.0);
    const double maxFreq = 0.46 * sr;
    const double root = std::clamp (rootHz, 55.0, 880.0);
    const double br = std::clamp (brightness, 0.0, 1.0);
    const double sp = std::clamp (stereoSpread, 0.0, 1.0);
    const double mVal = std::clamp (mix, 0.0, 1.0);
    const double fEval = std::clamp (evalFreqHz, 1.0, 0.499 * sr);
    const double wEval = kTwoPi * fEval / sr;
    const std::complex<double> z1 (std::cos (wEval), -std::sin (wEval));
    const std::complex<double> z2 = z1 * z1;

    const auto ratios = resonatorModeRatios (character);
    std::array<double, 4> rawG {};
    double sumSq = 0.0;
    for (std::size_t m = 0; m < 4; ++m)
    {
        const double uM = static_cast<double> (m) / 3.0;
        rawG[m] = std::pow (10.0, ((br - 0.5) * 24.0 * uM - 3.0 * uM) / 20.0);
        sumSq += rawG[m] * rawG[m];
    }
    const double rmsG = std::sqrt (0.25 * sumSq + 1e-12);

    std::complex<double> hWet (0.0, 0.0);
    for (std::size_t m = 0; m < 4; ++m)
    {
        const double detuneSemi = 0.35 * sp * (0.25 + 0.25 * static_cast<double> (m));
        const double detuneMul = std::pow (2.0, (kSigns[m] * detuneSemi) / 12.0);
        const double fMode = std::clamp ((channel == 0) ? (root * ratios[m] * detuneMul)
                                                        : (root * ratios[m] / detuneMul),
                                         20.0, maxFreq);
        const double qMode = resonatorModeQ (static_cast<int> (m), decay);
        const double w0 = kTwoPi * fMode / sr;
        const double alpha = std::sin (w0) / (2.0 * qMode);
        const std::complex<double> num = alpha * (1.0 - z2);
        const std::complex<double> den = (1.0 + alpha) + (-2.0 * std::cos (w0)) * z1 + (1.0 - alpha) * z2;
        const double modeGain = 0.75 * rawG[m] / rmsG;
        const double panDelta = kSigns[m] * 0.45 * sp;
        const double weight = modeGain * ((channel == 0) ? (1.0 + panDelta) : (1.0 - panDelta));
        hWet += weight * (num / den);
    }

    const std::complex<double> hTotal = (1.0 - mVal) + mVal * hWet;
    const double magSq = std::norm (hTotal);
    return 10.0 * std::log10 (std::max (magSq, 1e-12));
}

struct ShifterLadderStem
{
    float freqLeftHz {};
    float freqRightHz {};
    float gainLeft {};
    float gainRight {};
};

inline void shifterHarmonicLadder (double fundamentalHz, double shiftHz, double stereoOffset,
                                   double feedback, double toneHz, double sampleRate,
                                   int maxSteps, ShifterLadderStem* outStems) noexcept
{
    if (maxSteps <= 0 || outStems == nullptr)
        return;
    const double sr = std::max (sampleRate, 1.0);
    const double sh = std::clamp (shiftHz, -500.0, 500.0);
    const double off = std::clamp (stereoOffset, -40.0, 40.0);
    const double fb = std::clamp (feedback, 0.0, 0.72);
    const double tone = std::clamp (toneHz, 1000.0, std::min (18000.0, 0.46 * sr));
    const double aTone = std::exp (-kTwoPi * tone / sr);

    auto lpGainAt = [&] (double fHz) noexcept -> double
    {
        const double fClamped = std::clamp (std::abs (fHz), 0.0, 0.499 * sr);
        const double w = kTwoPi * fClamped / sr;
        const std::complex<double> zInv (std::cos (w), -std::sin (w));
        return std::abs ((1.0 - aTone) / (1.0 - aTone * zInv));
    };

    const double fLShift = sh - 0.5 * off;
    const double fRShift = sh + 0.5 * off;
    double gL = 1.0;
    double gR = 1.0;

    for (int step = 0; step < maxSteps; ++step)
    {
        const double mult = static_cast<double> (step + 1);
        const double fL = fundamentalHz + mult * fLShift;
        const double fR = fundamentalHz + mult * fRShift;
        gL *= lpGainAt (fL);
        gR *= lpGainAt (fR);
        outStems[step].freqLeftHz = static_cast<float> (fL);
        outStems[step].freqRightHz = static_cast<float> (fR);
        outStems[step].gainLeft = static_cast<float> (gL);
        outStems[step].gainRight = static_cast<float> (gR);
        gL *= fb;
        gR *= fb;
    }
}
}
