#pragma once

#include "DspMath.h"

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace semantifx::dsp
{
class Radix2Fft
{
public:
    Radix2Fft() = default;

    explicit Radix2Fft (std::size_t size)
    {
        prepare (size);
    }

    void prepare (std::size_t size)
    {
        fftSize = nextPow2 (size);
        log2Size = 0;
        for (std::size_t s = fftSize; s > 1; s >>= 1u)
            ++log2Size;

        bitRev.resize (fftSize);
        for (std::size_t i = 0; i < fftSize; ++i)
        {
            std::size_t r = 0;
            std::size_t x = i;
            for (std::size_t b = 0; b < log2Size; ++b)
            {
                r = (r << 1u) | (x & 1u);
                x >>= 1u;
            }
            bitRev[i] = r;
        }

        twiddlesFwd.resize (fftSize / 2);
        twiddlesInv.resize (fftSize / 2);
        for (std::size_t k = 0; k < fftSize / 2; ++k)
        {
            const double angle = -kTwoPi * static_cast<double> (k) / static_cast<double> (fftSize);
            const double c = std::cos (angle);
            const double s = std::sin (angle);
            twiddlesFwd[k] = { c, s };
            twiddlesInv[k] = { c, -s };
        }
    }

    std::size_t size() const noexcept { return fftSize; }

    void transform (std::complex<double>* data, bool inverse) const noexcept
    {
        if (fftSize <= 1)
            return;

        for (std::size_t i = 0; i < fftSize; ++i)
        {
            const std::size_t j = bitRev[i];
            if (i < j)
                std::swap (data[i], data[j]);
        }

        const auto& twiddles = inverse ? twiddlesInv : twiddlesFwd;
        for (std::size_t len = 2; len <= fftSize; len <<= 1u)
        {
            const std::size_t half = len >> 1u;
            const std::size_t step = fftSize / len;
            for (std::size_t i = 0; i < fftSize; i += len)
            {
                for (std::size_t j = 0; j < half; ++j)
                {
                    const auto u = data[i + j];
                    const auto v = data[i + j + half] * twiddles[j * step];
                    data[i + j] = u + v;
                    data[i + j + half] = u - v;
                }
            }
        }

        if (inverse)
        {
            const double invN = 1.0 / static_cast<double> (fftSize);
            for (std::size_t i = 0; i < fftSize; ++i)
                data[i] *= invN;
        }
    }

    void rfft (const double* realInput, std::complex<double>* outBins,
               std::vector<std::complex<double>>& scratch) const noexcept
    {
        for (std::size_t i = 0; i < fftSize; ++i)
            scratch[i] = { realInput[i], 0.0 };
        transform (scratch.data(), false);
        const std::size_t halfPlusOne = fftSize / 2 + 1;
        for (std::size_t k = 0; k < halfPlusOne; ++k)
            outBins[k] = scratch[k];
    }

    void irfft (const std::complex<double>* inBins, double* realOutput,
                std::vector<std::complex<double>>& scratch) const noexcept
    {
        const std::size_t half = fftSize / 2;
        scratch[0] = { inBins[0].real(), 0.0 };
        scratch[half] = { inBins[half].real(), 0.0 };
        for (std::size_t k = 1; k < half; ++k)
        {
            scratch[k] = inBins[k];
            scratch[fftSize - k] = std::conj (inBins[k]);
        }
        transform (scratch.data(), true);
        for (std::size_t i = 0; i < fftSize; ++i)
            realOutput[i] = scratch[i].real();
    }

private:
    std::size_t fftSize {};
    std::size_t log2Size {};
    std::vector<std::size_t> bitRev;
    std::vector<std::complex<double>> twiddlesFwd;
    std::vector<std::complex<double>> twiddlesInv;
};

class BluesteinFft
{
public:
    explicit BluesteinFft (std::size_t length)
        : n (length),
          m (nextPow2 (length > 0 ? 2 * length - 1 : 1)),
          radix (m),
          chirp (n),
          kernelSpec (m, { 0.0, 0.0 })
    {
        const std::uint64_t twoN = 2ull * static_cast<std::uint64_t> (n);
        for (std::size_t k = 0; k < n; ++k)
        {
            const std::uint64_t k2 = (static_cast<std::uint64_t> (k)
                                      * static_cast<std::uint64_t> (k)) % twoN;
            const double angle = -kPi * static_cast<double> (k2) / static_cast<double> (n);
            chirp[k] = { std::cos (angle), std::sin (angle) };
        }

        kernelSpec[0] = { 1.0, 0.0 };
        for (std::size_t k = 1; k < n; ++k)
        {
            const auto conjChirp = std::conj (chirp[k]);
            kernelSpec[k] = conjChirp;
            kernelSpec[m - k] = conjChirp;
        }
        radix.transform (kernelSpec.data(), false);
    }

    void rfft (const double* realInput, std::complex<double>* outHalfSpec) const
    {
        std::vector<std::complex<double>> buf (m, { 0.0, 0.0 });
        for (std::size_t i = 0; i < n; ++i)
            buf[i] = realInput[i] * chirp[i];

        radix.transform (buf.data(), false);
        for (std::size_t i = 0; i < m; ++i)
            buf[i] *= kernelSpec[i];
        radix.transform (buf.data(), true);

        const std::size_t halfPlusOne = n / 2 + 1;
        for (std::size_t k = 0; k < halfPlusOne; ++k)
            outHalfSpec[k] = buf[k] * chirp[k];
    }

    void irfft (const std::complex<double>* inHalfSpec, double* realOutput) const
    {
        std::vector<std::complex<double>> buf (m, { 0.0, 0.0 });
        const std::size_t halfPlusOne = n / 2 + 1;
        for (std::size_t k = 0; k < halfPlusOne; ++k)
            buf[k] = std::conj (inHalfSpec[k]) * chirp[k];

        const std::size_t mirrorEnd = (n + 1) / 2;
        for (std::size_t k = 1; k < mirrorEnd; ++k)
            buf[n - k] = inHalfSpec[k] * chirp[n - k];

        radix.transform (buf.data(), false);
        for (std::size_t i = 0; i < m; ++i)
            buf[i] *= kernelSpec[i];
        radix.transform (buf.data(), true);

        const double invN = 1.0 / static_cast<double> (n);
        for (std::size_t i = 0; i < n; ++i)
            realOutput[i] = (buf[i] * chirp[i]).real() * invN;
    }

private:
    std::size_t n {};
    std::size_t m {};
    Radix2Fft radix;
    std::vector<std::complex<double>> chirp;
    std::vector<std::complex<double>> kernelSpec;
};
}
