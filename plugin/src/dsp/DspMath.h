#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace semantifx::dsp
{
inline constexpr double kPi = 3.14159265358979323846264338327950288;
inline constexpr double kTwoPi = 6.28318530717958647692528676655900577;
inline constexpr double kButterworthQ = 0.70710678118654752440084436210484904;

inline std::size_t nextPow2 (std::size_t n) noexcept
{
    if (n <= 1)
        return 1;
    std::size_t p = 1;
    while (p < n)
        p <<= 1u;
    return p;
}

inline double xorshift32Uniform (std::uint32_t seed, std::uint32_t oneBasedIndex) noexcept
{
    std::uint32_t s = seed + oneBasedIndex * 0x9E3779B9u;
    if (s == 0u)
        s = 0x6D2B79F5u;
    for (int iter = 0; iter < 4; ++iter)
    {
        s ^= (s << 13u);
        s ^= (s >> 17u);
        s ^= (s << 5u);
    }
    return static_cast<double> (s) / 2147483648.0 - 1.0;
}

inline double xorshift32GaussianClt12 (std::uint32_t seed, std::uint32_t oneBasedIndex) noexcept
{
    std::uint32_t s = seed + oneBasedIndex * 0x9E3779B9u;
    if (s == 0u)
        s = 0x6D2B79F5u;
    for (int iter = 0; iter < 3; ++iter)
    {
        s ^= (s << 13u);
        s ^= (s >> 17u);
        s ^= (s << 5u);
    }
    double acc = 0.0;
    for (int iter = 0; iter < 12; ++iter)
    {
        s ^= (s << 13u);
        s ^= (s >> 17u);
        s ^= (s << 5u);
        acc += static_cast<double> (s) / 4294967296.0;
    }
    return acc - 6.0;
}

struct Lagrange4
{
    double l0 {};
    double l1 {};
    double l2 {};
    double l3 {};
};

inline Lagrange4 lagrange4Weights (double mu) noexcept
{
    const double m1 = mu - 1.0;
    const double m2 = mu - 2.0;
    const double m3 = mu - 3.0;
    return {
        -(m1 * m2 * m3) / 6.0,
        (mu * m2 * m3) / 2.0,
        -(mu * m1 * m3) / 2.0,
        (mu * m1 * m2) / 6.0
    };
}

inline double smoothingAlpha (double sampleRate, double timeConstantSeconds) noexcept
{
    const double sr = std::max (sampleRate, 1.0);
    const double tc = std::max (timeConstantSeconds, 1e-6);
    return 1.0 - std::exp (-1.0 / (sr * tc));
}

template <std::size_t N>
bool smoothStep (std::array<float, N>& current,
                 const std::array<float, N>& target,
                 double alpha) noexcept
{
    bool changed = false;
    for (std::size_t i = 0; i < N; ++i)
    {
        const double diff = static_cast<double> (target[i]) - static_cast<double> (current[i]);
        if (std::abs (diff) <= 1e-7)
        {
            if (current[i] != target[i])
            {
                current[i] = target[i];
                changed = true;
            }
        }
        else
        {
            current[i] = static_cast<float> (static_cast<double> (current[i]) + alpha * diff);
            changed = true;
        }
    }
    return changed;
}

template <std::size_t N>
bool needsSmoothing (const std::array<float, N>& current,
                     const std::array<float, N>& target) noexcept
{
    for (std::size_t i = 0; i < N; ++i)
        if (current[i] != target[i])
            return true;
    return false;
}
}
