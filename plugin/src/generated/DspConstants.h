#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace semantifx::dsp
{
inline constexpr std::size_t kHalfbandFirLength = 31;
inline constexpr std::size_t kHalfbandGroupDelay1x = 15;
inline constexpr double kReverbIrDurationSec = 4.65;
inline constexpr std::size_t kReverbBandCount = 8;
inline constexpr std::size_t kReverbEarlyReflectionCount = 12;

inline constexpr std::uint32_t kSeedReverbLeft = 305419896u;
inline constexpr std::uint32_t kSeedReverbRight = 2271560481u;
inline constexpr std::uint32_t kSeedSaturationHissLeft = 287454020u;
inline constexpr std::uint32_t kSeedSaturationHissRight = 19088743u;

inline constexpr std::array<double, 31> kHalfbandFir31 {{
    -0.00012585413067401439,
    0,
    0.001064443004703251,
    0,
    -0.0037722572307909439,
    0,
    0.0098035231462783763,
    0,
    -0.021590671475691606,
    0,
    0.043986471597961041,
    0,
    -0.093085237227565315,
    0,
    0.31371958231577923,
    0.5,
    0.31371958231577923,
    0,
    -0.093085237227565315,
    0,
    0.043986471597961041,
    0,
    -0.021590671475691606,
    0,
    0.0098035231462783763,
    0,
    -0.0037722572307909439,
    0,
    0.001064443004703251,
    0,
    -0.00012585413067401439,
}};

inline constexpr std::array<double, 7> kReverbOctaveEdgesHz {{
    125,
    250,
    500,
    1000,
    2000,
    4000,
    8000,
}};

struct EarlyReflectionSpec
{
    double delayNorm;
    double gain;
    double pan;
};

inline constexpr std::array<EarlyReflectionSpec, 12> kReverbEarlyReflections {{
    { 0.053435000000000003, 0.84999999999999998, -0.71999999999999997 },
    { 0.099237000000000006, 0.73950000000000005, 0.68000000000000005 },
    { 0.145038, 0.64336499999999996, -0.45000000000000001 },
    { 0.22137399999999999, 0.559728, 0.84999999999999998 },
    { 0.282443, 0.48696299999999998, -0.90000000000000002 },
    { 0.35877900000000001, 0.42365799999999998, 0.34999999999999998 },
    { 0.450382, 0.36858200000000002, -0.59999999999999998 },
    { 0.54198500000000005, 0.32066699999999998, 0.78000000000000003 },
    { 0.63358800000000004, 0.27898000000000001, -0.25 },
    { 0.74045799999999995, 0.24271300000000001, 0.55000000000000004 },
    { 0.862595, 0.21115999999999999, -0.81999999999999995 },
    { 1, 0.18370900000000001, 0.41999999999999998 },
}};

inline constexpr std::array<double, 4> kHilbertASq {{
    0.47940086558883999,
    0.87621849353931014,
    0.9765975895081993,
    0.99749925593554911,
}};

inline constexpr std::array<double, 4> kHilbertBSq {{
    0.16175849836770106,
    0.73302893234149047,
    0.94534970032911325,
    0.99059915668452925,
}};
}
