#include "SlotPool.h"
#include "engine/ChainEngine.h"
#include "engine/MiniJson.h"
#include "generated/EffectParameters.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
constexpr double kRmsGateDb = -50.0;
constexpr double kSilenceFloorLinear = 3.1622776601683795e-5;
constexpr double kPeakErrorGateDb = -40.0;
constexpr std::array<int, 6> kUnevenBlocks {{ 13, 64, 127, 256, 513, 1024 }};

std::string readTextFile (const std::string& path)
{
    std::ifstream in (path);
    if (! in)
        throw std::runtime_error ("Could not open file: " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::vector<float> readF32 (const std::string& path, std::size_t expectedFloats)
{
    std::ifstream in (path, std::ios::binary);
    if (! in)
        throw std::runtime_error ("Could not open binary file: " + path);
    std::vector<float> data (expectedFloats);
    in.read (reinterpret_cast<char*> (data.data()),
             static_cast<std::streamsize> (expectedFloats * sizeof (float)));
    if (! in)
        throw std::runtime_error ("Short read on: " + path);
    return data;
}

struct ParityMetrics
{
    double relRmsDb { -200.0 };
    double relPeakDb { -200.0 };
    double maxAbsDiff { 0.0 };
    double refPeak { 0.0 };
};

ParityMetrics measureStereo (const std::vector<float>& actual,
                             const std::vector<float>& expected,
                             std::size_t length)
{
    ParityMetrics worst;
    for (std::size_t ch = 0; ch < 2; ++ch)
    {
        double errSq = 0.0;
        double refSq = 0.0;
        double chMaxDiff = 0.0;
        double chRefPeak = 0.0;
        const std::size_t base = ch * length;
        for (std::size_t i = 0; i < length; ++i)
        {
            const double a = static_cast<double> (actual[base + i]);
            const double e = static_cast<double> (expected[base + i]);
            if (! std::isfinite (a))
                throw std::runtime_error ("Non-finite sample produced by C++ DSP");
            const double d = std::abs (a - e);
            errSq += d * d;
            refSq += e * e;
            chMaxDiff = std::max (chMaxDiff, d);
            chRefPeak = std::max (chRefPeak, std::abs (e));
        }

        const double errRms = std::sqrt (errSq / static_cast<double> (length));
        const double refRms = std::sqrt (refSq / static_cast<double> (length));

        double rmsDb = -200.0;
        if (refRms < kSilenceFloorLinear)
            rmsDb = (errRms <= 1e-12) ? -200.0 : 20.0 * std::log10 (errRms);
        else
            rmsDb = (errRms <= 1e-12) ? -200.0 : 20.0 * std::log10 (errRms / refRms);

        double peakDb = -200.0;
        if (chRefPeak < kSilenceFloorLinear)
            peakDb = (chMaxDiff <= 1e-12) ? -200.0 : 20.0 * std::log10 (chMaxDiff);
        else
            peakDb = (chMaxDiff <= 1e-12) ? -200.0 : 20.0 * std::log10 (chMaxDiff / chRefPeak);

        worst.relRmsDb = std::max (worst.relRmsDb, rmsDb);
        worst.relPeakDb = std::max (worst.relPeakDb, peakDb);
        worst.maxAbsDiff = std::max (worst.maxAbsDiff, chMaxDiff);
        worst.refPeak = std::max (worst.refPeak, chRefPeak);
    }
    return worst;
}
}

int main (int argc, char** argv)
{
    if (argc < 2)
    {
        std::cerr << "usage: semantifx_parity_v2_tests <fixtures_dir>\n";
        return 2;
    }

    const std::string fixturesDir = argv[1];
    const auto manifest = semantifx::json::parse (readTextFile (fixturesDir + "/manifest.json"));
    const auto& cases = manifest.at ("cases").asArray();

    std::map<std::pair<std::string, int>, ParityMetrics> summary;
    int failures = 0;

    for (std::size_t caseIdx = 0; caseIdx < cases.size(); ++caseIdx)
    {
        const auto& entry = cases[caseIdx];
        const std::string caseName = entry.at ("case_name").asString();
        const std::string effectType = entry.at ("effect_type").asString();
        const int sr = static_cast<int> (std::llround (entry.at ("sample_rate").asNumber()));
        const auto length = static_cast<std::size_t> (std::llround (entry.at ("length").asNumber()));
        const float amount = static_cast<float> (entry.at ("amount").asNumber());
        const std::string inputFile = fixturesDir + "/" + entry.at ("input_file").asString();
        const std::string expectedFile = fixturesDir + "/" + entry.at ("expected_file").asString();

        std::vector<float> audio = readF32 (inputFile, 2u * length);
        const std::vector<float> expected = readF32 (expectedFile, 2u * length);

        semantifx::engine::ChainEngine engine;
        engine.setConstantLatencyEnabled (false);
        engine.setLimiterEnabled (false);
        engine.setAmount (amount);

        semantifx::slots::Composition comp;
        std::array<int, semantifx::slots::kEffectTypeCount> nextOrdinal {};
        nextOrdinal.fill (1);

        const auto& chainArr = entry.at ("chain").asArray();
        for (const auto& item : chainArr)
        {
            const std::string typeName = item.at ("effect_type").asString();
            const int typeIndex = semantifx::slots::findEffectTypeIndex (typeName);
            if (typeIndex < 0)
                throw std::runtime_error ("Unknown effect type in fixture: " + typeName);
            const int ord = nextOrdinal[static_cast<std::size_t> (typeIndex)]++;
            const semantifx::slots::Slot slot { typeIndex, ord };
            const int slotIdx = semantifx::slots::slotIndex (slot);
            comp.items.push_back (slot);

            const auto& typeSpec = semantifx::protocol::effectTypes[static_cast<std::size_t> (typeIndex)];
            const auto& paramsObj = item.at ("parameters").asObject();
            std::array<float, 18> values {};
            for (std::size_t p = 0; p < typeSpec.parameterCount; ++p)
            {
                const auto& pSpec = semantifx::protocol::parameters[typeSpec.firstParameter + p];
                auto it = paramsObj.find (pSpec.name);
                values[p] = (it != paramsObj.end())
                    ? static_cast<float> (it->second.asNumber())
                    : pSpec.defaultValue;
            }
            engine.setSlotRawParameters (slotIdx, values.data());
        }

        engine.setComposition (comp);
        engine.prepare (static_cast<double> (sr), 1024);
        engine.snapAll();
        engine.rebuildDirtyReverbs();

        std::size_t offset = 0;
        std::size_t blockIdx = caseIdx % kUnevenBlocks.size();
        while (offset < length)
        {
            const std::size_t blockLen = std::min<std::size_t> (
                static_cast<std::size_t> (kUnevenBlocks[blockIdx % kUnevenBlocks.size()]),
                length - offset);
            std::array<float*, 2> ptrs {
                audio.data() + offset,
                audio.data() + length + offset
            };
            engine.process (ptrs.data(), 2, static_cast<int> (blockLen));
            offset += blockLen;
            ++blockIdx;
        }

        const auto metrics = measureStereo (audio, expected, length);
        auto& agg = summary[{ effectType, sr }];
        agg.relRmsDb = std::max (agg.relRmsDb, metrics.relRmsDb);
        agg.relPeakDb = std::max (agg.relPeakDb, metrics.relPeakDb);
        agg.maxAbsDiff = std::max (agg.maxAbsDiff, metrics.maxAbsDiff);

        const bool silenceCase = metrics.refPeak < kSilenceFloorLinear;
        const bool rmsFailed = silenceCase ? (metrics.relRmsDb > -90.0) : (metrics.relRmsDb > kRmsGateDb);
        const bool peakFailed = silenceCase ? (metrics.maxAbsDiff > kSilenceFloorLinear) : (metrics.relPeakDb > kPeakErrorGateDb);

        if (rmsFailed || peakFailed)
        {
            ++failures;
            std::fprintf (stderr,
                          "FAIL %-34s sr=%d relRms=%.2f dB relPeak=%.2f dB maxDiff=%.6g\n",
                          caseName.c_str(), sr, metrics.relRmsDb, metrics.relPeakDb, metrics.maxAbsDiff);
        }
    }

    std::printf ("SemantiFX v2 C++ vs Python Parity Summary (%zu cases, uneven host blocks):\n",
                 cases.size());
    std::printf ("%-14s %8s %14s %14s %14s\n", "Effect", "Rate", "Worst RMS dB", "Worst Peak dB", "Max Abs Diff");
    for (const auto& [key, m] : summary)
    {
        std::printf ("%-14s %8d %11.2f dB %11.2f dB %14.6g\n",
                     key.first.c_str(), key.second, m.relRmsDb, m.relPeakDb, m.maxAbsDiff);
    }

    if (failures > 0)
    {
        std::fprintf (stderr, "FAILED %d parity case(s)\n", failures);
        return 1;
    }
    std::printf ("ALL %zu PARITY CASES PASSED (< %.1f dB RMS gate)\n", cases.size(), kRmsGateDb);
    return 0;
}
