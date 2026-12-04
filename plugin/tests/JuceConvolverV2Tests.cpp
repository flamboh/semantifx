#include "JuceConvolver.h"
#include "dsp/ReverbEffect.h"

#include <juce_dsp/juce_dsp.h>

#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <iostream>
#include <thread>
#include <vector>

int main()
{
    constexpr double sr = 48000.0;
    constexpr int blockSize = 512;
    constexpr int totalSamples = 24000;

    juce::dsp::ConvolutionMessageQueue queue { 16 };
    semantifx::dsp::ReverbEffect juceReverb (std::make_unique<semantifx::dsp::JuceConvolver> (queue));
    semantifx::dsp::ReverbEffect fftReverb;

    const std::array<float, 6> params {{ 24.0f, 0.7f, 2.0f, 0.35f, 0.85f, 0.6f }};
    juceReverb.setTargets (params.data());
    fftReverb.setTargets (params.data());
    juceReverb.prepare (sr, blockSize);
    fftReverb.prepare (sr, blockSize);
    juceReverb.snapSmoothers();
    fftReverb.snapSmoothers();
    juceReverb.rebuildImpulseResponse();
    fftReverb.rebuildImpulseResponse();

    std::vector<float> warmL (blockSize, 0.0f), warmR (blockSize, 0.0f);
    std::array<float*, 2> warmPtrs { warmL.data(), warmR.data() };
    juceReverb.process (warmPtrs.data(), 2, blockSize);
    std::this_thread::sleep_for (std::chrono::milliseconds (250));
    juceReverb.process (warmPtrs.data(), 2, blockSize);
    juceReverb.reset();

    std::vector<float> lJuce (totalSamples, 0.0f), rJuce (totalSamples, 0.0f);
    for (int i = 0; i < totalSamples; ++i)
    {
        const double t = static_cast<double> (i) / sr;
        const float env = static_cast<float> (std::exp (-6.0 * t));
        lJuce[static_cast<std::size_t> (i)] = env * static_cast<float> (0.4 * std::sin (2.0 * 3.14159265358979323846 * 330.0 * t));
        rJuce[static_cast<std::size_t> (i)] = env * static_cast<float> (0.4 * std::sin (2.0 * 3.14159265358979323846 * 495.0 * t));
    }
    std::vector<float> lFft = lJuce;
    std::vector<float> rFft = rJuce;

    for (int off = 0; off < totalSamples; off += blockSize)
    {
        const int n = std::min (blockSize, totalSamples - off);
        std::array<float*, 2> pJ { lJuce.data() + off, rJuce.data() + off };
        std::array<float*, 2> pF { lFft.data() + off, rFft.data() + off };
        juceReverb.process (pJ.data(), 2, n);
        fftReverb.process (pF.data(), 2, n);
    }

    double errSq = 0.0;
    double refSq = 0.0;
    for (int i = 0; i < totalSamples; ++i)
    {
        const double dL = static_cast<double> (lJuce[static_cast<std::size_t> (i)]) - static_cast<double> (lFft[static_cast<std::size_t> (i)]);
        const double dR = static_cast<double> (rJuce[static_cast<std::size_t> (i)]) - static_cast<double> (rFft[static_cast<std::size_t> (i)]);
        errSq += dL * dL + dR * dR;
        refSq += static_cast<double> (lFft[static_cast<std::size_t> (i)]) * static_cast<double> (lFft[static_cast<std::size_t> (i)])
               + static_cast<double> (rFft[static_cast<std::size_t> (i)]) * static_cast<double> (rFft[static_cast<std::size_t> (i)]);
    }
    const double relDb = 20.0 * std::log10 (std::sqrt (errSq / std::max (refSq, 1e-12)));
    std::cout << "JuceConvolver vs PartitionedFftConvolver relRMS: " << relDb << " dB\n";
    assert (relDb < -60.0);
    return 0;
}
