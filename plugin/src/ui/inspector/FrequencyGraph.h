#pragma once

#include "EffectView.h"

#include <juce_dsp/juce_dsp.h>

#include <array>
#include <functional>
#include <vector>

namespace semantifx::ui
{
class SpectrumAnalyzer final
{
public:
    static constexpr int kOrder = 12;
    static constexpr int kSize = 1 << kOrder;
    static constexpr int kPoints = 160;

    SpectrumAnalyzer();

    void push (const float* samples, int count) noexcept;
    void process (double sampleRate, double dtSeconds);
    void reset() noexcept;
    bool hasData() const noexcept { return seenData; }
    const std::array<float, kPoints>& levelsDb() const noexcept { return display; }
    static double pointFrequency (int index) noexcept;

private:
    juce::dsp::FFT fft { kOrder };
    juce::dsp::WindowingFunction<float> window { static_cast<std::size_t> (kSize),
                                                 juce::dsp::WindowingFunction<float>::hann, false };
    std::array<float, kSize> ring {};
    std::array<float, 2 * kSize> work {};
    std::array<float, kPoints> display {};
    int writePos { 0 };
    int freshSamples { 0 };
    bool seenData { false };
};

class FrequencyGraph : public EffectView
{
public:
    FrequencyGraph (UiContext& context, int effectTypeIndex);

    void liveTick (double dtSeconds) override;
    void slotChanged() override;

protected:
    static constexpr double kMinHz = 20.0;
    static constexpr double kMaxHz = 20000.0;

    juce::Rectangle<float> plotArea() const noexcept;
    float xForHz (double hz) const noexcept;
    double hzForX (float x) const noexcept;
    float yForDb (double db) const noexcept;
    double dbForY (float y) const noexcept;
    void setDbRange (double minDb, double maxDb) noexcept;
    double getDbMin() const noexcept { return dbMin; }
    double getDbMax() const noexcept { return dbMax; }

    void paintBackdrop (juce::Graphics& g) const;
    void paintSpectrum (juce::Graphics& g) const;
    juce::Path buildCurve (const std::function<double (double)>& magnitudeDb, int points = 280) const;
    juce::Path closeToBaseline (const juce::Path& curve, float baselineY) const;
    juce::Path regionBetween (const std::function<double (double)>& upper, const std::function<double (double)>& lower,
                              double fromHz, double toHz, int points = 160) const;

    SpectrumAnalyzer preAnalyzer;
    SpectrumAnalyzer postAnalyzer;

private:
    double dbMin { -12.0 };
    double dbMax { 12.0 };
    std::vector<float> pullBuffer;
};
}
