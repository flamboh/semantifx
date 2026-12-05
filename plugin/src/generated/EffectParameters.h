#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace semantifx::protocol
{
enum class MorphCurve : std::uint8_t
{
    None = 0,
    Linear = 1,
    Log = 2,
};

struct ParameterSpec
{
    const char* name;
    const char* unit;
    const char* displayName;
    float minimum;
    float maximum;
    float defaultValue;
    float neutralValue;
    float step;
    bool logarithmic;
    MorphCurve morph;
    bool clapOptimizable;
};

struct EffectTypeSpec
{
    const char* name;
    std::size_t firstParameter;
    std::size_t parameterCount;
    const char* description;
};

struct SlotSpec
{
    std::size_t slotIndex;
    std::size_t effectTypeIndex;
    std::size_t instanceIndex;
    const char* instanceId;
};

inline constexpr std::size_t kEffectTypeCount = 11;
inline constexpr std::size_t kMaxInstancesPerType = 2;
inline constexpr std::size_t kSlotCount = 22;
inline constexpr std::size_t kTotalParameterCount = 75;

inline constexpr std::array<ParameterSpec, 75> parameters {{
    { "hpf_freq_hz", "Hz", "High-Pass Frequency", 20.0f, 4000.0f, 20.0f, 20.0f, 0.0f, true, MorphCurve::Log, true },
    { "hpf_q", "ratio", "High-Pass Q", 0.5f, 4.0f, 0.7071f, 0.7071f, 0.0f, true, MorphCurve::Log, true },
    { "lpf_freq_hz", "Hz", "Low-Pass Frequency", 300.0f, 20000.0f, 20000.0f, 20000.0f, 0.0f, true, MorphCurve::Log, true },
    { "lpf_q", "ratio", "Low-Pass Q", 0.5f, 4.0f, 0.7071f, 0.7071f, 0.0f, true, MorphCurve::Log, true },
    { "low_shelf_gain_db", "dB", "Low Shelf Gain", -18.0f, 18.0f, 0.0f, 0.0f, 0.1f, false, MorphCurve::Linear, true },
    { "low_shelf_cutoff_freq", "Hz", "Low Shelf Frequency", 20.0f, 1000.0f, 120.0f, 120.0f, 0.0f, true, MorphCurve::None, true },
    { "low_shelf_q_factor", "ratio", "Low Shelf Q", 0.4f, 2.0f, 0.7071f, 0.7071f, 0.0f, true, MorphCurve::None, true },
    { "band0_gain_db", "dB", "Low Mid Gain", -18.0f, 18.0f, 0.0f, 0.0f, 0.1f, false, MorphCurve::Linear, true },
    { "band0_cutoff_freq", "Hz", "Low Mid Frequency", 60.0f, 1500.0f, 300.0f, 300.0f, 0.0f, true, MorphCurve::None, true },
    { "band0_q_factor", "ratio", "Low Mid Q", 0.4f, 6.0f, 1.0f, 1.0f, 0.0f, true, MorphCurve::None, true },
    { "band1_gain_db", "dB", "Mid Gain", -18.0f, 18.0f, 0.0f, 0.0f, 0.1f, false, MorphCurve::Linear, true },
    { "band1_cutoff_freq", "Hz", "Mid Frequency", 250.0f, 4000.0f, 1000.0f, 1000.0f, 0.0f, true, MorphCurve::None, true },
    { "band1_q_factor", "ratio", "Mid Q", 0.4f, 6.0f, 1.0f, 1.0f, 0.0f, true, MorphCurve::None, true },
    { "band2_gain_db", "dB", "Presence Gain", -18.0f, 18.0f, 0.0f, 0.0f, 0.1f, false, MorphCurve::Linear, true },
    { "band2_cutoff_freq", "Hz", "Presence Frequency", 1000.0f, 8000.0f, 3000.0f, 3000.0f, 0.0f, true, MorphCurve::None, true },
    { "band2_q_factor", "ratio", "Presence Q", 0.4f, 6.0f, 1.0f, 1.0f, 0.0f, true, MorphCurve::None, true },
    { "band3_gain_db", "dB", "Brilliance Gain", -18.0f, 18.0f, 0.0f, 0.0f, 0.1f, false, MorphCurve::Linear, true },
    { "band3_cutoff_freq", "Hz", "Brilliance Frequency", 3000.0f, 16000.0f, 7000.0f, 7000.0f, 0.0f, true, MorphCurve::None, true },
    { "band3_q_factor", "ratio", "Brilliance Q", 0.4f, 6.0f, 1.0f, 1.0f, 0.0f, true, MorphCurve::None, true },
    { "high_shelf_gain_db", "dB", "High Shelf Gain", -18.0f, 18.0f, 0.0f, 0.0f, 0.1f, false, MorphCurve::Linear, true },
    { "high_shelf_cutoff_freq", "Hz", "High Shelf Frequency", 2000.0f, 18000.0f, 10000.0f, 10000.0f, 0.0f, true, MorphCurve::None, true },
    { "high_shelf_q_factor", "ratio", "High Shelf Q", 0.4f, 2.0f, 0.7071f, 0.7071f, 0.0f, true, MorphCurve::None, true },
    { "drive_db", "dB", "Drive", 0.0f, 36.0f, 12.0f, 0.0f, 0.1f, false, MorphCurve::Linear, true },
    { "topology", "ratio", "Topology", 0.0f, 1.0f, 0.35f, 0.35f, 0.001f, false, MorphCurve::None, true },
    { "asymmetry", "ratio", "Asymmetry", -0.4f, 0.4f, 0.0f, 0.0f, 0.001f, false, MorphCurve::Linear, true },
    { "tone_hz", "Hz", "Tone", 800.0f, 18000.0f, 12000.0f, 18000.0f, 0.0f, true, MorphCurve::Log, true },
    { "grit", "ratio", "Grit", 0.0f, 1.0f, 0.0f, 0.0f, 0.001f, false, MorphCurve::Linear, true },
    { "hiss", "ratio", "Hiss", 0.0f, 1.0f, 0.0f, 0.0f, 0.001f, false, MorphCurve::Linear, true },
    { "mix", "ratio", "Mix", 0.0f, 1.0f, 0.7f, 0.0f, 0.001f, false, MorphCurve::Linear, true },
    { "threshold_db", "dB", "Threshold", -48.0f, 0.0f, -18.0f, 0.0f, 0.1f, false, MorphCurve::Linear, true },
    { "ratio", "ratio", "Ratio", 1.0f, 20.0f, 4.0f, 1.0f, 0.01f, true, MorphCurve::Log, true },
    { "attack_ms", "ms", "Attack", 1.0f, 100.0f, 15.0f, 15.0f, 0.1f, true, MorphCurve::None, false },
    { "release_ms", "ms", "Release", 20.0f, 800.0f, 120.0f, 120.0f, 0.1f, true, MorphCurve::None, false },
    { "knee_db", "dB", "Knee", 1.0f, 12.0f, 6.0f, 6.0f, 0.1f, false, MorphCurve::None, true },
    { "makeup_db", "dB", "Makeup Gain", -6.0f, 18.0f, 0.0f, 0.0f, 0.1f, false, MorphCurve::Linear, false },
    { "mix", "ratio", "Mix", 0.0f, 1.0f, 1.0f, 0.0f, 0.001f, false, MorphCurve::Linear, true },
    { "base_delay_ms", "ms", "Base Delay", 1.0f, 18.0f, 10.0f, 10.0f, 0.01f, true, MorphCurve::None, false },
    { "rate_hz", "Hz", "Rate", 0.15f, 6.0f, 0.8f, 0.8f, 0.01f, true, MorphCurve::None, false },
    { "depth_cents", "cents", "Depth", 0.0f, 45.0f, 14.0f, 0.0f, 0.1f, false, MorphCurve::Linear, true },
    { "drift", "ratio", "Tape Drift", 0.0f, 1.0f, 0.25f, 0.0f, 0.001f, false, MorphCurve::Linear, true },
    { "stereo_phase", "ratio", "Stereo Phase", 0.0f, 1.0f, 0.5f, 0.0f, 0.001f, false, MorphCurve::Linear, true },
    { "mix", "ratio", "Mix", 0.0f, 1.0f, 0.45f, 0.0f, 0.001f, false, MorphCurve::Linear, true },
    { "time_ms", "ms", "Delay Time", 35.0f, 750.0f, 280.0f, 280.0f, 0.1f, true, MorphCurve::None, false },
    { "feedback", "ratio", "Feedback", 0.0f, 0.82f, 0.35f, 0.0f, 0.001f, false, MorphCurve::Linear, true },
    { "ping_pong", "ratio", "Ping-Pong", 0.0f, 1.0f, 0.4f, 0.0f, 0.001f, false, MorphCurve::Linear, true },
    { "damping_hz", "Hz", "Feedback Damping", 800.0f, 16000.0f, 4500.0f, 16000.0f, 0.0f, true, MorphCurve::Log, true },
    { "highpass_hz", "Hz", "Feedback High-Pass", 60.0f, 1500.0f, 180.0f, 60.0f, 0.0f, true, MorphCurve::Log, true },
    { "mix", "ratio", "Mix", 0.0f, 1.0f, 0.3f, 0.0f, 0.001f, false, MorphCurve::Linear, true },
    { "predelay_ms", "ms", "Pre-Delay", 0.0f, 120.0f, 18.0f, 18.0f, 0.1f, false, MorphCurve::None, false },
    { "size", "ratio", "Room Size", 0.1f, 1.0f, 0.55f, 0.55f, 0.001f, false, MorphCurve::None, true },
    { "decay_s", "s", "Decay Time", 0.2f, 4.5f, 1.6f, 1.6f, 0.01f, true, MorphCurve::None, true },
    { "damping", "ratio", "High Damping", 0.0f, 1.0f, 0.4f, 0.4f, 0.001f, false, MorphCurve::None, true },
    { "width", "ratio", "Stereo Width", 0.0f, 1.0f, 0.85f, 0.85f, 0.001f, false, MorphCurve::None, true },
    { "mix", "ratio", "Mix", 0.0f, 1.0f, 0.3f, 0.0f, 0.001f, false, MorphCurve::Linear, true },
    { "bit_depth", "bits", "Bit Depth", 2.0f, 16.0f, 8.0f, 16.0f, 0.01f, false, MorphCurve::Linear, true },
    { "downsample", "x", "Downsample", 1.0f, 40.0f, 6.0f, 1.0f, 0.01f, true, MorphCurve::Log, true },
    { "jitter", "ratio", "Clock Jitter", 0.0f, 1.0f, 0.15f, 0.0f, 0.001f, false, MorphCurve::Linear, true },
    { "tone_hz", "Hz", "Tone", 800.0f, 18000.0f, 9000.0f, 18000.0f, 1.0f, true, MorphCurve::Log, true },
    { "mix", "ratio", "Mix", 0.0f, 1.0f, 0.75f, 0.0f, 0.001f, false, MorphCurve::Linear, true },
    { "rate_hz", "Hz", "Rate", 0.25f, 18.0f, 4.0f, 4.0f, 0.01f, true, MorphCurve::None, true },
    { "depth", "ratio", "Depth", 0.0f, 1.0f, 0.65f, 0.0f, 0.001f, false, MorphCurve::Linear, true },
    { "shape", "ratio", "Shape", 0.0f, 1.0f, 0.35f, 0.0f, 0.001f, false, MorphCurve::Linear, true },
    { "stereo_phase", "deg", "Stereo Phase", 0.0f, 180.0f, 90.0f, 0.0f, 0.1f, false, MorphCurve::Linear, true },
    { "symmetry", "ratio", "Symmetry", 0.15f, 0.85f, 0.5f, 0.5f, 0.001f, false, MorphCurve::None, true },
    { "root_hz", "Hz", "Root", 55.0f, 880.0f, 220.0f, 220.0f, 0.1f, true, MorphCurve::None, true },
    { "character", "ratio", "Character", 0.0f, 1.0f, 0.4f, 0.0f, 0.001f, false, MorphCurve::Linear, true },
    { "decay", "ratio", "Decay", 0.05f, 0.96f, 0.65f, 0.05f, 0.001f, false, MorphCurve::Linear, true },
    { "brightness", "ratio", "Brightness", 0.0f, 1.0f, 0.55f, 0.5f, 0.001f, false, MorphCurve::Linear, true },
    { "stereo_spread", "ratio", "Stereo Spread", 0.0f, 1.0f, 0.45f, 0.0f, 0.001f, false, MorphCurve::Linear, true },
    { "mix", "ratio", "Mix", 0.0f, 1.0f, 0.55f, 0.0f, 0.001f, false, MorphCurve::Linear, true },
    { "shift_hz", "Hz", "Shift", -500.0f, 500.0f, 35.0f, 0.0f, 0.1f, false, MorphCurve::Linear, true },
    { "stereo_offset", "Hz", "Stereo Offset", -40.0f, 40.0f, 6.0f, 0.0f, 0.1f, false, MorphCurve::Linear, true },
    { "feedback", "ratio", "Feedback", 0.0f, 0.72f, 0.25f, 0.0f, 0.001f, false, MorphCurve::Linear, true },
    { "tone_hz", "Hz", "Tone", 1000.0f, 18000.0f, 10000.0f, 18000.0f, 1.0f, true, MorphCurve::Log, true },
    { "mix", "ratio", "Mix", 0.0f, 1.0f, 0.55f, 0.0f, 0.001f, false, MorphCurve::Linear, true },
}};

inline constexpr std::array<EffectTypeSpec, 11> effectTypes {{
    { "filter", 0, 4, "Fixed 24 dB/oct 2-stage Cytomic ZDF state-variable sculpting filter with high-pass and low-pass cutoffs and resonance. Carves extreme bandwidth limits for telephone, radio, underwater, muffled, lo-fi, or tight sub-cleaned tones." },
    { "eq", 4, 18, "Six-band musical parametric equalizer with a low shelf, four overlapping peaking bands, and a high shelf. Shapes tonal balance, warmth, body, presence, air, clarity, mud, and harshness." },
    { "saturation", 22, 7, "2x oversampled multi-topology saturator with tube, tape, and fuzz waveshaping, asymmetry bias, tone filter, smooth grit, and envelope-gated analog hiss. Adds harmonic warmth, crunch, overdrive, fuzz, and lo-fi texture." },
    { "compressor", 29, 7, "Causal stereo-linked Giannoulis decoupled peak VCA compressor with soft knee, makeup gain, and parallel mix. Shapes punch, snap, sustain, glue, dynamic control, and perceived density." },
    { "modulation", 36, 6, "Pure feed-forward stereo chorus, flanger, and tape wow-and-flutter modulator with organic multi-harmonic drift and stereo phase offset. Creates shimmer, width, lush ensemble detune, and worn cassette pitch warble." },
    { "delay", 42, 6, "Stereo and ping-pong filtered echo with feedback low-pass damping and high-pass clearing. Produces rhythmic echoes, slapback, dub tape repeats, and wide stereo bounces." },
    { "reverb", 48, 6, "Procedural 8-band stereo acoustic space with pre-delay, early reflections, frequency-dependent decay, stereo width, and equal-power wet/dry mix. Builds tight rooms, jazz clubs, concert halls, cathedrals, and ambient washes." },
    { "bitcrusher", 54, 5, "Lo-fi digital bit-depth reducer and sample-rate crusher with clock jitter, smooth staircase quantization, post-crush low-pass tone control, and wet/dry mix." },
    { "tremolo", 59, 5, "Stereo amplitude modulator and rhythmic chopper with continuous wave shaping from smooth sine to hard square, waveform symmetry skew, and stereo phase offset." },
    { "resonator", 64, 6, "Four-mode stereo modal resonator bank morphing smoothly between harmonic strings, vocal formants, and metallic bells with decay control, brightness tilt, and stereo spread." },
    { "shifter", 70, 5, "Single-sideband Bode-style frequency shifter using a precision all-pass Hilbert network with stereo detune offset, barberpole feedback delay, tone damping, and wet/dry mix." },
}};

inline constexpr std::array<SlotSpec, 22> slots {{
    { 0, 0, 0, "filter-1" },
    { 1, 0, 1, "filter-2" },
    { 2, 1, 0, "eq-1" },
    { 3, 1, 1, "eq-2" },
    { 4, 2, 0, "saturation-1" },
    { 5, 2, 1, "saturation-2" },
    { 6, 3, 0, "compressor-1" },
    { 7, 3, 1, "compressor-2" },
    { 8, 4, 0, "modulation-1" },
    { 9, 4, 1, "modulation-2" },
    { 10, 5, 0, "delay-1" },
    { 11, 5, 1, "delay-2" },
    { 12, 6, 0, "reverb-1" },
    { 13, 6, 1, "reverb-2" },
    { 14, 7, 0, "bitcrusher-1" },
    { 15, 7, 1, "bitcrusher-2" },
    { 16, 8, 0, "tremolo-1" },
    { 17, 8, 1, "tremolo-2" },
    { 18, 9, 0, "resonator-1" },
    { 19, 9, 1, "resonator-2" },
    { 20, 10, 0, "shifter-1" },
    { 21, 10, 1, "shifter-2" },
}};
}
