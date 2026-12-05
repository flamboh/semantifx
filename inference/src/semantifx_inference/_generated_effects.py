MAX_INSTANCES_PER_TYPE = 2
MAX_CHAIN_SLOTS = 22

EFFECTS = (
    ("filter", "Fixed 24 dB/oct 2-stage Cytomic ZDF state-variable sculpting filter with high-pass and low-pass cutoffs and resonance. Carves extreme bandwidth limits for telephone, radio, underwater, muffled, lo-fi, or tight sub-cleaned tones.", (
        ("hpf_freq_hz", "Hz", 20.0, 4000.0, 20.0, 20.0, "log", "log", True, 0.0, "High-Pass Frequency"),
        ("hpf_q", "ratio", 0.5, 4.0, 0.7071, 0.7071, "log", "log", True, 0.0, "High-Pass Q"),
        ("lpf_freq_hz", "Hz", 300.0, 20000.0, 20000.0, 20000.0, "log", "log", True, 0.0, "Low-Pass Frequency"),
        ("lpf_q", "ratio", 0.5, 4.0, 0.7071, 0.7071, "log", "log", True, 0.0, "Low-Pass Q"),
    )),
    ("eq", "Six-band musical parametric equalizer with a low shelf, four overlapping peaking bands, and a high shelf. Shapes tonal balance, warmth, body, presence, air, clarity, mud, and harshness.", (
        ("low_shelf_gain_db", "dB", -18.0, 18.0, 0.0, 0.0, "linear", "linear", True, 0.1, "Low Shelf Gain"),
        ("low_shelf_cutoff_freq", "Hz", 20.0, 1000.0, 120.0, 120.0, "log", "none", True, 0.0, "Low Shelf Frequency"),
        ("low_shelf_q_factor", "ratio", 0.4, 2.0, 0.7071, 0.7071, "log", "none", True, 0.0, "Low Shelf Q"),
        ("band0_gain_db", "dB", -18.0, 18.0, 0.0, 0.0, "linear", "linear", True, 0.1, "Low Mid Gain"),
        ("band0_cutoff_freq", "Hz", 60.0, 1500.0, 300.0, 300.0, "log", "none", True, 0.0, "Low Mid Frequency"),
        ("band0_q_factor", "ratio", 0.4, 6.0, 1.0, 1.0, "log", "none", True, 0.0, "Low Mid Q"),
        ("band1_gain_db", "dB", -18.0, 18.0, 0.0, 0.0, "linear", "linear", True, 0.1, "Mid Gain"),
        ("band1_cutoff_freq", "Hz", 250.0, 4000.0, 1000.0, 1000.0, "log", "none", True, 0.0, "Mid Frequency"),
        ("band1_q_factor", "ratio", 0.4, 6.0, 1.0, 1.0, "log", "none", True, 0.0, "Mid Q"),
        ("band2_gain_db", "dB", -18.0, 18.0, 0.0, 0.0, "linear", "linear", True, 0.1, "Presence Gain"),
        ("band2_cutoff_freq", "Hz", 1000.0, 8000.0, 3000.0, 3000.0, "log", "none", True, 0.0, "Presence Frequency"),
        ("band2_q_factor", "ratio", 0.4, 6.0, 1.0, 1.0, "log", "none", True, 0.0, "Presence Q"),
        ("band3_gain_db", "dB", -18.0, 18.0, 0.0, 0.0, "linear", "linear", True, 0.1, "Brilliance Gain"),
        ("band3_cutoff_freq", "Hz", 3000.0, 16000.0, 7000.0, 7000.0, "log", "none", True, 0.0, "Brilliance Frequency"),
        ("band3_q_factor", "ratio", 0.4, 6.0, 1.0, 1.0, "log", "none", True, 0.0, "Brilliance Q"),
        ("high_shelf_gain_db", "dB", -18.0, 18.0, 0.0, 0.0, "linear", "linear", True, 0.1, "High Shelf Gain"),
        ("high_shelf_cutoff_freq", "Hz", 2000.0, 18000.0, 10000.0, 10000.0, "log", "none", True, 0.0, "High Shelf Frequency"),
        ("high_shelf_q_factor", "ratio", 0.4, 2.0, 0.7071, 0.7071, "log", "none", True, 0.0, "High Shelf Q"),
    )),
    ("saturation", "2x oversampled multi-topology saturator with tube, tape, and fuzz waveshaping, asymmetry bias, tone filter, smooth grit, and envelope-gated analog hiss. Adds harmonic warmth, crunch, overdrive, fuzz, and lo-fi texture.", (
        ("drive_db", "dB", 0.0, 36.0, 12.0, 0.0, "linear", "linear", True, 0.1, "Drive"),
        ("topology", "ratio", 0.0, 1.0, 0.35, 0.35, "linear", "none", True, 0.001, "Topology"),
        ("asymmetry", "ratio", -0.4, 0.4, 0.0, 0.0, "linear", "linear", True, 0.001, "Asymmetry"),
        ("tone_hz", "Hz", 800.0, 18000.0, 12000.0, 18000.0, "log", "log", True, 0.0, "Tone"),
        ("grit", "ratio", 0.0, 1.0, 0.0, 0.0, "linear", "linear", True, 0.001, "Grit"),
        ("hiss", "ratio", 0.0, 1.0, 0.0, 0.0, "linear", "linear", True, 0.001, "Hiss"),
        ("mix", "ratio", 0.0, 1.0, 0.7, 0.0, "linear", "linear", True, 0.001, "Mix"),
    )),
    ("compressor", "Causal stereo-linked Giannoulis decoupled peak VCA compressor with soft knee, makeup gain, and parallel mix. Shapes punch, snap, sustain, glue, dynamic control, and perceived density.", (
        ("threshold_db", "dB", -48.0, 0.0, -18.0, 0.0, "linear", "linear", True, 0.1, "Threshold"),
        ("ratio", "ratio", 1.0, 20.0, 4.0, 1.0, "log", "log", True, 0.01, "Ratio"),
        ("attack_ms", "ms", 1.0, 100.0, 15.0, 15.0, "log", "none", False, 0.1, "Attack"),
        ("release_ms", "ms", 20.0, 800.0, 120.0, 120.0, "log", "none", False, 0.1, "Release"),
        ("knee_db", "dB", 1.0, 12.0, 6.0, 6.0, "linear", "none", True, 0.1, "Knee"),
        ("makeup_db", "dB", -6.0, 18.0, 0.0, 0.0, "linear", "linear", False, 0.1, "Makeup Gain"),
        ("mix", "ratio", 0.0, 1.0, 1.0, 0.0, "linear", "linear", True, 0.001, "Mix"),
    )),
    ("modulation", "Pure feed-forward stereo chorus, flanger, and tape wow-and-flutter modulator with organic multi-harmonic drift and stereo phase offset. Creates shimmer, width, lush ensemble detune, and worn cassette pitch warble.", (
        ("base_delay_ms", "ms", 1.0, 18.0, 10.0, 10.0, "log", "none", False, 0.01, "Base Delay"),
        ("rate_hz", "Hz", 0.15, 6.0, 0.8, 0.8, "log", "none", False, 0.01, "Rate"),
        ("depth_cents", "cents", 0.0, 45.0, 14.0, 0.0, "linear", "linear", True, 0.1, "Depth"),
        ("drift", "ratio", 0.0, 1.0, 0.25, 0.0, "linear", "linear", True, 0.001, "Tape Drift"),
        ("stereo_phase", "ratio", 0.0, 1.0, 0.5, 0.0, "linear", "linear", True, 0.001, "Stereo Phase"),
        ("mix", "ratio", 0.0, 1.0, 0.45, 0.0, "linear", "linear", True, 0.001, "Mix"),
    )),
    ("delay", "Stereo and ping-pong filtered echo with feedback low-pass damping and high-pass clearing. Produces rhythmic echoes, slapback, dub tape repeats, and wide stereo bounces.", (
        ("time_ms", "ms", 35.0, 750.0, 280.0, 280.0, "log", "none", False, 0.1, "Delay Time"),
        ("feedback", "ratio", 0.0, 0.82, 0.35, 0.0, "linear", "linear", True, 0.001, "Feedback"),
        ("ping_pong", "ratio", 0.0, 1.0, 0.4, 0.0, "linear", "linear", True, 0.001, "Ping-Pong"),
        ("damping_hz", "Hz", 800.0, 16000.0, 4500.0, 16000.0, "log", "log", True, 0.0, "Feedback Damping"),
        ("highpass_hz", "Hz", 60.0, 1500.0, 180.0, 60.0, "log", "log", True, 0.0, "Feedback High-Pass"),
        ("mix", "ratio", 0.0, 1.0, 0.3, 0.0, "linear", "linear", True, 0.001, "Mix"),
    )),
    ("reverb", "Procedural 8-band stereo acoustic space with pre-delay, early reflections, frequency-dependent decay, stereo width, and equal-power wet/dry mix. Builds tight rooms, jazz clubs, concert halls, cathedrals, and ambient washes.", (
        ("predelay_ms", "ms", 0.0, 120.0, 18.0, 18.0, "linear", "none", False, 0.1, "Pre-Delay"),
        ("size", "ratio", 0.1, 1.0, 0.55, 0.55, "linear", "none", True, 0.001, "Room Size"),
        ("decay_s", "s", 0.2, 4.5, 1.6, 1.6, "log", "none", True, 0.01, "Decay Time"),
        ("damping", "ratio", 0.0, 1.0, 0.4, 0.4, "linear", "none", True, 0.001, "High Damping"),
        ("width", "ratio", 0.0, 1.0, 0.85, 0.85, "linear", "none", True, 0.001, "Stereo Width"),
        ("mix", "ratio", 0.0, 1.0, 0.3, 0.0, "linear", "linear", True, 0.001, "Mix"),
    )),
    ("bitcrusher", "Lo-fi digital bit-depth reducer and sample-rate crusher with clock jitter, smooth staircase quantization, post-crush low-pass tone control, and wet/dry mix.", (
        ("bit_depth", "bits", 2.0, 16.0, 8.0, 16.0, "linear", "linear", True, 0.01, "Bit Depth"),
        ("downsample", "x", 1.0, 40.0, 6.0, 1.0, "log", "log", True, 0.01, "Downsample"),
        ("jitter", "ratio", 0.0, 1.0, 0.15, 0.0, "linear", "linear", True, 0.001, "Clock Jitter"),
        ("tone_hz", "Hz", 800.0, 18000.0, 9000.0, 18000.0, "log", "log", True, 1.0, "Tone"),
        ("mix", "ratio", 0.0, 1.0, 0.75, 0.0, "linear", "linear", True, 0.001, "Mix"),
    )),
    ("tremolo", "Stereo amplitude modulator and rhythmic chopper with continuous wave shaping from smooth sine to hard square, waveform symmetry skew, and stereo phase offset.", (
        ("rate_hz", "Hz", 0.25, 18.0, 4.0, 4.0, "log", "none", True, 0.01, "Rate"),
        ("depth", "ratio", 0.0, 1.0, 0.65, 0.0, "linear", "linear", True, 0.001, "Depth"),
        ("shape", "ratio", 0.0, 1.0, 0.35, 0.0, "linear", "linear", True, 0.001, "Shape"),
        ("stereo_phase", "deg", 0.0, 180.0, 90.0, 0.0, "linear", "linear", True, 0.1, "Stereo Phase"),
        ("symmetry", "ratio", 0.15, 0.85, 0.5, 0.5, "linear", "none", True, 0.001, "Symmetry"),
    )),
    ("resonator", "Four-mode stereo modal resonator bank morphing smoothly between harmonic strings, vocal formants, and metallic bells with decay control, brightness tilt, and stereo spread.", (
        ("root_hz", "Hz", 55.0, 880.0, 220.0, 220.0, "log", "none", True, 0.1, "Root"),
        ("character", "ratio", 0.0, 1.0, 0.4, 0.0, "linear", "linear", True, 0.001, "Character"),
        ("decay", "ratio", 0.05, 0.96, 0.65, 0.05, "linear", "linear", True, 0.001, "Decay"),
        ("brightness", "ratio", 0.0, 1.0, 0.55, 0.5, "linear", "linear", True, 0.001, "Brightness"),
        ("stereo_spread", "ratio", 0.0, 1.0, 0.45, 0.0, "linear", "linear", True, 0.001, "Stereo Spread"),
        ("mix", "ratio", 0.0, 1.0, 0.55, 0.0, "linear", "linear", True, 0.001, "Mix"),
    )),
    ("shifter", "Single-sideband Bode-style frequency shifter using a precision all-pass Hilbert network with stereo detune offset, barberpole feedback delay, tone damping, and wet/dry mix.", (
        ("shift_hz", "Hz", -500.0, 500.0, 35.0, 0.0, "linear", "linear", True, 0.1, "Shift"),
        ("stereo_offset", "Hz", -40.0, 40.0, 6.0, 0.0, "linear", "linear", True, 0.1, "Stereo Offset"),
        ("feedback", "ratio", 0.0, 0.72, 0.25, 0.0, "linear", "linear", True, 0.001, "Feedback"),
        ("tone_hz", "Hz", 1000.0, 18000.0, 10000.0, 18000.0, "log", "log", True, 1.0, "Tone"),
        ("mix", "ratio", 0.0, 1.0, 0.55, 0.0, "linear", "linear", True, 0.001, "Mix"),
    )),
)

HALFBAND_GROUP_DELAY_1X = 15
REVERB_IR_DURATION_S = 4.65
HALFBAND_FIR_31 = (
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
)

REVERB_OCTAVE_EDGES_HZ = (
    125,
    250,
    500,
    1000,
    2000,
    4000,
    8000,
)

REVERB_EARLY_REFLECTIONS = (
    (0.053435000000000003, 0.84999999999999998, -0.71999999999999997),
    (0.099237000000000006, 0.73950000000000005, 0.68000000000000005),
    (0.145038, 0.64336499999999996, -0.45000000000000001),
    (0.22137399999999999, 0.559728, 0.84999999999999998),
    (0.282443, 0.48696299999999998, -0.90000000000000002),
    (0.35877900000000001, 0.42365799999999998, 0.34999999999999998),
    (0.450382, 0.36858200000000002, -0.59999999999999998),
    (0.54198500000000005, 0.32066699999999998, 0.78000000000000003),
    (0.63358800000000004, 0.27898000000000001, -0.25),
    (0.74045799999999995, 0.24271300000000001, 0.55000000000000004),
    (0.862595, 0.21115999999999999, -0.81999999999999995),
    (1, 0.18370900000000001, 0.41999999999999998),
)

XORSHIFT32_SEEDS = {
    "reverb_left": 305419896,
    "reverb_right": 2271560481,
    "saturation_hiss_left": 287454020,
    "saturation_hiss_right": 19088743,
}

HILBERT_A_SQ = (
    0.47940086558883999,
    0.87621849353931014,
    0.9765975895081993,
    0.99749925593554911,
)

HILBERT_B_SQ = (
    0.16175849836770106,
    0.73302893234149047,
    0.94534970032911325,
    0.99059915668452925,
)
