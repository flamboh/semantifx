import math
import unittest

import numpy as np
import torch
from scipy import signal

from semantifx_inference._generated_effects import (
    EFFECTS,
    HALFBAND_FIR_31,
    HALFBAND_GROUP_DELAY_1X,
    HILBERT_A_SQ,
    HILBERT_B_SQ,
    MAX_CHAIN_SLOTS,
    XORSHIFT32_SEEDS,
)
from semantifx_inference.dsp import (
    PARAM_SPECS,
    RENDERERS,
    DifferentiableChain,
    apply_amount_morph,
    bitcrusher,
    compressor,
    delay,
    eq,
    filter as sculpting_filter,
    modulation,
    render_chain,
    resonator,
    reverb,
    saturation,
    shifter,
    tremolo,
)
from semantifx_inference.dsp.common import xorshift32_uniform
from semantifx_inference.recipes import REFERENCE_RECIPES, get_recipe, list_recipes


def _relative_rms_error_db(pred: np.ndarray, ref: np.ndarray) -> float:
    diff_rms = float(np.sqrt(np.mean((pred - ref) ** 2)))
    ref_rms = float(np.sqrt(np.mean(ref ** 2)))
    return 20.0 * math.log10(max(diff_rms, 1e-15) / max(ref_rms, 1e-12))


def _make_test_signal(sample_rate: float, duration_s: float = 0.25, seed: int = 7) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    length = int(round(sample_rate * duration_s))
    t = np.arange(length, dtype=np.float64) / sample_rate
    env = 0.5 + 0.5 * np.sin(2.0 * math.pi * 5.0 * t)
    sig_l = env * (
        0.25 * np.sin(2.0 * math.pi * 220.0 * t)
        + 0.18 * np.sin(2.0 * math.pi * 1100.0 * t)
        + 0.12 * np.sin(2.0 * math.pi * 4200.0 * t)
        + 0.10 * rng.standard_normal(length)
    )
    sig_r = env * (
        0.22 * np.sin(2.0 * math.pi * 277.0 * t + 0.4)
        + 0.16 * np.sin(2.0 * math.pi * 1480.0 * t + 0.9)
        + 0.10 * np.sin(2.0 * math.pi * 5100.0 * t + 1.2)
        + 0.10 * rng.standard_normal(length)
    )
    return torch.from_numpy(np.stack([sig_l, sig_r], axis=0).astype(np.float32)).unsqueeze(0)


def _ref_cytomic_svf_stage(x: np.ndarray, freq_hz: float, q: float, sr: float, highpass: bool) -> np.ndarray:
    g = math.tan(math.pi * freq_hz / sr)
    k = 1.0 / q
    a1 = 1.0 / (1.0 + g * (g + k))
    a2 = g * a1
    a3 = g * a2
    y = np.zeros_like(x, dtype=np.float64)
    for ch in range(x.shape[0]):
        ic1 = 0.0
        ic2 = 0.0
        for n in range(x.shape[1]):
            v0 = float(x[ch, n])
            v3 = v0 - ic2
            v1 = a1 * ic1 + a2 * v3
            v2 = ic2 + a2 * ic1 + a3 * v3
            ic1 = 2.0 * v1 - ic1
            ic2 = 2.0 * v2 - ic2
            if highpass:
                y[ch, n] = v0 - k * v1 - v2
            else:
                y[ch, n] = v2
    return y


def _ref_filter(x: np.ndarray, sr: float, params: dict) -> np.ndarray:
    max_f = 0.46 * sr
    f_hp = min(max(params["hpf_freq_hz"], 20.0), max_f)
    q_hp = min(max(params["hpf_q"], 0.5), 4.0)
    f_lp = max(min(max(params["lpf_freq_hz"], 300.0), max_f), min(max_f, f_hp * 1.25))
    q_lp = min(max(params["lpf_q"], 0.5), 4.0)
    q_bw = 1.0 / math.sqrt(2.0)
    y = _ref_cytomic_svf_stage(x, f_hp, q_bw, sr, True)
    y = _ref_cytomic_svf_stage(y, f_hp, q_hp, sr, True)
    y = _ref_cytomic_svf_stage(y, f_lp, q_bw, sr, False)
    y = _ref_cytomic_svf_stage(y, f_lp, q_lp, sr, False)
    return y


def _ref_tdf2_biquad(x: np.ndarray, b0: float, b1: float, b2: float, a0: float, a1: float, a2: float) -> np.ndarray:
    b0 /= a0
    b1 /= a0
    b2 /= a0
    a1 /= a0
    a2 /= a0
    y = np.zeros_like(x, dtype=np.float64)
    for ch in range(x.shape[0]):
        s1 = 0.0
        s2 = 0.0
        for n in range(x.shape[1]):
            v = float(x[ch, n])
            out = b0 * v + s1
            s1 = b1 * v - a1 * out + s2
            s2 = b2 * v - a2 * out
            y[ch, n] = out
    return y


def _ref_eq(x: np.ndarray, sr: float, params: dict) -> np.ndarray:
    y = x.astype(np.float64).copy()
    max_f = 0.46 * sr
    for prefix, kind, def_g, def_f, def_q, min_f, max_f_band, min_q, max_q in eq.BANDS:
        g = min(max(params.get("%s_gain_db" % prefix, def_g), -18.0), 18.0)
        f = min(max(params.get("%s_cutoff_freq" % prefix, def_f), min_f), min(max_f_band, max_f))
        q = min(max(params.get("%s_q_factor" % prefix, def_q), min_q), max_q)
        amp = 10.0 ** (g / 40.0)
        w0 = 2.0 * math.pi * f / sr
        cw = math.cos(w0)
        sw = math.sin(w0)
        alpha = sw / (2.0 * q)
        if kind == "peaking":
            b0, b1, b2 = 1.0 + alpha * amp, -2.0 * cw, 1.0 - alpha * amp
            a0, a1, a2 = 1.0 + alpha / amp, -2.0 * cw, 1.0 - alpha / amp
        elif kind == "low_shelf":
            beta = 2.0 * math.sqrt(amp) * alpha
            b0 = amp * ((amp + 1.0) - (amp - 1.0) * cw + beta)
            b1 = 2.0 * amp * ((amp - 1.0) - (amp + 1.0) * cw)
            b2 = amp * ((amp + 1.0) - (amp - 1.0) * cw - beta)
            a0 = (amp + 1.0) + (amp - 1.0) * cw + beta
            a1 = -2.0 * ((amp - 1.0) + (amp + 1.0) * cw)
            a2 = (amp + 1.0) + (amp - 1.0) * cw - beta
        else:
            beta = 2.0 * math.sqrt(amp) * alpha
            b0 = amp * ((amp + 1.0) + (amp - 1.0) * cw + beta)
            b1 = -2.0 * amp * ((amp - 1.0) + (amp + 1.0) * cw)
            b2 = amp * ((amp + 1.0) + (amp - 1.0) * cw - beta)
            a0 = (amp + 1.0) - (amp - 1.0) * cw + beta
            a1 = 2.0 * ((amp - 1.0) - (amp + 1.0) * cw)
            a2 = (amp + 1.0) - (amp - 1.0) * cw - beta
        y = _ref_tdf2_biquad(y, b0, b1, b2, a0, a1, a2)
    return y


def _ref_saturation(x: np.ndarray, sr: float, params: dict) -> np.ndarray:
    x64 = x.astype(np.float64)
    length = x64.shape[1]
    fir = np.array(HALFBAND_FIR_31, dtype=np.float64)
    drive_lin = 10.0 ** (params["drive_db"] / 20.0)
    topo = params["topology"]
    asym = params["asymmetry"]
    tone_hz = min(max(params["tone_hz"], 800.0), min(18000.0, 0.46 * sr))
    grit = params["grit"]
    hiss = params["hiss"]
    mix = params["mix"]

    w_tube = min(max(1.0 - 2.0 * topo, 0.0), 1.0)
    w_fuzz = min(max(2.0 * topo - 1.0, 0.0), 1.0)
    w_tape = 1.0 - w_tube - w_fuzz

    def shape_scalar(v: float) -> float:
        y_tube = math.tanh(0.8 * v + 0.22 * (v * v) / (1.0 + math.sqrt(v * v + 0.04)))
        y_tape = math.tanh(v)
        y_fuzz = (2.0 / math.pi) * math.atan(2.5 * v)
        return w_tube * y_tube + w_tape * y_tape + w_fuzz * y_fuzz

    s_topo = 0.8 * w_tube + 1.0 * w_tape + (2.0 * 2.5 / math.pi) * w_fuzz
    makeup = 1.0 / (s_topo * ((1.0 + 0.35 * (drive_lin - 1.0)) ** 0.72))
    asym_offset = shape_scalar(asym)

    y_down = np.zeros((2, length), dtype=np.float64)
    for ch in range(2):
        up_buf = np.zeros(31, dtype=np.float64)
        down_buf = np.zeros(31, dtype=np.float64)
        for n in range(length):
            for phase in (0, 1):
                up_buf[1:] = up_buf[:-1]
                up_buf[0] = x64[ch, n] if phase == 0 else 0.0
                s_up = 2.0 * float(np.dot(fir, up_buf))
                u = s_up * drive_lin
                y_s = shape_scalar(u + asym) - asym_offset
                y_g = y_s - grit * (0.125 / (2.0 * math.pi)) * math.sin((2.0 * math.pi / 0.125) * y_s)
                y_m = y_g * makeup
                down_buf[1:] = down_buf[:-1]
                down_buf[0] = y_m
                if phase == 0:
                    y_down[ch, n] = float(np.dot(fir, down_buf))

    r_dc = math.exp(-2.0 * math.pi * 20.0 / sr)
    g_dc = 0.5 * (1.0 + r_dc)
    a_tone = math.exp(-2.0 * math.pi * tone_hz / sr)
    y_filt = np.zeros((2, length), dtype=np.float64)
    for ch in range(2):
        prev_x = 0.0
        prev_dc = 0.0
        prev_lp = 0.0
        for n in range(length):
            cur = y_down[ch, n]
            dc = g_dc * (cur - prev_x) + r_dc * prev_dc
            prev_x = cur
            prev_dc = dc
            lp = (1.0 - a_tone) * dc + a_tone * prev_lp
            prev_lp = lp
            y_filt[ch, n] = lp

    dry_delayed = np.zeros((2, length), dtype=np.float64)
    if length > HALFBAND_GROUP_DELAY_1X:
        dry_delayed[:, HALFBAND_GROUP_DELAY_1X:] = x64[:, : length - HALFBAND_GROUP_DELAY_1X]

    a_env = math.exp(-2.0 * math.pi * 4.0 / sr)
    a_lp = math.exp(-2.0 * math.pi * 2200.0 / sr)
    a_hp = math.exp(-2.0 * math.pi * 300.0 / sr)
    g_hp = 0.5 * (1.0 + a_hp)
    white = np.stack(
        [
            xorshift32_uniform(XORSHIFT32_SEEDS["saturation_hiss_left"], length),
            xorshift32_uniform(XORSHIFT32_SEEDS["saturation_hiss_right"], length),
        ],
        axis=0,
    )
    pink = np.zeros((2, length), dtype=np.float64)
    for ch in range(2):
        lp_s = 0.0
        hp_x = 0.0
        hp_y = 0.0
        for n in range(length):
            lp_s = (1.0 - a_lp) * white[ch, n] + a_lp * lp_s
            hp_y = g_hp * (lp_s - hp_x) + a_hp * hp_y
            hp_x = lp_s
            pink[ch, n] = hp_y

    env = 0.0
    out = np.zeros((2, length), dtype=np.float64)
    for n in range(length):
        abs_in = max(abs(dry_delayed[0, n]), abs(dry_delayed[1, n]))
        env = (1.0 - a_env) * abs_in + a_env * env
        gate = max(env, 0.0) / (max(env, 0.0) + 0.003)
        for ch in range(2):
            wet = y_filt[ch, n] + hiss * 0.018 * gate * pink[ch, n]
            out[ch, n] = (1.0 - mix) * dry_delayed[ch, n] + mix * wet
    return out


def _ref_compressor(x: np.ndarray, sr: float, params: dict) -> np.ndarray:
    x64 = x.astype(np.float64)
    length = x64.shape[1]
    hop = max(1, int(round(sr * 0.000333)))
    dt = hop / sr
    n_hops = math.ceil(length / hop)
    t_db = params["threshold_db"]
    ratio = params["ratio"]
    a_a = math.exp(-dt / (params["attack_ms"] * 0.001))
    a_r = math.exp(-dt / (params["release_ms"] * 0.001))
    knee = params["knee_db"]
    makeup = params["makeup_db"]
    mix = params["mix"]
    slope = 1.0 - 1.0 / ratio

    y1 = 0.0
    yl = 0.0
    g_init = 10.0 ** (makeup / 20.0)
    g_prev = g_init
    g_curr = g_init
    out = np.zeros((2, length), dtype=np.float64)

    for k in range(n_hops):
        start = k * hop
        end = min(start + hop, length)
        for i in range(end - start):
            frac = (i + 1) / float(hop)
            gain = g_prev + frac * (g_curr - g_prev)
            for ch in range(2):
                out[ch, start + i] = (1.0 - mix) * x64[ch, start + i] + mix * (x64[ch, start + i] * gain)

        peak = 0.0
        for idx in range(start, end):
            peak = max(peak, abs(x64[0, idx]), abs(x64[1, idx]))
        x_db = 20.0 * math.log10(max(peak, 1e-6))
        over = x_db - t_db
        if 2.0 * over < -knee:
            gr = 0.0
        elif abs(2.0 * over) <= knee:
            gr = slope * ((over + 0.5 * knee) ** 2) / (2.0 * knee)
        else:
            gr = slope * over
        y1 = max(gr, a_r * y1)
        yl = (1.0 - a_a) * y1 + a_a * yl
        g_prev = g_curr
        g_curr = 10.0 ** ((-yl + makeup) / 20.0)
    return out


def _ref_modulation(x: np.ndarray, sr: float, params: dict) -> np.ndarray:
    x64 = x.astype(np.float64)
    length = x64.shape[1]
    base_ms = params["base_delay_ms"]
    rate_hz = params["rate_hz"]
    depth_cents = params["depth_cents"]
    drift = params["drift"]
    stereo_phase = params["stereo_phase"]
    mix = params["mix"]

    w0 = 2.0 * math.pi * rate_hz
    pitch_ratio = (2.0 ** (depth_cents / 1200.0)) - 1.0
    raw_exc = 1000.0 * pitch_ratio / w0
    max_exc = 0.85 * base_ms
    exc_ms = max_exc * math.tanh(raw_exc / max_exc)

    out = np.zeros((2, length), dtype=np.float64)
    for ch in range(2):
        phi = 0.0 if ch == 0 else math.pi * stereo_phase
        for n in range(length):
            t = n / sr
            wt = w0 * t
            s_main = math.sin(wt + phi)
            s_drift = (
                0.50 * math.sin(0.37 * wt + 0.7 * phi + 0.4)
                + 0.32 * math.sin(0.71 * wt + 1.3 * phi + 1.9)
                + 0.18 * math.sin(1.13 * wt + 1.7 * phi + 3.1)
            )
            lfo = (1.0 - 0.65 * drift) * s_main + 0.65 * drift * s_drift
            d_samp = (base_ms + exc_ms * lfo) * 0.001 * sr
            d_int = math.floor(d_samp)
            d_frac = d_samp - d_int
            idx = n - d_int - 1
            f = 1.0 - d_frac
            f2 = f * f
            f3 = f2 * f
            c_m1 = -0.5 * f + f2 - 0.5 * f3
            c_0 = 1.0 - 2.5 * f2 + 1.5 * f3
            c_1 = 0.5 * f + 2.0 * f2 - 1.5 * f3
            c_2 = -0.5 * f2 + 0.5 * f3

            def sample(i: int) -> float:
                if i < 0 or i >= length:
                    return 0.0
                return float(x64[ch, i])

            wet = c_m1 * sample(idx - 1) + c_0 * sample(idx) + c_1 * sample(idx + 1) + c_2 * sample(idx + 2)
            out[ch, n] = (1.0 - mix) * x64[ch, n] + mix * wet
    return out


def _ref_delay(x: np.ndarray, sr: float, params: dict) -> np.ndarray:
    x64 = x.astype(np.float64)
    length = x64.shape[1]
    d_samp = params["time_ms"] * 0.001 * sr
    fb = params["feedback"]
    pp = params["ping_pong"]
    a_lp = math.exp(-2.0 * math.pi * params["damping_hz"] / sr)
    a_hp = math.exp(-2.0 * math.pi * params["highpass_hz"] / sr)
    g_hp = 0.5 * (1.0 + a_hp)
    mix = params["mix"]

    n_int = int(math.floor(d_samp)) - 1
    mu = d_samp - n_int
    l0 = -((mu - 1.0) * (mu - 2.0) * (mu - 3.0)) / 6.0
    l1 = (mu * (mu - 2.0) * (mu - 3.0)) / 2.0
    l2 = -(mu * (mu - 1.0) * (mu - 3.0)) / 2.0
    l3 = (mu * (mu - 1.0) * (mu - 2.0)) / 6.0

    buf_size = n_int + 8
    buf_l = np.zeros(buf_size, dtype=np.float64)
    buf_r = np.zeros(buf_size, dtype=np.float64)
    wp = 0
    lp_l = lp_r = 0.0
    hp_xl = hp_xr = 0.0
    hp_yl = hp_yr = 0.0
    out = np.zeros((2, length), dtype=np.float64)

    for n in range(length):
        def read_tap(buf: np.ndarray) -> float:
            i0 = (wp - n_int) % buf_size
            i1 = (wp - n_int - 1) % buf_size
            i2 = (wp - n_int - 2) % buf_size
            i3 = (wp - n_int - 3) % buf_size
            return l0 * buf[i0] + l1 * buf[i1] + l2 * buf[i2] + l3 * buf[i3]

        dl = read_tap(buf_l)
        dr = read_tap(buf_r)

        lp_l = (1.0 - a_lp) * dl + a_lp * lp_l
        lp_r = (1.0 - a_lp) * dr + a_lp * lp_r
        hp_yl = g_hp * (lp_l - hp_xl) + a_hp * hp_yl
        hp_xl = lp_l
        hp_yr = g_hp * (lp_r - hp_xr) + a_hp * hp_yr
        hp_xr = lp_r

        fl = hp_yl
        fr = hp_yr

        in_l = x64[0, n]
        in_r = (1.0 - 0.5 * pp) * x64[1, n]
        buf_l[wp] = in_l + fb * ((1.0 - pp) * fl + pp * fr)
        buf_r[wp] = in_r + fb * (pp * fl + (1.0 - pp) * fr)
        wp = (wp + 1) % buf_size

        out[0, n] = (1.0 - mix) * x64[0, n] + mix * fl
        out[1, n] = (1.0 - mix) * x64[1, n] + mix * fr
    return out


def _ref_bitcrusher(x: np.ndarray, sr: float, params: dict) -> np.ndarray:
    x64 = x.astype(np.float64)
    length = x64.shape[1]
    bit_depth = min(max(params["bit_depth"], 2.0), 16.0)
    downsample = float(np.float32(min(max(params["downsample"], 1.0), 40.0)))
    jitter = float(np.float32(min(max(params["jitter"], 0.0), 1.0)))
    tone_hz = min(max(params["tone_hz"], 800.0), min(18000.0, 0.46 * sr))
    mix = min(max(params["mix"], 0.0), 1.0)

    levels = 2.0 ** (bit_depth - 1.0)
    two_pi_l = 2.0 * math.pi * levels
    t_fade = min(max((bit_depth - 14.5) / 1.5, 0.0), 1.0)
    fade = 1.0 - t_fade * t_fade * (3.0 - 2.0 * t_fade)
    a_tone = math.exp(-2.0 * math.pi * tone_hz / sr)
    jitter_freqs = (13.37, 17.91)

    out = np.zeros((2, length), dtype=np.float64)
    for ch in range(2):
        sh_phase = 0.0
        prev_tick = 0
        held = float(x64[ch, 0]) if length > 0 else 0.0
        lp = 0.0
        for n in range(length):
            if n > 0:
                u = (n * (jitter_freqs[ch] / sr)) % 1.0
                tri = 1.0 - 4.0 * abs(u - 0.5)
                inc = 1.0 / (downsample * (1.0 + 0.45 * jitter * tri))
                sh_phase += inc
                tick = int(math.floor(sh_phase + 1e-9))
                if tick > prev_tick:
                    prev_tick = tick
                    held = float(x64[ch, n])
            q = min(max(held, -1.5), 1.5)
            yq = q - (math.sin(two_pi_l * q) / two_pi_l) * fade
            lp = (1.0 - a_tone) * yq + a_tone * lp
            out[ch, n] = (1.0 - mix) * x64[ch, n] + mix * lp
    return out


def _ref_tremolo(x: np.ndarray, sr: float, params: dict) -> np.ndarray:
    x64 = x.astype(np.float64)
    length = x64.shape[1]
    rate_hz = min(max(params["rate_hz"], 0.25), 18.0)
    depth = min(max(params["depth"], 0.0), 1.0)
    shape = min(max(params["shape"], 0.0), 1.0)
    stereo_phase = min(max(params["stereo_phase"], 0.0), 180.0)
    symmetry = min(max(params["symmetry"], 0.15), 0.85)

    k = 14.0 * shape * shape
    inv_tk = 1.0 if k < 1e-6 else (1.0 / math.tanh(k))
    d_phase = rate_hz / sr
    st_off = stereo_phase / 360.0
    one_m_sym = 1.0 - symmetry
    out = np.zeros((2, length), dtype=np.float64)
    phase = 0.0
    for n in range(length):
        for ch in range(2):
            u = phase if ch == 0 else ((phase + st_off) % 1.0)
            w = (one_m_sym * u) / (one_m_sym * u + symmetry * (1.0 - u))
            b = math.sin(2.0 * math.pi * w)
            lfo = b if k < 1e-6 else (math.tanh(k * b) * inv_tk)
            g = 1.0 - depth * 0.5 * (1.0 - lfo)
            out[ch, n] = x64[ch, n] * g
        phase += d_phase
        if phase >= 1.0:
            phase -= math.floor(phase)
    return out


def _ref_resonator(x: np.ndarray, sr: float, params: dict) -> np.ndarray:
    x64 = x.astype(np.float64)
    max_f = 0.46 * sr
    root_hz = min(max(params["root_hz"], 55.0), 880.0)
    character = min(max(params["character"], 0.0), 1.0)
    decay = min(max(params["decay"], 0.05), 0.96)
    brightness = min(max(params["brightness"], 0.0), 1.0)
    spread = min(max(params["stereo_spread"], 0.0), 1.0)
    mix = min(max(params["mix"], 0.0), 1.0)

    str_r = (1.0, 2.0, 3.0, 4.0)
    fmt_r = (1.0, 2.35, 3.85, 5.10)
    bll_r = (1.0, 2.756, 5.404, 8.933)
    signs = (-1.0, 1.0, -1.0, 1.0)
    w0c = min(max(1.0 - 2.0 * character, 0.0), 1.0)
    w2c = min(max(2.0 * character - 1.0, 0.0), 1.0)
    w1c = 1.0 - w0c - w2c
    q_base = 2.5 * (12.8 ** decay)

    raw_g = [10.0 ** (((brightness - 0.5) * 24.0 * (m / 3.0) - 3.0 * (m / 3.0)) / 20.0) for m in range(4)]
    rms_g = math.sqrt(0.25 * sum(g * g for g in raw_g) + 1e-12)

    wet = np.zeros_like(x64)
    for m in range(4):
        ratio = math.exp(w0c * math.log(str_r[m]) + w1c * math.log(fmt_r[m]) + w2c * math.log(bll_r[m]))
        detune_semi = 0.35 * spread * (0.25 + 0.25 * m)
        detune_mul = 2.0 ** ((signs[m] * detune_semi) / 12.0)
        q_m = min(max(q_base / (1.0 + 0.12 * m), 1.0), 32.0)
        mode_gain = 0.75 * raw_g[m] / rms_g
        pan_delta = signs[m] * 0.45 * spread
        for ch in range(2):
            f_m = min(max(root_hz * ratio * (detune_mul if ch == 0 else (1.0 / detune_mul)), 20.0), max_f)
            w0 = 2.0 * math.pi * f_m / sr
            alpha = math.sin(w0) / (2.0 * q_m)
            y_m = _ref_tdf2_biquad(x64[ch : ch + 1], alpha, 0.0, -alpha, 1.0 + alpha, -2.0 * math.cos(w0), 1.0 - alpha)
            w_ch = mode_gain * (1.0 + pan_delta if ch == 0 else 1.0 - pan_delta)
            wet[ch] += w_ch * y_m[0]
    return (1.0 - mix) * x64 + mix * wet


def _ref_shifter(x: np.ndarray, sr: float, params: dict) -> np.ndarray:
    x64 = x.astype(np.float64)
    length = x64.shape[1]
    shift_hz = min(max(params["shift_hz"], -500.0), 500.0)
    stereo_offset = min(max(params["stereo_offset"], -40.0), 40.0)
    feedback = min(max(params["feedback"], 0.0), 0.72)
    tone_hz = min(max(params["tone_hz"], 1000.0), min(18000.0, 0.46 * sr))
    mix = min(max(params["mix"], 0.0), 1.0)

    d_samp = max(1, int(math.floor(0.045 * sr + 0.5)))
    f_ch = (shift_hz - 0.5 * stereo_offset, shift_hz + 0.5 * stereo_offset)
    a_tone = math.exp(-2.0 * math.pi * tone_hz / sr)
    out = np.zeros((2, length), dtype=np.float64)

    for ch in range(2):
        aw1 = [0.0] * 4
        aw2 = [0.0] * 4
        bw1 = [0.0] * 4
        bw2 = [0.0] * 4
        a_del = 0.0
        lp = 0.0
        buf = np.zeros(d_samp, dtype=np.float64)
        wp = 0
        ph = 0.0
        dphi = 2.0 * math.pi * f_ch[ch] / sr
        for n in range(length):
            u = 1.5 * math.tanh((float(x64[ch, n]) + feedback * buf[wp]) / 1.5)
            va = u
            for k in range(4):
                c = HILBERT_A_SQ[k]
                yo = c * va + aw1[k]
                aw1[k] = aw2[k]
                aw2[k] = -va + c * yo
                va = yo
            im = a_del
            a_del = va
            vb = u
            for k in range(4):
                c = HILBERT_B_SQ[k]
                yo = c * vb + bw1[k]
                bw1[k] = bw2[k]
                bw2[k] = -vb + c * yo
                vb = yo
            s = vb * math.cos(ph) - im * math.sin(ph)
            ph += dphi
            lp = (1.0 - a_tone) * s + a_tone * lp
            buf[wp] = lp
            wp = (wp + 1) % d_samp
            out[ch, n] = (1.0 - mix) * x64[ch, n] + mix * lp
    return out


def _band_energy_db(audio: np.ndarray, sr: float, f_lo: float, f_hi: float) -> float:
    mono = 0.5 * (audio[0] + audio[1])
    spec = np.abs(np.fft.rfft(mono)) ** 2
    freqs = np.fft.rfftfreq(len(mono), d=1.0 / sr)
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    energy = float(np.mean(spec[mask]))
    return 10.0 * math.log10(max(energy, 1e-20))


class ProtocolConstantsTests(unittest.TestCase):
    def test_effect_count_and_parameter_count(self) -> None:
        self.assertEqual(11, len(EFFECTS))
        self.assertEqual(22, MAX_CHAIN_SLOTS)
        total = sum(len(params) for _etype, _desc, params in EFFECTS)
        self.assertEqual(75, total)
        self.assertEqual(4, len(HILBERT_A_SQ))
        self.assertEqual(4, len(HILBERT_B_SQ))

    def test_niemitalo_hilbert_phase_quadrature(self) -> None:
        for sr in (44100.0, 48000.0):
            freqs = np.geomspace(25.0, min(20000.0, 0.45 * sr), 2000)
            z1 = np.exp(-1j * 2.0 * math.pi * freqs / sr)
            z2 = z1 * z1
            ha = z1.copy()
            for c in HILBERT_A_SQ:
                ha *= (c - z2) / (1.0 - c * z2)
            hb = np.ones_like(z1)
            for c in HILBERT_B_SQ:
                hb *= (c - z2) / (1.0 - c * z2)
            phase_diff = np.angle(ha / hb, deg=True)
            err = np.max(np.abs(((phase_diff + 90.0 + 180.0) % 360.0) - 180.0))
            self.assertLess(float(err), 0.75)

    def test_halfband_fir_specification(self) -> None:
        h = np.array(HALFBAND_FIR_31, dtype=np.float64)
        self.assertEqual(31, len(h))
        self.assertEqual(15, HALFBAND_GROUP_DELAY_1X)
        self.assertAlmostEqual(0.5, h[15], places=12)
        self.assertAlmostEqual(1.0, float(h.sum()), places=12)
        for k in range(31):
            if k != 15 and ((k - 15) % 2) == 0:
                self.assertEqual(0.0, h[k])
        w, resp = signal.freqz(h, worN=8192)
        f = w / math.pi
        stopband_db = float(np.max(20.0 * np.log10(np.abs(resp[f >= 0.65]) + 1e-15)))
        self.assertLess(stopband_db, -65.0)


class GradientHealthAll75ParamsTests(unittest.TestCase):
    def test_all_75_parameters_have_accurate_nonzero_gradients(self) -> None:
        sr = 48000.0
        audio = _make_test_signal(sr, duration_s=0.18, seed=11)
        active_configs = {
            "filter": {"hpf_freq_hz": 220.0, "hpf_q": 1.4, "lpf_freq_hz": 3600.0, "lpf_q": 1.3},
            "eq": {
                "low_shelf_gain_db": 4.0,
                "low_shelf_cutoff_freq": 150.0,
                "low_shelf_q_factor": 0.9,
                "band0_gain_db": -3.5,
                "band0_cutoff_freq": 320.0,
                "band0_q_factor": 1.4,
                "band1_gain_db": 4.5,
                "band1_cutoff_freq": 1100.0,
                "band1_q_factor": 1.5,
                "band2_gain_db": -4.0,
                "band2_cutoff_freq": 2800.0,
                "band2_q_factor": 1.6,
                "band3_gain_db": 3.5,
                "band3_cutoff_freq": 6200.0,
                "band3_q_factor": 1.3,
                "high_shelf_gain_db": -3.5,
                "high_shelf_cutoff_freq": 9000.0,
                "high_shelf_q_factor": 0.85,
            },
            "saturation": {
                "drive_db": 16.0,
                "topology": 0.35,
                "asymmetry": 0.12,
                "tone_hz": 5500.0,
                "grit": 0.25,
                "hiss": 0.20,
                "mix": 0.75,
            },
            "compressor": {
                "threshold_db": -10.0,
                "ratio": 4.5,
                "attack_ms": 12.0,
                "release_ms": 60.0,
                "knee_db": 8.0,
                "makeup_db": 2.0,
                "mix": 0.85,
            },
            "modulation": {
                "base_delay_ms": 8.0,
                "rate_hz": 1.5,
                "depth_cents": 18.0,
                "drift": 0.35,
                "stereo_phase": 0.45,
                "mix": 0.60,
            },
            "delay": {
                "time_ms": 48.37,
                "feedback": 0.45,
                "ping_pong": 0.35,
                "damping_hz": 4200.0,
                "highpass_hz": 240.0,
                "mix": 0.50,
            },
            "reverb": {
                "predelay_ms": 14.37,
                "size": 0.503,
                "decay_s": 1.2,
                "damping": 0.40,
                "width": 0.75,
                "mix": 0.45,
            },
            "bitcrusher": {
                "bit_depth": 6.5,
                "downsample": 7.3,
                "jitter": 0.35,
                "tone_hz": 6400.0,
                "mix": 0.8,
            },
            "tremolo": {
                "rate_hz": 5.5,
                "depth": 0.75,
                "shape": 0.45,
                "stereo_phase": 95.0,
                "symmetry": 0.38,
            },
            "resonator": {
                "root_hz": 210.0,
                "character": 0.35,
                "decay": 0.62,
                "brightness": 0.58,
                "stereo_spread": 0.48,
                "mix": 0.7,
            },
            "shifter": {
                "shift_hz": 68.0,
                "stereo_offset": 11.0,
                "feedback": 0.38,
                "tone_hz": 7200.0,
                "mix": 0.75,
            },
        }

        ste_params = {("bitcrusher", "downsample"), ("bitcrusher", "jitter")}

        checked = 0
        audio_f64 = audio.to(torch.float64)
        target_f64 = torch.roll(audio_f64, shifts=17, dims=-1) * 0.8 + 0.05
        target_f32 = target_f64.to(torch.float32)
        for effect_type, _desc, params in EFFECTS:
            renderer = RENDERERS[effect_type]
            base = active_configs[effect_type]
            for entry in params:
                pname = entry[0]
                lo = float(entry[2])
                hi = float(entry[3])
                span = hi - lo

                p_f32 = torch.tensor(float(base[pname]), dtype=torch.float32, requires_grad=True)
                cp_f32 = dict(base)
                cp_f32[pname] = p_f32
                out_f32 = renderer(audio, sr, cp_f32, fast=True)
                ((out_f32 - target_f32) ** 2).mean().backward()
                grad_f32 = float(p_f32.grad.item())
                self.assertTrue(math.isfinite(grad_f32), "Non-finite f32 grad for %s.%s" % (effect_type, pname))
                self.assertGreater(abs(grad_f32), 1e-11, "Zero f32 grad for %s.%s" % (effect_type, pname))

                p_tensor = torch.tensor(float(base[pname]), dtype=torch.float64, requires_grad=True)
                call_params = dict(base)
                call_params[pname] = p_tensor
                out = renderer(audio_f64, sr, call_params)
                loss = ((out - target_f64) ** 2).mean()
                loss.backward()
                grad = float(p_tensor.grad.item())
                self.assertTrue(math.isfinite(grad), "Non-finite grad for %s.%s" % (effect_type, pname))
                self.assertGreater(abs(grad), 1e-11, "Zero grad for %s.%s" % (effect_type, pname))

                if (effect_type, pname) not in ste_params:
                    eps = max(1e-5 * span, 1e-6)
                    if effect_type == "delay" and pname == "time_ms":
                        eps = 1e-4
                    if effect_type == "reverb" and pname == "predelay_ms":
                        eps = 1e-5
                    if effect_type == "reverb" and pname == "size":
                        eps = 1e-6
                    p_plus = dict(base)
                    p_minus = dict(base)
                    p_plus[pname] = min(hi, float(base[pname]) + eps)
                    p_minus[pname] = max(lo, float(base[pname]) - eps)
                    actual_step = p_plus[pname] - p_minus[pname]
                    with torch.no_grad():
                        loss_p = float(((renderer(audio_f64, sr, p_plus) - target_f64) ** 2).mean().item())
                        loss_m = float(((renderer(audio_f64, sr, p_minus) - target_f64) ** 2).mean().item())
                    fd_grad = (loss_p - loss_m) / actual_step
                    rel_err = abs(grad - fd_grad) / max(abs(grad), abs(fd_grad), 1e-9)
                    self.assertLess(
                        rel_err,
                        0.05,
                        "FD mismatch for %s.%s: autodiff=%g fd=%g rel=%g"
                        % (effect_type, pname, grad, fd_grad, rel_err),
                    )
                checked += 1

        self.assertEqual(75, checked)

    def test_bitcrusher_transient_gradients_and_single_input_grad_path(self) -> None:
        sr = 48000.0
        n = int(0.12 * sr)
        t = torch.arange(n, dtype=torch.float32) / sr
        env = torch.exp(-28.0 * t)
        transient = torch.stack(
            [
                env * torch.sin(2.0 * math.pi * 440.0 * t),
                env * torch.sin(2.0 * math.pi * 660.0 * t + 0.3),
            ],
            dim=0,
        ).unsqueeze(0)
        target = torch.roll(transient, shifts=9, dims=-1) * 0.7

        cfg = {"bit_depth": 6.0, "downsample": 8.5, "jitter": 0.4, "tone_hz": 5500.0, "mix": 0.85}
        for fast in (False, True):
            for pname in ("bit_depth", "downsample", "jitter", "tone_hz", "mix"):
                p = torch.tensor(cfg[pname], dtype=torch.float32, requires_grad=True)
                cp = dict(cfg)
                cp[pname] = p
                out = bitcrusher.render(transient, sr, cp, fast=fast)
                ((out - target) ** 2).mean().backward()
                self.assertTrue(torch.isfinite(p.grad).item())
                self.assertGreater(abs(float(p.grad.item())), 1e-9)

        x_in = transient.to(torch.float64).clone().requires_grad_(True)
        p_ds = torch.tensor(6.0, dtype=torch.float64, requires_grad=True)
        p_jit = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
        cp_both = {"bit_depth": 8.0, "downsample": p_ds, "jitter": p_jit, "tone_hz": 9000.0, "mix": 1.0}
        out_both = bitcrusher.render(x_in, sr, cp_both, fast=False)
        out_both.sum().backward()
        gx_with_surrogate = x_in.grad.detach().clone()

        x_in2 = transient.to(torch.float64).clone().requires_grad_(True)
        cp_fixed = {"bit_depth": 8.0, "downsample": 6.0, "jitter": 0.3, "tone_hz": 9000.0, "mix": 1.0}
        out_fixed = bitcrusher.render(x_in2, sr, cp_fixed, fast=False)
        out_fixed.sum().backward()
        gx_without_surrogate = x_in2.grad.detach().clone()

        self.assertLess(float((gx_with_surrogate - gx_without_surrogate).abs().max().item()), 1e-12)


class CausalityAndWraparoundTests(unittest.TestCase):
    def test_last_sample_impulse_has_zero_wraparound(self) -> None:
        sr = 48000.0
        length = 16384
        impulse = torch.zeros((1, 2, length), dtype=torch.float32)
        impulse[:, :, -1] = 1.0

        configs = {
            "filter": {"hpf_freq_hz": 300.0, "hpf_q": 2.0, "lpf_freq_hz": 2400.0, "lpf_q": 2.0},
            "eq": {"low_shelf_gain_db": 8.0, "band1_gain_db": -9.0, "band1_q_factor": 4.0, "high_shelf_gain_db": 6.0},
            "saturation": {"drive_db": 18.0, "topology": 0.5, "asymmetry": 0.2, "tone_hz": 3000.0, "grit": 0.3, "hiss": 0.5, "mix": 1.0},
            "compressor": {"threshold_db": -24.0, "ratio": 8.0, "attack_ms": 5.0, "release_ms": 80.0, "knee_db": 4.0, "makeup_db": 6.0, "mix": 1.0},
            "modulation": {"base_delay_ms": 5.0, "rate_hz": 2.0, "depth_cents": 30.0, "drift": 0.5, "stereo_phase": 0.5, "mix": 1.0},
            "delay": {"time_ms": 120.0, "feedback": 0.80, "ping_pong": 0.9, "damping_hz": 3000.0, "highpass_hz": 120.0, "mix": 1.0},
            "reverb": {"predelay_ms": 25.0, "size": 0.9, "decay_s": 4.2, "damping": 0.2, "width": 1.0, "mix": 1.0},
            "bitcrusher": {"bit_depth": 4.0, "downsample": 16.0, "jitter": 0.8, "tone_hz": 2000.0, "mix": 1.0},
            "tremolo": {"rate_hz": 12.0, "depth": 1.0, "shape": 0.8, "stereo_phase": 180.0, "symmetry": 0.25},
            "resonator": {"root_hz": 55.0, "character": 1.0, "decay": 0.96, "brightness": 0.9, "stereo_spread": 1.0, "mix": 1.0},
            "shifter": {"shift_hz": 300.0, "stereo_offset": 30.0, "feedback": 0.72, "tone_hz": 3000.0, "mix": 1.0},
        }
        for name, cfg in configs.items():
            for fast in (False, True):
                out = RENDERERS[name](impulse, sr, cfg, fast=fast)
                prefix_peak = float(out[:, :, :-1].abs().max().item())
                tol = 1e-5 if (not fast or name in ("bitcrusher", "tremolo", "resonator", "shifter")) else 5e-5
                self.assertLess(prefix_peak, tol, "Wraparound detected in %s (fast=%s): %g" % (name, fast, prefix_peak))

    def test_silence_stays_silent_including_saturation_hiss(self) -> None:
        sr = 48000.0
        silence = torch.zeros((1, 2, 8192), dtype=torch.float32)
        for name, renderer in RENDERERS.items():
            params = {k: v["default"] for k, v in PARAM_SPECS[name].items()}
            if name == "saturation":
                params["hiss"] = 1.0
                params["asymmetry"] = 0.35
                params["mix"] = 1.0
            out = renderer(silence, sr, params)
            peak = float(out.abs().max().item())
            self.assertLess(peak, 1e-6, "Silence floor violated in %s: %g" % (name, peak))

    def test_saturation_dry_path_exact_15_sample_group_delay(self) -> None:
        sr = 48000.0
        length = 256
        imp = torch.zeros((1, 2, length), dtype=torch.float32)
        imp[:, :, 32] = 0.1
        out_wet = saturation.render(
            imp,
            sr,
            {
                "drive_db": 0.0,
                "topology": 0.5,
                "asymmetry": 0.0,
                "tone_hz": 18000.0,
                "grit": 0.0,
                "hiss": 0.0,
                "mix": 1.0,
            },
        )
        out_dry = saturation.render(
            imp,
            sr,
            {
                "drive_db": 0.0,
                "topology": 0.5,
                "asymmetry": 0.0,
                "tone_hz": 18000.0,
                "grit": 0.0,
                "hiss": 0.0,
                "mix": 0.0,
            },
        )
        peak_wet = int(torch.argmax(out_wet[0, 0]).item())
        peak_dry = int(torch.argmax(out_dry[0, 0]).item())
        self.assertEqual(32 + 15, peak_dry)
        self.assertEqual(32 + 15, peak_wet)


class ExactCausalReferenceParityTests(unittest.TestCase):
    def test_all_effects_match_causal_reference_across_sample_rates(self) -> None:
        for sr in (44100.0, 48000.0, 96000.0):
            dur = 0.09 if sr < 90000.0 else 0.05
            audio = _make_test_signal(sr, duration_s=dur, seed=int(sr) % 97)
            x_np = audio[0].numpy().astype(np.float64)

            p_filt = {"hpf_freq_hz": 320.0, "hpf_q": 1.6, "lpf_freq_hz": 3100.0, "lpf_q": 1.4}
            y_filt = sculpting_filter.render(audio, sr, p_filt)[0].numpy().astype(np.float64)
            self.assertLess(_relative_rms_error_db(y_filt, _ref_filter(x_np, sr, p_filt)), -85.0)

            p_eq = {
                "low_shelf_gain_db": 4.5,
                "low_shelf_cutoff_freq": 160.0,
                "low_shelf_q_factor": 0.85,
                "band0_gain_db": -5.0,
                "band0_cutoff_freq": 420.0,
                "band0_q_factor": 1.8,
                "band2_gain_db": 5.5,
                "band2_cutoff_freq": 2800.0,
                "band2_q_factor": 1.4,
                "high_shelf_gain_db": -4.0,
                "high_shelf_cutoff_freq": 8500.0,
                "high_shelf_q_factor": 0.8,
            }
            y_eq = eq.render(audio, sr, p_eq)[0].numpy().astype(np.float64)
            self.assertLess(_relative_rms_error_db(y_eq, _ref_eq(x_np, sr, p_eq)), -85.0)

            p_sat = {
                "drive_db": 18.0,
                "topology": 0.3,
                "asymmetry": 0.15,
                "tone_hz": 5200.0,
                "grit": 0.25,
                "hiss": 0.3,
                "mix": 0.8,
            }
            y_sat = saturation.render(audio, sr, p_sat)[0].numpy().astype(np.float64)
            self.assertLess(_relative_rms_error_db(y_sat, _ref_saturation(x_np, sr, p_sat)), -80.0)

            p_comp = {
                "threshold_db": -22.0,
                "ratio": 5.0,
                "attack_ms": 8.0,
                "release_ms": 60.0,
                "knee_db": 6.0,
                "makeup_db": 3.0,
                "mix": 0.9,
            }
            y_comp = compressor.render(audio, sr, p_comp)[0].numpy().astype(np.float64)
            self.assertLess(_relative_rms_error_db(y_comp, _ref_compressor(x_np, sr, p_comp)), -80.0)

            p_mod = {
                "base_delay_ms": 6.5,
                "rate_hz": 2.2,
                "depth_cents": 22.0,
                "drift": 0.45,
                "stereo_phase": 0.65,
                "mix": 0.75,
            }
            y_mod = modulation.render(audio, sr, p_mod)[0].numpy().astype(np.float64)
            self.assertLess(_relative_rms_error_db(y_mod, _ref_modulation(x_np, sr, p_mod)), -80.0)

            p_del = {
                "time_ms": 37.3,
                "feedback": 0.65,
                "ping_pong": 0.75,
                "damping_hz": 3800.0,
                "highpass_hz": 260.0,
                "mix": 0.65,
            }
            y_del = delay.render(audio, sr, p_del)[0].numpy().astype(np.float64)
            self.assertLess(_relative_rms_error_db(y_del, _ref_delay(x_np, sr, p_del)), -85.0)

            p_rev = {
                "predelay_ms": 15.0,
                "size": 0.55,
                "decay_s": 1.4,
                "damping": 0.45,
                "width": 0.85,
                "mix": 0.45,
            }
            y_rev = reverb.render(audio, sr, p_rev)[0].numpy().astype(np.float64)
            ir = reverb.build_ir(sr, p_rev, 1, torch.device("cpu"))[0].numpy()
            wet_ref = np.stack(
                [
                    signal.oaconvolve(x_np[0], ir[0], mode="full")[: x_np.shape[1]],
                    signal.oaconvolve(x_np[1], ir[1], mode="full")[: x_np.shape[1]],
                ],
                axis=0,
            )
            dry_g = math.cos(0.5 * math.pi * p_rev["mix"])
            wet_g = math.sin(0.5 * math.pi * p_rev["mix"])
            self.assertLess(_relative_rms_error_db(y_rev, dry_g * x_np + wet_g * wet_ref), -90.0)

            p_crush = {"bit_depth": 5.5, "downsample": 9.2, "jitter": 0.45, "tone_hz": 6200.0, "mix": 0.85}
            y_crush = bitcrusher.render(audio, sr, p_crush)[0].numpy().astype(np.float64)
            self.assertLess(_relative_rms_error_db(y_crush, _ref_bitcrusher(x_np, sr, p_crush)), -85.0)

            p_trem = {"rate_hz": 6.4, "depth": 0.85, "shape": 0.55, "stereo_phase": 115.0, "symmetry": 0.32}
            y_trem = tremolo.render(audio, sr, p_trem)[0].numpy().astype(np.float64)
            self.assertLess(_relative_rms_error_db(y_trem, _ref_tremolo(x_np, sr, p_trem)), -85.0)

            p_res = {
                "root_hz": 185.0,
                "character": 0.72,
                "decay": 0.78,
                "brightness": 0.68,
                "stereo_spread": 0.6,
                "mix": 0.8,
            }
            y_res = resonator.render(audio, sr, p_res)[0].numpy().astype(np.float64)
            self.assertLess(_relative_rms_error_db(y_res, _ref_resonator(x_np, sr, p_res)), -85.0)

            p_shf = {
                "shift_hz": 115.0,
                "stereo_offset": 14.0,
                "feedback": 0.52,
                "tone_hz": 7500.0,
                "mix": 0.8,
            }
            y_shf = shifter.render(audio, sr, p_shf)[0].numpy().astype(np.float64)
            self.assertLess(_relative_rms_error_db(y_shf, _ref_shifter(x_np, sr, p_shf)), -85.0)

    def test_reverb_cross_rate_energy_consistency(self) -> None:
        p_rev = {"predelay_ms": 20.0, "size": 0.6, "decay_s": 1.8, "damping": 0.4, "width": 0.85, "mix": 1.0}
        energies = []
        for sr in (44100.0, 48000.0, 96000.0):
            ir = reverb.build_ir(sr, p_rev, 1, torch.device("cpu"))[0].numpy()
            e = float(0.5 * np.sum(ir ** 2))
            energies.append(e)
            self.assertAlmostEqual(1.0, e, places=5)
        self.assertLess(max(energies) - min(energies), 1e-5)


class ChainAndMorphTests(unittest.TestCase):
    def test_amount_morph_zero_is_transparent(self) -> None:
        sr = 48000.0
        audio = _make_test_signal(sr, duration_s=0.15, seed=3)
        chain = get_recipe("dreamy_shoegaze")
        out_zero = render_chain(audio, sr, chain, amount=0.0)
        shift = HALFBAND_GROUP_DELAY_1X
        diff = (out_zero[:, :, shift:] - audio[:, :, :-shift]).abs().max().item()
        self.assertLess(diff, 1e-5)

    def test_batched_chain_and_mps(self) -> None:
        sr = 48000.0
        audio = _make_test_signal(sr, duration_s=0.1, seed=5).repeat(3, 1, 1)
        chain = DifferentiableChain(get_recipe("warm_analog"))
        drive_batch = torch.tensor([4.0, 14.0, 26.0], requires_grad=True)
        out = chain(audio, sr, param_overrides={"saturation-1": {"drive_db": drive_batch}})
        self.assertEqual((3, 2, audio.shape[2]), tuple(out.shape))
        out.pow(2).mean().backward()
        self.assertTrue(torch.isfinite(drive_batch.grad).all().item())
        self.assertGreater(float(drive_batch.grad.abs().min().item()), 1e-8)

        if torch.backends.mps.is_available():
            dev = torch.device("mps")
            audio_mps = audio[:1].to(dev)
            drive_mps = torch.tensor([14.0], device=dev, requires_grad=True)
            out_mps = chain(audio_mps, sr, param_overrides={"saturation-1": {"drive_db": drive_mps}})
            self.assertEqual(dev.type, out_mps.device.type)
            out_mps.pow(2).mean().backward()
            self.assertTrue(torch.isfinite(drive_mps.grad).all().item())
            err = _relative_rms_error_db(out_mps[0].detach().cpu().numpy(), out[1].detach().cpu().numpy())
            self.assertLess(err, -80.0)


class AcousticRecipeTests(unittest.TestCase):
    def test_all_16_recipes_exist_and_satisfy_acoustic_assertions(self) -> None:
        self.assertEqual(16, len(REFERENCE_RECIPES))
        sr = 48000.0

        rng = np.random.default_rng(123)
        noise_len = int(sr * 1.5)
        white = torch.from_numpy((0.12 * rng.standard_normal((1, 2, noise_len))).astype(np.float32))

        t_sine = np.arange(int(sr * 0.5), dtype=np.float64) / sr
        sine_440 = torch.from_numpy(
            np.tile((0.25 * np.sin(2.0 * math.pi * 440.0 * t_sine)).astype(np.float32), (1, 2, 1))
        )

        imp_4s = torch.zeros((1, 2, int(sr * 4.0)), dtype=torch.float32)
        imp_4s[:, :, 100] = 0.8

        y_tel = render_chain(white, sr, get_recipe("telephone"))[0].numpy()
        tel_mid = _band_energy_db(y_tel, sr, 900.0, 2000.0)
        tel_lo = _band_energy_db(y_tel, sr, 40.0, 250.0)
        tel_hi = _band_energy_db(y_tel, sr, 4200.0, 14000.0)
        self.assertGreater(tel_mid - tel_lo, 20.0)
        self.assertGreater(tel_mid - tel_hi, 20.0)

        y_uw = render_chain(white, sr, get_recipe("underwater"))[0].numpy()
        uw_lo = _band_energy_db(y_uw, sr, 60.0, 400.0)
        uw_hi = _band_energy_db(y_uw, sr, 1000.0, 12000.0)
        self.assertGreater(uw_lo - uw_hi, 24.0)

        y_cat = render_chain(imp_4s, sr, get_recipe("cathedral"))[0].numpy()
        cat_early = float(np.sqrt(np.mean(y_cat[:, int(0.1 * sr) : int(0.6 * sr)] ** 2)))
        cat_late = float(np.sqrt(np.mean(y_cat[:, int(2.6 * sr) : int(3.4 * sr)] ** 2)))
        cat_drop_db = 20.0 * math.log10(max(cat_early, 1e-12) / max(cat_late, 1e-12))
        cat_t60_s = 60.0 * (3.0 - 0.35) / max(cat_drop_db, 1e-6)
        self.assertGreater(cat_t60_s, 2.5)

        y_club = render_chain(imp_4s, sr, get_recipe("small_jazz_club"))[0].numpy()
        club_early = float(np.sqrt(np.mean(y_club[:, int(0.05 * sr) : int(0.35 * sr)] ** 2)))
        club_late = float(np.sqrt(np.mean(y_club[:, int(1.0 * sr) : int(1.5 * sr)] ** 2)))
        club_drop_db = 20.0 * math.log10(max(club_early, 1e-12) / max(club_late, 1e-12))
        club_t60_s = 60.0 * (1.25 - 0.20) / max(club_drop_db, 1e-6)
        self.assertLess(club_t60_s, 1.0)

        def measure_thd_db(recipe_name: str) -> float:
            y = render_chain(sine_440, sr, get_recipe(recipe_name))[0, 0].numpy()
            seg = y[int(0.1 * sr) :] * np.hanning(len(y) - int(0.1 * sr))
            mag2 = np.abs(np.fft.rfft(seg)) ** 2
            freqs = np.fft.rfftfreq(len(seg), d=1.0 / sr)
            fund = float(np.sum(mag2[(freqs >= 410.0) & (freqs <= 470.0)]))
            harm = float(np.sum(mag2[(freqs >= 750.0) & (freqs <= 12000.0)]))
            return 10.0 * math.log10(max(harm, 1e-20) / max(fund, 1e-20))

        thd_crunch = measure_thd_db("crunchy_overdrive")
        thd_fuzz = measure_thd_db("fuzzy_garage")
        self.assertGreater(thd_crunch, -22.0)
        self.assertGreater(thd_fuzz, -12.0)
        self.assertGreater(thd_fuzz, thd_crunch)

        y_bright = render_chain(white, sr, get_recipe("bright_airy"))[0].numpy()
        self.assertGreater(
            _band_energy_db(y_bright, sr, 7000.0, 15000.0) - _band_energy_db(y_bright, sr, 200.0, 1500.0),
            4.0,
        )

        y_warm = render_chain(white, sr, get_recipe("warm_analog"))[0].numpy()
        self.assertGreater(
            _band_energy_db(y_warm, sr, 60.0, 320.0) - _band_energy_db(y_warm, sr, 6000.0, 15000.0),
            5.0,
        )

        y_cass = render_chain(white, sr, get_recipe("worn_cassette"))[0].numpy()
        self.assertGreater(
            _band_energy_db(y_cass, sr, 200.0, 2000.0) - _band_energy_db(y_cass, sr, 9000.0, 16000.0),
            8.0,
        )

        y_mega = render_chain(white, sr, get_recipe("am_radio_megaphone"))[0].numpy()
        mega_mid = _band_energy_db(y_mega, sr, 1000.0, 2200.0)
        self.assertGreater(mega_mid - _band_energy_db(y_mega, sr, 40.0, 350.0), 22.0)
        self.assertGreater(mega_mid - _band_energy_db(y_mega, sr, 4200.0, 14000.0), 22.0)

        y_slap = render_chain(imp_4s[:, :, : int(sr * 0.6)], sr, get_recipe("slapback"))[0].numpy()
        slap_idx = int(round(0.095 * sr)) + 100 + HALFBAND_GROUP_DELAY_1X
        slap_window = y_slap[:, slap_idx - 200 : slap_idx + 200]
        self.assertGreater(float(np.max(np.abs(slap_window))), 0.05)

        y_dub = render_chain(imp_4s[:, :, : int(sr * 1.5)], sr, get_recipe("dub_tape_echo"))[0].numpy()
        echo1_idx = int(round(0.330 * sr)) + 100 + HALFBAND_GROUP_DELAY_1X
        echo2_idx = int(round(0.660 * sr)) + 100 + HALFBAND_GROUP_DELAY_1X
        self.assertGreater(float(np.max(np.abs(y_dub[:, echo1_idx - 200 : echo1_idx + 200]))), 0.05)
        self.assertGreater(float(np.max(np.abs(y_dub[:, echo2_idx - 200 : echo2_idx + 200]))), 0.02)

        y_dark = render_chain(white, sr, get_recipe("dark_ambient"))[0].numpy()
        self.assertGreater(
            _band_energy_db(y_dark, sr, 80.0, 600.0) - _band_energy_db(y_dark, sr, 4500.0, 14000.0),
            18.0,
        )

        y_shoe = render_chain(imp_4s, sr, get_recipe("dreamy_shoegaze"))[0].numpy()
        shoe_early = float(np.sqrt(np.mean(y_shoe[:, int(0.1 * sr) : int(0.6 * sr)] ** 2)))
        shoe_late = float(np.sqrt(np.mean(y_shoe[:, int(2.2 * sr) : int(3.0 * sr)] ** 2)))
        shoe_drop_db = 20.0 * math.log10(max(shoe_early, 1e-12) / max(shoe_late, 1e-12))
        shoe_t60_s = 60.0 * (2.6 - 0.35) / max(shoe_drop_db, 1e-6)
        self.assertGreater(shoe_t60_s, 2.2)

        burst = torch.zeros((1, 2, int(sr * 0.6)), dtype=torch.float32)
        burst[:, :, 1000:4000] = 0.7
        burst[:, :, 8000:20000] = 0.1
        y_punch = render_chain(burst, sr, get_recipe("punchy_drums"))[0].numpy()
        self.assertTrue(np.all(np.isfinite(y_punch)))

        y_vocal = render_chain(white, sr, get_recipe("studio_vocal_polish"))[0].numpy()
        self.assertTrue(np.all(np.isfinite(y_vocal)))
        self.assertGreater(
            _band_energy_db(y_vocal, sr, 2500.0, 14000.0) - _band_energy_db(y_vocal, sr, 20.0, 55.0),
            10.0,
        )

        for name in list_recipes():
            y_all = render_chain(white[:, :, : int(sr * 0.25)], sr, get_recipe(name))
            self.assertTrue(torch.isfinite(y_all).all().item(), "Non-finite output for recipe %s" % name)


class CreativeEffectsSpecTests(unittest.TestCase):
    def test_shifter_single_tone_upper_sideband_and_suppression(self) -> None:
        sr = 48000.0
        n = int(sr * 1.0)
        t = np.arange(n, dtype=np.float64) / sr
        tone = torch.from_numpy(np.tile((0.5 * np.cos(2.0 * math.pi * 1000.0 * t)).astype(np.float32), (1, 2, 1)))
        cfg = {"shift_hz": 200.0, "stereo_offset": 0.0, "feedback": 0.0, "tone_hz": 18000.0, "mix": 1.0}
        for fast in (False, True):
            y = shifter.render(tone, sr, cfg, fast=fast)[0, 0].numpy()
            seg = y[8000:] * np.hanning(n - 8000)
            spec = np.abs(np.fft.rfft(seg))
            freqs = np.fft.rfftfreq(len(seg), d=1.0 / sr)
            peak_f = float(freqs[int(np.argmax(spec))])
            self.assertAlmostEqual(1200.0, peak_f, delta=3.0)
            usb = float(np.max(spec[(freqs >= 1180.0) & (freqs <= 1220.0)]))
            lsb = float(np.max(spec[(freqs >= 780.0) & (freqs <= 820.0)]))
            supp_db = 20.0 * math.log10(usb / max(lsb, 1e-12))
            self.assertGreater(supp_db, 40.0)

    def test_tremolo_exact_zero_shape_limit(self) -> None:
        sr = 48000.0
        audio = _make_test_signal(sr, duration_s=0.2, seed=21)
        shape_zero = torch.tensor(0.0, dtype=torch.float32, requires_grad=True)
        out_zero = tremolo.render(
            audio,
            sr,
            {"rate_hz": 4.0, "depth": 0.8, "shape": shape_zero, "stereo_phase": 90.0, "symmetry": 0.5},
        )
        out_zero.pow(2).mean().backward()
        self.assertTrue(torch.isfinite(shape_zero.grad).item())
        out_tiny = tremolo.render(
            audio,
            sr,
            {"rate_hz": 4.0, "depth": 0.8, "shape": 1e-4, "stereo_phase": 90.0, "symmetry": 0.5},
        )
        self.assertLess(float((out_zero.detach() - out_tiny).abs().max().item()), 1e-6)

    def test_resonator_and_shifter_fast_vs_exact_spectral_parity(self) -> None:
        sr = 48000.0
        audio = _make_test_signal(sr, duration_s=0.6, seed=31)
        for name, cfg in (
            (
                "resonator",
                {"root_hz": 110.0, "character": 0.85, "decay": 0.88, "brightness": 0.7, "stereo_spread": 0.7, "mix": 0.85},
            ),
            (
                "shifter",
                {"shift_hz": 120.0, "stereo_offset": 12.0, "feedback": 0.55, "tone_hz": 8000.0, "mix": 0.85},
            ),
        ):
            y_exact = RENDERERS[name](audio, sr, cfg, fast=False)[0].numpy()
            y_fast = RENDERERS[name](audio, sr, cfg, fast=True)[0].numpy()
            s1 = np.log1p(np.abs(np.fft.rfft(y_exact, axis=-1))).reshape(-1)
            s2 = np.log1p(np.abs(np.fft.rfft(y_fast, axis=-1))).reshape(-1)
            cos = float(np.dot(s1, s2) / (np.linalg.norm(s1) * np.linalg.norm(s2)))
            self.assertGreater(cos, 0.999)

    def test_amount_morph_zero_transparent_across_all_11_effects(self) -> None:
        sr = 48000.0
        audio = _make_test_signal(sr, duration_s=0.15, seed=9)
        chain = [
            {"effect_type": etype, "parameters": {k: 0.5 * (v["min"] + v["max"]) for k, v in PARAM_SPECS[etype].items()}}
            for etype in RENDERERS
            if etype != "filter"
        ]
        out_zero = render_chain(audio, sr, chain, amount=0.0)
        shift = HALFBAND_GROUP_DELAY_1X
        diff = float((out_zero[:, :, shift:] - audio[:, :, :-shift]).abs().max().item())
        self.assertLess(diff, 1e-5)


if __name__ == "__main__":
    unittest.main()
