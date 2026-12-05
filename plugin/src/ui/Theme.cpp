#include "Theme.h"

#include <BinaryData.h>

#include <atomic>
#include <cmath>

namespace semantifx::ui
{
namespace
{
Palette makeDark()
{
    Palette p;
    p.surface = juce::Colour (0xff151e1a);
    p.surfaceContainerLow = juce::Colour (0xff1b2521);
    p.surfaceContainer = juce::Colour (0xff222d28);
    p.surfaceContainerHigh = juce::Colour (0xff2b3732);
    p.surfaceContainerHighest = juce::Colour (0xff36433e);
    p.onSurface = juce::Colour (0xffe2eae6);
    p.onSurfaceVariant = juce::Colour (0xffa6b1ac);
    p.outline = juce::Colour (0xff76807c);
    p.outlineVariant = juce::Colour (0xff38433e);
    p.primary = juce::Colour (0xfffb84b8);
    p.onPrimary = juce::Colour (0xff37001e);
    p.primaryContainer = juce::Colour (0xff9f1e63);
    p.onPrimaryContainer = juce::Colour (0xfffcedf3);
    p.secondaryContainer = juce::Colour (0xff224937);
    p.onSecondaryContainer = juce::Colour (0xffc5e8d5);
    p.tertiary = juce::Colour (0xff7abcff);
    p.tertiaryContainer = juce::Colour (0xff0b4378);
    p.onTertiaryContainer = juce::Colour (0xffd5eaff);
    p.wash = p.primary.withAlpha (0.24f);
    p.tint = p.tertiary.withAlpha (0.055f);
    p.danger = juce::Colour (0xfff28b82);
    p.success = juce::Colour (0xff8fd5b0);
    p.shadow = juce::Colour (0xff000000);
    p.scrim = juce::Colour (0xff000000).withAlpha (0.32f);
    return p;
}

Palette makeLight()
{
    Palette p;
    p.surface = juce::Colour (0xffe3ece8);
    p.surfaceContainerLow = juce::Colour (0xffdae4df);
    p.surfaceContainer = juce::Colour (0xffd0dcd7);
    p.surfaceContainerHigh = juce::Colour (0xffc5d3cd);
    p.surfaceContainerHighest = juce::Colour (0xffb8c6c0);
    p.onSurface = juce::Colour (0xff0b1410);
    p.onSurfaceVariant = juce::Colour (0xff404b46);
    p.outline = juce::Colour (0xff67726d);
    p.outlineVariant = juce::Colour (0xffabb8b2);
    p.primary = juce::Colour (0xff9f1e63);
    p.onPrimary = juce::Colour (0xfffdf6f9);
    p.primaryContainer = juce::Colour (0xfff9b8d2);
    p.onPrimaryContainer = juce::Colour (0xff490028);
    p.secondaryContainer = juce::Colour (0xffaad3ba);
    p.onSecondaryContainer = juce::Colour (0xff002813);
    p.tertiary = juce::Colour (0xff2863ab);
    p.tertiaryContainer = juce::Colour (0xffb3d4fe);
    p.onTertiaryContainer = juce::Colour (0xff001d4a);
    p.wash = p.primary.withAlpha (0.22f);
    p.tint = p.tertiary.withAlpha (0.06f);
    p.danger = juce::Colour (0xffb3261e);
    p.success = juce::Colour (0xff2e7d55);
    p.shadow = juce::Colour (0xff1a2620);
    p.scrim = juce::Colour (0xff0b1410).withAlpha (0.18f);
    return p;
}

std::atomic<int> gThemeMode { static_cast<int> (ThemeMode::Dark) };

const std::array<EffectIdentity, protocol::kEffectTypeCount> kIdentities {{
    { "Filter", "Filter", "High and low cut, 24 dB/oct" },
    { "EQ", "EQ", "Six musical bands" },
    { "Saturation", "Saturate", "Tube, tape and fuzz drive" },
    { "Compressor", "Comp", "Dynamics, punch and glue" },
    { "Modulation", "Mod", "Chorus, flanger and tape wobble" },
    { "Delay", "Delay", "Stereo and ping-pong echoes" },
    { "Reverb", "Reverb", "Rooms, plates and halls" },
    { "Bitcrusher", "Crush", "Bit depth and sample-rate lo-fi" },
    { "Tremolo", "Trem", "Rhythmic amplitude chop and stereo pan" },
    { "Resonator", "Reson", "Strings, formants and metallic bells" },
    { "Shifter", "Shift", "Bode frequency shift and barberpole feedback" },
}};

const std::array<const char*, 6> kEqBandLong {{ "Low shelf", "Low mid", "Mid", "Presence", "Brilliance", "High shelf" }};

juce::Typeface::Ptr loadTypeface (const char* data, int size)
{
    return juce::Typeface::createSystemTypefaceFor (data, static_cast<std::size_t> (size));
}

struct Typefaces
{
    juce::Typeface::Ptr regular;
    juce::Typeface::Ptr medium;
    juce::Typeface::Ptr semibold;
};

const Typefaces& typefaces()
{
    static const Typefaces cached = []
    {
        Typefaces t;
        t.regular = loadTypeface (BinaryData::GeistRegular_ttf, BinaryData::GeistRegular_ttfSize);
        t.medium = loadTypeface (BinaryData::GeistMedium_ttf, BinaryData::GeistMedium_ttfSize);
        t.semibold = loadTypeface (BinaryData::GeistSemiBold_ttf, BinaryData::GeistSemiBold_ttfSize);
        return t;
    }();
    return cached;
}

juce::Path svg (const char* d)
{
    return juce::Drawable::parseSVGPath (d);
}
}

const Palette& palette (ThemeMode mode) noexcept
{
    static const Palette dark = makeDark();
    static const Palette light = makeLight();
    return mode == ThemeMode::Light ? light : dark;
}

const Palette& pal() noexcept
{
    return palette (currentThemeMode());
}

ThemeMode currentThemeMode() noexcept
{
    return static_cast<ThemeMode> (gThemeMode.load (std::memory_order_relaxed));
}

void setCurrentThemeMode (ThemeMode mode) noexcept
{
    gThemeMode.store (static_cast<int> (mode), std::memory_order_relaxed);
}

const EffectIdentity& identityFor (int typeIndex) noexcept
{
    const int maxIdx = static_cast<int> (protocol::kEffectTypeCount) - 1;
    return kIdentities[static_cast<std::size_t> (std::clamp (typeIndex, 0, maxIdx))];
}

const char* eqBandLongName (int band) noexcept
{
    return kEqBandLong[static_cast<std::size_t> (std::clamp (band, 0, 5))];
}

namespace fonts
{
juce::Font ui (float size, Weight weight)
{
    const auto& t = typefaces();
    const auto& face = weight == Weight::semibold ? t.semibold : weight == Weight::medium ? t.medium : t.regular;
    if (face == nullptr)
        return juce::Font (juce::FontOptions {}.withPointHeight (size));
    return juce::Font (juce::FontOptions { face }.withPointHeight (size));
}

float textWidth (const juce::Font& font, const juce::String& text)
{
    return juce::GlyphArrangement::getStringWidth (font, text);
}
}

namespace glyphs
{
juce::Path effect (int typeIndex)
{
    const int maxIdx = static_cast<int> (protocol::kEffectTypeCount) - 1;
    switch (std::clamp (typeIndex, 0, maxIdx))
    {
        case 0: return svg ("M1.5 12.5c2.4 0 2.4-8 4.9-8h3.2c2.5 0 2.5 8 4.9 8");
        case 1: return svg ("M1.5 8h1.6c1.6 0 1.6-4.5 3.2-4.5S8 12.5 9.7 12.5 11.3 8 12.9 8h1.6");
        case 2: return svg ("M1.5 13h1.8c4.4 0 5-10 9.4-10h1.8");
        case 3: return svg ("M1.5 13.5 8 7l6.5-2.5");
        case 4: return svg ("M1.5 8c1.4-3.6 2.9-3.6 4.3 0s2.9 3.6 4.3 0 2.9-3.6 4.4 0");
        case 5: return svg ("M2.5 13V3M6.5 13V6M10.5 13V9M14.5 13v-1.6");
        case 6: return svg ("M3 2.5v11M6.3 5v6M9.6 6.6v2.8M12.9 7.5v1");
        case 7: return svg ("M1.5 8.5h2.2V4.6h2.2V3h2.2v3.4h2.2v5.2h2.2V13h1.8");
        case 8: return svg ("M1.5 12.5V5.5h2.6v7h1.8V3h2.6v9.5h1.8V7h2.6v5.5h1.6");
        case 9: return svg ("M1.5 13h1.6c.9 0 .9-10 1.7-10s.8 10 1.7 10h.8c.9 0 .9-7 1.7-7s.8 7 1.7 7h.8c.9 0 .9-4.4 1.7-4.4s.8 4.4 1.7 4.4h.2");
        default: return svg ("M3 13V8M6.5 13V6M10 13V9.5M13.5 13V7.5M2 3.5h9.5M10 1.8l1.7 1.7L10 5.2");
    }
}

juce::Path undo() { return svg ("M5.5 3.5 2.5 6.5l3 3M2.5 6.5h7a3.25 3.25 0 0 1 0 6.5H7.5"); }
juce::Path redo() { return svg ("M10.5 3.5l3 3-3 3M13.5 6.5h-7a3.25 3.25 0 0 0 0 6.5h2"); }
juce::Path history() { return svg ("M2 8a6 6 0 1 0 6-6 6.5 6.5 0 0 0-4.5 1.83L2 5.33M2 2v3.33h3.33M8 4.67V8l2.67 1.33"); }
juce::Path enter() { return svg ("M13 3.5V8a1 1 0 0 1-1 1H3.5M6.5 6 3.5 9l3 3"); }
juce::Path shuffle() { return svg ("M2 4.5h2.2c3.6 0 3.9 7 7.4 7H13.8M2 11.5h2.2c1.3 0 2.2-.9 2.9-2.1M9 6.6c.7-1.2 1.6-2.1 2.9-2.1h1.9M12 2.6l1.9 1.9L12 6.4M12 9.6l1.9 1.9L12 13.4"); }
juce::Path chip() { return svg ("M5.75 4.25h4.5a1.5 1.5 0 0 1 1.5 1.5v4.5a1.5 1.5 0 0 1-1.5 1.5h-4.5a1.5 1.5 0 0 1-1.5-1.5v-4.5a1.5 1.5 0 0 1 1.5-1.5zM6.5 2v2.25M9.5 2v2.25M6.5 11.75V14M9.5 11.75V14M2 6.5h2.25M2 9.5h2.25M11.75 6.5H14M11.75 9.5H14"); }
juce::Path play() { return svg ("M4.5 3v10l8.5-5z"); }
juce::Path stop() { return svg ("M5 4h6a1 1 0 0 1 1 1v6a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V5a1 1 0 0 1 1-1z"); }
juce::Path pin() { return svg ("M5.75 2.5h4.5l-.6 4.1 2.1 2.4h-7.5l2.1-2.4zM8 9v4.5"); }
juce::Path recapture() { return svg ("M14 8a6 6 0 1 1-6-6c1.68 0 3.29.67 4.5 1.83L14 5.33M14 2v3.33h-3.33"); }
juce::Path mic() { return svg ("M8 2a2 2 0 0 1 2 2v3.5a2 2 0 0 1-4 0V4a2 2 0 0 1 2-2zM3.5 7.5a4.5 4.5 0 0 0 9 0M8 12v2"); }
juce::Path micOff() { return svg ("M8 2a2 2 0 0 1 2 2v3.5a2 2 0 0 1-4 0V4a2 2 0 0 1 2-2zM3.5 7.5a4.5 4.5 0 0 0 9 0M8 12v2M2.5 2.5l11 11"); }
juce::Path ceiling() { return svg ("M2 3.5h12M2 12.5c1.6 0 1.9-5.5 3.6-5.5h4.8c1.7 0 2 5.5 3.6 5.5"); }
juce::Path wave() { return svg ("M2 7v2M4.4 5v6M6.8 2.5v11M9.2 5.5v5M11.6 4v8M14 7v2"); }
juce::Path chevronDown() { return svg ("M4.5 6.5 8 10l3.5-3.5"); }
juce::Path chevronLeft() { return svg ("M9.5 4.5 6 8l3.5 3.5"); }
juce::Path chevronRight() { return svg ("M6.5 4.5 10 8l-3.5 3.5"); }
juce::Path plus() { return svg ("M8 3.5v9M3.5 8h9"); }
juce::Path check() { return svg ("M3.2 8.4l3.1 3.1 6.5-7"); }
juce::Path close() { return svg ("M4 4l8 8M12 4l-8 8"); }
juce::Path trash() { return svg ("M3 4.5h10M6.5 4.5V3h3v1.5M4.5 4.5l.6 8.5h5.8l.6-8.5"); }
juce::Path power() { return svg ("M8 2.5v5M4.8 4.6a4.6 4.6 0 1 0 6.4 0"); }
juce::Path speaker() { return svg ("M2.5 6v4h2.5l3.5 3V3L5 6zM11 5.5a3.5 3.5 0 0 1 0 5M12.8 3.8a6 6 0 0 1 0 8.4"); }
juce::Path sun() { return svg ("M8 5.25a2.75 2.75 0 1 1 0 5.5 2.75 2.75 0 0 1 0-5.5zM8 1.5v1.5M8 13v1.5M1.5 8H3M13 8h1.5M3.4 3.4l1.06 1.06M11.54 11.54l1.06 1.06M3.4 12.6l1.06-1.06M11.54 4.46l1.06-1.06"); }
juce::Path moon() { return svg ("M13.5 9.6A5.75 5.75 0 1 1 6.4 2.5a4.6 4.6 0 0 0 7.1 7.1z"); }

juce::Path grip()
{
    juce::Path p;
    for (int row = 0; row < 3; ++row)
        for (int col = 0; col < 2; ++col)
            p.addEllipse (5.9f + 3.6f * static_cast<float> (col) - 1.1f, 3.0f + 5.0f * static_cast<float> (row) - 1.1f, 2.2f, 2.2f);
    return p;
}

juce::Path eqBand (int band, float gainDb)
{
    const float s = gainDb >= 0.0f ? 1.0f : -1.0f;
    const float a = std::abs (gainDb) < 0.05f ? 0.0f : std::clamp (std::abs (gainDb) / 6.0f, 0.45f, 1.0f) * 3.0f;
    const float mid = 8.0f;
    juce::Path p;
    if (band == 0 || band == 5)
    {
        const bool low = band == 0;
        const float yL = low ? mid - s * a : mid + s * a;
        const float yR = low ? mid + s * a : mid - s * a;
        const float x0 = low ? 4.5f : 6.0f;
        p.startNewSubPath (1.0f, yL);
        p.lineTo (x0, yL);
        p.cubicTo (x0 + 2.6f, yL, x0 + 2.9f, yR, x0 + 5.5f, yR);
        p.lineTo (15.0f, yR);
        return p;
    }
    const float base = mid + s * a * 0.5f;
    const float peak = mid - s * a * 1.5f;
    p.startNewSubPath (1.0f, base);
    p.lineTo (3.0f, base);
    p.cubicTo (5.2f, base, 5.6f, peak, 8.0f, peak);
    p.cubicTo (10.4f, peak, 10.8f, base, 13.0f, base);
    p.lineTo (15.0f, base);
    return p;
}
}

void drawGlyph (juce::Graphics& g, const juce::Path& glyph, juce::Rectangle<float> box,
                juce::Colour colour, float strokeWidth, bool filled)
{
    const float sx = box.getWidth() / 16.0f;
    const float sy = box.getHeight() / 16.0f;
    auto p = glyph;
    p.applyTransform (juce::AffineTransform::scale (sx, sy).translated (box.getX(), box.getY()));
    g.setColour (colour);
    if (filled)
        g.fillPath (p);
    else
        g.strokePath (p, juce::PathStrokeType (strokeWidth * 0.5f * (sx + sy), juce::PathStrokeType::curved,
                                               juce::PathStrokeType::rounded));
}

void drawText (juce::Graphics& g, const juce::String& text, juce::Rectangle<float> r,
               const juce::Font& font, juce::Colour colour, juce::Justification just)
{
    g.setFont (font);
    g.setColour (colour);
    g.drawText (text, r, just, true);
}

void drawFocusRing (juce::Graphics& g, juce::Rectangle<float> r, float radius)
{
    g.setColour (pal().primary.withAlpha (0.85f));
    g.drawRoundedRectangle (r.expanded (2.5f), radius + 2.5f, 1.5f);
}

void drawDashedPath (juce::Graphics& g, const juce::Path& path, float thickness, float dash, float gap)
{
    juce::Path dashed;
    const float lengths[] = { dash, gap };
    juce::PathStrokeType (thickness, juce::PathStrokeType::curved, juce::PathStrokeType::rounded)
        .createDashedStroke (dashed, path, lengths, 2);
    g.fillPath (dashed);
}

void drawHalo (juce::Graphics& g, juce::Point<float> centre, float coreRadius, float haloRadius)
{
    const auto& c = pal();
    g.setColour (c.wash);
    g.fillEllipse (juce::Rectangle<float> (haloRadius * 2.0f, haloRadius * 2.0f).withCentre (centre));
    g.setColour (c.primary);
    g.fillEllipse (juce::Rectangle<float> (coreRadius * 2.0f, coreRadius * 2.0f).withCentre (centre));
}

void drawHLine (juce::Graphics& g, float y, float x0, float x1, juce::Colour colour)
{
    const float h = hairline (g);
    g.setColour (colour);
    g.fillRect (juce::Rectangle<float> (x0, snapToPixel (g, y) - 0.5f * h, x1 - x0, h));
}

void drawVLine (juce::Graphics& g, float x, float y0, float y1, juce::Colour colour)
{
    const float h = hairline (g);
    g.setColour (colour);
    g.fillRect (juce::Rectangle<float> (snapToPixel (g, x) - 0.5f * h, y0, h, y1 - y0));
}

namespace format
{
juce::String minus()
{
    return juce::String::fromUTF8 ("\xe2\x88\x92");
}

juce::String signedNumber (double v, int decimals)
{
    const double scale = std::pow (10.0, decimals);
    const double rounded = std::round (v * scale) / scale;
    juce::String s = juce::String (std::abs (rounded), decimals);
    if (rounded < 0.0)
        return minus() + s;
    return s;
}

juce::String hz (double v)
{
    if (v >= 10000.0)
        return juce::String (v / 1000.0, 1).trimCharactersAtEnd ("0").trimCharactersAtEnd (".") + " kHz";
    if (v >= 1000.0)
        return juce::String (v / 1000.0, 2).trimCharactersAtEnd ("0").trimCharactersAtEnd (".") + " kHz";
    if (v >= 100.0)
        return juce::String (juce::roundToInt (v)) + " Hz";
    return juce::String (v, v < 10.0 ? 2 : 1).trimCharactersAtEnd ("0").trimCharactersAtEnd (".") + " Hz";
}

juce::String db (double v, bool sign, int decimals)
{
    const double scale = std::pow (10.0, decimals);
    const double rounded = std::round (v * scale) / scale;
    juce::String s = juce::String (std::abs (rounded), decimals);
    if (rounded < 0.0)
        s = minus() + s;
    else if (sign && rounded > 0.0)
        s = "+" + s;
    return s + " dB";
}

juce::String ms (double v)
{
    if (v >= 1000.0)
        return juce::String (v / 1000.0, 2) + " s";
    if (v < 10.0)
        return juce::String (v, 1) + " ms";
    return juce::String (juce::roundToInt (v)) + " ms";
}

juce::String seconds (double v)
{
    return juce::String (v, v < 10.0 ? 1 : 0) + " s";
}

juce::String percent (double ratio)
{
    return juce::String (juce::roundToInt (ratio * 100.0)) + "%";
}

juce::String parameter (const protocol::ParameterSpec& spec, float value)
{
    const juce::String name (spec.name);
    const juce::String unit (spec.unit);
    const double v = static_cast<double> (value);
    if (unit == "Hz")
    {
        if (name == "shift_hz" || name == "stereo_offset")
            return (v > 0.05 ? juce::String ("+") : juce::String()) + signedNumber (v, 1) + " Hz";
        return name == "rate_hz" ? juce::String (v, 2) + " Hz" : hz (v);
    }
    if (unit == "dB")
        return db (v, name.contains ("gain") || name.contains ("makeup"), name == "drive_db" ? 0 : 1);
    if (unit == "ms")
        return ms (v);
    if (unit == "s")
        return seconds (v);
    if (unit == "cents")
        return juce::String (v, 1) + " ct";
    if (unit == "bits")
        return juce::String (v, 1) + " bit";
    if (unit == "x")
        return juce::String (v, v < 10.0 ? 1 : 0) + "x";
    if (unit == "deg")
        return juce::String (juce::roundToInt (v)) + juce::String::fromUTF8 ("\xc2\xb0");
    if (name == "ratio")
        return juce::String (v, v < 10.0 ? 1 : 0) + ":1";
    if (name.endsWith ("_q") || name.contains ("q_factor"))
        return juce::String (v, 2);
    if (name == "asymmetry")
        return (v > 0.0005 ? juce::String ("+") : juce::String()) + signedNumber (v * 250.0, 0);
    if (name == "stereo_phase")
        return juce::String (juce::roundToInt (v * 180.0)) + juce::String::fromUTF8 ("\xc2\xb0");
    if (name == "topology")
        return v < 0.25 ? "Tube" : v < 0.75 ? "Tape" : "Fuzz";
    if (name == "character")
        return v < 0.25 ? "String" : v < 0.75 ? "Formant" : "Bell";
    return percent (v);
}

bool parseValue (const protocol::ParameterSpec& spec, const juce::String& text, float& out)
{
    auto t = text.trim().toLowerCase().replace (minus(), "-");
    if (t.isEmpty())
        return false;
    const auto numeric = t.initialSectionContainingOnly ("+-0123456789.");
    if (numeric.isEmpty() || numeric == "-" || numeric == "+")
        return false;
    double v = numeric.getDoubleValue();
    const auto suffix = t.substring (numeric.length()).trim();
    const juce::String unit (spec.unit);
    const juce::String name (spec.name);

    if (suffix.startsWith ("k"))
        v *= 1000.0;
    else if (unit == "ms" && suffix == "s")
        v *= 1000.0;
    else if (unit == "s" && suffix == "ms")
        v /= 1000.0;
    else if (suffix.startsWith ("%"))
        v /= 100.0;
    else if (name == "stereo_phase" && unit != "deg")
        v /= 180.0;
    else if (name == "asymmetry")
        v /= 250.0;
    else if (unit == "ratio" && name != "ratio" && ! name.contains ("q") && v > 1.0 && suffix.isEmpty())
        v /= 100.0;

    out = std::clamp (static_cast<float> (v), spec.minimum, spec.maximum);
    return std::isfinite (out);
}
}
}
