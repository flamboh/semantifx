#include "Theme.h"

#include <cmath>

namespace semantifx::ui
{
namespace
{
const std::array<EffectIdentity, 7> kIdentities {{
    { juce::Colour (0xffe6c75c), "Filter", "FL", "Sculpt lows and highs, 24 dB/oct" },
    { juce::Colour (0xff62b3f0), "EQ", "EQ", "Six musical bands" },
    { juce::Colour (0xfff08a4e), "Saturation", "SA", "Tube, tape, fuzz, grit and hiss" },
    { juce::Colour (0xffa9d86e), "Compressor", "CO", "Dynamics and punch" },
    { juce::Colour (0xffc97ef5), "Modulation", "MO", "Chorus, flanger, tape wobble" },
    { juce::Colour (0xffef7fb0), "Delay", "DL", "Stereo and ping-pong echoes" },
    { juce::Colour (0xff4fd1c1), "Reverb", "RV", "Space, from room to hall" },
}};

const std::array<juce::Colour, 6> kEqBandColours {{
    juce::Colour (0xfff08a4e),
    juce::Colour (0xffe6c75c),
    juce::Colour (0xffa9d86e),
    juce::Colour (0xff4fd1c1),
    juce::Colour (0xff62b3f0),
    juce::Colour (0xffb48cf2),
}};

const std::array<const char*, 6> kEqBandShort {{ "LS", "LM", "MID", "PRS", "BRL", "HS" }};
const std::array<const char*, 6> kEqBandLong {{ "Low Shelf", "Low-Mid", "Mid", "Presence", "Brilliance", "High Shelf" }};

struct FontFamilies
{
    juce::String ui;
    juce::String mono;
    juce::String uiRegular;
    juce::String uiMedium;
    juce::String uiSemibold;
    juce::String monoRegular;
    juce::String monoMedium;
};

juce::String pickName (const juce::StringArray& available,
                       std::initializer_list<const char*> candidates,
                       const juce::String& fallback)
{
    for (auto* candidate : candidates)
        if (available.contains (candidate))
            return candidate;
    return fallback;
}

const FontFamilies& families()
{
    static const FontFamilies cached = []
    {
        FontFamilies f;
        const auto names = juce::Font::findAllTypefaceNames();
        f.ui = pickName (names, { "SF Pro Text", "SF Pro", "Helvetica Neue", "Helvetica" },
                         juce::Font::getDefaultSansSerifFontName());
        f.mono = pickName (names, { "SF Mono", "Menlo", "Monaco" },
                           juce::Font::getDefaultMonospacedFontName());
        const auto uiStyles = juce::Font::findAllTypefaceStyles (f.ui);
        const auto monoStyles = juce::Font::findAllTypefaceStyles (f.mono);
        f.uiRegular = pickName (uiStyles, { "Regular", "Roman" }, "Regular");
        f.uiMedium = pickName (uiStyles, { "Medium", "Regular" }, f.uiRegular);
        f.uiSemibold = pickName (uiStyles, { "Semibold", "SemiBold", "Bold", "Medium" }, f.uiMedium);
        f.monoRegular = pickName (monoStyles, { "Regular" }, "Regular");
        f.monoMedium = pickName (monoStyles, { "Medium", "Regular" }, f.monoRegular);
        return f;
    }();
    return cached;
}

juce::Path strokeArcPath (float cx, float cy, float r, float a0, float a1)
{
    juce::Path p;
    p.addCentredArc (cx, cy, r, r, 0.0f, a0, a1, true);
    return p;
}
}

const EffectIdentity& identityFor (int typeIndex) noexcept
{
    return kIdentities[static_cast<std::size_t> (std::clamp (typeIndex, 0, 6))];
}

juce::Colour eqBandColour (int band) noexcept
{
    return kEqBandColours[static_cast<std::size_t> (std::clamp (band, 0, 5))];
}

const char* eqBandShortName (int band) noexcept
{
    return kEqBandShort[static_cast<std::size_t> (std::clamp (band, 0, 5))];
}

const char* eqBandLongName (int band) noexcept
{
    return kEqBandLong[static_cast<std::size_t> (std::clamp (band, 0, 5))];
}

namespace fonts
{
juce::Font ui (float size, Weight weight)
{
    const auto& f = families();
    const auto& style = weight == Weight::semibold ? f.uiSemibold
                      : weight == Weight::medium ? f.uiMedium
                                                 : f.uiRegular;
    return juce::Font (juce::FontOptions {}
                           .withName (f.ui)
                           .withStyle (style)
                           .withPointHeight (std::max (kMinimumSize, size)));
}

juce::Font mono (float size, Weight weight)
{
    const auto& f = families();
    const auto& style = weight == Weight::regular ? f.monoRegular : f.monoMedium;
    return juce::Font (juce::FontOptions {}
                           .withName (f.mono)
                           .withStyle (style)
                           .withPointHeight (std::max (kMinimumSize, size)));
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
    juce::Path p;
    switch (std::clamp (typeIndex, 0, 6))
    {
        case 0:
            p.startNewSubPath (3.0f, 19.0f);
            p.cubicTo (6.0f, 18.0f, 6.0f, 8.0f, 9.0f, 7.0f);
            p.lineTo (15.0f, 7.0f);
            p.cubicTo (18.0f, 8.0f, 18.0f, 18.0f, 21.0f, 19.0f);
            break;
        case 1:
            p.startNewSubPath (2.0f, 14.0f);
            p.cubicTo (5.0f, 14.0f, 5.0f, 7.0f, 8.0f, 7.0f);
            p.cubicTo (11.0f, 7.0f, 11.0f, 17.0f, 14.0f, 17.0f);
            p.cubicTo (17.0f, 17.0f, 17.0f, 10.0f, 22.0f, 10.0f);
            p.addEllipse (6.5f, 5.5f, 3.0f, 3.0f);
            p.addEllipse (12.5f, 15.5f, 3.0f, 3.0f);
            p.addEllipse (18.5f, 8.5f, 3.0f, 3.0f);
            break;
        case 2:
            p.startNewSubPath (3.0f, 20.0f);
            p.cubicTo (9.0f, 20.0f, 9.0f, 17.0f, 12.0f, 12.0f);
            p.cubicTo (15.0f, 7.0f, 15.0f, 4.0f, 21.0f, 4.0f);
            break;
        case 3:
            p.startNewSubPath (3.0f, 21.0f);
            p.lineTo (11.0f, 13.0f);
            p.quadraticTo (13.0f, 11.0f, 16.0f, 10.0f);
            p.lineTo (21.0f, 8.5f);
            break;
        case 4:
            p.startNewSubPath (2.0f, 10.0f);
            p.cubicTo (5.0f, 4.0f, 8.0f, 4.0f, 11.0f, 10.0f);
            p.cubicTo (14.0f, 16.0f, 17.0f, 16.0f, 22.0f, 10.0f);
            p.startNewSubPath (2.0f, 15.0f);
            p.cubicTo (5.0f, 21.0f, 8.0f, 21.0f, 11.0f, 15.0f);
            p.cubicTo (14.0f, 9.0f, 17.0f, 9.0f, 22.0f, 15.0f);
            break;
        case 5:
            p.startNewSubPath (5.0f, 4.0f);
            p.lineTo (5.0f, 20.0f);
            p.startNewSubPath (12.0f, 9.0f);
            p.lineTo (12.0f, 20.0f);
            p.startNewSubPath (19.0f, 14.0f);
            p.lineTo (19.0f, 20.0f);
            break;
        default:
            p.startNewSubPath (4.0f, 4.0f);
            p.lineTo (4.0f, 20.0f);
            p.startNewSubPath (7.0f, 8.0f);
            p.lineTo (7.0f, 20.0f);
            p.startNewSubPath (10.0f, 6.0f);
            p.lineTo (10.0f, 20.0f);
            p.startNewSubPath (10.0f, 9.0f);
            p.cubicTo (14.0f, 12.0f, 17.0f, 17.0f, 21.0f, 19.0f);
            break;
    }
    return p;
}

juce::Path power()
{
    auto p = strokeArcPath (12.0f, 13.0f, 7.0f, 0.22f * juce::MathConstants<float>::pi,
                            1.78f * juce::MathConstants<float>::pi);
    p.startNewSubPath (12.0f, 3.5f);
    p.lineTo (12.0f, 12.0f);
    return p;
}

juce::Path close()
{
    juce::Path p;
    p.startNewSubPath (7.0f, 7.0f);
    p.lineTo (17.0f, 17.0f);
    p.startNewSubPath (17.0f, 7.0f);
    p.lineTo (7.0f, 17.0f);
    return p;
}

juce::Path pin()
{
    juce::Path p;
    p.startNewSubPath (9.0f, 4.0f);
    p.lineTo (15.0f, 4.0f);
    p.startNewSubPath (10.0f, 4.0f);
    p.lineTo (10.0f, 10.0f);
    p.lineTo (7.0f, 14.0f);
    p.lineTo (17.0f, 14.0f);
    p.lineTo (14.0f, 10.0f);
    p.lineTo (14.0f, 4.0f);
    p.startNewSubPath (12.0f, 14.0f);
    p.lineTo (12.0f, 21.0f);
    return p;
}

juce::Path recapture()
{
    auto p = strokeArcPath (12.0f, 12.0f, 7.0f, 0.15f * juce::MathConstants<float>::pi,
                            1.7f * juce::MathConstants<float>::pi);
    p.startNewSubPath (5.5f, 4.5f);
    p.lineTo (7.6f, 8.4f);
    p.lineTo (11.5f, 6.6f);
    return p;
}

juce::Path play()
{
    juce::Path p;
    p.addTriangle (8.0f, 5.5f, 19.0f, 12.0f, 8.0f, 18.5f);
    return p;
}

juce::Path stop()
{
    juce::Path p;
    p.addRoundedRectangle (7.0f, 7.0f, 10.0f, 10.0f, 1.5f);
    return p;
}

juce::Path mic()
{
    juce::Path p;
    p.addRoundedRectangle (9.0f, 3.0f, 6.0f, 11.0f, 3.0f);
    p.addCentredArc (12.0f, 11.0f, 6.0f, 6.0f, 0.0f, 0.5f * juce::MathConstants<float>::pi,
                     1.5f * juce::MathConstants<float>::pi, true);
    p.startNewSubPath (12.0f, 17.0f);
    p.lineTo (12.0f, 21.0f);
    p.startNewSubPath (8.5f, 21.0f);
    p.lineTo (15.5f, 21.0f);
    return p;
}

juce::Path micStruck()
{
    auto p = mic();
    p.startNewSubPath (4.0f, 4.0f);
    p.lineTo (20.0f, 20.0f);
    return p;
}

juce::Path enter()
{
    juce::Path p;
    p.startNewSubPath (18.0f, 6.0f);
    p.lineTo (18.0f, 13.0f);
    p.lineTo (6.5f, 13.0f);
    p.startNewSubPath (10.0f, 9.5f);
    p.lineTo (6.5f, 13.0f);
    p.lineTo (10.0f, 16.5f);
    return p;
}

juce::Path chevronLeft()
{
    juce::Path p;
    p.startNewSubPath (14.5f, 6.0f);
    p.lineTo (8.5f, 12.0f);
    p.lineTo (14.5f, 18.0f);
    return p;
}

juce::Path chevronRight()
{
    juce::Path p;
    p.startNewSubPath (9.5f, 6.0f);
    p.lineTo (15.5f, 12.0f);
    p.lineTo (9.5f, 18.0f);
    return p;
}

juce::Path pencil()
{
    juce::Path p;
    p.startNewSubPath (5.0f, 19.0f);
    p.lineTo (6.0f, 15.0f);
    p.lineTo (16.0f, 5.0f);
    p.lineTo (19.0f, 8.0f);
    p.lineTo (9.0f, 18.0f);
    p.closeSubPath();
    p.startNewSubPath (14.0f, 7.0f);
    p.lineTo (17.0f, 10.0f);
    return p;
}

juce::Path padlock()
{
    juce::Path p;
    p.addRoundedRectangle (5.5f, 11.0f, 13.0f, 10.0f, 2.0f);
    p.startNewSubPath (8.5f, 11.0f);
    p.lineTo (8.5f, 8.0f);
    p.addCentredArc (12.0f, 8.0f, 3.5f, 3.5f, 0.0f, -0.5f * juce::MathConstants<float>::pi,
                     0.5f * juce::MathConstants<float>::pi, false);
    p.lineTo (15.5f, 11.0f);
    return p;
}

juce::Path dots()
{
    juce::Path p;
    p.addEllipse (4.5f, 10.5f, 3.0f, 3.0f);
    p.addEllipse (10.5f, 10.5f, 3.0f, 3.0f);
    p.addEllipse (16.5f, 10.5f, 3.0f, 3.0f);
    return p;
}

juce::Path plus()
{
    juce::Path p;
    p.startNewSubPath (12.0f, 5.0f);
    p.lineTo (12.0f, 19.0f);
    p.startNewSubPath (5.0f, 12.0f);
    p.lineTo (19.0f, 12.0f);
    return p;
}

juce::Path undo()
{
    juce::Path p;
    p.startNewSubPath (8.0f, 6.0f);
    p.lineTo (4.5f, 9.5f);
    p.lineTo (8.0f, 13.0f);
    p.startNewSubPath (4.5f, 9.5f);
    p.lineTo (14.0f, 9.5f);
    p.cubicTo (18.0f, 9.5f, 20.0f, 12.0f, 20.0f, 14.5f);
    p.cubicTo (20.0f, 17.0f, 18.0f, 19.0f, 14.0f, 19.0f);
    p.lineTo (10.0f, 19.0f);
    return p;
}

juce::Path redo()
{
    auto p = undo();
    p.applyTransform (juce::AffineTransform::scale (-1.0f, 1.0f).translated (24.0f, 0.0f));
    return p;
}

juce::Path logoWave()
{
    juce::Path p;
    p.startNewSubPath (3.0f, 12.0f);
    p.cubicTo (5.0f, 3.0f, 8.0f, 3.0f, 9.5f, 12.0f);
    p.cubicTo (11.0f, 19.0f, 13.0f, 19.0f, 14.5f, 12.0f);
    p.lineTo (21.0f, 12.0f);
    return p;
}

juce::Path waveform()
{
    juce::Path p;
    const float heights[] = { 4.0f, 9.0f, 14.0f, 7.0f, 11.0f, 5.0f, 3.0f };
    for (int i = 0; i < 7; ++i)
    {
        const float x = 3.0f + 3.0f * static_cast<float> (i);
        p.startNewSubPath (x, 12.0f - 0.5f * heights[i]);
        p.lineTo (x, 12.0f + 0.5f * heights[i]);
    }
    return p;
}

juce::Path history()
{
    auto p = strokeArcPath (12.0f, 12.0f, 8.0f, 0.0f, 2.0f * juce::MathConstants<float>::pi);
    p.startNewSubPath (12.0f, 7.0f);
    p.lineTo (12.0f, 12.0f);
    p.lineTo (15.5f, 14.0f);
    return p;
}
}

void drawGlyph (juce::Graphics& g, const juce::Path& glyph, juce::Rectangle<float> box,
                juce::Colour colour, float strokeDu, bool filled)
{
    auto p = glyph;
    p.applyTransform (juce::AffineTransform::scale (box.getWidth() / 24.0f, box.getHeight() / 24.0f)
                          .translated (box.getX(), box.getY()));
    g.setColour (colour);
    if (filled)
        g.fillPath (p);
    else
        g.strokePath (p, juce::PathStrokeType (strokeDu, juce::PathStrokeType::curved,
                                               juce::PathStrokeType::rounded));
}

void drawRaised (juce::Graphics& g, juce::Rectangle<float> r, float radius,
                 juce::Colour fill, bool pressed)
{
    const float hl = hairline (g);
    auto body = pressed ? r.translated (0.0f, 0.5f) : r;
    if (! pressed)
    {
        g.setColour (colours::shadow.withAlpha (0.45f));
        g.fillRoundedRectangle (body.translated (0.0f, 1.0f), radius);
    }
    g.setColour (fill);
    g.fillRoundedRectangle (body, radius);
    g.setColour (juce::Colours::white.withAlpha (pressed ? 0.02f : 0.05f));
    g.drawRoundedRectangle (body.reduced (hl * 0.5f), radius, hl);
    g.saveState();
    g.reduceClipRegion (body.withHeight (radius + 1.0f).toNearestInt());
    g.setColour (juce::Colours::white.withAlpha (0.04f));
    g.drawRoundedRectangle (body.reduced (0.5f), radius, 1.0f);
    g.restoreState();
}

void drawWell (juce::Graphics& g, juce::Rectangle<float> r, float radius)
{
    const float hl = hairline (g);
    g.setColour (colours::well);
    g.fillRoundedRectangle (r, radius);
    g.saveState();
    g.reduceClipRegion (r.withHeight (radius + 2.0f).toNearestInt());
    g.setColour (juce::Colours::black.withAlpha (0.6f));
    g.drawRoundedRectangle (r.reduced (0.5f), radius, 1.0f);
    g.restoreState();
    g.setColour (juce::Colours::white.withAlpha (0.035f));
    g.drawRoundedRectangle (r.reduced (hl * 0.5f), radius, hl);
}

void drawText (juce::Graphics& g, const juce::String& text, juce::Rectangle<float> r,
               const juce::Font& font, juce::Colour colour, juce::Justification just)
{
    g.setFont (font);
    g.setColour (colour);
    g.drawText (text, r, just, true);
}

void drawCaps (juce::Graphics& g, const juce::String& text, juce::Rectangle<float> r,
               juce::Colour colour, juce::Justification just, float size)
{
    auto font = fonts::ui (size, fonts::Weight::semibold).withExtraKerningFactor (0.08f);
    drawText (g, text.toUpperCase(), r, font, colour, just);
}

void drawMonogram (juce::Graphics& g, int typeIndex, juce::Rectangle<float> r, float alpha)
{
    const auto& id = identityFor (typeIndex);
    g.setColour (id.colour.withAlpha (0.16f * alpha));
    g.fillRoundedRectangle (r, 5.0f);
    g.setColour (id.colour.withAlpha (0.55f * alpha));
    g.drawRoundedRectangle (r.reduced (0.5f), 5.0f, hairline (g));
    drawText (g, id.monogram, r, fonts::ui (11.0f, fonts::Weight::semibold).withExtraKerningFactor (0.06f),
              id.colour.withAlpha (alpha), juce::Justification::centred);
}

void drawFocusRing (juce::Graphics& g, juce::Rectangle<float> r, float radius)
{
    g.setColour (colours::lilac);
    g.drawRoundedRectangle (r.expanded (3.0f), radius + 3.0f, 2.0f);
}

void drawDashedPath (juce::Graphics& g, const juce::Path& path, float thickness, float dash, float gap)
{
    juce::Path dashed;
    const float lengths[] = { dash, gap };
    juce::PathStrokeType (thickness).createDashedStroke (dashed, path, lengths, 2);
    g.fillPath (dashed);
}

namespace format
{
juce::String hz (double v)
{
    if (v >= 10000.0)
        return juce::String (v / 1000.0, 1) + " kHz";
    if (v >= 1000.0)
        return juce::String (v / 1000.0, 2).trimCharactersAtEnd ("0").trimCharactersAtEnd (".") + " kHz";
    if (v >= 100.0)
        return juce::String (juce::roundToInt (v)) + " Hz";
    return juce::String (v, v < 10.0 ? 2 : 1).trimCharactersAtEnd ("0").trimCharactersAtEnd (".") + " Hz";
}

juce::String db (double v, bool sign, int decimals)
{
    const double rounded = std::round (v * std::pow (10.0, decimals)) / std::pow (10.0, decimals);
    juce::String s = juce::String (std::abs (rounded), decimals);
    if (rounded < 0.0)
        s = juce::String::fromUTF8 ("\xe2\x88\x92") + s;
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
    return juce::String (v, v < 10.0 ? 2 : 1) + " s";
}

juce::String percent (double ratio)
{
    return juce::String (juce::roundToInt (ratio * 100.0)) + " %";
}

std::pair<juce::String, juce::String> parameterSplit (const protocol::ParameterSpec& spec, float value)
{
    const juce::String name (spec.name);
    const juce::String unit (spec.unit);
    const double v = static_cast<double> (value);
    auto splitLast = [] (const juce::String& s) -> std::pair<juce::String, juce::String>
    {
        const int idx = s.lastIndexOfChar (' ');
        if (idx < 0)
            return { s, {} };
        return { s.substring (0, idx), s.substring (idx + 1) };
    };

    if (unit == "Hz")
        return splitLast (hz (v));
    if (unit == "dB")
        return splitLast (db (v, name.contains ("gain") || name.contains ("makeup")));
    if (unit == "ms")
        return splitLast (ms (v));
    if (unit == "s")
        return splitLast (seconds (v));
    if (unit == "cents")
        return { juce::String (v, 1), "ct" };
    if (name == "ratio")
        return { juce::String (v, v < 10.0 ? 1 : 0), ": 1" };
    if (name.endsWith ("_q") || name.contains ("q_factor"))
        return { juce::String (v, 2), {} };
    if (name == "asymmetry")
        return { (v > 0.0005 ? "+" : "") + juce::String (v, 2), {} };
    if (name == "stereo_phase")
        return { juce::String (juce::roundToInt (v * 180.0)), juce::String::fromUTF8 ("\xc2\xb0") };
    if (name == "topology")
    {
        if (v < 0.25)
            return { "Tube", {} };
        if (v < 0.75)
            return { "Tape", {} };
        return { "Fuzz", {} };
    }
    return { juce::String (juce::roundToInt (v * 100.0)), "%" };
}

juce::String parameter (const protocol::ParameterSpec& spec, float value)
{
    const auto parts = parameterSplit (spec, value);
    if (parts.second.isEmpty())
        return parts.first;
    if (parts.second == "%" || parts.second.startsWith (juce::String::fromUTF8 ("\xc2\xb0")))
        return parts.first + parts.second;
    return parts.first + " " + parts.second;
}

bool parseValue (const protocol::ParameterSpec& spec, const juce::String& text, float& out)
{
    auto t = text.trim().toLowerCase().replace (juce::String::fromUTF8 ("\xe2\x88\x92"), "-");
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
    else if (name == "stereo_phase")
        v /= 180.0;
    else if (unit == "ratio" && name != "ratio" && ! name.contains ("q") && name != "asymmetry"
             && v > 1.0 && suffix.isEmpty())
        v /= 100.0;

    out = std::clamp (static_cast<float> (v), spec.minimum, spec.maximum);
    return std::isfinite (out);
}
}
}
