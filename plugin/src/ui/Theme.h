#pragma once

#include "../generated/EffectParameters.h"

#include <juce_gui_basics/juce_gui_basics.h>

#include <algorithm>
#include <array>
#include <cmath>

namespace semantifx::ui
{
inline constexpr float kGutter = 48.0f;

enum class ThemeMode
{
    Dark,
    Light,
};

struct Palette
{
    juce::Colour surface;
    juce::Colour surfaceContainerLow;
    juce::Colour surfaceContainer;
    juce::Colour surfaceContainerHigh;
    juce::Colour surfaceContainerHighest;
    juce::Colour onSurface;
    juce::Colour onSurfaceVariant;
    juce::Colour outline;
    juce::Colour outlineVariant;
    juce::Colour primary;
    juce::Colour onPrimary;
    juce::Colour primaryContainer;
    juce::Colour onPrimaryContainer;
    juce::Colour secondaryContainer;
    juce::Colour onSecondaryContainer;
    juce::Colour tertiary;
    juce::Colour tertiaryContainer;
    juce::Colour onTertiaryContainer;
    juce::Colour wash;
    juce::Colour tint;
    juce::Colour danger;
    juce::Colour success;
    juce::Colour shadow;
    juce::Colour scrim;
};

const Palette& palette (ThemeMode mode) noexcept;
const Palette& pal() noexcept;
ThemeMode currentThemeMode() noexcept;
void setCurrentThemeMode (ThemeMode mode) noexcept;

enum class EffectKind : int
{
    filter = 0,
    eq = 1,
    saturation = 2,
    compressor = 3,
    modulation = 4,
    delay = 5,
    reverb = 6,
    bitcrusher = 7,
    tremolo = 8,
    resonator = 9,
    shifter = 10,
};

struct EffectIdentity
{
    const char* name;
    const char* shortName;
    const char* blurb;
};

const EffectIdentity& identityFor (int typeIndex) noexcept;
const char* eqBandLongName (int band) noexcept;

namespace fonts
{
enum class Weight
{
    regular,
    medium,
    semibold,
};

juce::Font ui (float size, Weight weight = Weight::regular);
float textWidth (const juce::Font& font, const juce::String& text);
}

namespace glyphs
{
juce::Path effect (int typeIndex);
juce::Path undo();
juce::Path redo();
juce::Path history();
juce::Path enter();
juce::Path shuffle();
juce::Path chip();
juce::Path play();
juce::Path stop();
juce::Path pin();
juce::Path recapture();
juce::Path mic();
juce::Path micOff();
juce::Path ceiling();
juce::Path wave();
juce::Path chevronDown();
juce::Path chevronLeft();
juce::Path chevronRight();
juce::Path plus();
juce::Path check();
juce::Path close();
juce::Path grip();
juce::Path trash();
juce::Path power();
juce::Path speaker();
juce::Path sun();
juce::Path moon();
juce::Path eqBand (int band, float gainDb);
}

inline float hairline (juce::Graphics& g) noexcept
{
    return 1.0f / std::max (1.0f, g.getInternalContext().getPhysicalPixelScaleFactor());
}

inline float snapToPixel (juce::Graphics& g, float v) noexcept
{
    const float scale = std::max (1.0f, g.getInternalContext().getPhysicalPixelScaleFactor());
    return (std::floor (v * scale) + 0.5f) / scale;
}

void drawGlyph (juce::Graphics& g, const juce::Path& glyph, juce::Rectangle<float> box,
                juce::Colour colour, float strokeWidth = 1.4f, bool filled = false);
void drawText (juce::Graphics& g, const juce::String& text, juce::Rectangle<float> r,
               const juce::Font& font, juce::Colour colour,
               juce::Justification just = juce::Justification::centredLeft);
void drawFocusRing (juce::Graphics& g, juce::Rectangle<float> r, float radius);
void drawDashedPath (juce::Graphics& g, const juce::Path& path, float thickness,
                     float dash = 2.0f, float gap = 5.0f);
void drawHalo (juce::Graphics& g, juce::Point<float> centre, float coreRadius = 5.5f, float haloRadius = 11.0f);
void drawHLine (juce::Graphics& g, float y, float x0, float x1, juce::Colour colour);
void drawVLine (juce::Graphics& g, float x, float y0, float y1, juce::Colour colour);

namespace format
{
juce::String minus();
juce::String hz (double hz);
juce::String db (double db, bool sign = true, int decimals = 1);
juce::String ms (double ms);
juce::String seconds (double s);
juce::String percent (double ratio);
juce::String signedNumber (double v, int decimals);
juce::String parameter (const protocol::ParameterSpec& spec, float value);
bool parseValue (const protocol::ParameterSpec& spec, const juce::String& text, float& out);
}

inline double logNorm (double v, double lo, double hi) noexcept
{
    return (std::log (std::max (v, 1e-9)) - std::log (lo)) / (std::log (hi) - std::log (lo));
}

inline double logDenorm (double t, double lo, double hi) noexcept
{
    return std::exp (std::log (lo) + t * (std::log (hi) - std::log (lo)));
}

inline float paramToNorm (const protocol::ParameterSpec& spec, float v) noexcept
{
    const float clamped = std::clamp (v, spec.minimum, spec.maximum);
    if (spec.logarithmic && spec.minimum > 0.0f)
        return static_cast<float> (logNorm (clamped, spec.minimum, spec.maximum));
    return (clamped - spec.minimum) / std::max (1e-9f, spec.maximum - spec.minimum);
}

inline float normToParam (const protocol::ParameterSpec& spec, float t) noexcept
{
    const float n = std::clamp (t, 0.0f, 1.0f);
    if (spec.logarithmic && spec.minimum > 0.0f)
        return static_cast<float> (logDenorm (n, spec.minimum, spec.maximum));
    return spec.minimum + n * (spec.maximum - spec.minimum);
}
}
