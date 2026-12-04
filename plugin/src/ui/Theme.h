#pragma once

#include "../generated/EffectParameters.h"

#include <juce_gui_basics/juce_gui_basics.h>

#include <algorithm>
#include <array>
#include <cmath>

namespace semantifx::ui
{
namespace colours
{
inline const juce::Colour chassis { 0xff111014 };
inline const juce::Colour panel { 0xff19181d };
inline const juce::Colour well { 0xff0b0a0e };
inline const juce::Colour raised { 0xff222027 };
inline const juce::Colour raisedHover { 0xff2b2931 };
inline const juce::Colour raisedActive { 0xff34313b };
inline const juce::Colour lineHair { 0xff2a2830 };
inline const juce::Colour lineStrong { 0xff3b3843 };
inline const juce::Colour gridMinor { 0xff1e1c23 };
inline const juce::Colour gridMajor { 0xff2a2731 };

inline const juce::Colour textPrimary { 0xffeeebf3 };
inline const juce::Colour textSecondary { 0xffaba6b8 };
inline const juce::Colour textTertiary { 0xff837e91 };
inline const juce::Colour textDisabled { 0xff4e4a58 };
inline const juce::Colour placeholder { 0xff9b95a9 };

inline const juce::Colour lilac { 0xffa59ecb };
inline const juce::Colour lilacHover { 0xffb8b2da };
inline const juce::Colour ink { 0xff141218 };
inline const juce::Colour rose { 0xffd9c8c4 };
inline const juce::Colour slate { 0xff6e6a81 };

inline const juce::Colour ok { 0xff7ed3a6 };
inline const juce::Colour warn { 0xfff2c36b };
inline const juce::Colour danger { 0xfff0787a };
inline const juce::Colour info { 0xff7db6f0 };
inline const juce::Colour meterMid { 0xffc9d97a };

inline const juce::Colour cableIdle { 0xff585466 };
inline const juce::Colour shadow { 0xff000000 };
}

enum class EffectKind : int
{
    filter = 0,
    eq = 1,
    saturation = 2,
    compressor = 3,
    modulation = 4,
    delay = 5,
    reverb = 6,
};

struct EffectIdentity
{
    juce::Colour colour;
    const char* name;
    const char* monogram;
    const char* blurb;
};

const EffectIdentity& identityFor (int typeIndex) noexcept;
juce::Colour eqBandColour (int band) noexcept;
const char* eqBandShortName (int band) noexcept;
const char* eqBandLongName (int band) noexcept;

namespace fonts
{
inline constexpr float kMinimumSize = 11.0f;

enum class Weight
{
    regular,
    medium,
    semibold,
};

juce::Font ui (float size, Weight weight = Weight::regular);
juce::Font mono (float size, Weight weight = Weight::regular);
float textWidth (const juce::Font& font, const juce::String& text);
}

namespace glyphs
{
juce::Path effect (int typeIndex);
juce::Path power();
juce::Path close();
juce::Path pin();
juce::Path recapture();
juce::Path play();
juce::Path stop();
juce::Path mic();
juce::Path micStruck();
juce::Path enter();
juce::Path chevronLeft();
juce::Path chevronRight();
juce::Path pencil();
juce::Path padlock();
juce::Path dots();
juce::Path plus();
juce::Path undo();
juce::Path redo();
juce::Path logoWave();
juce::Path waveform();
juce::Path history();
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
                juce::Colour colour, float strokeDu = 1.5f, bool filled = false);
void drawRaised (juce::Graphics& g, juce::Rectangle<float> r, float radius,
                 juce::Colour fill, bool pressed = false);
void drawWell (juce::Graphics& g, juce::Rectangle<float> r, float radius);
void drawText (juce::Graphics& g, const juce::String& text, juce::Rectangle<float> r,
               const juce::Font& font, juce::Colour colour,
               juce::Justification just = juce::Justification::centredLeft);
void drawCaps (juce::Graphics& g, const juce::String& text, juce::Rectangle<float> r,
               juce::Colour colour, juce::Justification just = juce::Justification::centredLeft,
               float size = 11.0f);
void drawMonogram (juce::Graphics& g, int typeIndex, juce::Rectangle<float> r, float alpha = 1.0f);
void drawFocusRing (juce::Graphics& g, juce::Rectangle<float> r, float radius);
void drawDashedPath (juce::Graphics& g, const juce::Path& path, float thickness,
                     float dash = 4.0f, float gap = 3.0f);

namespace format
{
juce::String hz (double hz);
juce::String db (double db, bool sign = true, int decimals = 1);
juce::String ms (double ms);
juce::String seconds (double s);
juce::String percent (double ratio);
juce::String parameter (const protocol::ParameterSpec& spec, float value);
std::pair<juce::String, juce::String> parameterSplit (const protocol::ParameterSpec& spec, float value);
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
