#include "ChainStrip.h"

#include "../dsp/ResponseMath.h"

#include <cmath>

namespace semantifx::ui
{
namespace response = semantifx::dsp::response;

namespace
{
constexpr float kAddTileWidth = 48.0f;
constexpr float kMaxCard = 148.0f;
constexpr float kMinCard = 72.0f;

const juce::String kDot = juce::String::fromUTF8 (" \xc2\xb7 ");

const std::array<const char*, 7> kCardNames {{ "Filter", "EQ", "Saturate", "Comp", "Mod", "Delay", "Reverb" }};

juce::String cardName (UiContext& ctx, int slot)
{
    const auto type = std::clamp (slots::slotAt (slot).typeIndex, 0, 6);
    const juce::String full = ctx.slotDisplayName (slot);
    const juce::String base = identityFor (type).name;
    return juce::String (kCardNames[static_cast<std::size_t> (type)]) + full.substring (base.length());
}

juce::String compactHz (double v)
{
    if (v >= 10000.0)
        return juce::String (v / 1000.0, 1).trimCharactersAtEnd ("0").trimCharactersAtEnd (".") + "k";
    if (v >= 1000.0)
        return juce::String (v / 1000.0, 2).trimCharactersAtEnd ("0").trimCharactersAtEnd (".") + "k";
    return juce::String (juce::roundToInt (v));
}

juce::String compactReadout (UiContext& ctx, int slot)
{
    const auto type = slots::slotAt (slot).typeIndex;
    const float* p = ctx.slotParams (slot);
    if (p == nullptr)
        return {};
    const auto minus = juce::String::fromUTF8 ("\xe2\x88\x92");
    switch (type)
    {
        case 0: return compactHz (p[0]) + juce::String::fromUTF8 ("\xe2\x80\x93") + compactHz (p[2]);
        case 1:
        {
            int best = 0;
            for (int b = 1; b < 6; ++b)
                if (std::abs (p[b * 3]) > std::abs (p[best * 3]))
                    best = b;
            if (std::abs (p[best * 3]) < 0.05f)
                return "Flat";
            const float gain = p[best * 3];
            return (gain < 0.0f ? minus : juce::String ("+")) + juce::String (std::abs (gain), 1) + " @ " + compactHz (p[best * 3 + 1]);
        }
        case 2:
        {
            const juce::String topo = p[1] < 0.25f ? "Tube" : p[1] < 0.75f ? "Tape" : "Fuzz";
            return juce::String (juce::roundToInt (p[0])) + "dB" + kDot + topo;
        }
        case 3:
        {
            const float gr = std::abs (ctx.processor.getCompressorGainReductionDb (slot));
            return (gr >= 0.05f ? minus : juce::String()) + juce::String (gr, 1) + " GR";
        }
        case 4: return juce::String (p[1], 1) + " Hz" + kDot + juce::String (juce::roundToInt (p[2])) + "c";
        case 5: return juce::String (juce::roundToInt (p[0])) + "ms" + kDot + juce::String (juce::roundToInt (p[1] * 100.0f)) + "%";
        case 6: return juce::String (p[2], 1) + "s" + kDot + juce::String (juce::roundToInt (p[5] * 100.0f)) + "%";
        default: return {};
    }
}

juce::String keyReadout (UiContext& ctx, int slot)
{
    const auto type = slots::slotAt (slot).typeIndex;
    const float* p = ctx.slotParams (slot);
    if (p == nullptr)
        return {};
    switch (type)
    {
        case 0: return format::hz (p[0]) + juce::String::fromUTF8 (" \xe2\x80\x93 ") + format::hz (p[2]);
        case 1:
        {
            int best = 0;
            for (int b = 1; b < 6; ++b)
                if (std::abs (p[b * 3]) > std::abs (p[best * 3]))
                    best = b;
            if (std::abs (p[best * 3]) < 0.05f)
                return "Flat";
            return format::db (p[best * 3]) + " @ " + format::hz (p[best * 3 + 1]);
        }
        case 2:
        {
            const juce::String topo = p[1] < 0.25f ? "Tube" : p[1] < 0.75f ? "Tape" : "Fuzz";
            return juce::String (juce::roundToInt (p[0])) + " dB" + kDot + topo;
        }
        case 3:
        {
            const float gr = ctx.processor.getCompressorGainReductionDb (slot);
            return format::db (-std::abs (gr), true, 1) + " GR";
        }
        case 4:
        {
            const juce::String tag = p[0] < 5.0f ? "Flanger" : (p[1] < 1.0f && p[3] > 0.5f ? "Wow" : "Chorus");
            return tag + kDot + juce::String (p[1], 1) + " Hz";
        }
        case 5: return juce::String (juce::roundToInt (p[0])) + " ms" + kDot + format::percent (p[1]);
        case 6: return juce::String (p[2], 1) + " s" + kDot + format::percent (p[5]);
        default: return {};
    }
}

void paintMiniVisual (juce::Graphics& g, UiContext& ctx, int slot, juce::Rectangle<float> r, juce::Colour c)
{
    const auto type = slots::slotAt (slot).typeIndex;
    const auto eff = ctx.effectiveParams (slot);
    const float* p = eff.data();
    const double sr = ctx.state().sampleRate;
    g.setColour (colours::well);
    g.fillRoundedRectangle (r, 4.0f);
    auto plot = r.reduced (4.0f, 3.0f);
    juce::Path path;

    auto curve = [&] (auto&& fn, double lo, double hi)
    {
        for (int i = 0; i <= 48; ++i)
        {
            const double t = static_cast<double> (i) / 48.0;
            const double db = std::clamp (fn (logDenorm (t, 20.0, 20000.0)), lo, hi);
            const float x = plot.getX() + plot.getWidth() * static_cast<float> (t);
            const float y = plot.getBottom() - plot.getHeight() * static_cast<float> ((db - lo) / (hi - lo));
            if (i == 0)
                path.startNewSubPath (x, y);
            else
                path.lineTo (x, y);
        }
    };

    switch (type)
    {
        case 0:
            curve ([&] (double f) { return response::filterMagnitudeDb (p[0], p[1], p[2], p[3], sr, f); }, -36.0, 9.0);
            break;
        case 1:
            curve ([&] (double f) { return response::eqTotalMagnitudeDb (p, sr, f); }, -13.0, 13.0);
            break;
        case 2:
        {
            for (int i = 0; i <= 40; ++i)
            {
                const double x = -1.0 + 2.0 * i / 40.0;
                const double y = std::clamp (response::saturationTransfer (x, p[0], p[1], p[2], p[4]), -1.2, 1.2);
                const float px = plot.getX() + plot.getWidth() * static_cast<float> ((x + 1.0) * 0.5);
                const float py = plot.getCentreY() - plot.getHeight() * 0.45f * static_cast<float> (y);
                if (i == 0)
                    path.startNewSubPath (px, py);
                else
                    path.lineTo (px, py);
            }
            const float peak = std::clamp (ctx.processor.getSaturationInputPeak (slot), 0.0f, 1.0f);
            if (peak > 0.001f)
            {
                const double y = response::saturationTransfer (peak, p[0], p[1], p[2], p[4]);
                const float px = plot.getX() + plot.getWidth() * (peak + 1.0f) * 0.5f;
                const float py = plot.getCentreY() - plot.getHeight() * 0.45f * static_cast<float> (std::clamp (y, -1.2, 1.2));
                g.setColour (c);
                g.fillEllipse (juce::Rectangle<float> (5.0f, 5.0f).withCentre ({ px, py }));
            }
            break;
        }
        case 3:
        {
            const float gr = std::clamp (std::abs (ctx.processor.getCompressorGainReductionDb (slot)), 0.0f, 24.0f);
            const float h = plot.getHeight() * gr / 24.0f;
            g.setColour (c.withAlpha (0.85f));
            g.fillRoundedRectangle (juce::Rectangle<float> (plot.getCentreX() - 10.0f, plot.getY(), 20.0f, std::max (1.0f, h)), 2.0f);
            for (int i = 0; i <= 40; ++i)
            {
                const double in = -48.0 + 48.0 * i / 40.0;
                const double out = response::compressorTransferDb (in, p[0], p[1], p[4], 0.0);
                const float px = plot.getX() + plot.getWidth() * 0.35f * static_cast<float> (i) / 40.0f;
                const float py = plot.getBottom() - plot.getHeight() * static_cast<float> (std::clamp ((out + 48.0) / 48.0, 0.0, 1.0));
                if (i == 0)
                    path.startNewSubPath (px, py);
                else
                    path.lineTo (px, py);
            }
            break;
        }
        case 4:
        {
            const double phase = ctx.reducedMotion ? 0.0 : ctx.clock.now() * 0.6;
            juce::Path second;
            for (int i = 0; i <= 40; ++i)
            {
                const double t = static_cast<double> (i) / 40.0;
                const float x = plot.getX() + plot.getWidth() * static_cast<float> (t);
                const double a = juce::MathConstants<double>::twoPi * (2.0 * t + phase);
                const float y1 = plot.getCentreY() - plot.getHeight() * 0.38f * static_cast<float> (std::sin (a));
                const float y2 = plot.getCentreY() - plot.getHeight() * 0.38f
                               * static_cast<float> (std::sin (a + juce::MathConstants<double>::pi * p[4]));
                if (i == 0)
                {
                    path.startNewSubPath (x, y1);
                    second.startNewSubPath (x, y2);
                }
                else
                {
                    path.lineTo (x, y1);
                    second.lineTo (x, y2);
                }
            }
            g.setColour (c.withAlpha (0.5f));
            g.strokePath (second, juce::PathStrokeType (1.0f));
            break;
        }
        case 5:
        {
            std::array<float, 6> l {};
            std::array<float, 6> rr {};
            response::delayTapAmplitudes (p[0], p[1], p[2], p[3], p[4], 6, l.data(), rr.data(), sr);
            for (int i = 0; i < 6; ++i)
            {
                const float x = plot.getX() + 6.0f + static_cast<float> (i) * (plot.getWidth() - 12.0f) / 5.0f;
                const float hl = plot.getHeight() * 0.48f * std::clamp (l[static_cast<std::size_t> (i)], 0.0f, 1.0f);
                const float hr = plot.getHeight() * 0.48f * std::clamp (rr[static_cast<std::size_t> (i)], 0.0f, 1.0f);
                g.setColour (c.withAlpha (1.0f - 0.12f * static_cast<float> (i)));
                g.fillRect (juce::Rectangle<float> (x - 1.5f, plot.getCentreY() - hl, 3.0f, hl));
                g.fillRect (juce::Rectangle<float> (x - 1.5f, plot.getCentreY(), 3.0f, hr));
            }
            return;
        }
        case 6:
        {
            const float pd = plot.getWidth() * std::clamp (p[0] / 400.0f, 0.0f, 0.3f);
            const float tail = std::clamp (p[2] / 4.5f, 0.1f, 1.0f);
            path.startNewSubPath (plot.getX(), plot.getBottom());
            path.lineTo (plot.getX() + pd, plot.getBottom());
            path.lineTo (plot.getX() + pd + 3.0f, plot.getY());
            for (int i = 0; i <= 30; ++i)
            {
                const float t = static_cast<float> (i) / 30.0f;
                const float x = plot.getX() + pd + 3.0f + (plot.getWidth() - pd - 3.0f) * t;
                const float env = std::exp (-t * 6.9f / (tail * 1.6f));
                path.lineTo (x, plot.getBottom() - plot.getHeight() * env);
            }
            juce::Path fill (path);
            fill.lineTo (plot.getRight(), plot.getBottom());
            fill.closeSubPath();
            g.setColour (c.withAlpha (0.18f));
            g.fillPath (fill);
            for (int i = 0; i < 5; ++i)
            {
                const float x = plot.getX() + pd + 4.0f + static_cast<float> (i) * 4.0f;
                g.setColour (c.withAlpha (0.8f));
                g.fillRect (juce::Rectangle<float> (x, plot.getY() + plot.getHeight() * (0.2f + 0.12f * static_cast<float> (i)), 1.0f,
                                                    plot.getHeight() * (0.8f - 0.12f * static_cast<float> (i))));
            }
            break;
        }
        default:
            break;
    }
    g.setColour (c);
    g.strokePath (path, juce::PathStrokeType (1.5f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
}

class EffectPalette final : public juce::Component
{
public:
    EffectPalette (UiContext& c, int insertAt) : ctx (c), insertIndex (insertAt)
    {
        filter.setFont (fonts::ui (13.0f));
        filter.setTextToShowWhenEmpty (juce::String::fromUTF8 ("Filter effects\xe2\x80\xa6  Return adds the first match"), colours::placeholder);
        filter.setIndents (10, 6);
        filter.onTextChange = [this] { repaint(); };
        filter.onReturnKey = [this]
        {
            for (int t = 0; t < 7; ++t)
                if (matches (t) && available (t))
                {
                    add (t);
                    return;
                }
        };
        filter.onEscapeKey = [this] { ctx.overlay.dismiss(); };
        addAndMakeVisible (filter);
        setWantsKeyboardFocus (false);
        setSize (4 * kTileW + 3 * kGap, 32 + 10 + 2 * kTileH + kGap + 22);
    }

    void parentHierarchyChanged() override
    {
        if (isShowing())
            filter.grabKeyboardFocus();
    }

    void resized() override
    {
        filter.setBounds (0, 0, getWidth(), 32);
    }

    void paint (juce::Graphics& g) override
    {
        const bool full = static_cast<int> (ctx.state().audible.composition.items.size()) >= slots::kMaxChainLength;
        for (int t = 0; t < 7; ++t)
        {
            const auto r = tileBounds (t);
            const auto& id = identityFor (t);
            const bool ok = available (t);
            const bool match = matches (t);
            const float a = ok && match ? 1.0f : 0.35f;
            const bool hot = t == hovered && ok;
            g.setColour (hot ? colours::raisedHover : colours::raised);
            g.fillRoundedRectangle (r, 8.0f);
            g.setColour (hot ? id.colour.withAlpha (0.7f) : colours::lineHair);
            g.drawRoundedRectangle (r.reduced (0.5f), 8.0f, hot ? 1.5f : hairline (g));
            g.setColour (id.colour.withAlpha (0.9f * a));
            g.fillRect (r.withHeight (3.0f).reduced (8.0f, 0.0f));
            drawGlyph (g, glyphs::effect (t), juce::Rectangle<float> (30.0f, 30.0f).withCentre ({ r.getCentreX(), r.getY() + 26.0f }),
                       id.colour.withAlpha (a), 1.8f);
            drawText (g, id.name, { r.getX(), r.getY() + 44.0f, r.getWidth(), 18.0f }, fonts::ui (13.0f, fonts::Weight::semibold),
                      colours::textPrimary.withAlpha (a), juce::Justification::centred);
            g.setFont (fonts::ui (11.0f));
            g.setColour (colours::textTertiary.withAlpha (std::max (0.5f, a)));
            g.drawFittedText (id.blurb, juce::Rectangle<float> (r.getX() + 6.0f, r.getY() + 62.0f, r.getWidth() - 12.0f, 28.0f).toNearestInt(),
                              juce::Justification::centredTop, 2, 0.9f);
            const int used = ctx.typeCount (t);
            const auto usage = full ? juce::String ("Chain full") : used >= 2 ? juce::String ("Both in use") : juce::String (used) + " of 2 used";
            drawText (g, usage, { r.getX(), r.getBottom() - 18.0f, r.getWidth(), 14.0f }, fonts::mono (11.0f),
                      used >= 2 || full ? colours::warn.withAlpha (0.8f) : colours::textTertiary, juce::Justification::centred);
        }
        drawText (g, insertIndex >= 0 ? "Inserts at the marked gap. New modules start at neutral."
                                      : "Adds to the end of the chain. New modules start at neutral.",
                  getLocalBounds().toFloat().removeFromBottom (18.0f), fonts::ui (11.0f), colours::textTertiary, juce::Justification::centred);
    }

    void mouseMove (const juce::MouseEvent& e) override
    {
        const int t = tileAt (e.position);
        if (t != hovered)
        {
            hovered = t;
            repaint();
        }
    }

    void mouseExit (const juce::MouseEvent&) override
    {
        hovered = -1;
        repaint();
    }

    void mouseUp (const juce::MouseEvent& e) override
    {
        const int t = tileAt (e.position);
        if (t >= 0 && available (t))
            add (t);
    }

private:
    static constexpr int kTileW = 88;
    static constexpr int kTileH = 112;
    static constexpr int kGap = 8;

    juce::Rectangle<float> tileBounds (int t) const
    {
        const int row = t < 4 ? 0 : 1;
        const int col = t < 4 ? t : t - 4;
        const float rowOffset = row == 1 ? 0.5f * static_cast<float> (kTileW + kGap) : 0.0f;
        return { rowOffset + static_cast<float> (col * (kTileW + kGap)), 42.0f + static_cast<float> (row * (kTileH + kGap)),
                 static_cast<float> (kTileW), static_cast<float> (kTileH) };
    }

    int tileAt (juce::Point<float> p) const
    {
        for (int t = 0; t < 7; ++t)
            if (tileBounds (t).contains (p))
                return t;
        return -1;
    }

    bool matches (int t) const
    {
        const auto q = filter.getText().trim().toLowerCase();
        if (q.isEmpty())
            return true;
        return juce::String (identityFor (t).name).toLowerCase().startsWith (q)
            || juce::String (protocol::effectTypes[static_cast<std::size_t> (t)].name).startsWith (q);
    }

    bool available (int t) const
    {
        return ctx.typeCount (t) < 2
            && static_cast<int> (ctx.state().audible.composition.items.size()) < slots::kMaxChainLength
            && ! ctx.editsLocked();
    }

    void add (int t)
    {
        auto* c = &ctx;
        const int at = insertIndex;
        c->overlay.dismiss();
        auto added = c->processor.addSlot (t);
        if (added.has_value() && at >= 0)
        {
            const int last = static_cast<int> (c->processor.getAudibleChainState().composition.items.size()) - 1;
            if (at < last)
                c->processor.moveSlot (last, at);
        }
        c->refresh (true);
    }

    UiContext& ctx;
    int insertIndex { -1 };
    int hovered { -1 };
    juce::TextEditor filter;
};
}

class ChainStrip::Content final : public juce::Component
{
public:
    explicit Content (ChainStrip& s) : strip (s) { setOpaque (false); }

    void paint (juce::Graphics& g) override
    {
        strip.paintContent (g, *this);
    }

    void mouseMove (const juce::MouseEvent& e) override { strip.contentHover (e.position); }
    void mouseExit (const juce::MouseEvent&) override { strip.contentHover ({ -100.0f, -100.0f }); }
    void mouseUp (const juce::MouseEvent& e) override { strip.contentClick (e.position); }

private:
    ChainStrip& strip;
};

class ChainStrip::AddTile final : public juce::Button
{
public:
    explicit AddTile (ChainStrip& s) : juce::Button ("Add effect"), strip (s)
    {
        setWantsKeyboardFocus (true);
        setTooltip ("Add an effect");
        onClick = [this] { strip.openPalette (boundsInOverlay (strip.ctx.overlay, *this), -1); };
    }

    void paintButton (juce::Graphics& g, bool highlighted, bool) override
    {
        auto r = getLocalBounds().toFloat().reduced (1.0f);
        if (highlighted)
        {
            g.setColour (colours::raisedHover);
            g.fillRoundedRectangle (r, 8.0f);
        }
        juce::Path outline;
        outline.addRoundedRectangle (r, 8.0f);
        g.setColour (highlighted ? colours::lilac.withAlpha (0.7f) : colours::lineStrong);
        drawDashedPath (g, outline, 1.0f, 4.0f, 3.0f);
        drawGlyph (g, glyphs::plus(), juce::Rectangle<float> (20.0f, 20.0f).withCentre ({ r.getCentreX(), r.getCentreY() - 8.0f }),
                   highlighted ? colours::textPrimary : colours::textSecondary, 1.8f);
        drawText (g, "Add", { r.getX(), r.getCentreY() + 6.0f, r.getWidth(), 16.0f }, fonts::ui (12.0f, fonts::Weight::medium),
                  colours::textSecondary, juce::Justification::centred);
        if (hasKeyboardFocus (false))
            drawFocusRing (g, r, 8.0f);
    }

private:
    ChainStrip& strip;
};

ModuleCard::ModuleCard (UiContext& context, ChainStrip& owner, int slotIndex, bool ghost)
    : ctx (context),
      strip (owner),
      slot (slotIndex),
      ghostCard (ghost)
{
    setWantsKeyboardFocus (! ghost);
    setMouseClickGrabsKeyboardFocus (true);
    setTitle (ctx.slotDisplayName (slot));
}

juce::Rectangle<float> ModuleCard::cardBounds() const noexcept
{
    return getLocalBounds().toFloat().reduced (kMargin);
}

juce::Rectangle<float> ModuleCard::powerBounds() const
{
    const auto c = cardBounds();
    return { c.getRight() - 26.0f, c.getY() + 8.0f, 20.0f, 20.0f };
}

juce::Rectangle<float> ModuleCard::menuBounds() const
{
    const auto p = powerBounds();
    if (! hovering || cardWidth() < 96.0f)
        return {};
    return p.translated (-22.0f, 0.0f);
}

juce::Rectangle<float> ModuleCard::removeBounds() const
{
    const auto c = cardBounds();
    return { c.getX() - 6.0f, c.getY() - 6.0f, 16.0f, 16.0f };
}

ModuleCard::Zone ModuleCard::zoneAt (juce::Point<float> p) const
{
    if (ghostCard)
        return Zone::body;
    if (powerBounds().expanded (2.0f).contains (p))
        return Zone::power;
    if (! menuBounds().isEmpty() && menuBounds().expanded (2.0f).contains (p))
        return Zone::menu;
    if (hovering && removeBounds().expanded (2.0f).contains (p))
        return Zone::remove;
    return Zone::body;
}

void ModuleCard::paint (juce::Graphics& g)
{
    const auto type = slots::slotAt (slot).typeIndex;
    const auto& id = identityFor (type);
    const auto c = cardBounds();
    const bool selected = ctx.state().selectedSlot == slot && ! ghostCard;
    const bool bypassed = ctx.isBypassed (slot) && ! ghostCard;
    const auto diff = ctx.diffFor (slot);
    const float w = cardWidth();

    if (lifted)
    {
        juce::DropShadow (juce::Colours::black.withAlpha (0.55f), 22, { 0, 8 }).drawForRectangle (g, c.toNearestInt());
    }

    if (ghostCard)
    {
        juce::Path outline;
        outline.addRoundedRectangle (c.reduced (0.5f), 8.0f);
        g.setColour (id.colour.withAlpha (0.55f));
        drawDashedPath (g, outline, 1.0f, 5.0f, 4.0f);
        g.setColour (id.colour.withAlpha (0.06f));
        g.fillRoundedRectangle (c, 8.0f);
        drawMonogram (g, type, { c.getX() + 8.0f, c.getY() + 9.0f, 26.0f, 20.0f }, 0.55f);
        if (w >= 84.0f)
            drawText (g, cardName (ctx, slot), { c.getX() + 40.0f, c.getY() + 9.0f, w - 48.0f, 20.0f },
                      fonts::ui (13.0f, fonts::Weight::semibold), colours::textTertiary);
        const auto badge = juce::Rectangle<float> (40.0f, 18.0f).withCentre ({ c.getCentreX(), c.getCentreY() + 10.0f });
        g.setColour (colours::danger.withAlpha (0.16f));
        g.fillRoundedRectangle (badge, 9.0f);
        drawText (g, juce::String::fromUTF8 ("\xe2\x88\x92 out"), badge, fonts::ui (11.0f, fonts::Weight::semibold), colours::danger,
                  juce::Justification::centred);
        return;
    }

    g.saveState();
    if (bypassed)
        g.beginTransparencyLayer (0.55f);
    drawRaised (g, c, 8.0f, selected || hovering ? colours::raisedHover : colours::raised);
    g.saveState();
    juce::Path clip;
    clip.addRoundedRectangle (c, 8.0f);
    g.reduceClipRegion (clip);
    g.setColour (id.colour);
    g.fillRect (c.withHeight (3.0f));
    g.restoreState();

    {
        const auto name = cardName (ctx, slot);
        const float right = powerBounds().getX() - 2.0f;
        const float widest = fonts::textWidth (fonts::ui (13.0f, fonts::Weight::semibold), "Saturate");
        const bool showMonogram = right - (c.getX() + 40.0f) >= widest;
        const float titleX = showMonogram ? c.getX() + 40.0f : c.getX() + 10.0f;
        if (showMonogram)
            drawMonogram (g, type, { c.getX() + 8.0f, c.getY() + 9.0f, 26.0f, 20.0f });
        const float space = right - titleX;
        auto nameFont = fonts::ui (13.0f, fonts::Weight::semibold);
        for (float size = 12.0f; size >= 11.0f && fonts::textWidth (nameFont, name) > space; size -= 1.0f)
            nameFont = fonts::ui (size, fonts::Weight::semibold);
        drawText (g, name, { titleX, c.getY() + 9.0f, space, 20.0f }, nameFont, colours::textPrimary);
    }

    paintMiniVisual (g, ctx, slot, { c.getX() + 8.0f, c.getY() + 34.0f, w - 16.0f, 26.0f }, id.colour);

    if (w >= 84.0f)
    {
        const auto readoutFont = fonts::mono (11.0f);
        auto readout = keyReadout (ctx, slot);
        if (fonts::textWidth (readoutFont, readout) > w - 16.0f)
            readout = compactReadout (ctx, slot);
        drawText (g, readout, { c.getX() + 8.0f, c.getY() + 62.0f, w - 16.0f, 15.0f }, readoutFont, colours::textSecondary);
    }

    if (! menuBounds().isEmpty())
    {
        const bool hot = hovering && hoverZone == Zone::menu;
        g.setColour (hot ? colours::raisedActive : colours::raisedHover);
        g.fillRoundedRectangle (menuBounds().expanded (2.0f, 0.0f), 5.0f);
        drawGlyph (g, glyphs::dots(), menuBounds().reduced (3.0f), hot ? colours::textPrimary : colours::textTertiary, 1.0f, true);
    }
    if (bypassed)
        g.endTransparencyLayer();
    g.restoreState();

    {
        const auto pr = powerBounds();
        const bool hot = hovering && hoverZone == Zone::power;
        if (hot)
        {
            g.setColour (colours::raisedActive);
            g.fillRoundedRectangle (pr, 5.0f);
        }
        drawGlyph (g, glyphs::power(), pr.reduced (2.5f), bypassed ? colours::textTertiary : id.colour, 1.6f);
    }

    if (diff == SlotDiff::changed || diff == SlotDiff::added)
    {
        const juce::String badge = diff == SlotDiff::added ? "NEW" : juce::String::fromUTF8 ("\xce\x94");
        const auto f = fonts::ui (11.0f, fonts::Weight::semibold);
        const float bw = std::max (fonts::textWidth (f, badge), fonts::textWidth (f, "NEW")) + 12.0f;
        const auto br = juce::Rectangle<float> (bw, 16.0f).withCentre ({ c.getCentreX(), c.getY() + 1.0f });
        g.setColour (colours::chassis);
        g.fillRoundedRectangle (br.expanded (2.0f), 10.0f);
        g.setColour (colours::lilac);
        g.fillRoundedRectangle (br, 8.0f);
        drawText (g, badge, br, f, colours::ink, juce::Justification::centred);
    }

    if (selected)
    {
        g.setColour (id.colour);
        g.drawRoundedRectangle (c.reduced (0.75f), 8.0f, 1.5f);
    }

    if (hovering && ! ctx.editsLocked())
    {
        const auto rb = removeBounds();
        const bool hot = hoverZone == Zone::remove;
        g.setColour (hot ? colours::danger : colours::raisedActive);
        g.fillEllipse (rb);
        g.setColour (colours::chassis);
        g.drawEllipse (rb, 1.0f);
        drawGlyph (g, glyphs::close(), rb.reduced (2.5f), hot ? colours::ink : colours::textPrimary, 1.6f);
    }

    if (hasKeyboardFocus (false))
        drawFocusRing (g, c, 8.0f);
}

void ModuleCard::mouseEnter (const juce::MouseEvent& e)
{
    hovering = true;
    hoverZone = zoneAt (e.position);
    repaint();
}

void ModuleCard::mouseExit (const juce::MouseEvent&)
{
    hovering = false;
    repaint();
}

void ModuleCard::mouseMove (const juce::MouseEvent& e)
{
    const auto z = zoneAt (e.position);
    if (z != hoverZone)
    {
        hoverZone = z;
        repaint();
    }
}

void ModuleCard::mouseDown (const juce::MouseEvent& e)
{
    downZone = zoneAt (e.position);
    dragging = false;
    if (ghostCard)
        return;
    if (e.mods.isPopupMenu())
    {
        strip.openCardMenu (*this);
        downZone = Zone::menu;
    }
}

void ModuleCard::mouseDrag (const juce::MouseEvent& e)
{
    if (ghostCard || downZone != Zone::body || e.mods.isPopupMenu())
        return;
    if (! dragging && e.getDistanceFromDragStart() > 4)
    {
        if (ctx.editsLocked())
            return;
        dragging = true;
        strip.beginCardDrag (*this, e);
    }
    if (dragging)
        strip.dragCard (*this, e);
}

void ModuleCard::mouseUp (const juce::MouseEvent& e)
{
    if (dragging)
    {
        dragging = false;
        strip.endCardDrag (*this, true);
        return;
    }
    if (ghostCard || e.mods.isPopupMenu())
        return;
    const auto z = zoneAt (e.position);
    if (z != downZone)
        return;
    switch (z)
    {
        case Zone::power:
            ctx.processor.toggleSlotBypass (slot);
            ctx.refresh (true);
            break;
        case Zone::menu:
            strip.openCardMenu (*this);
            break;
        case Zone::remove:
            if (! ctx.editsLocked())
            {
                ctx.processor.removeSlot (slot);
                ctx.refresh (true);
            }
            break;
        case Zone::body:
            ctx.selectSlot (slot);
            break;
    }
}

bool ModuleCard::keyPressed (const juce::KeyPress& key)
{
    if (ghostCard)
        return false;
    const int code = key.getKeyCode();
    const bool alt = key.getModifiers().isAltDown();
    if ((code == juce::KeyPress::leftKey || code == juce::KeyPress::rightKey) && alt)
    {
        if (ctx.editsLocked())
            return true;
        const int pos = strip.positionOf (slot);
        const int to = pos + (code == juce::KeyPress::rightKey ? 1 : -1);
        if (pos >= 0 && to >= 0 && to < static_cast<int> (ctx.state().audible.composition.items.size()))
        {
            ctx.processor.moveSlot (pos, to);
            ctx.refresh (true);
            strip.focusSelectedCard();
        }
        return true;
    }
    if (code == juce::KeyPress::leftKey || code == juce::KeyPress::rightKey)
    {
        ctx.selectSlot (slot);
        strip.moveSelection (code == juce::KeyPress::rightKey ? 1 : -1);
        return true;
    }
    if (code == juce::KeyPress::deleteKey || code == juce::KeyPress::backspaceKey)
    {
        if (! ctx.editsLocked())
        {
            ctx.processor.removeSlot (slot);
            ctx.refresh (true);
        }
        return true;
    }
    if (code == juce::KeyPress::spaceKey)
    {
        ctx.processor.toggleSlotBypass (slot);
        ctx.refresh (true);
        return true;
    }
    if (code == juce::KeyPress::returnKey)
    {
        ctx.selectSlot (slot);
        return true;
    }
    if (code == juce::KeyPress::F10Key && key.getModifiers().isShiftDown())
    {
        strip.openCardMenu (*this);
        return true;
    }
    return false;
}

std::unique_ptr<juce::AccessibilityHandler> ModuleCard::createAccessibilityHandler()
{
    return std::make_unique<juce::AccessibilityHandler> (
        *this, juce::AccessibilityRole::button,
        juce::AccessibilityActions()
            .addAction (juce::AccessibilityActionType::press, [this] { ctx.selectSlot (slot); })
            .addAction (juce::AccessibilityActionType::showMenu, [this] { strip.openCardMenu (*this); }));
}

ChainStrip::ChainStrip (UiContext& context)
    : ctx (context)
{
    setOpaque (false);
    content = std::make_unique<Content> (*this);
    addTile = std::make_unique<AddTile> (*this);
    content->addAndMakeVisible (*addTile);
    viewport.setViewedComponent (content.get(), false);
    viewport.setScrollBarsShown (false, true, false, true);
    viewport.setScrollBarThickness (6);
    viewport.setScrollOnDragMode (juce::Viewport::ScrollOnDragMode::never);
    addAndMakeVisible (viewport);
    ctx.addListener (this);
    ctx.clock.add (this);
    rebuildCards();
}

ChainStrip::~ChainStrip()
{
    ctx.clock.remove (this);
    ctx.removeListener (this);
    viewport.setViewedComponent (nullptr, false);
}

bool ChainStrip::hitTest (int x, int y)
{
    juce::ignoreUnused (x);
    return static_cast<float> (y) < kBandHeight;
}

void ChainStrip::uiStateChanged()
{
    rebuildCards();
    repaint();
}

void ChainStrip::rebuildCards()
{
    if (dragCardPtr != nullptr)
        return;
    const auto& s = ctx.state();
    std::vector<int> order;
    std::vector<bool> ghost;
    for (const auto item : s.audible.composition.items)
    {
        order.push_back (slots::slotIndex (item));
        ghost.push_back (false);
    }
    if (s.previewActive)
    {
        const auto& committed = s.committed.composition.items;
        for (int i = 0; i < static_cast<int> (committed.size()); ++i)
        {
            const int idx = slots::slotIndex (committed[static_cast<std::size_t> (i)]);
            if (ctx.isInAudible (idx))
                continue;
            const auto at = std::min (static_cast<std::size_t> (i), order.size());
            order.insert (order.begin() + static_cast<std::ptrdiff_t> (at), idx);
            ghost.insert (ghost.begin() + static_cast<std::ptrdiff_t> (at), true);
        }
    }

    std::vector<std::unique_ptr<ModuleCard>> next;
    for (std::size_t i = 0; i < order.size(); ++i)
    {
        std::unique_ptr<ModuleCard> found;
        for (auto& c : cards)
            if (c != nullptr && c->getSlot() == order[i])
            {
                found = std::move (c);
                break;
            }
        if (found == nullptr)
        {
            found = std::make_unique<ModuleCard> (ctx, *this, order[i], ghost[i]);
            content->addAndMakeVisible (*found);
            found->currentX = -1.0f;
        }
        found->setGhost (ghost[i]);
        found->setWantsKeyboardFocus (! ghost[i]);
        found->setTitle (ctx.slotDisplayName (order[i]));
        next.push_back (std::move (found));
    }
    for (auto& c : cards)
        if (c != nullptr)
            content->removeChildComponent (c.get());
    cards = std::move (next);
    displayOrder = order;
    displayGhost = ghost;
    addTile->setVisible (static_cast<int> (s.audible.composition.items.size()) < slots::kMaxChainLength);
    addTile->setEnabled (! ctx.editsLocked());
    layoutCards (false);
    for (auto& c : cards)
        c->repaint();
}

float ChainStrip::cardWidthFor (int count, float available, float& gapOut) const noexcept
{
    if (count <= 0)
    {
        gapOut = 24.0f;
        return kMaxCard;
    }
    float w = kMaxCard;
    float g = 24.0f;
    for (int iter = 0; iter < 4; ++iter)
    {
        w = (available - kAddTileWidth - g * static_cast<float> (count + 2)) / static_cast<float> (count);
        w = std::clamp (w, kMinCard, kMaxCard);
        g = 12.0f + 12.0f * std::clamp ((w - kMinCard) / (kMaxCard - kMinCard), 0.0f, 1.0f);
    }
    gapOut = g;
    return w;
}

void ChainStrip::layoutCards (bool snap)
{
    const float available = static_cast<float> (viewport.getWidth());
    const int n = static_cast<int> (cards.size());
    cardW = cardWidthFor (n, available, gap);

    std::vector<ModuleCard*> ordered;
    for (auto& c : cards)
        if (c.get() != dragCardPtr)
            ordered.push_back (c.get());
    if (dragCardPtr != nullptr)
    {
        const int at = std::clamp (dragInsertIndex, 0, static_cast<int> (ordered.size()));
        ordered.insert (ordered.begin() + at, dragCardPtr);
    }

    float x = gap;
    for (auto* c : ordered)
    {
        c->targetX = x;
        if (snap || c->currentX < 0.0f || ctx.reducedMotion)
            c->currentX = x;
        x += cardW + gap;
    }
    const float addX = x;
    x += kAddTileWidth + gap;
    const int contentW = x <= available + 2.0f ? viewport.getWidth() : static_cast<int> (std::ceil (x));
    content->setSize (contentW, static_cast<int> (kBandHeight));
    addTile->setBounds (juce::Rectangle<float> (addX, kCardTop + 6.0f, kAddTileWidth, kCardHeight - 12.0f).toNearestInt());

    for (auto& c : cards)
    {
        const float cx = c.get() == dragCardPtr ? c->currentX : c->currentX;
        c->setBounds (juce::Rectangle<float> (cx - ModuleCard::kMargin, kCardTop - ModuleCard::kMargin,
                                              cardW + 2.0f * ModuleCard::kMargin, kCardHeight + 2.0f * ModuleCard::kMargin)
                          .toNearestInt());
    }
    if (dragCardPtr != nullptr)
        dragCardPtr->toFront (false);
    content->repaint();
}

int ChainStrip::positionOf (int slotIndex) const noexcept
{
    const auto& items = ctx.state().audible.composition.items;
    for (int i = 0; i < static_cast<int> (items.size()); ++i)
        if (slots::slotIndex (items[static_cast<std::size_t> (i)]) == slotIndex)
            return i;
    return -1;
}

int ChainStrip::predictedIndex (float centreX) const
{
    int idx = 0;
    for (auto& c : cards)
    {
        if (c.get() == dragCardPtr || c->isGhost())
            continue;
        if (centreX > c->targetX + cardW * 0.5f)
            ++idx;
    }
    return idx;
}

void ChainStrip::beginCardDrag (ModuleCard& card, const juce::MouseEvent& e)
{
    if (card.isGhost() || ctx.editsLocked())
        return;
    dragCardPtr = &card;
    dragFromIndex = positionOf (card.getSlot());
    dragInsertIndex = dragFromIndex;
    card.lifted = true;
    const auto local = e.getEventRelativeTo (content.get()).position;
    dragGrabOffset = local.x - card.currentX;
    card.setMouseCursor (juce::MouseCursor::DraggingHandCursor);
    card.toFront (false);
}

void ChainStrip::dragCard (ModuleCard& card, const juce::MouseEvent& e)
{
    if (dragCardPtr != &card)
        return;
    const auto local = e.getEventRelativeTo (content.get()).position;
    card.currentX = std::clamp (local.x - dragGrabOffset, 0.0f, static_cast<float> (content->getWidth()) - cardW);
    dragInsertIndex = predictedIndex (card.currentX + cardW * 0.5f);
    const auto inViewport = e.getEventRelativeTo (&viewport).getPosition();
    viewport.autoScroll (inViewport.x, inViewport.y, 36, 10);
    layoutCards (false);
}

void ChainStrip::endCardDrag (ModuleCard& card, bool commit)
{
    if (dragCardPtr != &card)
        return;
    const int from = dragFromIndex;
    const int to = dragInsertIndex;
    card.lifted = false;
    card.setMouseCursor (juce::MouseCursor::NormalCursor);
    dragCardPtr = nullptr;
    dragFromIndex = -1;
    dragInsertIndex = -1;
    if (commit && from >= 0 && to >= 0 && from != to)
        ctx.processor.moveSlot (from, to);
    ctx.refresh (true);
    rebuildCards();
}

bool ChainStrip::cancelDrag()
{
    if (dragCardPtr == nullptr)
        return false;
    endCardDrag (*dragCardPtr, false);
    return true;
}

void ChainStrip::moveSelection (int delta)
{
    const auto& items = ctx.state().audible.composition.items;
    if (items.empty())
        return;
    int pos = positionOf (ctx.state().selectedSlot);
    pos = std::clamp (pos < 0 ? 0 : pos + delta, 0, static_cast<int> (items.size()) - 1);
    ctx.selectSlot (slots::slotIndex (items[static_cast<std::size_t> (pos)]));
    focusSelectedCard();
}

void ChainStrip::focusSelectedCard()
{
    for (auto& c : cards)
        if (c->getSlot() == ctx.state().selectedSlot && ! c->isGhost())
        {
            c->grabKeyboardFocus();
            viewport.setViewPosition (std::max (0, juce::roundToInt (c->targetX - static_cast<float> (viewport.getWidth()) * 0.4f)), 0);
        }
}

void ChainStrip::openPalette (juce::Rectangle<int> anchorInOverlay, int insertIndex)
{
    if (ctx.editsLocked())
        return;
    ctx.overlay.show (std::make_unique<EffectPalette> (ctx, insertIndex), anchorInOverlay, PopoverOverlay::Placement::below);
}

void ChainStrip::openPaletteFromAddTile()
{
    openPalette (boundsInOverlay (ctx.overlay, *addTile), -1);
}

void ChainStrip::openCardMenu (ModuleCard& card)
{
    const int s = card.getSlot();
    const int pos = positionOf (s);
    const int n = static_cast<int> (ctx.state().audible.composition.items.size());
    const bool lockedNow = ctx.editsLocked();
    auto* c = &ctx;
    auto* self = this;
    std::vector<MenuItem> items;
    items.push_back ({ juce::String::fromUTF8 ("Move left  \xe2\x86\x90"), juce::String::fromUTF8 ("\xe2\x8c\xa5\xe2\x86\x90"),
                       [c, pos] { c->processor.moveSlot (pos, pos - 1); c->refresh (true); }, ! lockedNow && pos > 0 });
    items.push_back ({ juce::String::fromUTF8 ("Move right  \xe2\x86\x92"), juce::String::fromUTF8 ("\xe2\x8c\xa5\xe2\x86\x92"),
                       [c, pos] { c->processor.moveSlot (pos, pos + 1); c->refresh (true); }, ! lockedNow && pos >= 0 && pos < n - 1 });
    items.push_back ({ ctx.isBypassed (s) ? "Enable" : "Bypass", "Space",
                       [c, s] { c->processor.toggleSlotBypass (s); c->refresh (true); }, true });
    items.push_back ({ "Reset to neutral", {},
                       [c, s]
                       {
                           const auto slot = slots::slotAt (s);
                           const auto& type = protocol::effectTypes[static_cast<std::size_t> (slot.typeIndex)];
                           c->beginParamGesture();
                           for (std::size_t p = 0; p < type.parameterCount; ++p)
                               c->setParam (s, static_cast<int> (p), protocol::parameters[type.firstParameter + p].neutralValue);
                           c->endParamGesture();
                       },
                       ! lockedNow });
    juce::Component::SafePointer<ModuleCard> safeCard (&card);
    items.push_back ({ juce::String::fromUTF8 ("Insert effect after\xe2\x80\xa6"), {},
                       [self, c, safeCard, pos]
                       {
                           if (safeCard != nullptr)
                               self->openPalette (boundsInOverlay (c->overlay, *safeCard), pos + 1);
                       },
                       ! lockedNow && n < slots::kMaxChainLength, false, true });
    items.push_back ({ "Remove", "Delete", [c, s] { c->processor.removeSlot (s); c->refresh (true); }, ! lockedNow, false, false, colours::danger });
    MenuPopover::open (ctx.overlay, card, std::move (items));
}

juce::Colour ChainStrip::cableColour() const
{
    if (ctx.state().abDry)
        return colours::lineHair;
    return colours::cableIdle.interpolatedWith (colours::textTertiary, std::clamp (outputLevel, 0.0f, 1.0f));
}

void ChainStrip::animationTick (double dtSeconds, bool liveFrame)
{
    bool moved = false;
    const float k = static_cast<float> (std::min (1.0, dtSeconds * 16.0));
    for (auto& c : cards)
    {
        if (c.get() == dragCardPtr)
            continue;
        if (std::abs (c->targetX - c->currentX) > 0.25f)
        {
            c->currentX += (c->targetX - c->currentX) * k;
            moved = true;
        }
        else if (! juce::approximatelyEqual (c->currentX, c->targetX))
        {
            c->currentX = c->targetX;
            moved = true;
        }
    }
    if (moved)
        layoutCards (false);

    const bool optimizing = ctx.state().request.active;
    if (optimizing && ! ctx.reducedMotion)
    {
        pulsePhase += dtSeconds * 120.0;
        content->repaint (0, static_cast<int> (kCableY) - 8, content->getWidth(), 16);
    }

    if (liveFrame)
    {
        const auto m = ctx.processor.getAudioTelemetry().getMeters();
        const float rms = std::max (m.outputRmsDb[0], m.outputRmsDb[1]);
        const float level = std::clamp ((rms + 60.0f) / 48.0f, 0.0f, 1.0f);
        if (std::abs (level - outputLevel) > 0.02f)
        {
            outputLevel = level;
            content->repaint();
            repaint();
        }
        for (auto& c : cards)
        {
            const auto t = slots::slotAt (c->getSlot()).typeIndex;
            if (t == 2 || t == 3 || t == 4)
                c->repaint();
        }
    }
}

void ChainStrip::timerCallback()
{
    stopTimer();
    if (gapHoverPending != gapHover)
    {
        gapHover = gapHoverPending;
        content->repaint();
    }
}

void ChainStrip::resized()
{
    viewport.setBounds (juce::Rectangle<int> (48, 0, getWidth() - 96, static_cast<int> (kBandHeight)));
    layoutCards (true);
}

void ChainStrip::paint (juce::Graphics& g)
{
    g.setColour (colours::chassis);
    g.fillRect (juce::Rectangle<float> (0.0f, 0.0f, static_cast<float> (getWidth()), kBandHeight));

    const auto cable = cableColour();
    const float cy = jackY();
    const float vx0 = static_cast<float> (viewport.getX());
    const float vx1 = static_cast<float> (viewport.getRight());
    g.setColour (colours::well);
    g.fillRoundedRectangle (juce::Rectangle<float> (20.0f, cy - 7.0f, static_cast<float> (getWidth()) - 40.0f, 14.0f), 7.0f);
    g.setColour (cable);
    g.fillRect (juce::Rectangle<float> (28.0f, cy - 1.0f, vx0 - 28.0f, 2.0f));
    g.fillRect (juce::Rectangle<float> (vx1, cy - 1.0f, static_cast<float> (getWidth()) - 28.0f - vx1, 2.0f));

    for (const auto& [x, label] : { std::pair<float, const char*> { 28.0f, "IN" }, { static_cast<float> (getWidth()) - 28.0f, "OUT" } })
    {
        const auto jack = juce::Rectangle<float> (14.0f, 14.0f).withCentre ({ x, cy });
        g.setColour (colours::raised);
        g.fillEllipse (jack);
        g.setColour (cable.brighter (0.2f));
        g.drawEllipse (jack.reduced (1.0f), 2.0f);
        g.setColour (colours::textTertiary);
        g.fillEllipse (jack.reduced (4.5f));
        drawCaps (g, label, juce::Rectangle<float> (40.0f, 14.0f).withCentre ({ x, cy - 18.0f }), colours::textTertiary,
                  juce::Justification::centred);
    }
}

void ChainStrip::paintContent (juce::Graphics& g, juce::Component& c)
{
    const float cy = kCableY;
    const float w = static_cast<float> (c.getWidth());
    const auto cable = cableColour();
    const bool optimizing = ctx.state().request.active;

    g.setColour (colours::well);
    g.fillRect (juce::Rectangle<float> (0.0f, cy - 7.0f, w, 14.0f));
    if (optimizing && ctx.reducedMotion)
        g.setColour (colours::lilac);
    else
        g.setColour (cable);
    g.fillRect (juce::Rectangle<float> (0.0f, cy - 1.0f, w, 2.0f));

    for (auto& card : cards)
    {
        const float x = card->currentX + cardW * 0.5f;
        const float bottom = kCardTop + kCardHeight;
        const auto id = identityFor (slots::slotAt (card->getSlot()).typeIndex);
        if (card->isGhost())
        {
            g.setColour (id.colour.withAlpha (0.4f));
            g.fillEllipse (juce::Rectangle<float> (5.0f, 5.0f).withCentre ({ x, bottom + 1.0f }));
            continue;
        }
        const bool bypassed = ctx.isBypassed (card->getSlot());
        if (bypassed)
        {
            g.setColour (cable.withAlpha (0.6f));
            g.fillRect (juce::Rectangle<float> (x - 1.0f, bottom, 2.0f, 3.0f));
            g.setColour (colours::well);
            g.fillEllipse (juce::Rectangle<float> (7.0f, 7.0f).withCentre ({ x, bottom + 1.0f }));
            g.setColour (id.colour.withAlpha (0.5f));
            g.drawEllipse (juce::Rectangle<float> (7.0f, 7.0f).withCentre ({ x, bottom + 1.0f }), 1.0f);
        }
        else
        {
            g.setColour (cable);
            g.fillRect (juce::Rectangle<float> (x - 1.0f, bottom, 2.0f, cy - bottom));
            g.setColour (id.colour);
            g.fillEllipse (juce::Rectangle<float> (7.0f, 7.0f).withCentre ({ x, bottom + 1.0f }));
            g.fillEllipse (juce::Rectangle<float> (5.0f, 5.0f).withCentre ({ x, cy }));
        }
    }

    if (optimizing && ! ctx.reducedMotion)
    {
        const float offset = static_cast<float> (std::fmod (pulsePhase, 28.0));
        g.setColour (colours::lilac);
        for (float x = offset; x < w; x += 28.0f)
            g.fillEllipse (juce::Rectangle<float> (4.0f, 4.0f).withCentre ({ x, cy }));
    }

    if (gapHover >= 0 && ! ctx.editsLocked() && dragCardPtr == nullptr)
    {
        const float gx = gapHover == 0 ? gap * 0.5f : cards[static_cast<std::size_t> (gapHover - 1)]->targetX + cardW + gap * 0.5f;
        const auto r = juce::Rectangle<float> (18.0f, 18.0f).withCentre ({ gx, cy });
        g.setColour (colours::lilac);
        g.fillEllipse (r);
        drawGlyph (g, glyphs::plus(), r.reduced (3.0f), colours::ink, 2.0f);
    }

    if (cards.empty())
    {
        drawText (g, "Describe a sound above, or add an effect.", { 0.0f, 26.0f, w - kAddTileWidth - 40.0f, 30.0f },
                  fonts::ui (13.0f), colours::textTertiary, juce::Justification::centred);
    }
}

void ChainStrip::contentHover (juce::Point<float> p)
{
    int found = -1;
    if (std::abs (p.y - kCableY) < 12.0f && ! cards.empty())
    {
        for (int i = 0; i <= static_cast<int> (cards.size()); ++i)
        {
            const float gx = i == 0 ? gap * 0.5f : cards[static_cast<std::size_t> (i - 1)]->targetX + cardW + gap * 0.5f;
            if (std::abs (p.x - gx) < std::max (10.0f, gap * 0.5f) && i < static_cast<int> (cards.size()))
                found = i;
        }
    }
    if (found != gapHoverPending)
    {
        gapHoverPending = found;
        if (found < 0)
        {
            gapHover = -1;
            content->repaint();
        }
        else
        {
            startTimer (250);
        }
    }
}

void ChainStrip::contentClick (juce::Point<float> p)
{
    if (gapHover < 0 || std::abs (p.y - kCableY) > 14.0f)
        return;
    int insertAt = 0;
    for (int i = 0; i < gapHover; ++i)
        if (! cards[static_cast<std::size_t> (i)]->isGhost())
            ++insertAt;
    const float gx = gapHover == 0 ? gap * 0.5f : cards[static_cast<std::size_t> (gapHover - 1)]->targetX + cardW + gap * 0.5f;
    const auto anchor = ctx.overlay.getLocalArea (content.get(), juce::Rectangle<float> (18.0f, 18.0f).withCentre ({ gx, kCableY }).toNearestInt());
    openPalette (anchor, insertAt);
}

void ChainStrip::paintOverChildren (juce::Graphics& g)
{
    const int sel = ctx.state().selectedSlot;
    for (auto& card : cards)
    {
        if (card->getSlot() != sel || card->isGhost())
            continue;
        const float cx = static_cast<float> (viewport.getX()) + card->currentX + cardW * 0.5f
                       - static_cast<float> (viewport.getViewPositionX());
        if (cx < static_cast<float> (viewport.getX()) + 8.0f || cx > static_cast<float> (viewport.getRight()) - 8.0f)
            break;
        const auto id = identityFor (slots::slotAt (sel).typeIndex);
        const float top = kCardTop + kCardHeight - 1.0f;
        auto tab = juce::Rectangle<float> (cx - 13.0f, top, 26.0f, static_cast<float> (getHeight()) - top + 2.0f);
        g.setColour (colours::panel);
        g.fillRect (tab.withTrimmedTop (kCableY + 8.0f - top));
        g.setColour (colours::lineHair);
        g.fillRect (juce::Rectangle<float> (tab.getX(), kCableY + 8.0f, hairline (g), tab.getBottom() - kCableY - 10.0f));
        g.fillRect (juce::Rectangle<float> (tab.getRight() - hairline (g), kCableY + 8.0f, hairline (g), tab.getBottom() - kCableY - 10.0f));
        g.setColour (id.colour);
        g.fillRoundedRectangle (juce::Rectangle<float> (cx - 6.0f, static_cast<float> (getHeight()) - 6.0f, 12.0f, 3.0f), 1.5f);
        break;
    }

    if (ctx.state().abDry)
    {
        const auto jack = juce::Rectangle<float> (14.0f, 14.0f).withCentre ({ static_cast<float> (getWidth()) - 28.0f, kCableY });
        g.setColour (colours::rose);
        g.drawEllipse (jack.expanded (3.0f), 2.0f);
        drawCaps (g, "DRY", juce::Rectangle<float> (44.0f, 14.0f).withCentre ({ static_cast<float> (getWidth()) - 28.0f, kCableY + 20.0f }),
                  colours::rose, juce::Justification::centred);
    }
}
}
