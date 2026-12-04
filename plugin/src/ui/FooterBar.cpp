#include "FooterBar.h"

#include <cmath>

namespace semantifx::ui
{
namespace
{
float meterNorm (float db) noexcept
{
    if (db >= -24.0f)
        return std::clamp (0.4f + 0.6f * (db + 24.0f) / 30.0f, 0.4f, 1.0f);
    return std::clamp (0.4f * (db + 60.0f) / 36.0f, 0.0f, 0.4f);
}

juce::String dbText (float db)
{
    if (db <= -119.0f)
        return juce::String::fromUTF8 ("\xe2\x88\x92\xe2\x88\x9e");
    return format::db (db, false, 1);
}

juce::String sentenceCase (const std::string& s)
{
    auto t = juce::String (s).replaceCharacter ('_', ' ').trim();
    if (t.isEmpty())
        return t;
    return t.substring (0, 1).toUpperCase() + t.substring (1);
}
}

IoMeters::IoMeters (UiContext& context) : ctx (context)
{
    setTooltip ("Input and output level. Click to reset clip lights.");
}

void IoMeters::update()
{
    meters = ctx.processor.getAudioTelemetry().getMeters();
    const auto in = std::max (meters.inputRmsDb[0], meters.inputRmsDb[1]);
    const auto inPk = std::max (meters.inputPeakHoldDb[0], meters.inputPeakHoldDb[1]);
    const auto out = std::max (meters.outputRmsDb[0], meters.outputRmsDb[1]);
    const auto outPk = std::max (meters.outputPeakHoldDb[0], meters.outputPeakHoldDb[1]);
    const auto sep = juce::String::fromUTF8 (" \xc2\xb7 ");
    setTooltip ("IN " + dbText (in) + " / " + dbText (inPk) + " pk" + sep + "OUT " + dbText (out) + " / " + dbText (outPk) + " pk" + sep
                + dbText (meters.shortTermLoudnessDb) + " LUFS-S" + "\nClick to reset clip lights.");
    repaint();
}

void IoMeters::paint (juce::Graphics& g)
{
    const auto r = getLocalBounds().toFloat();
    const float labelW = 38.0f;
    const float barX = r.getX() + labelW;
    const float barW = r.getWidth() - labelW - 4.0f;

    auto row = [&] (const char* label, float y, const std::array<float, 2>& rms, const std::array<float, 2>& pk,
                    const std::array<bool, 2>& clip)
    {
        drawCaps (g, label, { r.getX(), y - 2.0f, labelW - 4.0f, 16.0f }, colours::textTertiary);
        g.setColour (colours::well);
        g.fillRoundedRectangle (juce::Rectangle<float> (barX - 2.0f, y - 2.0f, barW + 4.0f, 16.0f), 3.0f);
        for (std::size_t ch = 0; ch < 2; ++ch)
        {
            const float by = y + static_cast<float> (ch) * 7.0f;
            const auto track = juce::Rectangle<float> (barX, by, barW, 5.0f);
            g.setColour (colours::gridMinor);
            g.fillRect (track);
            const float lv = meterNorm (rms[ch]);
            const float split0 = meterNorm (-18.0f);
            const float split1 = meterNorm (-6.0f);
            auto seg = [&] (float a, float b, juce::Colour c)
            {
                const float x0 = barX + barW * a;
                const float x1 = barX + barW * std::min (b, lv);
                if (x1 > x0)
                {
                    g.setColour (c);
                    g.fillRect (juce::Rectangle<float> (x0, by, x1 - x0, 5.0f));
                }
            };
            seg (0.0f, split0, colours::ok.withAlpha (0.85f));
            seg (split0, split1, colours::meterMid);
            seg (split1, 1.0f, colours::warn);
            if (pk[ch] > -119.0f)
            {
                const float px = barX + barW * meterNorm (pk[ch]);
                g.setColour (pk[ch] > -0.1f ? colours::danger : colours::textPrimary);
                g.fillRect (juce::Rectangle<float> (std::min (px, barX + barW - 2.0f), by, 2.0f, 5.0f));
            }
            g.setColour (clip[ch] ? colours::danger : colours::lineHair);
            g.fillRect (juce::Rectangle<float> (barX + barW + 1.0f, by, 3.0f, 5.0f));
        }
    };

    row ("IN", r.getY() + 6.0f, meters.inputRmsDb, meters.inputPeakHoldDb, meters.inputClipped);
    row ("OUT", r.getY() + 24.0f, meters.outputRmsDb, meters.outputPeakHoldDb, meters.outputClipped);
}

void IoMeters::mouseUp (const juce::MouseEvent&)
{
    ctx.processor.getAudioTelemetry().clearClips();
    update();
}

LimiterKey::LimiterKey (UiContext& context) : juce::Button ("True-peak limiter"), ctx (context)
{
    setWantsKeyboardFocus (true);
    setTooltip ("True-peak limiter. Right-click or hold to set the ceiling.");
}

void LimiterKey::paintButton (juce::Graphics& g, bool highlighted, bool down)
{
    const auto& s = ctx.state();
    const bool on = s.limiterEnabled;
    auto r = getLocalBounds().toFloat().reduced (0.5f);
    drawRaised (g, r, 6.0f, on ? colours::raisedActive : (highlighted ? colours::raisedHover : colours::raised), down);
    const auto fg = on ? colours::lilac : (highlighted ? colours::textPrimary : colours::textSecondary);
    drawText (g, "TP", { r.getX(), r.getY() + 3.0f, r.getWidth(), 14.0f }, fonts::ui (12.0f, fonts::Weight::semibold), fg,
              juce::Justification::centred);
    drawText (g, juce::String (s.limiterCeilingDb, 1).replace ("-", juce::String::fromUTF8 ("\xe2\x88\x92")),
              { r.getX(), r.getY() + 15.0f, r.getWidth(), 12.0f }, fonts::mono (11.0f), on ? fg : colours::textTertiary,
              juce::Justification::centred);
    if (on)
    {
        g.setColour (colours::lilac);
        const auto line = juce::Rectangle<float> (r.getCentreX() - 9.0f, r.getBottom() - 3.0f, 18.0f, 2.0f);
        g.fillRoundedRectangle (line, 1.0f);
        const float gr = std::clamp (std::abs (ctx.processor.getLimiterGainReductionDb()), 0.0f, 6.0f);
        if (gr > 0.05f)
        {
            g.setColour (colours::warn);
            g.fillRect (juce::Rectangle<float> (r.getCentreX() - 2.0f, r.getBottom() - 1.0f, 4.0f, gr * 0.5f));
        }
    }
    if (hasKeyboardFocus (false))
        drawFocusRing (g, r, 6.0f);
}

void LimiterKey::mouseDown (const juce::MouseEvent& e)
{
    pressStart = juce::Time::getMillisecondCounterHiRes();
    menuOpenedByPress = false;
    if (e.mods.isPopupMenu() || e.mods.isAltDown())
    {
        menuOpenedByPress = true;
        openCeilingMenu();
        return;
    }
    juce::Button::mouseDown (e);
}

void LimiterKey::mouseUp (const juce::MouseEvent& e)
{
    if (menuOpenedByPress)
    {
        menuOpenedByPress = false;
        return;
    }
    if (juce::Time::getMillisecondCounterHiRes() - pressStart > 500.0 && contains (e.getPosition()))
    {
        setState (juce::Button::buttonNormal);
        openCeilingMenu();
        return;
    }
    juce::Button::mouseUp (e);
}

void LimiterKey::openCeilingMenu()
{
    auto* c = &ctx;
    std::vector<MenuItem> items;
    for (const float ceiling : { -0.1f, -0.3f, -1.0f, -2.0f })
    {
        MenuItem item;
        item.text = juce::String (ceiling, 1).replace ("-", juce::String::fromUTF8 ("\xe2\x88\x92")) + " dBTP ceiling";
        item.ticked = std::abs (ctx.state().limiterCeilingDb - ceiling) < 0.01f;
        item.action = [c, ceiling]
        {
            c->processor.setLimiterCeilingDb (ceiling);
            c->refresh (true);
        };
        items.push_back (std::move (item));
    }
    items.back().separatorAfter = true;
    MenuItem toggle;
    toggle.text = ctx.state().limiterEnabled ? "Turn limiter off" : "Turn limiter on";
    toggle.action = [c]
    {
        c->processor.setLimiterEnabled (! c->state().limiterEnabled);
        c->refresh (true);
    };
    items.push_back (std::move (toggle));
    MenuPopover::open (ctx.overlay, *this, std::move (items), PopoverOverlay::Placement::above);
}

FooterBar::FooterBar (UiContext& context)
    : ctx (context),
      meters (context),
      limiterKey (context)
{
    undoKey.setGlyph (glyphs::undo());
    undoKey.setStyle (RaisedKey::Style::ghost);
    undoKey.setTooltip (juce::String::fromUTF8 ("Undo  \xe2\x8c\x98Z"));
    undoKey.onClick = [this]
    {
        ctx.processor.undo();
        ctx.refresh (true);
    };
    redoKey.setGlyph (glyphs::redo());
    redoKey.setStyle (RaisedKey::Style::ghost);
    redoKey.setTooltip (juce::String::fromUTF8 ("Redo  \xe2\x87\xa7\xe2\x8c\x98Z"));
    redoKey.onClick = [this]
    {
        ctx.processor.redo();
        ctx.refresh (true);
    };
    cancelKey.setStyle (RaisedKey::Style::neutral);
    cancelKey.setTooltip ("Cancel  Esc");
    cancelKey.onClick = [this] { ctx.cancelPreviewOrRequest(); };
    acceptKey.setStyle (RaisedKey::Style::primary);
    acceptKey.setButtonText (juce::String::fromUTF8 ("Accept \xe2\x86\xb5"));
    acceptKey.setLabelFont (fonts::ui (13.0f, fonts::Weight::semibold));
    acceptKey.setTooltip ("Keep this suggestion. It becomes one undo step.");
    acceptKey.onClick = [this] { ctx.acceptPreview(); };
    limiterKey.onClick = [this]
    {
        ctx.processor.setLimiterEnabled (! ctx.state().limiterEnabled);
        ctx.refresh (true);
    };

    for (juce::Component* c : { static_cast<juce::Component*> (&undoKey), static_cast<juce::Component*> (&redoKey),
                                static_cast<juce::Component*> (&cancelKey), static_cast<juce::Component*> (&acceptKey),
                                static_cast<juce::Component*> (&meters), static_cast<juce::Component*> (&limiterKey) })
        addAndMakeVisible (c);

    ctx.addListener (this);
    ctx.clock.add (this);
    syncControls();
}

FooterBar::~FooterBar()
{
    ctx.clock.remove (this);
    ctx.removeListener (this);
}

void FooterBar::resized()
{
    undoKey.setBounds (572, 12, 28, 28);
    redoKey.setBounds (602, 12, 28, 28);
    meters.setBounds (834, 6, 168, 40);
    limiterKey.setBounds (1012, 10, 42, 32);
    syncControls();
}

void FooterBar::syncControls()
{
    const auto& s = ctx.state();
    undoKey.setEnabled (s.canUndo && ! s.request.active);
    redoKey.setEnabled (s.canRedo && ! s.request.active);
    const bool busy = s.request.active;
    const bool pending = s.previewActive || busy;
    cancelKey.setVisible (pending);
    acceptKey.setVisible (s.previewActive);
    acceptKey.setEnabled (ctx.previewReady());
    if (busy)
        cancelKey.setBounds (748, 12, 72, 28);
    else
        cancelKey.setBounds (644, 12, 76, 28);
    acceptKey.setBounds (busy ? 0 : 728, 12, 92, 28);
    if (busy)
        acceptKey.setVisible (false);
    limiterKey.repaint();
}

void FooterBar::uiStateChanged()
{
    syncControls();
    repaint();
}

void FooterBar::animationTick (double, bool liveFrame)
{
    if (! liveFrame)
        return;
    meters.update();
    if (ctx.state().limiterEnabled)
        limiterKey.repaint();
    if (ctx.state().request.active)
        repaint (640, 0, 110, getHeight());
}

FooterBar::Chip FooterBar::statusChip() const
{
    const auto& s = ctx.state();
    switch (s.engineStatus)
    {
        case engine::EngineStatus::FallbackActive:
            return { juce::String::fromUTF8 ("Server fallback \xe2\x86\x92 Local"), colours::warn,
                     s.statusDetail.empty() ? juce::String ("The server did not answer, so the Local engine ran instead.")
                                            : juce::String (s.statusDetail) };
        case engine::EngineStatus::Error:
            return { "Engine error", colours::danger, juce::String (s.lastError.empty() ? s.statusDetail : s.lastError) };
        case engine::EngineStatus::Offline:
            return { "Engine offline", colours::textTertiary,
                     s.statusDetail.empty() ? juce::String ("Start the engine or pick another one in Engine settings.")
                                            : juce::String (s.statusDetail) };
        case engine::EngineStatus::Queued:
            return { "Queued", colours::info, juce::String (s.statusDetail) };
        case engine::EngineStatus::Ready:
        case engine::EngineStatus::Loading:
        case engine::EngineStatus::Connecting:
            break;
    }
    if (! s.lastError.empty() && ! s.request.active && ! s.previewActive)
        return { "Last request failed", colours::danger, juce::String (s.lastError) };
    return {};
}

juce::String FooterBar::progressLabel() const
{
    const auto& r = ctx.state().request;
    auto stage = sentenceCase (r.stage);
    if (stage.isEmpty())
        stage = r.hasPreview ? "Refining" : "Listening";
    if (r.progressTotal > 0)
        stage << " " << r.progressStep << "/" << r.progressTotal;
    return stage;
}

void FooterBar::paintNote (juce::Graphics& g, juce::Rectangle<float> area)
{
    const auto& s = ctx.state();
    juce::String note;
    juce::String prefix;
    bool provisional = false;
    if (s.previewActive)
    {
        note = juce::String (s.meta.engineerNote);
        provisional = ! s.meta.isFinal;
    }
    else if (ctx.lastAppliedNote.isNotEmpty() || ctx.lastAppliedPrompt.isNotEmpty())
    {
        prefix = juce::String::fromUTF8 ("Applied \xe2\x80\x9c") + ctx.lastAppliedPrompt + juce::String::fromUTF8 ("\xe2\x80\x9d");
        note = ctx.lastAppliedNote;
    }

    if (note.isEmpty() && prefix.isEmpty())
    {
        if (s.request.active)
            note = s.request.mode == "refine" ? "Refining the current chain from the pinned capture." : "Listening to the capture.";
        else
        {
            drawText (g, "Describe a sound above and press Return. Every change stays editable.", area, fonts::ui (13.0f),
                      colours::textTertiary);
            return;
        }
        provisional = true;
    }

    drawGlyph (g, glyphs::pencil(), area.removeFromLeft (16.0f).withSizeKeepingCentre (14.0f, 14.0f),
               provisional ? colours::textTertiary : colours::lilac, 1.5f);
    area.removeFromLeft (8.0f);

    if (s.previewActive && s.meta.qwenUsed && ! s.meta.qwenIntent.empty())
    {
        auto intent = juce::String (s.meta.qwenIntent);
        if (intent.length() > 48)
            intent = intent.substring (0, 47) + juce::String::fromUTF8 ("\xe2\x80\xa6");
        const auto f = fonts::ui (11.0f, fonts::Weight::semibold);
        const float tw = fonts::textWidth (f, "INTENT " + intent) + 14.0f;
        const auto chip = area.removeFromLeft (std::min (tw, area.getWidth() * 0.5f)).withSizeKeepingCentre (std::min (tw, area.getWidth() * 0.5f), 20.0f);
        g.setColour (colours::info.withAlpha (0.14f));
        g.fillRoundedRectangle (chip, 4.0f);
        drawText (g, "INTENT", chip.withTrimmedLeft (7.0f), f, colours::info);
        drawText (g, intent, chip.withTrimmedLeft (7.0f + fonts::textWidth (f, "INTENT ")), fonts::ui (11.0f), colours::textSecondary);
        area.removeFromLeft (8.0f);
    }

    const auto font = fonts::ui (13.0f);
    const auto dot = juce::String::fromUTF8 ("\xc2\xb7");
    const auto ellipsis = juce::String::fromUTF8 ("\xe2\x80\xa6");
    struct Token
    {
        juce::String text;
        juce::Colour colour;
    };
    std::vector<Token> tokens;
    if (prefix.isNotEmpty())
    {
        tokens.push_back ({ prefix, colours::textPrimary });
        if (note.isNotEmpty())
            tokens.push_back ({ dot, colours::textPrimary });
    }
    juce::StringArray words;
    words.addTokens (note, " ", "");
    words.removeEmptyStrings();
    for (const auto& w : words)
    {
        const bool numeric = w.containsAnyOf ("0123456789");
        tokens.push_back ({ w, provisional ? colours::textTertiary : (numeric ? colours::textPrimary : colours::textSecondary) });
    }

    const float space = fonts::textWidth (font, " ");
    float total = 0.0f;
    for (std::size_t i = 0; i < tokens.size(); ++i)
        total += fonts::textWidth (font, tokens[i].text) + (i > 0 ? space : 0.0f);

    bool elided = false;
    if (total > area.getWidth())
    {
        elided = true;
        const float budget = area.getWidth() - fonts::textWidth (font, ellipsis) - space;
        float used = 0.0f;
        std::size_t keep = 0;
        for (; keep < tokens.size(); ++keep)
        {
            const float w = fonts::textWidth (font, tokens[keep].text) + (keep > 0 ? space : 0.0f);
            if (used + w > budget)
                break;
            used += w;
        }
        if (keep == 0 && ! tokens.empty())
        {
            auto t = tokens.front().text;
            while (t.isNotEmpty() && fonts::textWidth (font, t) > budget)
                t = t.dropLastCharacters (1);
            tokens.front().text = t.trimEnd();
            keep = 1;
        }
        tokens.resize (keep);
        while (! tokens.empty() && (tokens.back().text == dot || tokens.back().text.trim().isEmpty()))
            tokens.pop_back();
    }

    juce::AttributedString as;
    as.setJustification (juce::Justification::centredLeft);
    as.setWordWrap (juce::AttributedString::none);
    for (std::size_t i = 0; i < tokens.size(); ++i)
        as.append ((i > 0 ? " " : "") + tokens[i].text, font, tokens[i].colour);
    if (elided)
        as.append ((tokens.empty() ? "" : " ") + ellipsis, font, colours::textTertiary);
    juce::TextLayout layout;
    layout.createLayout (as, 10000.0f);
    layout.draw (g, area.withWidth (std::max (area.getWidth(), layout.getWidth() + 4.0f)));
}

void FooterBar::paint (juce::Graphics& g)
{
    const auto bounds = getLocalBounds().toFloat();
    g.setColour (colours::panel);
    g.fillRect (bounds);
    g.setColour (colours::lineHair);
    g.fillRect (bounds.withHeight (hairline (g)));

    auto noteArea = juce::Rectangle<float> (20.0f, 10.0f, 540.0f, 32.0f);
    const auto chip = statusChip();
    if (chip.text.isNotEmpty())
    {
        const auto f = fonts::ui (11.0f, fonts::Weight::semibold);
        const float w = fonts::textWidth (f, chip.text) + 20.0f;
        const auto cr = juce::Rectangle<float> (noteArea.getRight() - w, noteArea.getY() + 6.0f, w, 20.0f);
        g.setColour (chip.colour.withAlpha (0.14f));
        g.fillRoundedRectangle (cr, 10.0f);
        g.setColour (chip.colour);
        g.fillEllipse (juce::Rectangle<float> (6.0f, 6.0f).withCentre ({ cr.getX() + 9.0f, cr.getCentreY() }));
        drawText (g, chip.text, cr.withTrimmedLeft (15.0f), f, chip.colour);
        noteArea.setRight (cr.getX() - 10.0f);
    }
    paintNote (g, noteArea);

    if (ctx.state().request.active)
    {
        const auto& r = ctx.state().request;
        const auto label = progressLabel();
        const bool server = ctx.state().engineMode == engine::EngineMode::Server;
        drawText (g, label, { 644.0f, 10.0f, 100.0f, 16.0f }, fonts::ui (12.0f, fonts::Weight::medium),
                  colours::textSecondary);
        const auto track = juce::Rectangle<float> (644.0f, 32.0f, server ? 46.0f : 96.0f, 4.0f);
        g.setColour (colours::well);
        g.fillRoundedRectangle (track, 2.0f);
        const float frac = std::clamp (r.progressFraction, 0.0f, 1.0f);
        if (frac > 0.0f)
        {
            g.setColour (colours::info);
            g.fillRoundedRectangle (track.withWidth (std::max (4.0f, track.getWidth() * frac)), 2.0f);
        }
        else if (! ctx.reducedMotion)
        {
            const float t = static_cast<float> (std::fmod (ctx.clock.now() * 0.8, 1.0));
            g.setColour (colours::info.withAlpha (0.7f));
            g.fillRoundedRectangle (juce::Rectangle<float> (track.getX() + (track.getWidth() - 24.0f) * t, track.getY(), 24.0f, 4.0f), 2.0f);
        }
        if (server)
        {
            const auto f = fonts::mono (11.0f);
            const auto txt = juce::String::fromUTF8 ("8\xc3\x97 GPU");
            const float w = fonts::textWidth (f, txt) + 10.0f;
            const auto cr = juce::Rectangle<float> (740.0f - w, track.getCentreY() - 7.5f, w, 15.0f);
            g.setColour (colours::raised);
            g.fillRoundedRectangle (cr, 3.0f);
            drawText (g, txt, cr, f, colours::textSecondary, juce::Justification::centred);
        }
    }
}
}
