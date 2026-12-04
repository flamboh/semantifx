#include "TopBar.h"

#include <cmath>

namespace semantifx::ui
{
namespace
{
const juce::StringArray kShapeChips { "warm tape", "telephone", "lo-fi cassette", "big hall",
                                      "tight punchy drums", "airy vocal", "dreamy chorus", "slapback" };
const juce::StringArray kRefineChips { "brighter", "darker", "more punch", "drier",
                                       "wider", "less grit", "a touch more", "subtler" };

juce::String relativeTime (std::int64_t timestampMs)
{
    if (timestampMs <= 0)
        return "earlier";
    const auto now = juce::Time::currentTimeMillis();
    const auto secs = std::max<std::int64_t> (0, (now - timestampMs) / 1000);
    if (secs < 60)
        return "just now";
    if (secs < 3600)
        return juce::String (secs / 60) + " m ago";
    if (secs < 86400)
        return juce::String (secs / 3600) + " h ago";
    return juce::String (secs / 86400) + " d ago";
}

juce::String serverName (const std::string& url)
{
    const juce::URL u { juce::String (url) };
    auto host = u.getDomain();
    if (host.isEmpty() || host == "127.0.0.1" || host == "localhost")
        return "Server";
    return host.upToFirstOccurrenceOf (".", false, false);
}

class SwitchRow final : public juce::Component
{
public:
    SwitchRow (juce::String labelText, juce::String detailText, bool initial, std::function<void (bool)> onToggle)
        : label (std::move (labelText)), detail (std::move (detailText)), state (initial), callback (std::move (onToggle))
    {
        setWantsKeyboardFocus (true);
        setTitle (label);
    }

    void setEnabledState (bool e) { enabledState = e; repaint(); }

    void paint (juce::Graphics& g) override
    {
        auto r = getLocalBounds().toFloat();
        auto sw = r.removeFromRight (40.0f).withSizeKeepingCentre (36.0f, 20.0f);
        const auto alpha = enabledState ? 1.0f : 0.4f;
        g.setColour ((state ? colours::lilac : colours::lineStrong).withMultipliedAlpha (alpha));
        g.fillRoundedRectangle (sw, 10.0f);
        const auto knob = juce::Rectangle<float> (16.0f, 16.0f).withCentre ({ state ? sw.getRight() - 10.0f : sw.getX() + 10.0f, sw.getCentreY() });
        g.setColour (colours::textPrimary.withMultipliedAlpha (alpha));
        g.fillEllipse (knob);
        if (detail.isNotEmpty())
        {
            drawText (g, label, r.removeFromTop (r.getHeight() * 0.5f), fonts::ui (13.0f, fonts::Weight::medium),
                      colours::textPrimary.withMultipliedAlpha (alpha), juce::Justification::bottomLeft);
            drawText (g, detail, r, fonts::ui (11.0f), colours::textTertiary.withMultipliedAlpha (alpha),
                      juce::Justification::topLeft);
        }
        else
        {
            drawText (g, label, r, fonts::ui (13.0f, fonts::Weight::medium), colours::textPrimary.withMultipliedAlpha (alpha));
        }
        if (hasKeyboardFocus (false))
            drawFocusRing (g, sw, 10.0f);
    }

    void mouseUp (const juce::MouseEvent& e) override
    {
        if (enabledState && getLocalBounds().contains (e.getPosition()))
            toggle();
    }

    bool keyPressed (const juce::KeyPress& key) override
    {
        if (key == juce::KeyPress::spaceKey || key == juce::KeyPress::returnKey)
        {
            if (enabledState)
                toggle();
            return true;
        }
        return false;
    }

private:
    void toggle()
    {
        state = ! state;
        repaint();
        if (callback)
            callback (state);
    }

    juce::String label;
    juce::String detail;
    bool state { false };
    bool enabledState { true };
    std::function<void (bool)> callback;
};

class LatencySparkline final : public juce::Component
{
public:
    explicit LatencySparkline (std::vector<float> values) : data (std::move (values)) {}

    void paint (juce::Graphics& g) override
    {
        auto r = getLocalBounds().toFloat();
        drawWell (g, r, 6.0f);
        auto plot = r.reduced (8.0f, 8.0f).withTrimmedRight (64.0f);
        if (data.size() < 2)
        {
            drawText (g, "No requests yet", r.reduced (10.0f, 0.0f), fonts::ui (12.0f), colours::textTertiary);
            return;
        }
        const float hi = std::max (50.0f, *std::max_element (data.begin(), data.end()));
        juce::Path p;
        for (std::size_t i = 0; i < data.size(); ++i)
        {
            const float x = plot.getX() + plot.getWidth() * static_cast<float> (i) / static_cast<float> (data.size() - 1);
            const float y = plot.getBottom() - plot.getHeight() * std::clamp (data[i] / hi, 0.0f, 1.0f);
            if (i == 0)
                p.startNewSubPath (x, y);
            else
                p.lineTo (x, y);
        }
        g.setColour (colours::info);
        g.strokePath (p, juce::PathStrokeType (1.5f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
        drawText (g, juce::String (juce::roundToInt (data.back())) + " ms", r.removeFromRight (64.0f).reduced (6.0f, 0.0f),
                  fonts::mono (12.0f, fonts::Weight::medium), colours::textPrimary, juce::Justification::centredRight);
    }

private:
    std::vector<float> data;
};

class EnginePopover final : public juce::Component
{
public:
    explicit EnginePopover (UiContext& context) : ctx (context)
    {
        tabs.setSelected (0);
        tabs.onChange = [this] (int) { showTab(); };
        addAndMakeVisible (tabs);

        const auto& s = ctx.state();
        localKey.setClickingTogglesState (false);
        serverKey.setClickingTogglesState (false);
        localKey.setCaption ("On this Mac");
        serverKey.setCaption (serverName (s.serverUrl));
        localKey.setAccent (colours::lilac);
        serverKey.setAccent (colours::lilac);
        localKey.onClick = [this] { ctx.processor.setEngineMode (engine::EngineMode::Local); syncFromState(); };
        serverKey.onClick = [this] { ctx.processor.setEngineMode (engine::EngineMode::Server); syncFromState(); };

        urlField.setFont (fonts::mono (12.0f));
        urlField.setText (juce::String (s.serverUrl), false);
        urlField.setIndents (8, 6);
        urlField.onReturnKey = [this] { ctx.processor.setServerUrl (urlField.getText().trim().toStdString()); ctx.processor.checkEngineHealth(); syncFromState(); };
        urlField.onFocusLost = [this] { ctx.processor.setServerUrl (urlField.getText().trim().toStdString()); };
        testKey.onClick = [this] { ctx.processor.setServerUrl (urlField.getText().trim().toStdString()); ctx.processor.checkEngineHealth(); syncFromState(); };

        consent = std::make_unique<SwitchRow> ("Upload consent", "Send the 8 s capture to this server when generating",
                                               s.uploadConsent, [this] (bool v)
                                               {
                                                   ctx.processor.setUploadConsent (v);
                                                   if (! v && ctx.state().engineMode == engine::EngineMode::Server)
                                                       ctx.processor.setEngineMode (engine::EngineMode::Local);
                                                   syncFromState();
                                               });
        fallback = std::make_unique<SwitchRow> ("Fall back to Local", "If the server takes longer than 4.0 s",
                                                s.fallbackToLocal, [this] (bool v) { ctx.processor.setFallbackToLocal (v); syncFromState(); });
        sparkline = std::make_unique<LatencySparkline> (s.latencyMs);

        sizes.setSelected (ctx.uiScale < 0.9f ? 0 : ctx.uiScale < 1.1f ? 1 : ctx.uiScale < 1.35f ? 2 : 3);
        sizes.onChange = [this] (int i)
        {
            const float scales[] = { 0.85f, 1.0f, 1.25f, 1.5f };
            if (ctx.onScaleRequested)
                ctx.onScaleRequested (scales[i]);
        };
        spectrum.setSelected (ctx.spectrumMode == SpectrumMode::off ? 0 : ctx.spectrumMode == SpectrumMode::post ? 1 : 2);
        spectrum.onChange = [this] (int i)
        {
            ctx.spectrumMode = i == 0 ? SpectrumMode::off : i == 1 ? SpectrumMode::post : SpectrumMode::prePost;
            ctx.notifyLocalChange();
        };
        motion = std::make_unique<SwitchRow> ("Reduced motion", "Static cable, no animated playheads", ctx.reducedMotion,
                                              [this] (bool v) { ctx.reducedMotion = v; ctx.clock.setReducedMotion (v); ctx.notifyLocalChange(); });
        tooltips = std::make_unique<SwitchRow> ("Tooltips", juce::String(), ctx.tooltipsEnabled,
                                                [this] (bool v) { ctx.tooltipsEnabled = v; if (ctx.onTooltipsToggled) ctx.onTooltipsToggled (v); });

        for (juce::Component* c : std::initializer_list<juce::Component*> { &localKey, &serverKey, &urlField, &testKey,
                                                                            consent.get(), fallback.get(), sparkline.get(),
                                                                            &sizes, &spectrum, motion.get(), tooltips.get() })
            addChildComponent (c);

        setSize (348, 424);
        syncFromState();
        showTab();
    }

    void syncFromState()
    {
        ctx.refresh (true);
        const auto& s = ctx.state();
        localKey.setToggleState (s.engineMode == engine::EngineMode::Local, juce::dontSendNotification);
        serverKey.setToggleState (s.engineMode == engine::EngineMode::Server, juce::dontSendNotification);
        serverKey.setEnabled (s.uploadConsent && ! s.serverUrl.empty());
        serverKey.setTooltip (s.uploadConsent ? "Use the GPU server" : "Turn on upload consent first");
        repaint();
    }

    void showTab()
    {
        const bool engineTab = tabs.getSelected() == 0;
        for (juce::Component* c : std::initializer_list<juce::Component*> { &localKey, &serverKey, &urlField, &testKey,
                                                                            consent.get(), fallback.get(), sparkline.get() })
            c->setVisible (engineTab);
        for (juce::Component* c : std::initializer_list<juce::Component*> { &sizes, &spectrum, motion.get(), tooltips.get() })
            c->setVisible (! engineTab);
        repaint();
    }

    void resized() override
    {
        auto r = getLocalBounds();
        tabs.setBounds (r.removeFromTop (30));
        r.removeFromTop (14);
        auto engineArea = r;
        auto cards = engineArea.removeFromTop (52);
        localKey.setBounds (cards.removeFromLeft (cards.getWidth() / 2 - 4));
        cards.removeFromLeft (8);
        serverKey.setBounds (cards);
        engineArea.removeFromTop (28);
        auto urlRow = engineArea.removeFromTop (30);
        testKey.setBounds (urlRow.removeFromRight (64));
        urlRow.removeFromRight (8);
        urlField.setBounds (urlRow);
        engineArea.removeFromTop (34);
        consent->setBounds (engineArea.removeFromTop (40));
        engineArea.removeFromTop (8);
        fallback->setBounds (engineArea.removeFromTop (40));
        engineArea.removeFromTop (26);
        sparkline->setBounds (engineArea.removeFromTop (48));

        auto display = r;
        display.removeFromTop (22);
        sizes.setBounds (display.removeFromTop (30));
        display.removeFromTop (34);
        spectrum.setBounds (display.removeFromTop (30));
        display.removeFromTop (18);
        motion->setBounds (display.removeFromTop (40));
        display.removeFromTop (8);
        tooltips->setBounds (display.removeFromTop (32));
    }

    void paint (juce::Graphics& g) override
    {
        const auto& s = ctx.state();
        if (tabs.getSelected() == 0)
        {
            drawCaps (g, "Server URL", { 0.0f, static_cast<float> (urlField.getY() - 20), 200.0f, 16.0f }, colours::textTertiary);
            const auto health = ctx.processor.getLastHealthInfo();
            juce::String line;
            if (! health.reachable)
                line = health.error.empty() ? juce::String ("Not tested yet") : juce::String (health.error);
            else
            {
                line = health.ready ? "Ready" : juce::String (health.status);
                for (const auto& gpu : health.gpuNames)
                    line << juce::String::fromUTF8 ("  \xc2\xb7  ") << juce::String (gpu);
                if (health.qwenReady)
                    line << juce::String::fromUTF8 ("  \xc2\xb7  Qwen ready");
            }
            drawText (g, line, { 0.0f, static_cast<float> (urlField.getBottom() + 6), static_cast<float> (getWidth()), 18.0f },
                      fonts::ui (11.0f), health.reachable ? colours::ok : colours::textTertiary);
            drawCaps (g, "Latency, last 20 requests", { 0.0f, static_cast<float> (sparkline->getY() - 20), 260.0f, 16.0f }, colours::textTertiary);
            juce::ignoreUnused (s);
        }
        else
        {
            drawCaps (g, "Size", { 0.0f, static_cast<float> (sizes.getY() - 20), 200.0f, 16.0f }, colours::textTertiary);
            drawCaps (g, "Live spectrum", { 0.0f, static_cast<float> (spectrum.getY() - 20), 200.0f, 16.0f }, colours::textTertiary);
        }
    }

private:
    UiContext& ctx;
    SegmentedControl tabs { juce::StringArray { "Engine", "Display" } };
    RaisedKey localKey { "Local" };
    RaisedKey serverKey { "Server" };
    juce::TextEditor urlField;
    RaisedKey testKey { "Test" };
    std::unique_ptr<SwitchRow> consent;
    std::unique_ptr<SwitchRow> fallback;
    std::unique_ptr<LatencySparkline> sparkline;
    SegmentedControl sizes { juce::StringArray { "85 %", "100 %", "125 %", "150 %" } };
    SegmentedControl spectrum { juce::StringArray { "Off", "Post", "Pre + Post" } };
    std::unique_ptr<SwitchRow> motion;
    std::unique_ptr<SwitchRow> tooltips;
};

class HistoryPopover final : public juce::Component
{
public:
    explicit HistoryPopover (UiContext& context) : ctx (context)
    {
        setWantsKeyboardFocus (true);
        const int n = std::min<int> (12, static_cast<int> (ctx.state().history.size()));
        setSize (380, std::max (64, n * kRow + 28));
    }

    void paint (juce::Graphics& g) override
    {
        const auto& hist = ctx.state().history;
        drawCaps (g, "Recent suggestions", getLocalBounds().toFloat().removeFromTop (20.0f), colours::textTertiary);
        if (hist.empty())
        {
            drawText (g, "Nothing yet. Generate to start a history.", getLocalBounds().toFloat().withTrimmedTop (24.0f),
                      fonts::ui (12.0f), colours::textTertiary, juce::Justification::centred);
            return;
        }
        for (int i = 0; i < std::min<int> (12, static_cast<int> (hist.size())); ++i)
        {
            const auto& e = hist[static_cast<std::size_t> (i)];
            auto row = juce::Rectangle<float> (0.0f, 24.0f + static_cast<float> (i * kRow), static_cast<float> (getWidth()), static_cast<float> (kRow));
            if (i == hovered)
            {
                g.setColour (colours::raisedHover);
                g.fillRoundedRectangle (row, 6.0f);
            }
            if (i == ctx.historyCursor)
            {
                g.setColour (colours::lilac);
                g.fillRoundedRectangle (row.withWidth (3.0f).reduced (0.0f, 6.0f), 1.5f);
            }
            auto inner = row.reduced (10.0f, 0.0f);
            const auto modeBox = inner.removeFromLeft (20.0f).withSizeKeepingCentre (20.0f, 18.0f);
            g.setColour (colours::raisedActive);
            g.fillRoundedRectangle (modeBox, 4.0f);
            drawText (g, e.mode == "refine" ? "R" : "S", modeBox, fonts::ui (11.0f, fonts::Weight::semibold),
                      colours::textSecondary, juce::Justification::centred);
            inner.removeFromLeft (8.0f);
            auto right = inner.removeFromRight (110.0f);
            drawText (g, relativeTime (e.timestampMs), right, fonts::ui (11.0f), colours::textTertiary, juce::Justification::centredRight);
            const auto badge = right.removeFromLeft (20.0f).withSizeKeepingCentre (18.0f, 16.0f);
            g.setColour (colours::raised);
            g.fillRoundedRectangle (badge, 4.0f);
            drawText (g, e.engineBadge.rfind ("Server", 0) == 0 || e.engineBadge == "vectr" ? "S" : "L", badge,
                      fonts::mono (11.0f), colours::textTertiary, juce::Justification::centred);
            if (e.edited)
                drawGlyph (g, glyphs::pencil(), right.removeFromLeft (16.0f).withSizeKeepingCentre (13.0f, 13.0f), colours::rose, 1.3f);
            drawText (g, juce::String::fromUTF8 ("\xe2\x80\x9c") + juce::String (e.prompt) + juce::String::fromUTF8 ("\xe2\x80\x9d"),
                      inner, fonts::ui (13.0f), colours::textPrimary);
        }
    }

    void mouseMove (const juce::MouseEvent& e) override
    {
        const int r = rowAt (e.y);
        if (r != hovered)
        {
            hovered = r;
            repaint();
        }
    }

    void mouseUp (const juce::MouseEvent& e) override
    {
        const int r = rowAt (e.y);
        if (r < 0)
            return;
        auto* c = &ctx;
        c->overlay.dismiss();
        if (c->editsLocked())
            return;
        if (c->processor.recallHistoryEntry (static_cast<std::size_t> (r)))
            c->historyCursor = r;
        c->refresh (true);
    }

private:
    int rowAt (int y) const
    {
        const int n = std::min<int> (12, static_cast<int> (ctx.state().history.size()));
        const int r = (y - 24) / kRow;
        return (y >= 24 && r < n) ? r : -1;
    }

    static constexpr int kRow = 30;
    UiContext& ctx;
    int hovered { -1 };
};
}

InspirationTray::InspirationTray (UiContext& context)
    : ctx (context)
{
    setAlwaysOnTop (true);
    rebuild (false);
}

void InspirationTray::rebuild (bool refine)
{
    for (auto& c : chips)
        removeChildComponent (c.get());
    chips.clear();
    for (const auto& text : refine ? kRefineChips : kShapeChips)
    {
        auto chip = std::make_unique<RaisedKey> (text);
        chip->setButtonText (text);
        chip->setCornerRadius (13.0f);
        chip->setLabelFont (fonts::ui (12.0f, fonts::Weight::medium));
        chip->setMouseClickGrabsKeyboardFocus (false);
        chip->setWantsKeyboardFocus (false);
        chip->onClick = [this, text] { if (onChip) onChip (text); };
        addAndMakeVisible (*chip);
        chips.push_back (std::move (chip));
    }
    juce::ignoreUnused (ctx);
    resized();
}

void InspirationTray::paint (juce::Graphics& g)
{
    auto r = getLocalBounds().toFloat();
    juce::DropShadow (juce::Colours::black.withAlpha (0.55f), 16, { 0, 6 }).drawForRectangle (g, r.toNearestInt());
    g.setColour (colours::panel);
    g.fillRoundedRectangle (r, 10.0f);
    g.setColour (colours::lineStrong);
    g.drawRoundedRectangle (r.reduced (0.5f), 10.0f, hairline (g));
}

void InspirationTray::resized()
{
    int x = 8;
    for (auto& c : chips)
    {
        const int w = static_cast<int> (fonts::textWidth (fonts::ui (12.0f, fonts::Weight::medium), c->getButtonText())) + 24;
        c->setBounds (x, 5, w, 26);
        c->setVisible (x + w <= getWidth() - 8);
        x += w + 6;
    }
}

PromptEditor::PromptEditor()
{
    setMultiLine (false);
    setReturnKeyStartsNewLine (false);
    setInputRestrictions (200);
    setFont (fonts::ui (15.0f, fonts::Weight::medium));
    setIndents (4, 0);
    setJustification (juce::Justification::centredLeft);
    setColour (juce::TextEditor::backgroundColourId, juce::Colours::transparentBlack);
    setColour (juce::TextEditor::outlineColourId, juce::Colours::transparentBlack);
    setColour (juce::TextEditor::focusedOutlineColourId, juce::Colours::transparentBlack);
    setColour (juce::TextEditor::textColourId, colours::textPrimary);
    setTitle ("Prompt");
}

void PromptEditor::focusGained (FocusChangeType cause)
{
    juce::TextEditor::focusGained (cause);
    if (onFocusChange)
        onFocusChange (true);
}

void PromptEditor::focusLost (FocusChangeType cause)
{
    juce::TextEditor::focusLost (cause);
    if (onFocusChange)
        onFocusChange (false);
}

GenerateKey::GenerateKey()
    : RaisedKey ("Generate")
{
    setStyle (Style::primary);
    setGlyph (glyphs::enter(), false, 1.8f);
    setCornerRadius (8.0f);
}

void GenerateKey::setBusy (bool b, double phase)
{
    if (busy != b || (b && std::abs (spinPhase - phase) > 1.0e-3))
    {
        busy = b;
        spinPhase = phase;
        repaint();
    }
}

void GenerateKey::paintButton (juce::Graphics& g, bool highlighted, bool down)
{
    if (! busy)
    {
        RaisedKey::paintButton (g, highlighted, down);
        return;
    }
    auto r = getLocalBounds().toFloat().reduced (0.5f);
    drawRaised (g, r, cornerRadius, highlighted ? colours::lilacHover : colours::lilac, down);
    const auto c = r.getCentre();
    juce::Path ring;
    const float a0 = static_cast<float> (spinPhase * juce::MathConstants<double>::twoPi);
    ring.addCentredArc (c.x, c.y, 8.0f, 8.0f, 0.0f, a0, a0 + 4.4f, true);
    g.setColour (colours::ink);
    g.strokePath (ring, juce::PathStrokeType (2.0f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
    g.fillRoundedRectangle (juce::Rectangle<float> (6.0f, 6.0f).withCentre (c), 1.0f);
}

AbToggle::AbToggle (UiContext& context)
    : ctx (context)
{
    setWantsKeyboardFocus (true);
    setMouseClickGrabsKeyboardFocus (false);
    setTitle ("A/B: dry or effect");
    setHelpText ("Click to latch, hold to compare momentarily");
}

juce::Rectangle<float> AbToggle::segment (int index) const
{
    auto r = getLocalBounds().toFloat().removeFromTop (26.0f).reduced (1.0f);
    const float w = r.getWidth() * 0.5f;
    return { r.getX() + w * static_cast<float> (index), r.getY(), w, r.getHeight() };
}

void AbToggle::paint (juce::Graphics& g)
{
    const bool dry = ctx.state().abDry;
    auto track = getLocalBounds().toFloat().removeFromTop (26.0f);
    g.setColour (colours::well);
    g.fillRoundedRectangle (track, 7.0f);
    g.setColour (colours::lineHair);
    g.drawRoundedRectangle (track.reduced (0.5f), 7.0f, hairline (g));
    const auto dryR = segment (0).reduced (1.0f);
    const auto fxR = segment (1).reduced (1.0f);
    if (dry)
        drawRaised (g, dryR, 6.0f, colours::raisedActive);
    else
        drawRaised (g, fxR, 6.0f, colours::rose);
    const auto f = fonts::ui (11.0f, fonts::Weight::semibold).withExtraKerningFactor (0.06f);
    drawText (g, "DRY", dryR, f, dry ? colours::textPrimary : colours::textTertiary, juce::Justification::centred);
    drawText (g, "FX", fxR, f, dry ? colours::textTertiary : colours::ink, juce::Justification::centred);
    const float makeup = ctx.state().audible.abMakeupDb;
    auto cap = getLocalBounds().toFloat().withTrimmedTop (27.0f);
    drawText (g, "FX " + juce::String::fromUTF8 ("\xe2\x89\x88 ") + format::db (makeup, true, 1), cap,
              fonts::mono (11.0f), colours::textSecondary, juce::Justification::centred);
    if (hasKeyboardFocus (false))
        drawFocusRing (g, track, 7.0f);
}

void AbToggle::mouseDown (const juce::MouseEvent& e)
{
    const bool wantDry = segment (0).contains (e.position);
    if (! wantDry && ! segment (1).contains (e.position))
        return;
    latchedBeforePress = ctx.state().abDry;
    pressStart = juce::Time::getMillisecondCounterHiRes();
    pressChanged = wantDry != latchedBeforePress;
    if (pressChanged)
    {
        ctx.processor.setAbDry (wantDry);
        ctx.refresh (true);
    }
}

void AbToggle::mouseUp (const juce::MouseEvent&)
{
    if (! pressChanged)
        return;
    const double held = juce::Time::getMillisecondCounterHiRes() - pressStart;
    if (held > 350.0)
    {
        ctx.processor.setAbDry (latchedBeforePress);
        ctx.refresh (true);
    }
    pressChanged = false;
}

bool AbToggle::keyPressed (const juce::KeyPress& key)
{
    if (key == juce::KeyPress::spaceKey || key == juce::KeyPress::returnKey
        || key == juce::KeyPress::leftKey || key == juce::KeyPress::rightKey)
    {
        ctx.processor.setAbDry (! ctx.state().abDry);
        ctx.refresh (true);
        return true;
    }
    return false;
}

EnginePill::EnginePill (UiContext& context)
    : juce::Button ("Engine"),
      ctx (context)
{
    setWantsKeyboardFocus (true);
    setMouseClickGrabsKeyboardFocus (false);
    setTooltip ("Engine and display settings");
}

juce::String EnginePill::statusText() const
{
    const auto& s = ctx.state();
    const auto dot = juce::String::fromUTF8 (" \xc2\xb7 ");
    const juce::String name = s.engineMode == engine::EngineMode::Server ? serverName (s.serverUrl) : juce::String ("Local");
    const juce::String latency = s.latencyMs.empty() ? juce::String ("ready")
                                                     : s.latencyMs.back() >= 1000.0f ? juce::String (s.latencyMs.back() / 1000.0f, 1) + " s"
                                                     : juce::String (juce::roundToInt (s.latencyMs.back())) + " ms";
    switch (s.engineStatus)
    {
        case engine::EngineStatus::Ready: return name + dot + latency;
        case engine::EngineStatus::Loading: return name + dot + "loading";
        case engine::EngineStatus::Connecting: return name + dot + "connecting";
        case engine::EngineStatus::Queued: return name + dot + "queued";
        case engine::EngineStatus::FallbackActive: return juce::String::fromUTF8 ("Local \xe2\x86\xa9 fallback");
        case engine::EngineStatus::Offline: return "Engine off";
        case engine::EngineStatus::Error: return name + dot + "restart";
    }
    return name;
}

juce::Colour EnginePill::statusColour() const
{
    switch (ctx.state().engineStatus)
    {
        case engine::EngineStatus::Ready: return colours::ok;
        case engine::EngineStatus::Loading:
        case engine::EngineStatus::Connecting:
        case engine::EngineStatus::Queued: return colours::info;
        case engine::EngineStatus::FallbackActive: return colours::warn;
        case engine::EngineStatus::Offline: return colours::textTertiary;
        case engine::EngineStatus::Error: return colours::danger;
    }
    return colours::textTertiary;
}

void EnginePill::paintButton (juce::Graphics& g, bool highlighted, bool down)
{
    auto r = getLocalBounds().toFloat().reduced (0.5f);
    const auto status = ctx.state().engineStatus;
    drawRaised (g, r, r.getHeight() * 0.5f, highlighted ? colours::raisedHover : colours::raised, down);
    if (status == engine::EngineStatus::FallbackActive)
    {
        g.setColour (colours::warn.withAlpha (0.8f));
        g.drawRoundedRectangle (r.reduced (0.5f), r.getHeight() * 0.5f, 1.0f);
    }
    auto inner = r.reduced (12.0f, 0.0f);
    const auto dotBox = inner.removeFromLeft (10.0f).withSizeKeepingCentre (8.0f, 8.0f);
    const auto c = statusColour();
    const float pulse = 0.5f + 0.5f * std::sin (static_cast<float> (ctx.clock.now()) * 4.0f);
    switch (status)
    {
        case engine::EngineStatus::Offline:
            g.setColour (c);
            g.drawEllipse (dotBox, 1.5f);
            break;
        case engine::EngineStatus::Connecting:
            g.setColour (c.withAlpha (0.35f + 0.5f * pulse));
            g.drawEllipse (dotBox.expanded (1.5f * pulse), 1.5f);
            g.fillEllipse (dotBox.reduced (2.0f));
            break;
        case engine::EngineStatus::Queued:
        case engine::EngineStatus::Loading:
        {
            g.setColour (c);
            g.drawEllipse (dotBox, 1.5f);
            juce::Path half;
            half.addPieSegment (dotBox, 0.0f, juce::MathConstants<float>::pi, 0.0f);
            g.fillPath (half);
            break;
        }
        case engine::EngineStatus::Ready:
        case engine::EngineStatus::FallbackActive:
        case engine::EngineStatus::Error:
            g.setColour (c);
            g.fillEllipse (dotBox);
            break;
    }
    inner.removeFromLeft (8.0f);
    drawText (g, statusText(), inner, fonts::mono (12.0f, fonts::Weight::medium), colours::textPrimary.withAlpha (0.92f));
    if (hasKeyboardFocus (false))
        drawFocusRing (g, r, r.getHeight() * 0.5f);
}

TopBar::TopBar (UiContext& context)
    : ctx (context),
      abToggle (context),
      enginePill (context),
      tray (context)
{
    setOpaque (true);

    modePill.setFont (fonts::ui (12.0f, fonts::Weight::semibold));
    modePill.setSegmentColour (0, colours::raisedActive, colours::textPrimary);
    modePill.setSegmentColour (1, colours::raisedActive, colours::rose);
    modePill.setTitle ("Prompt mode");
    modePill.onChange = [this] (int idx)
    {
        ctx.refineMode = idx == 1;
        if (! ctx.refineMode && ctx.autoPinned)
        {
            ctx.processor.unpinCapture();
            ctx.autoPinned = false;
        }
        ctx.notifyLocalChange();
    };
    addAndMakeVisible (modePill);

    prompt.onTextChange = [this]
    {
        if (suppressTextCallback)
            return;
        ctx.promptText = prompt.getText();
        ctx.notifyLocalChange();
    };
    prompt.onReturnKey = [this] { handleReturn(); };
    prompt.onEscapeKey = [this] { if (onEscape) onEscape(); };
    prompt.onFocusChange = [this] (bool focused)
    {
        promptHasFocus = focused;
        if (focused)
            updateTray();
        else
            startTimer (180);
    };
    addAndMakeVisible (prompt);

    historyListKey.setGlyph (glyphs::history(), false, 1.5f);
    historyListKey.setStyle (RaisedKey::Style::ghost);
    historyListKey.setTooltip ("Recent suggestions");
    historyListKey.onClick = [this] { openHistory(); };
    addAndMakeVisible (historyListKey);

    generate.setTooltip (juce::String::fromUTF8 ("Generate  \xe2\x86\xb5"));
    generate.onClick = [this]
    {
        if (generate.isBusy())
            ctx.cancelPreviewOrRequest();
        else
            handleReturn();
    };
    addAndMakeVisible (generate);

    backKey.setGlyph (glyphs::chevronLeft(), false, 1.8f);
    forwardKey.setGlyph (glyphs::chevronRight(), false, 1.8f);
    backKey.setTooltip ("Recall the previous suggestion (undoable)");
    forwardKey.setTooltip ("Recall the next suggestion (undoable)");
    backKey.onClick = [this] { stepHistory (1); };
    forwardKey.onClick = [this] { stepHistory (-1); };
    addAndMakeVisible (backKey);
    addAndMakeVisible (forwardKey);

    amount.setOverlay (&ctx.overlay);
    amount.onGestureBegin = [this] { ctx.processor.beginEditGesture(); };
    amount.onValueChange = [this] (float v) { ctx.processor.setAmount (v, true); ctx.refresh(); };
    amount.onGestureEnd = [this] { ctx.processor.endEditGesture(); ctx.refresh (true); };
    addAndMakeVisible (amount);

    addAndMakeVisible (abToggle);

    enginePill.onClick = [this] { openEngineSettings(); };
    addAndMakeVisible (enginePill);

    tray.onChip = [this] (const juce::String& text)
    {
        setPromptText (text);
        ctx.promptText = text;
        ctx.notifyLocalChange();
        focusPrompt();
        tray.setVisible (false);
    };
    tray.setVisible (false);

    ctx.addListener (this);
    ctx.clock.add (this);
    uiStateChanged();
}

TopBar::~TopBar()
{
    ctx.clock.remove (this);
    ctx.removeListener (this);
}

void TopBar::focusPrompt()
{
    if (prompt.isShowing())
        prompt.grabKeyboardFocus();
}

bool TopBar::isPromptFocused() const
{
    return prompt.hasKeyboardFocus (true);
}

void TopBar::setPromptText (const juce::String& text)
{
    suppressTextCallback = true;
    prompt.setText (text, false);
    suppressTextCallback = false;
}

void TopBar::openEngineSettings()
{
    ctx.overlay.show (std::make_unique<EnginePopover> (ctx), boundsInOverlay (ctx.overlay, enginePill),
                      PopoverOverlay::Placement::below);
}

void TopBar::openHistory()
{
    ctx.overlay.show (std::make_unique<HistoryPopover> (ctx), boundsInOverlay (ctx.overlay, historyListKey),
                      PopoverOverlay::Placement::below);
}

void TopBar::stepHistory (int direction)
{
    const int n = static_cast<int> (ctx.state().history.size());
    if (n == 0 || ctx.editsLocked())
        return;
    const int next = std::clamp (ctx.historyCursor + direction, 0, n - 1);
    if (next == ctx.historyCursor)
        return;
    if (ctx.processor.recallHistoryEntry (static_cast<std::size_t> (next)))
        ctx.historyCursor = next;
    ctx.refresh (true);
}

void TopBar::handleReturn()
{
    const bool unchanged = ctx.promptText.trim() == ctx.submittedPromptText.trim();
    if (ctx.previewReady() && (unchanged || ctx.promptText.trim().isEmpty()))
    {
        ctx.acceptPreview();
        return;
    }
    ctx.submitPrompt();
}

void TopBar::timerCallback()
{
    stopTimer();
    if (! promptHasFocus)
        tray.setVisible (false);
}

void TopBar::updateTray()
{
    const bool show = promptHasFocus && ctx.promptText.isEmpty() && ! ctx.editsLocked();
    if (show && ! tray.isVisible())
        tray.rebuild (ctx.refineMode);
    tray.setVisible (show);
    if (show)
        tray.toFront (false);
}

void TopBar::updateGenerate()
{
    const auto& s = ctx.state();
    juce::String reason;
    const bool can = ctx.canSubmit (&reason);
    const bool acceptMode = ctx.previewReady() && ctx.promptText.trim() == ctx.submittedPromptText.trim();
    generate.setEnabled (s.request.active || can || acceptMode);
    generate.setTooltip (s.request.active ? juce::String ("Stop  (Esc)")
                         : acceptMode ? juce::String::fromUTF8 ("Accept preview  \xe2\x86\xb5")
                         : can ? juce::String::fromUTF8 ("Generate  \xe2\x86\xb5")
                               : reason);
}

void TopBar::uiStateChanged()
{
    const auto& s = ctx.state();
    if (prompt.getText() != ctx.promptText)
        setPromptText (ctx.promptText);
    modePill.setSelected (ctx.refineMode ? 1 : 0);
    modePill.setSegmentEnabled (1, ! s.audible.composition.items.empty() || ctx.refineMode);
    prompt.setTextToShowWhenEmpty (ctx.refineMode ? juce::String::fromUTF8 ("Adjust it\xe2\x80\xa6  e.g. \xe2\x80\x9cless reverb, more punch\xe2\x80\x9d")
                                                  : juce::String::fromUTF8 ("Describe a sound\xe2\x80\xa6 e.g. \xe2\x80\x9cworn cassette\xe2\x80\x9d"),
                                   colours::placeholder);
    amount.setValue (s.audible.amount);
    amount.setEditLocked (ctx.editsLocked());
    const int n = static_cast<int> (s.history.size());
    backKey.setEnabled (n > 0 && ctx.historyCursor < n - 1 && ! ctx.editsLocked());
    forwardKey.setEnabled (n > 0 && ctx.historyCursor > 0 && ! ctx.editsLocked());
    updateGenerate();
    updateTray();
    abToggle.repaint();
    enginePill.repaint();
    repaint();
}

void TopBar::animationTick (double, bool liveFrame)
{
    const auto& s = ctx.state();
    if (s.request.active)
        generate.setBusy (true, ctx.reducedMotion ? 0.0 : ctx.clock.now() * 1.2);
    else
        generate.setBusy (false, 0.0);
    if (liveFrame && (s.engineStatus == engine::EngineStatus::Connecting))
        enginePill.repaint();
}

juce::Rectangle<int> TopBar::capsuleBounds() const
{
    return { 56, 12, 560, 40 };
}

void TopBar::resized()
{
    const auto cap = capsuleBounds();
    modePill.setBounds (cap.getX() + 4, cap.getY() + 5, 128, 30);
    generate.setBounds (cap.getRight() - 40, cap.getY() + 4, 36, 32);
    historyListKey.setBounds (cap.getRight() - 76, cap.getY() + 4, 32, 32);
    prompt.setBounds (cap.getX() + 140, cap.getY() + 4, cap.getWidth() - 140 - 80, 32);
    backKey.setBounds (626, 18, 28, 28);
    forwardKey.setBounds (658, 18, 28, 28);
    amount.setBounds (696, 10, 120, 44);
    abToggle.setBounds (826, 13, 76, 40);
    enginePill.setBounds (912, 16, 148, 32);
}

void TopBar::paint (juce::Graphics& g)
{
    g.fillAll (colours::panel);
    g.setColour (colours::lineHair);
    g.fillRect (juce::Rectangle<float> (0.0f, static_cast<float> (getHeight()) - hairline (g), static_cast<float> (getWidth()), hairline (g)));

    const auto logo = juce::Rectangle<float> (20.0f, 20.0f, 24.0f, 24.0f);
    g.setColour (colours::slate);
    g.fillRoundedRectangle (logo, 7.0f);
    drawGlyph (g, glyphs::logoWave(), logo.reduced (3.0f), colours::lilac, 1.8f);

    const auto cap = capsuleBounds().toFloat();
    const bool focused = promptHasFocus;
    drawRaised (g, cap, 10.0f, colours::raised);
    if (focused)
    {
        g.setColour (colours::lilac.withAlpha (0.7f));
        g.drawRoundedRectangle (cap.reduced (0.5f), 10.0f, 1.5f);
    }
    if (ctx.editsLocked())
    {
        const float pulse = 0.5f + 0.5f * std::sin (static_cast<float> (ctx.clock.now()) * 3.0f);
        g.setColour (colours::info.withAlpha (0.25f + 0.25f * pulse));
        g.drawRoundedRectangle (cap.reduced (0.5f), 10.0f, 1.0f);
    }
    g.setColour (colours::lineHair);
    g.fillRect (juce::Rectangle<float> (cap.getRight() - 80.0f, cap.getY() + 10.0f, hairline (g), cap.getHeight() - 20.0f));

    if (ctx.historyCursor >= 0 && ! ctx.state().history.empty())
    {
        drawText (g, juce::String (ctx.historyCursor + 1) + "/" + juce::String (ctx.state().history.size()),
                  { 626.0f, 48.0f, 60.0f, 14.0f }, fonts::mono (11.0f), colours::textTertiary, juce::Justification::centred);
    }
}
}
