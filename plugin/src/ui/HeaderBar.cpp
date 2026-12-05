#include "HeaderBar.h"

#include <cmath>

namespace semantifx::ui
{
namespace
{
constexpr float kPad = kGutter;
constexpr float kUtilityY = 27.0f;
constexpr float kPromptY = 78.0f;
constexpr float kUnderlineY = 104.0f;
constexpr float kNoteY = 124.0f;

const juce::String kDot = juce::String::fromUTF8 (" \xc2\xb7 ");

juce::String latencyText (const std::vector<float>& latency)
{
    if (latency.empty())
        return {};
    const float v = latency.back();
    if (v >= 1000.0f)
        return juce::String (v / 1000.0f, 1) + " s";
    return juce::String (juce::roundToInt (v)) + " ms";
}

juce::String statusWord (engine::EngineStatus s)
{
    switch (s)
    {
        case engine::EngineStatus::Ready: return "Ready";
        case engine::EngineStatus::Loading: return juce::String::fromUTF8 ("Loading\xe2\x80\xa6");
        case engine::EngineStatus::Connecting: return juce::String::fromUTF8 ("Connecting\xe2\x80\xa6");
        case engine::EngineStatus::Queued: return "Queued";
        case engine::EngineStatus::FallbackActive: return "Using local fallback";
        case engine::EngineStatus::Offline: return "Offline";
        case engine::EngineStatus::Error: return "Error";
    }
    return {};
}

juce::Colour statusColour (engine::EngineStatus s)
{
    const auto& c = pal();
    switch (s)
    {
        case engine::EngineStatus::Ready: return c.success;
        case engine::EngineStatus::Loading:
        case engine::EngineStatus::Connecting:
        case engine::EngineStatus::Queued:
        case engine::EngineStatus::FallbackActive: return c.tertiary;
        case engine::EngineStatus::Offline:
        case engine::EngineStatus::Error: return c.danger;
    }
    return c.outline;
}

juce::String relativeTime (std::int64_t timestampMs)
{
    const auto now = juce::Time::currentTimeMillis();
    const double secs = static_cast<double> (now - timestampMs) / 1000.0;
    if (timestampMs <= 0 || secs < 60.0)
        return "Just now";
    if (secs < 3600.0)
        return juce::String (static_cast<int> (secs / 60.0)) + " min ago";
    if (secs < 86400.0)
        return juce::String (static_cast<int> (secs / 3600.0)) + " h ago";
    return juce::String (static_cast<int> (secs / 86400.0)) + " d ago";
}

juce::String sentenceCase (juce::String s)
{
    s = s.trim().replaceCharacter ('_', ' ');
    if (s.isEmpty())
        return s;
    return s.substring (0, 1).toUpperCase() + s.substring (1);
}

struct SectionLabel final : public juce::Component
{
    explicit SectionLabel (juce::String t) : text (std::move (t)) { setInterceptsMouseClicks (false, false); }
    void paint (juce::Graphics& g) override
    {
        drawText (g, text, getLocalBounds().toFloat(), fonts::ui (12.0f, fonts::Weight::medium), pal().onSurfaceVariant);
    }
    juce::String text;
};

class SettingsPopover final : public juce::Component,
                              public UiContext::Listener
{
public:
    explicit SettingsPopover (UiContext& context) : ctx (context)
    {
        const auto& s = ctx.state();
        engineMode.setSelected (s.engineMode == engine::EngineMode::Server ? 1 : 0);
        engineMode.onChange = [this] (int i)
        {
            if (i == 1 && ! ctx.state().uploadConsent)
            {
                consent.setToggleState (true, juce::dontSendNotification);
                ctx.processor.setUploadConsent (true);
            }
            if (i == 1)
                ctx.processor.setServerUrl (urlField.getText().trim().toStdString());
            ctx.processor.setEngineMode (i == 1 ? engine::EngineMode::Server : engine::EngineMode::Local);
            ctx.processor.checkEngineHealth();
            ctx.refresh (true);
        };
        addAndMakeVisible (engineMode);

        deepPolish.setToggleState (s.deepPolish, juce::dontSendNotification);
        deepPolish.setTooltip (juce::String::fromUTF8 ("Polish each suggestion on this computer. About 0.9 s, higher accuracy."));
        deepPolish.onClick = [this] { ctx.setDeepPolish (deepPolish.getToggleState()); };
        addChildComponent (deepPolish);

        urlField.setFont (fonts::ui (12.5f));
        urlField.setText (juce::String (s.serverUrl), false);
        urlField.setIndents (10, 7);
        urlField.setTextToShowWhenEmpty ("http://gpu-box:8000", pal().outline);
        urlField.onReturnKey = [this] { commitUrl (true); };
        urlField.onFocusLost = [this] { commitUrl (false); };
        addChildComponent (urlField);

        testButton.onClick = [this] { commitUrl (true); };
        addChildComponent (testButton);

        consent.setToggleState (s.uploadConsent, juce::dontSendNotification);
        consent.onClick = [this]
        {
            const bool v = consent.getToggleState();
            ctx.processor.setUploadConsent (v);
            if (! v && ctx.state().engineMode == engine::EngineMode::Server)
                ctx.processor.setEngineMode (engine::EngineMode::Local);
            ctx.refresh (true);
        };
        addAndMakeVisible (consent);

        appearance.setSelected (ctx.themeMode() == ThemeMode::Light ? 1 : 0);
        appearance.onChange = [this] (int i) { ctx.setThemeMode (i == 1 ? ThemeMode::Light : ThemeMode::Dark); };
        addAndMakeVisible (appearance);

        const float sc = ctx.uiScale;
        scale.setSelected (sc < 0.92f ? 0 : sc < 1.07f ? 1 : sc < 1.22f ? 2 : 3);
        scale.onChange = [this] (int i)
        {
            const float scales[] = { 0.85f, 1.0f, 1.15f, 1.3f };
            if (ctx.onScaleRequested)
                ctx.onScaleRequested (scales[std::clamp (i, 0, 3)]);
        };
        addAndMakeVisible (scale);

        tooltips.setToggleState (ctx.tooltipsEnabled, juce::dontSendNotification);
        tooltips.onClick = [this]
        {
            ctx.tooltipsEnabled = tooltips.getToggleState();
            if (ctx.onTooltipsToggled)
                ctx.onTooltipsToggled (ctx.tooltipsEnabled);
        };
        addAndMakeVisible (tooltips);

        tasteToggle.setToggleState (s.tasteLoggingEnabled, juce::dontSendNotification);
        tasteToggle.onClick = [this]
        {
            ctx.processor.setTasteLoggingEnabled (tasteToggle.getToggleState());
            ctx.refresh (true);
        };
        addAndMakeVisible (tasteToggle);

        tasteResetButton.onClick = [this]
        {
            ctx.processor.resetTasteLog();
            ctx.refresh (true);
        };
        addAndMakeVisible (tasteResetButton);

        audioButton.setLeadingGlyph (glyphs::speaker());
        audioButton.onClick = [this]
        {
            auto cb = ctx.onOpenAudioSettings;
            ctx.overlay.dismiss();
            if (cb)
                cb();
        };
        if (s.standalone)
            addAndMakeVisible (audioButton);

        for (auto* l : { &engineLabel, &privacyLabel, &appearanceLabel, &scaleLabel })
            addAndMakeVisible (l);

        ctx.addListener (this);
        ctx.processor.refreshTasteStats();
        syncLocalOnly();
        setSize (312, preferredHeight());
    }

    ~SettingsPopover() override
    {
        ctx.removeListener (this);
    }

    void uiStateChanged() override
    {
        const auto& s = ctx.state();
        engineMode.setSelected (s.engineMode == engine::EngineMode::Server ? 1 : 0);
        consent.setToggleState (s.uploadConsent, juce::dontSendNotification);
        deepPolish.setToggleState (s.deepPolish, juce::dontSendNotification);
        tasteToggle.setToggleState (s.tasteLoggingEnabled, juce::dontSendNotification);
        appearance.setSelected (ctx.themeMode() == ThemeMode::Light ? 1 : 0);
        urlField.setColour (juce::TextEditor::backgroundColourId, pal().surfaceContainerHighest);
        urlField.setColour (juce::TextEditor::textColourId, pal().onSurface);
        urlField.setColour (juce::TextEditor::outlineColourId, juce::Colours::transparentBlack);
        urlField.setColour (juce::TextEditor::focusedOutlineColourId, pal().primary);
        urlField.applyColourToAllText (pal().onSurface, true);
        syncLocalOnly();
        const int h = preferredHeight();
        if (h != getHeight())
            setSize (getWidth(), h);
        else
            resized();
        repaint();
    }

    void parentHierarchyChanged() override
    {
        uiStateChanged();
    }

    void resized() override
    {
        auto r = getLocalBounds().reduced (8, 6);
        engineLabel.setBounds (r.removeFromTop (18));
        r.removeFromTop (4);
        engineMode.setBounds (r.removeFromTop (28));
        r.removeFromTop (5);
        statusArea = r.removeFromTop (18);
        r.removeFromTop (5);
        if (deepPolish.isVisible())
        {
            polishArea = r.removeFromTop (34);
            deepPolish.setBounds (polishArea.withSizeKeepingCentre (polishArea.getWidth(), 28).removeFromRight (44));
            r.removeFromTop (10);
        }
        else
        {
            polishArea = {};
        }
        if (urlField.isVisible())
        {
            auto urlRow = r.removeFromTop (30);
            testButton.setBounds (urlRow.removeFromRight (56));
            urlRow.removeFromRight (8);
            urlField.setBounds (urlRow);
            r.removeFromTop (10);
        }
        privacyDividerY = static_cast<float> (r.getY()) - 5.0f;
        privacyLabel.setBounds (r.removeFromTop (18));
        r.removeFromTop (2);
        consentArea = r.removeFromTop (28);
        consent.setBounds (consentArea.removeFromRight (44));
        r.removeFromTop (2);
        tasteToggleArea = r.removeFromTop (28);
        tasteToggle.setBounds (tasteToggleArea.removeFromRight (44));
        r.removeFromTop (2);
        tasteStatsArea = r.removeFromTop (24);
        tasteResetButton.setBounds (tasteStatsArea.removeFromRight (54));
        tasteStatsArea.removeFromRight (8);
        r.removeFromTop (10);
        dividerY = static_cast<float> (r.getY()) - 5.0f;
        appearanceLabel.setBounds (r.removeFromTop (18));
        r.removeFromTop (4);
        appearance.setBounds (r.removeFromTop (28));
        r.removeFromTop (8);
        scaleLabel.setBounds (r.removeFromTop (18));
        r.removeFromTop (4);
        scale.setBounds (r.removeFromTop (28));
        r.removeFromTop (6);
        tooltipArea = r.removeFromTop (28);
        tooltips.setBounds (tooltipArea.removeFromRight (44));
        r.removeFromTop (6);
        if (audioButton.isVisible())
            audioButton.setBounds (r.removeFromTop (30).withWidth (static_cast<int> (audioButton.idealWidth())));
    }

    void paint (juce::Graphics& g) override
    {
        const auto& c = pal();
        const auto& s = ctx.state();
        auto st = statusArea.toFloat();
        const auto dotC = statusColour (s.engineStatus);
        g.setColour (dotC);
        g.fillEllipse (juce::Rectangle<float> (7.0f, 7.0f).withCentre ({ st.getX() + 4.0f, st.getCentreY() }));
        juce::String line = statusWord (s.engineStatus);
        const auto lat = latencyText (s.latencyMs);
        if (lat.isNotEmpty() && s.engineStatus == engine::EngineStatus::Ready)
            line << kDot << lat;
        const auto health = ctx.processor.getLastHealthInfo();
        if (s.engineMode == engine::EngineMode::Server && health.reachable && ! health.gpuNames.empty())
            line << kDot << juce::String (health.gpuNames.front());
        drawText (g, line, st.withTrimmedLeft (16.0f), fonts::ui (12.5f), c.onSurface);
        if (! polishArea.isEmpty())
        {
            auto pa = polishArea.toFloat();
            drawText (g, "Deep polish", pa.removeFromTop (18.0f), fonts::ui (12.5f), c.onSurface);
            drawText (g, juce::String::fromUTF8 ("~0.9 s \xc2\xb7 higher accuracy"), pa, fonts::ui (11.5f), c.onSurfaceVariant);
        }
        drawHLine (g, privacyDividerY, 0.0f, static_cast<float> (getWidth()), c.outlineVariant);
        drawText (g, "Send audio to server", consentArea.toFloat(), fonts::ui (12.5f), c.onSurface);
        drawText (g, "Learn from edits", tasteToggleArea.toFloat(), fonts::ui (12.5f), c.onSurface);
        const int count = (s.tasteEditsTrained > 0) ? s.tasteEditsTrained : s.tasteEditsCollected;
        const juce::String noun = (count == 1) ? " edit " : " edits ";
        const juce::String verb = (s.tasteEditsTrained > 0) ? "learned" : "collected";
        drawText (g, juce::String (count) + noun + verb, tasteStatsArea.toFloat(), fonts::ui (11.5f), c.onSurfaceVariant);
        drawHLine (g, dividerY, 0.0f, static_cast<float> (getWidth()), c.outlineVariant);
        drawText (g, "Tooltips", tooltipArea.toFloat(), fonts::ui (12.5f), c.onSurface);
    }

private:
    void syncLocalOnly()
    {
        const bool isLocal = ctx.state().engineMode == engine::EngineMode::Local;
        deepPolish.setVisible (isLocal);
        urlField.setVisible (! isLocal);
        testButton.setVisible (! isLocal);
    }

    int preferredHeight() const
    {
        int h = 346;
        if (deepPolish.isVisible())
            h += 44;
        if (urlField.isVisible())
            h += 40;
        if (ctx.state().standalone)
            h += 36;
        return h;
    }

    void commitUrl (bool test)
    {
        ctx.processor.setServerUrl (urlField.getText().trim().toStdString());
        if (test)
            ctx.processor.checkEngineHealth();
        ctx.refresh (true);
    }

    UiContext& ctx;
    SectionLabel engineLabel { "Engine" };
    SectionLabel privacyLabel { "Privacy" };
    SectionLabel appearanceLabel { "Appearance" };
    SectionLabel scaleLabel { "Interface scale" };
    PillSegments engineMode { juce::StringArray { "Local", "Server" } };
    SwitchToggle deepPolish { "Deep polish" };
    juce::TextEditor urlField;
    TextPill testButton { "Test", TextPill::Style::outline };
    SwitchToggle consent { "Send audio to server" };
    PillSegments appearance { juce::StringArray { "Dark", "Light" } };
    PillSegments scale { juce::StringArray { "85%", "100%", "115%", "130%" } };
    SwitchToggle tooltips { "Tooltips" };
    SwitchToggle tasteToggle { "Learn from edits" };
    TextPill tasteResetButton { "Reset", TextPill::Style::outline };
    TextPill audioButton { juce::String::fromUTF8 ("Audio settings\xe2\x80\xa6"), TextPill::Style::outline };
    juce::Rectangle<int> statusArea;
    juce::Rectangle<int> polishArea;
    juce::Rectangle<int> consentArea;
    juce::Rectangle<int> tooltipArea;
    juce::Rectangle<int> tasteToggleArea;
    juce::Rectangle<int> tasteStatsArea;
    float privacyDividerY { 0.0f };
    float dividerY { 0.0f };
};

class HistoryPopover final : public juce::Component
{
public:
    explicit HistoryPopover (UiContext& context) : ctx (context)
    {
        setWantsKeyboardFocus (true);
        const int n = rows();
        setSize (360, n == 0 ? 72 : 30 + n * kRow);
    }

    void paint (juce::Graphics& g) override
    {
        const auto& c = pal();
        const auto& hist = ctx.state().history;
        drawText (g, "Recent prompts", getLocalBounds().toFloat().removeFromTop (24.0f).withTrimmedLeft (10.0f),
                  fonts::ui (12.0f, fonts::Weight::medium), c.onSurfaceVariant);
        if (hist.empty())
        {
            drawText (g, "Nothing yet. Describe a sound to start.", getLocalBounds().toFloat().withTrimmedTop (24.0f),
                      fonts::ui (12.5f), c.onSurfaceVariant, juce::Justification::centred);
            return;
        }
        for (int i = 0; i < rows(); ++i)
        {
            const auto& e = hist[static_cast<std::size_t> (i)];
            auto row = juce::Rectangle<float> (0.0f, 30.0f + static_cast<float> (i * kRow), static_cast<float> (getWidth()),
                                               static_cast<float> (kRow));
            if (i == hovered)
            {
                g.setColour (c.onSurface.withAlpha (0.08f));
                g.fillRoundedRectangle (row, 10.0f);
            }
            auto inner = row.reduced (10.0f, 0.0f);
            auto right = inner.removeFromRight (78.0f);
            drawText (g, relativeTime (e.timestampMs), right, fonts::ui (11.5f), c.onSurfaceVariant,
                      juce::Justification::centredRight);
            const bool refine = e.mode == "refine";
            auto badge = inner.removeFromLeft (refine ? 48.0f : 44.0f).withSizeKeepingCentre (refine ? 48.0f : 44.0f, 20.0f);
            g.setColour (i == ctx.historyCursor ? c.secondaryContainer : c.surfaceContainerHighest);
            g.fillRoundedRectangle (badge, 10.0f);
            drawText (g, refine ? "Refine" : "Shape", badge, fonts::ui (11.0f, fonts::Weight::medium),
                      i == ctx.historyCursor ? c.onSecondaryContainer : c.onSurfaceVariant, juce::Justification::centred);
            inner.removeFromLeft (10.0f);
            drawText (g, juce::String (e.prompt), inner, fonts::ui (13.0f), c.onSurface);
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

    void mouseExit (const juce::MouseEvent&) override
    {
        hovered = -1;
        repaint();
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
        {
            c->historyCursor = r;
            const auto& hist = c->state().history;
            if (r < static_cast<int> (hist.size()))
            {
                c->promptText = juce::String (hist[static_cast<std::size_t> (r)].prompt);
                c->lastAppliedNote = juce::String (hist[static_cast<std::size_t> (r)].engineerNote);
            }
        }
        c->refresh (true);
    }

private:
    int rows() const { return std::min<int> (10, static_cast<int> (ctx.state().history.size())); }

    int rowAt (int y) const
    {
        const int r = (y - 30) / kRow;
        return (y >= 30 && r < rows()) ? r : -1;
    }

    static constexpr int kRow = 34;
    UiContext& ctx;
    int hovered { -1 };
};

struct Keyword
{
    int type;
    std::initializer_list<const char*> words;
};

int classifyClause (const juce::String& clause)
{
    const auto t = clause.toLowerCase();
    static const std::array<std::pair<int, std::vector<const char*>>, 11> table {{
        { 10, { "shift", "bode", "barber", "alien", "inharmonic", "ring" } },
        { 9, { "resonat", "formant", "bell", "metallic", "modal", "karplus" } },
        { 8, { "tremolo", "chop", "stutter", "pulse", "gating", "autopan" } },
        { 7, { "crush", "bit", "8-bit", "8bit", "downsample", "lo-fi", "lofi", "aliasing", "retro" } },
        { 6, { "hall", "plate", "room", "reverb", "verb", "space", "ambien", "cathedral", "chamber", "tail" } },
        { 5, { "echo", "delay", "ping", "slap", "repeat", "dub" } },
        { 4, { "chorus", "flang", "wobble", "wow", "flutter", "vibrato", "detune", "modulat", "shimmer", "warble", "lfo" } },
        { 3, { "compress", "comp ", "glue", "punch", "ratio", "threshold", "squash", " gr" } },
        { 2, { "drive", "tape", "tube", "fuzz", "satur", "grit", "hiss", "crunch", "distort", "overdrive" } },
        { 0, { "high-pass", "low-pass", "highpass", "lowpass", "hpf", "lpf", "filter", "roll off", "rolled off", "rolloff",
               "telephone", "low cut", "high cut", "cutoff", "band-limit" } },
        { 1, { "hz", "eq", "shelf", "presence", "mud", "air", "boost", "cut", "lift", "scoop", "bass", "treble", "mids",
               "body", "bright", "boxy", "harsh" } },
    }};
    for (const auto& [type, words] : table)
        for (const auto* w : words)
            if (t.contains (w))
                return type;
    return -1;
}
}

NoteRuns splitEngineerNote (const juce::String& rawNote, int typeIndex)
{
    const auto note = rawNote.replace (juce::String::fromUTF8 (" \xe2\x86\x92 "), " to ")
                          .replace (juce::String::fromUTF8 ("\xe2\x86\x92"), " to ");
    NoteRuns runs;
    runs.before = note;
    if (typeIndex < 0 || note.isEmpty())
        return runs;
    const auto delims = juce::String::fromUTF8 (",;\xc2\xb7");
    int start = 0;
    const int n = note.length();
    while (start < n)
    {
        int end = start;
        while (end < n && delims.indexOfChar (note[end]) < 0)
            ++end;
        int a = start;
        int b = end;
        while (a < b && juce::CharacterFunctions::isWhitespace (note[a]))
            ++a;
        while (b > a && (juce::CharacterFunctions::isWhitespace (note[b - 1]) || note[b - 1] == '.'))
            --b;
        if (b > a && classifyClause (note.substring (a, b)) == typeIndex)
        {
            runs.before = note.substring (0, a);
            runs.highlight = note.substring (a, b);
            runs.after = note.substring (b);
            return runs;
        }
        start = end + 1;
    }
    return runs;
}

PromptEditor::PromptEditor()
{
    setMultiLine (false);
    setReturnKeyStartsNewLine (false);
    setScrollbarsShown (false);
    setPopupMenuEnabled (true);
    setIndents (0, 0);
    setBorder ({});
    setJustification (juce::Justification::centredLeft);
    setFont (fonts::ui (31.0f, fonts::Weight::medium).withExtraKerningFactor (-0.026f));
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

SubmitButton::SubmitButton() : juce::Button ("Generate")
{
    setWantsKeyboardFocus (true);
    setMouseClickGrabsKeyboardFocus (false);
}

void SubmitButton::setBusy (bool isBusy, double phase)
{
    if (busy == isBusy && ! isBusy)
        return;
    busy = isBusy;
    pulse = phase;
    repaint();
}

void SubmitButton::setVary (bool shouldVary)
{
    if (vary == shouldVary)
        return;
    vary = shouldVary;
    repaint();
}

void SubmitButton::paintButton (juce::Graphics& g, bool highlighted, bool down)
{
    const auto& c = pal();
    auto r = getLocalBounds().toFloat();
    const bool enabled = isEnabled();
    const float rad = 13.0f;
    if (busy)
    {
        const float wave = 0.5f + 0.5f * std::sin (static_cast<float> (pulse) * juce::MathConstants<float>::twoPi);
        g.setColour (c.primary.withAlpha (0.18f + 0.18f * wave));
        g.fillRoundedRectangle (r, rad);
        g.setColour (c.primary);
        g.fillRoundedRectangle (r.reduced (3.0f + 1.5f * (1.0f - wave)), rad - 3.0f);
        drawGlyph (g, glyphs::stop(), r.withSizeKeepingCentre (15.0f, 15.0f), c.onPrimary, 1.0f, true);
        return;
    }
    g.setColour (enabled ? c.primary : c.onSurface.withAlpha (0.12f));
    g.fillRoundedRectangle (r, rad);
    if (enabled && (highlighted || down))
    {
        g.setColour (c.onPrimary.withAlpha (down ? 0.14f : 0.08f));
        g.fillRoundedRectangle (r, rad);
    }
    const auto ink = enabled ? c.onPrimary : c.onSurface.withAlpha (0.38f);
    if (vary)
        drawGlyph (g, glyphs::shuffle(), r.withSizeKeepingCentre (19.0f, 19.0f), ink, 1.6f);
    else
        drawGlyph (g, glyphs::enter(), r.withSizeKeepingCentre (20.0f, 20.0f), ink, 1.7f);
    if (hasKeyboardFocus (false))
        drawFocusRing (g, r, rad);
}

HeaderBar::HeaderBar (UiContext& context) : ctx (context)
{
    setOpaque (false);

    modePill.setTitle ("Prompt mode");
    modePill.setSegmentTooltip (0, "Shape: build a chain from your words");
    modePill.setSegmentTooltip (1, "Refine: adjust the current chain");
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

    explorePill.setTitle ("Explore");
    explorePill.setSegmentTooltip (0, "Faithful: stay close to your words");
    explorePill.setSegmentTooltip (1, "Creative: try bolder chains and pairings");
    explorePill.setSegmentTooltip (2, "Wild: unexpected, experimental takes");
    explorePill.onChange = [this] (int idx) { ctx.setExploreIndex (idx); };
    addChildComponent (explorePill);

    undoButton.setTooltip (juce::String::fromUTF8 ("Undo  \xe2\x8c\x98Z"));
    redoButton.setTooltip (juce::String::fromUTF8 ("Redo  \xe2\x87\xa7\xe2\x8c\x98Z"));
    undoButton.onClick = [this]
    {
        if (ctx.editsLocked())
            return;
        ctx.processor.undo();
        ctx.refresh (true);
    };
    redoButton.onClick = [this]
    {
        if (ctx.editsLocked())
            return;
        ctx.processor.redo();
        ctx.refresh (true);
    };
    addAndMakeVisible (undoButton);
    addAndMakeVisible (redoButton);

    abPill.setTitle ("Compare");
    abPill.setSegmentPadding (9.0f);
    abPill.onChange = [this] (int idx)
    {
        ctx.processor.setAbDry (idx == 1);
        ctx.refresh (true);
    };
    addAndMakeVisible (abPill);

    settingsButton.onClick = [this] { openSettings(); };
    settingsButton.setGlyphSize (17.0f);
    addAndMakeVisible (settingsButton);

    prompt.onTextChange = [this]
    {
        if (suppressTextCallback)
            return;
        ctx.promptText = prompt.getText();
        ctx.notifyLocalChange();
    };
    prompt.onReturnKey = [this] { handleReturn(); };
    prompt.onEscapeKey = [this]
    {
        if (onEscape)
            onEscape();
    };
    prompt.onFocusChange = [this] (bool focused)
    {
        promptHasFocus = focused;
        repaint();
    };
    addAndMakeVisible (prompt);

    historyButton.setGlyphSize (17.0f);
    historyButton.onClick = [this] { openHistory(); };
    addAndMakeVisible (historyButton);

    submit.onClick = [this]
    {
        if (submit.isBusy())
            ctx.cancelPreviewOrRequest();
        else
            handleReturn();
    };
    addAndMakeVisible (submit);

    cancelButton.onClick = [this] { ctx.cancelPreviewOrRequest(); };
    addChildComponent (cancelButton);

    acceptPill.setLeadingGlyph (glyphs::check());
    acceptPill.setTooltip (juce::String::fromUTF8 ("Keep this suggestion  \xe2\x8c\x98\xe2\x86\xa9"));
    acceptPill.onClick = [this] { ctx.acceptPreview(); };
    addChildComponent (acceptPill);

    applyTheme();
    ctx.addListener (this);
    ctx.clock.add (this);
    uiStateChanged();
}

HeaderBar::~HeaderBar()
{
    ctx.clock.remove (this);
    ctx.removeListener (this);
}

void HeaderBar::applyTheme()
{
    const auto& c = pal();
    prompt.setColour (juce::TextEditor::backgroundColourId, juce::Colours::transparentBlack);
    prompt.setColour (juce::TextEditor::outlineColourId, juce::Colours::transparentBlack);
    prompt.setColour (juce::TextEditor::focusedOutlineColourId, juce::Colours::transparentBlack);
    prompt.setColour (juce::TextEditor::textColourId, c.onSurface);
    prompt.setColour (juce::TextEditor::highlightColourId, c.primary.withAlpha (0.28f));
    prompt.setColour (juce::TextEditor::highlightedTextColourId, c.onSurface);
    prompt.setColour (juce::CaretComponent::caretColourId, c.primary);
    prompt.applyColourToAllText (c.onSurface, true);
    prompt.setTextToShowWhenEmpty (ctx.refineMode ? juce::String::fromUTF8 ("Adjust the sound\xe2\x80\xa6")
                                                  : juce::String::fromUTF8 ("Describe a sound\xe2\x80\xa6"),
                                   c.outline);
    appliedTheme = currentThemeMode();
}

void HeaderBar::focusPrompt()
{
    if (prompt.isShowing())
        prompt.grabKeyboardFocus();
}

bool HeaderBar::isPromptFocused() const
{
    return prompt.hasKeyboardFocus (true);
}

void HeaderBar::setPromptText (const juce::String& text)
{
    suppressTextCallback = true;
    prompt.setText (text, false);
    suppressTextCallback = false;
}

void HeaderBar::openSettings()
{
    ctx.overlay.show (std::make_unique<SettingsPopover> (ctx), boundsInOverlay (ctx.overlay, settingsButton),
                      PopoverOverlay::Placement::belowRight);
}

void HeaderBar::openHistory()
{
    ctx.overlay.show (std::make_unique<HistoryPopover> (ctx), boundsInOverlay (ctx.overlay, historyButton),
                      PopoverOverlay::Placement::belowRight);
}

void HeaderBar::handleReturn()
{
    if (ctx.varyReady())
    {
        ctx.submitPrompt();
        return;
    }
    const bool unchanged = ctx.promptText.trim() == ctx.submittedPromptText.trim();
    if (ctx.previewReady() && (unchanged || ctx.promptText.trim().isEmpty()))
    {
        ctx.acceptPreview();
        return;
    }
    ctx.submitPrompt();
}

juce::String HeaderBar::engineSummary() const
{
    const auto& s = ctx.state();
    juce::String text = s.engineMode == engine::EngineMode::Server ? "Server" : "Local";
    const auto lat = latencyText (s.latencyMs);
    if (s.engineStatus == engine::EngineStatus::Ready && lat.isNotEmpty())
        return text + kDot + lat;
    return text + kDot + statusWord (s.engineStatus);
}

juce::Colour HeaderBar::engineDotColour() const
{
    return statusColour (ctx.state().engineStatus);
}

void HeaderBar::syncControls()
{
    const auto& s = ctx.state();
    if (prompt.getText() != ctx.promptText)
        setPromptText (ctx.promptText);
    modePill.setSelected (ctx.refineMode ? 1 : 0);
    modePill.setSegmentEnabled (1, ! s.audible.composition.items.empty() || ctx.refineMode);
    undoButton.setEnabled (s.canUndo && ! ctx.editsLocked());
    redoButton.setEnabled (s.canRedo && ! ctx.editsLocked());
    abPill.setSelected (s.abDry ? 1 : 0);
    const auto matched = "Matched " + format::db (s.audible.abMakeupDb, true, 1);
    abPill.setSegmentTooltip (0, "A: with effects" + kDot + matched);
    abPill.setSegmentTooltip (1, "B: original" + kDot + matched);
    settingsButton.setDot (engineDotColour());
    settingsButton.setTooltip (engineSummary());

    juce::String reason;
    const bool can = ctx.canSubmit (&reason);
    const bool vary = ctx.varyReady();
    const bool acceptMode = ! vary && ctx.previewReady() && ctx.promptText.trim() == ctx.submittedPromptText.trim();
    submit.setVary (vary);
    submit.setEnabled (s.request.active || can || acceptMode);
    submit.setTooltip (s.request.active ? juce::String ("Stop  (Esc)")
                       : vary && can    ? juce::String ("Try another take (Enter)")
                       : acceptMode     ? juce::String::fromUTF8 ("Accept suggestion  \xe2\x86\xa9")
                       : can            ? juce::String::fromUTF8 ("Generate  \xe2\x86\xa9")
                                        : reason);

    const bool pending = s.previewActive || s.request.active;
    cancelButton.setVisible (pending);
    cancelButton.setTooltip (s.request.active ? "Stop" : "Discard suggestion");
    acceptPill.setVisible (ctx.previewReady());
    explorePill.setVisible (! pending);
    explorePill.setSelected (ctx.exploreIndex());
    explorePill.setEnabled (! s.request.active);
}

void HeaderBar::uiStateChanged()
{
    applyTheme();
    syncControls();
    resized();
    repaint();
}

void HeaderBar::animationTick (double dt, bool)
{
    const auto& s = ctx.state();
    if (s.request.active)
    {
        progressPhase = std::fmod (progressPhase + static_cast<float> (dt) * 0.6f, 1.0f);
        submit.setBusy (true, ctx.reducedMotion ? 0.0 : ctx.clock.now() * 0.9);
        repaint (0, static_cast<int> (kUnderlineY) - 3, getWidth(), 6);
    }
    else
    {
        submit.setBusy (false, 0.0);
    }
}

void HeaderBar::resized()
{
    const int w = getWidth();
    const int pad = static_cast<int> (kPad);
    const float brandW = fonts::textWidth (fonts::ui (14.0f, fonts::Weight::semibold), "semantifx");
    const int modeX = pad + static_cast<int> (std::ceil (brandW)) + 18;
    modePill.setBounds (modeX, static_cast<int> (kUtilityY) - 15, static_cast<int> (modePill.idealWidth()), 30);

    int x = w - pad;
    settingsButton.setBounds (x - 32, static_cast<int> (kUtilityY) - 16, 32, 32);
    x -= 32 + 14;
    const int abW = static_cast<int> (abPill.idealWidth()) + 6;
    abPill.setBounds (x - abW, static_cast<int> (kUtilityY) - 15, abW, 30);
    x -= abW + 14;
    redoButton.setBounds (x - 30, static_cast<int> (kUtilityY) - 15, 30, 30);
    x -= 30 + 2;
    undoButton.setBounds (x - 30, static_cast<int> (kUtilityY) - 15, 30, 30);

    submit.setBounds (w - pad - 38, static_cast<int> (kPromptY) - 19, 38, 38);
    historyButton.setBounds (submit.getX() - 10 - 34, static_cast<int> (kPromptY) - 17, 34, 34);
    prompt.setBounds (pad, static_cast<int> (kPromptY) - 24, historyButton.getX() - 16 - pad, 48);

    const int acceptW = static_cast<int> (acceptPill.idealWidth());
    acceptPill.setBounds (w - pad - acceptW, static_cast<int> (kNoteY) - 15, acceptW, 30);
    const int cancelRight = acceptPill.isVisible() ? acceptPill.getX() - 6 : w - pad;
    cancelButton.setBounds (cancelRight - 30, static_cast<int> (kNoteY) - 15, 30, 30);
    const int exploreW = static_cast<int> (std::ceil (explorePill.idealWidth()));
    explorePill.setBounds (w - pad - exploreW, static_cast<int> (kNoteY) - 15, exploreW, 30);
}

juce::String HeaderBar::noteText (juce::Colour& colourOut, bool& highlightable) const
{
    const auto& c = pal();
    const auto& s = ctx.state();
    colourOut = c.onSurfaceVariant;
    highlightable = false;
    if (s.request.active)
    {
        juce::String t = s.request.stage.empty() ? juce::String::fromUTF8 ("Listening to your capture\xe2\x80\xa6")
                                                 : sentenceCase (juce::String (s.request.stage)) + juce::String::fromUTF8 ("\xe2\x80\xa6");
        if (s.request.progressTotal > 0)
            t << kDot << "Step " << juce::jmax (1, s.request.progressStep) << " of " << s.request.progressTotal;
        return t;
    }
    if (s.engineStatus == engine::EngineStatus::Error && s.lastError.size() > 0 && ! s.previewActive)
    {
        colourOut = c.danger;
        return juce::String (s.lastError);
    }
    juce::String note;
    if (s.previewActive)
        note = juce::String (s.meta.engineerNote);
    else if (ctx.lastAppliedNote.isNotEmpty())
        note = ctx.lastAppliedNote;
    else if (! s.history.empty())
        note = juce::String (s.history.front().engineerNote);
    if (note.isNotEmpty())
    {
        highlightable = true;
        return note;
    }
    if (s.audible.composition.items.empty())
        return juce::String::fromUTF8 ("Describe a sound and press Return. Try \xe2\x80\x9cwarm tape\xe2\x80\x9d or \xe2\x80\x9c""big hall\xe2\x80\x9d.");
    return ctx.refineMode ? juce::String ("Say what to change, like less reverb or more punch.")
                          : juce::String ("Drag tiles to reorder. Click a tile to edit it.");
}

void HeaderBar::paintNote (juce::Graphics& g, juce::Rectangle<float> area)
{
    const auto& c = pal();
    juce::Colour base;
    bool highlightable = false;
    const auto text = noteText (base, highlightable);
    const int selected = ctx.state().selectedSlot;
    const int type = highlightable && selected >= 0 ? slots::slotAt (selected).typeIndex : -1;
    const auto runs = splitEngineerNote (text, type);
    const auto regular = fonts::ui (13.0f);
    const auto bold = fonts::ui (13.0f, fonts::Weight::semibold);
    float x = area.getX();
    const float right = area.getRight();
    auto drawRun = [&] (const juce::String& run, const juce::Font& f, juce::Colour col)
    {
        if (run.isEmpty() || x >= right)
            return;
        const float w = fonts::textWidth (f, run);
        drawText (g, run, { x, area.getY(), std::min (w + 2.0f, right - x), area.getHeight() }, f, col);
        x += w;
    };
    drawRun (runs.before, regular, base);
    drawRun (runs.highlight, bold, c.primary);
    drawRun (runs.after, regular, base);
}

void HeaderBar::paint (juce::Graphics& g)
{
    const auto& c = pal();
    drawText (g, "semantifx", { kPad, kUtilityY - 12.0f, 120.0f, 24.0f }, fonts::ui (14.0f, fonts::Weight::semibold), c.onSurface);

    const float x0 = kPad;
    const float x1 = static_cast<float> (historyButton.getX()) - 16.0f;
    const auto& s = ctx.state();
    if (s.request.active)
    {
        drawHLine (g, kUnderlineY, x0, x1, c.outlineVariant);
        const float span = (x1 - x0) * 0.28f;
        const float t = progressPhase;
        const float start = x0 - span + (x1 - x0 + span) * t;
        g.setColour (c.primary);
        g.fillRoundedRectangle (juce::Rectangle<float> (std::max (x0, start), kUnderlineY - 1.0f,
                                                        std::max (0.0f, std::min (x1, start + span) - std::max (x0, start)), 2.0f),
                                1.0f);
    }
    else if (promptHasFocus)
    {
        g.setColour (c.primary);
        g.fillRect (juce::Rectangle<float> (x0, kUnderlineY - 0.75f, x1 - x0, 1.5f));
    }
    else
    {
        drawHLine (g, kUnderlineY, x0, x1, c.outlineVariant);
    }

    float noteRight = static_cast<float> (getWidth()) - kPad;
    if (cancelButton.isVisible())
        noteRight = static_cast<float> (cancelButton.getX()) - 16.0f;
    else if (explorePill.isVisible())
        noteRight = static_cast<float> (explorePill.getX()) - 24.0f;
    paintNote (g, { kPad, kNoteY - 11.0f, noteRight - kPad, 22.0f });
}
}
