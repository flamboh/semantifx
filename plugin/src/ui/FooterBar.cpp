#include "FooterBar.h"

#include <cmath>

namespace semantifx::ui
{
namespace
{
constexpr float kRowY = 21.0f;

class MicConfirmSheet final : public juce::Component
{
public:
    MicConfirmSheet (PopoverOverlay& o, std::function<void()> confirm)
        : overlay (o), onConfirm (std::move (confirm))
    {
        cancel.onClick = [this] { overlay.dismiss(); };
        accept.onClick = [this]
        {
            auto cb = onConfirm;
            overlay.dismiss();
            if (cb)
                cb();
        };
        addAndMakeVisible (cancel);
        addAndMakeVisible (accept);
        setWantsKeyboardFocus (true);
        setSize (360, 140);
    }

    void parentHierarchyChanged() override
    {
        if (isShowing())
            cancel.grabKeyboardFocus();
    }

    void paint (juce::Graphics& g) override
    {
        const auto& c = pal();
        drawGlyph (g, glyphs::mic(), { 0.0f, 3.0f, 20.0f, 20.0f }, c.primary, 1.5f);
        drawText (g, "Turn on live input?", { 30.0f, 2.0f, static_cast<float> (getWidth()) - 30.0f, 22.0f },
                  fonts::ui (15.0f, fonts::Weight::semibold), c.onSurface);
        g.setFont (fonts::ui (13.0f));
        g.setColour (c.onSurfaceVariant);
        g.drawFittedText ("Live input can feed back through your speakers. Use headphones. The loop stops while input is on.",
                          juce::Rectangle<int> (0, 34, getWidth(), 54), juce::Justification::topLeft, 3, 1.0f);
    }

    void resized() override
    {
        const int w = static_cast<int> (accept.idealWidth());
        accept.setBounds (getWidth() - w, getHeight() - 34, w, 34);
        const int cw = static_cast<int> (cancel.idealWidth());
        cancel.setBounds (accept.getX() - 8 - cw, getHeight() - 34, cw, 34);
    }

    bool keyPressed (const juce::KeyPress& key) override
    {
        if (key == juce::KeyPress::escapeKey)
        {
            overlay.dismiss();
            return true;
        }
        return false;
    }

private:
    PopoverOverlay& overlay;
    std::function<void()> onConfirm;
    TextPill cancel { "Cancel", TextPill::Style::outline };
    TextPill accept { "Turn on input", TextPill::Style::primary };
};
}

WaveformScrubber::WaveformScrubber (UiContext& context) : ctx (context)
{
    setRepaintsOnMouseActivity (true);
}

void WaveformScrubber::update (bool force)
{
    if (ctx.state().request.active && ! force)
        return;
    ctx.processor.getCaptureBuffer().readWaveformSummary (summary);
    repaint();
}

void WaveformScrubber::paint (juce::Graphics& g)
{
    const auto& c = pal();
    const auto r = getLocalBounds().toFloat();
    const float mid = r.getCentreY();
    const float half = r.getHeight() * 0.5f - 1.0f;

    if (message.isNotEmpty() && ctx.clock.now() < messageUntil)
    {
        drawText (g, message, r, fonts::ui (12.0f), c.danger, juce::Justification::centredLeft);
        return;
    }

    const std::size_t total = CaptureBuffer::kWaveformBuckets;
    const std::size_t valid = std::min (summary.validBuckets, total);
    const bool hasAudio = ctx.hasCaptureAudio() && valid > 0;
    const float hl = hairline (g);
    if (! hasAudio)
    {
        drawHLine (g, mid, r.getX(), r.getRight(), c.outlineVariant);
        const juce::String waiting = ctx.state().standalone ? "Press play or turn on input" : "Play something in your session";
        const auto font = fonts::ui (11.5f);
        const float tw = fonts::textWidth (font, waiting) + 16.0f;
        const auto label = juce::Rectangle<float> (tw, r.getHeight()).withCentre (r.getCentre());
        g.setColour (c.surface);
        g.fillRect (label);
        drawText (g, waiting, label, font, c.outline, juce::Justification::centred);
        return;
    }

    const int columns = std::max (1, static_cast<int> (r.getWidth() / 2.0f));
    const float colW = r.getWidth() / static_cast<float> (columns);
    float position = -1.0f;
    auto& player = ctx.processor.getAuditionPlayer();
    if (scrubPosition >= 0.0f)
        position = scrubPosition;
    else if (ctx.state().standalone && player.isPlaying() && ! player.isLiveMicEnabled())
        position = player.getLoopPositionNormalized();

    for (int col = 0; col < columns; ++col)
    {
        const std::size_t b0 = static_cast<std::size_t> (static_cast<double> (col) / columns * static_cast<double> (valid));
        const std::size_t b1 = std::max (b0 + 1, static_cast<std::size_t> (static_cast<double> (col + 1) / columns * static_cast<double> (valid)));
        float peak = 0.0f;
        for (std::size_t b = b0; b < std::min (b1, valid); ++b)
            peak = std::max ({ peak, std::abs (summary.minPeak[b]), std::abs (summary.maxPeak[b]) });
        const float x = r.getX() + (static_cast<float> (col) + 0.5f) * colW;
        const float h = std::max (hl, half * std::sqrt (std::clamp (peak, 0.0f, 1.0f)));
        const bool played = position >= 0.0f && (static_cast<float> (col) + 0.5f) / static_cast<float> (columns) <= position;
        const bool dim = b0 > summary.lastActiveBucket;
        auto colour = played ? c.onSurface : c.onSurfaceVariant.withAlpha (0.55f);
        if (dim)
            colour = colour.withMultipliedAlpha (0.4f);
        g.setColour (colour);
        g.fillRect (juce::Rectangle<float> (snapToPixel (g, x) - 0.5f * hl, mid - h, hl, 2.0f * h));
    }

    if (position >= 0.0f)
    {
        const float x = r.getX() + r.getWidth() * position;
        g.setColour (c.primary);
        g.fillRoundedRectangle (juce::Rectangle<float> (x - 1.0f, r.getY(), 2.0f, r.getHeight()), 1.0f);
    }

    if (summary.pinned)
    {
        g.setColour (c.tertiary);
        g.fillEllipse (juce::Rectangle<float> (4.0f, 4.0f).withCentre ({ r.getRight() - 2.0f, r.getY() + 2.0f }));
    }
}

void WaveformScrubber::seekTo (float x)
{
    const float t = std::clamp (x / std::max (1.0f, static_cast<float> (getWidth())), 0.0f, 1.0f);
    scrubPosition = t;
    ctx.processor.getAuditionPlayer().seekNormalized (t);
    repaint();
}

void WaveformScrubber::mouseDown (const juce::MouseEvent& e)
{
    if (ctx.state().standalone)
        seekTo (e.position.x);
}

void WaveformScrubber::mouseDrag (const juce::MouseEvent& e)
{
    if (ctx.state().standalone)
        seekTo (e.position.x);
}

void WaveformScrubber::mouseUp (const juce::MouseEvent&)
{
    scrubPosition = -1.0f;
    repaint();
}

LimiterPill::LimiterPill (UiContext& context)
    : juce::Button ("Limiter"), ctx (context)
{
    setWantsKeyboardFocus (true);
    setMouseClickGrabsKeyboardFocus (false);
    setTooltip ("True-peak limiter. Click to turn on or off, right-click for ceiling.");
    onClick = [this]
    {
        ctx.processor.setLimiterEnabled (! ctx.state().limiterEnabled);
        ctx.refresh (true);
    };
}

void LimiterPill::paintButton (juce::Graphics& g, bool highlighted, bool down)
{
    const auto& c = pal();
    const auto r = getLocalBounds().toFloat();
    const bool on = ctx.state().limiterEnabled;
    const float rad = r.getHeight() * 0.5f;
    if (on)
    {
        g.setColour (c.secondaryContainer);
        g.fillRoundedRectangle (r, rad);
    }
    const auto fg = on ? c.onSecondaryContainer : c.onSurfaceVariant;
    if (highlighted || down)
    {
        g.setColour (fg.withAlpha (down ? 0.12f : 0.08f));
        g.fillRoundedRectangle (r, rad);
    }
    juce::String text = format::minus() + juce::String (std::abs (ctx.state().limiterCeilingDb), 1);
    const auto font = fonts::ui (12.5f, fonts::Weight::medium);
    const float iconW = 15.0f;
    const float gap = 5.0f;
    const float textW = fonts::textWidth (font, text);
    const float totalW = iconW + gap + textW;
    const float startX = r.getCentreX() - totalW * 0.5f;
    drawGlyph (g, glyphs::ceiling(), juce::Rectangle<float> (startX, r.getCentreY() - iconW * 0.5f, iconW, iconW), fg, 1.4f);
    drawText (g, text, { startX + iconW + gap, r.getY(), textW + 4.0f, r.getHeight() }, font, on ? fg : c.outline,
              juce::Justification::centredLeft);
    const float gr = std::clamp (std::abs (ctx.processor.getLimiterGainReductionDb()), 0.0f, 6.0f);
    if (on && gr > 0.1f)
    {
        g.setColour (c.primary);
        g.fillEllipse (juce::Rectangle<float> (5.0f, 5.0f).withCentre ({ r.getRight() - 6.0f, r.getY() + 6.0f }));
    }
    if (hasKeyboardFocus (false))
        drawFocusRing (g, r, rad);
}

void LimiterPill::mouseDown (const juce::MouseEvent& e)
{
    if (e.mods.isPopupMenu())
    {
        openCeilingMenu();
        return;
    }
    juce::Button::mouseDown (e);
}

void LimiterPill::openCeilingMenu()
{
    auto* c = &ctx;
    std::vector<MenuItem> items;
    for (const float ceiling : { -0.1f, -0.3f, -1.0f, -2.0f })
    {
        MenuItem item;
        item.text = format::minus() + juce::String (std::abs (ceiling), 1) + " dB ceiling";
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
      standalone (context.processor.isStandaloneMode()),
      waveform (context),
      limiter (context)
{
    setOpaque (false);

    sourcePill.setLeadingGlyph (glyphs::wave());
    sourcePill.setTrailingGlyph (glyphs::chevronDown());
    sourcePill.setFontSize (13.0f);
    sourcePill.setTooltip ("Audition source");
    sourcePill.onClick = [this] { openSourceMenu(); };

    playButton.setGlyphSize (16.0f);
    playButton.onClick = [this] { togglePlay(); };
    micButton.onClick = [this] { toggleMic(); };

    if (standalone)
    {
        addAndMakeVisible (sourcePill);
        addAndMakeVisible (playButton);
        addAndMakeVisible (micButton);
        ctx.processor.ensureCaptureReadyForStandalone();
    }
    addAndMakeVisible (waveform);

    pinButton.onClick = [this] { togglePin(); };
    addAndMakeVisible (pinButton);
    recaptureButton.onClick = [this] { recapture(); };
    addAndMakeVisible (recaptureButton);

    amount.setTitle ("Amount");
    amount.onGestureBegin = [this] { ctx.processor.beginEditGesture(); };
    amount.onValueChange = [this] (float v)
    {
        ctx.processor.setAmount (v, true);
        ctx.refresh();
        repaint();
    };
    amount.onGestureEnd = [this]
    {
        ctx.processor.endEditGesture();
        ctx.refresh (true);
    };
    addAndMakeVisible (amount);
    addAndMakeVisible (limiter);

    ctx.addListener (this);
    ctx.clock.add (this);
    syncControls();
    waveform.update (true);
}

FooterBar::~FooterBar()
{
    ctx.clock.remove (this);
    ctx.removeListener (this);
}

juce::String FooterBar::sourceName() const
{
    auto& player = ctx.processor.getAuditionPlayer();
    if (player.isLiveMicEnabled())
        return "Live input";
    const int idx = player.getSelectedLoopIndex();
    if (idx == engine::AuditionPlayer::kUserLoopSlot)
    {
        auto name = juce::String (player.getCurrentLoopName());
        if (name.length() > 16)
            name = name.substring (0, 15) + juce::String::fromUTF8 ("\xe2\x80\xa6");
        return name;
    }
    static const juce::StringArray names { "Guitar", "Drums", "Piano" };
    return names[std::clamp (idx, 0, 2)];
}

void FooterBar::resized()
{
    const int w = getWidth();
    const int g = static_cast<int> (kGutter);
    const int cy = static_cast<int> (kRowY);
    int x = g - 10;
    if (standalone)
    {
        const int sw = static_cast<int> (std::ceil (sourcePill.idealWidth())) - 6;
        sourcePill.setBounds (x, cy - 15, sw, 30);
        x += sw + 12;
        playButton.setBounds (x, cy - 15, 30, 30);
        x += 30 + 8;
    }
    else
    {
        x = g;
    }
    waveform.setBounds (x, cy - 11, standalone ? 236 : 360, 22);
    x = waveform.getRight() + 16;
    pinButton.setBounds (x, cy - 15, 30, 30);
    x += 32;
    recaptureButton.setBounds (x, cy - 15, 30, 30);
    x += 32;
    if (standalone)
        micButton.setBounds (x, cy - 15, 30, 30);

    const int limW = 72;
    limiter.setBounds (w - g - limW, cy - 15, limW, 30);
    amountTextX = limiter.getX() - 20 - 38;
    amount.setBounds (amountTextX - 14 - 140, cy - 11, 140, 22);
}

void FooterBar::paint (juce::Graphics& g)
{
    const auto& c = pal();
    drawHLine (g, 0.0f, 0.0f, static_cast<float> (getWidth()), c.outlineVariant);
    const float cy = kRowY;
    const auto labelFont = fonts::ui (12.5f);
    const float lw = fonts::textWidth (labelFont, "Amount");
    drawText (g, "Amount", { static_cast<float> (amount.getX()) - lw - 10.0f, cy - 10.0f, lw + 4.0f, 20.0f }, labelFont,
              c.onSurfaceVariant);
    drawText (g, format::percent (ctx.amount()), { static_cast<float> (amountTextX), cy - 10.0f, 38.0f, 20.0f },
              fonts::ui (12.5f, fonts::Weight::medium), c.onSurface, juce::Justification::centredRight);
}

void FooterBar::syncControls()
{
    const bool pinned = ctx.processor.getCaptureBuffer().isPinned();
    pinButton.setActive (pinned);
    pinButton.setTooltip (pinned ? (ctx.autoPinned ? "Pinned for Refine. Click to unpin." : "Unpin capture")
                                 : "Pin this capture so new audio does not replace it");
    amount.setValue (ctx.amount());
    amount.setEditLocked (ctx.editsLocked());
    limiter.repaint();
    if (! standalone)
        return;
    auto& player = ctx.processor.getAuditionPlayer();
    const bool playing = player.isPlaying();
    playButton.setGlyph (playing ? glyphs::stop() : glyphs::play(), true);
    playButton.setTooltip (playing ? "Stop loop" : "Play loop");
    const bool mic = player.isLiveMicEnabled();
    micButton.setGlyph (mic ? glyphs::mic() : glyphs::micOff());
    micButton.setActive (mic);
    micButton.setTooltip (mic ? "Turn off live input" : "Turn on live input. Off by default to avoid feedback.");
    const auto name = sourceName();
    if (name != sourcePill.getButtonText())
    {
        sourcePill.setButtonText (name);
        resized();
    }
}

void FooterBar::uiStateChanged()
{
    syncControls();
    waveform.update (true);
    repaint();
}

void FooterBar::animationTick (double, bool liveFrame)
{
    if (! liveFrame)
        return;
    waveform.update (false);
    limiter.repaint();
    if (ctx.processor.getCaptureBuffer().isPinned() != pinButton.isActive())
        syncControls();
}

void FooterBar::openSourceMenu()
{
    juce::Component::SafePointer<FooterBar> self (this);
    const int current = ctx.processor.getAuditionPlayer().getSelectedLoopIndex();
    std::vector<MenuItem> items;
    const juce::StringArray names { "Guitar", "Drums", "Piano" };
    for (int i = 0; i < names.size(); ++i)
    {
        MenuItem item;
        item.text = names[i];
        item.ticked = current == i;
        item.action = [self, i]
        {
            if (self != nullptr)
                self->selectSource (i);
        };
        items.push_back (std::move (item));
    }
    if (lastUserFile.existsAsFile())
    {
        MenuItem user;
        user.text = lastUserFile.getFileNameWithoutExtension();
        user.ticked = current == engine::AuditionPlayer::kUserLoopSlot;
        user.action = [self]
        {
            if (self != nullptr)
                self->selectSource (engine::AuditionPlayer::kUserLoopSlot);
        };
        items.push_back (std::move (user));
    }
    items.back().separatorAfter = true;
    MenuItem load;
    load.text = juce::String::fromUTF8 ("Load audio file\xe2\x80\xa6");
    load.action = [self]
    {
        if (self != nullptr)
            self->chooseFile();
    };
    items.push_back (std::move (load));
    MenuItem device;
    device.text = juce::String::fromUTF8 ("Audio device\xe2\x80\xa6");
    device.action = [self]
    {
        if (self != nullptr && self->onOpenAudioSettings)
            self->onOpenAudioSettings();
    };
    items.push_back (std::move (device));
    MenuPopover::open (ctx.overlay, sourcePill, std::move (items), PopoverOverlay::Placement::above);
}

void FooterBar::refreshCaptureFromLoop()
{
    auto& cap = ctx.processor.getCaptureBuffer();
    if (cap.isPinned() || ctx.state().request.active)
        return;
    ctx.processor.clearCapture();
    ctx.processor.ensureCaptureReadyForStandalone();
}

void FooterBar::selectSource (int index)
{
    auto& player = ctx.processor.getAuditionPlayer();
    if (index < engine::AuditionPlayer::kBuiltinLoopCount)
    {
        player.selectBuiltinLoop (index);
        refreshCaptureFromLoop();
        syncControls();
        ctx.refresh (true);
        return;
    }
    if (lastUserFile.existsAsFile())
        loadAudioFile (lastUserFile);
}

void FooterBar::chooseFile()
{
    chooser = std::make_unique<juce::FileChooser> ("Load a loop", lastUserFile.existsAsFile() ? lastUserFile : juce::File(),
                                                   "*.wav;*.aif;*.aiff;*.flac");
    juce::Component::SafePointer<FooterBar> safe (this);
    chooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
                          [safe] (const juce::FileChooser& fc)
                          {
                              if (safe == nullptr)
                                  return;
                              const auto f = fc.getResult();
                              if (f.existsAsFile())
                                  safe->loadAudioFile (f);
                          });
}

bool FooterBar::loadAudioFile (const juce::File& file)
{
    if (! standalone)
        return false;
    std::string error;
    const bool ok = ctx.processor.getAuditionPlayer().loadUserFile (file, &error);
    if (ok)
    {
        lastUserFile = file;
        refreshCaptureFromLoop();
    }
    else
    {
        waveform.message = juce::String (error);
        waveform.messageUntil = ctx.clock.now() + 4.0;
    }
    syncControls();
    ctx.refresh (true);
    waveform.update (true);
    return ok;
}

void FooterBar::togglePlay()
{
    auto& player = ctx.processor.getAuditionPlayer();
    if (! player.isPlaying() && player.isLiveMicEnabled())
        player.setLiveMicEnabled (false);
    player.togglePlaying();
    syncControls();
    ctx.refresh (true);
}

void FooterBar::toggleMic()
{
    auto& player = ctx.processor.getAuditionPlayer();
    if (player.isLiveMicEnabled())
    {
        player.setLiveMicEnabled (false);
        syncControls();
        ctx.refresh (true);
        return;
    }
    juce::Component::SafePointer<FooterBar> safe (this);
    ctx.overlay.show (std::make_unique<MicConfirmSheet> (ctx.overlay,
                                                         [safe]
                                                         {
                                                             if (safe != nullptr)
                                                                 safe->confirmMic();
                                                         }),
                      boundsInOverlay (ctx.overlay, micButton), PopoverOverlay::Placement::centred, {}, true);
}

void FooterBar::confirmMic()
{
    auto& player = ctx.processor.getAuditionPlayer();
    player.setPlaying (false);
    player.setLiveMicEnabled (true);
    if (! ctx.processor.getCaptureBuffer().isPinned())
        ctx.processor.clearCapture();
    syncControls();
    ctx.refresh (true);
}

void FooterBar::togglePin()
{
    auto& cap = ctx.processor.getCaptureBuffer();
    if (cap.isPinned())
    {
        if (ctx.autoPinned)
        {
            ctx.autoPinned = false;
            syncControls();
            return;
        }
        ctx.processor.unpinCapture();
    }
    else
    {
        ctx.processor.pinCurrentCapture();
    }
    ctx.autoPinned = false;
    syncControls();
    ctx.refresh (true);
    waveform.update (true);
}

void FooterBar::recapture()
{
    if (ctx.state().request.active)
        ctx.processor.cancelActiveRequest();
    ctx.autoPinned = false;
    ctx.processor.unpinCapture();
    ctx.processor.clearCapture();
    if (standalone)
    {
        auto& player = ctx.processor.getAuditionPlayer();
        if (! player.isPlaying() && ! player.isLiveMicEnabled())
            ctx.processor.ensureCaptureReadyForStandalone();
    }
    syncControls();
    ctx.refresh (true);
    waveform.update (true);
}
}
