#include "CaptureStrip.h"

#include <cmath>

namespace semantifx::ui
{
namespace
{
class MicConfirmSheet final : public juce::Component
{
public:
    MicConfirmSheet (PopoverOverlay& o, std::function<void()> confirm) : overlay (o), onConfirm (std::move (confirm))
    {
        cancel.setStyle (RaisedKey::Style::neutral);
        accept.setStyle (RaisedKey::Style::primary);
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
        setSize (360, 148);
    }

    void parentHierarchyChanged() override
    {
        if (isShowing())
            cancel.grabKeyboardFocus();
    }

    void paint (juce::Graphics& g) override
    {
        auto r = getLocalBounds().toFloat();
        drawGlyph (g, glyphs::mic(), { 0.0f, 2.0f, 22.0f, 22.0f }, colours::warn, 1.7f);
        drawText (g, "Turn on live input?", { 30.0f, 2.0f, r.getWidth() - 30.0f, 22.0f },
                  fonts::ui (15.0f, fonts::Weight::semibold), colours::textPrimary);
        g.setFont (fonts::ui (13.0f));
        g.setColour (colours::textSecondary);
        g.drawFittedText ("Live input can feed back through your speakers. Use headphones. The loop player stops while input is on.",
                          juce::Rectangle<int> (0, 34, getWidth(), 54), juce::Justification::topLeft, 3, 1.0f);
    }

    void resized() override
    {
        accept.setBounds (getWidth() - 128, getHeight() - 34, 128, 32);
        cancel.setBounds (getWidth() - 128 - 8 - 84, getHeight() - 34, 84, 32);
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
    RaisedKey cancel { "Cancel" };
    RaisedKey accept { "Turn on input" };
};

juce::String agoText (juce::Time since)
{
    const auto secs = (juce::Time::getCurrentTime() - since).inSeconds();
    if (secs < 60.0)
        return "just now";
    if (secs < 3600.0)
        return juce::String (static_cast<int> (secs / 60.0)) + " m ago";
    return juce::String (static_cast<int> (secs / 3600.0)) + " h ago";
}
}

WaveformWell::WaveformWell (UiContext& context) : ctx (context)
{
    setInterceptsMouseClicks (false, false);
}

void WaveformWell::update (bool force)
{
    if (ctx.state().request.active && ! force)
        return;
    ctx.processor.getCaptureBuffer().readWaveformSummary (summary);
    if (summary.pinned && ! wasPinned)
        pinnedAt = juce::Time::getCurrentTime();
    wasPinned = summary.pinned;
    repaint();
}

void WaveformWell::paint (juce::Graphics& g)
{
    const auto r = getLocalBounds().toFloat();
    drawWell (g, r, 6.0f);
    const bool snapshotted = ctx.state().request.active;
    const auto plot = r.reduced (8.0f, 4.0f).withTrimmedTop (12.0f);
    const float mid = plot.getCentreY();
    const float half = plot.getHeight() * 0.5f;
    const std::size_t total = CaptureBuffer::kWaveformBuckets;
    const std::size_t valid = std::min (summary.validBuckets, total);
    const float colW = plot.getWidth() / static_cast<float> (total);
    const bool hasAudio = ctx.hasCaptureAudio() && valid > 0;

    juce::String overlay;
    if (summary.pinned)
        overlay = "PINNED" + juce::String::fromUTF8 (" \xc2\xb7 captured ") + agoText (pinnedAt) + (ctx.autoPinned ? "  auto" : "");
    else if (hasAudio)
        overlay = "CAPTURE " + juce::String (summary.activeSeconds, 1) + " s"
                + juce::String::fromUTF8 (" \xc2\xb7 ") + juce::String (juce::roundToInt (summary.rmsDb)) + " dB RMS";
    if (loadedName.isNotEmpty())
        overlay = loadedName.toUpperCase() + (overlay.isNotEmpty() ? juce::String::fromUTF8 (" \xc2\xb7 ") + overlay : juce::String());
    if (transientMessage.isNotEmpty() && ctx.clock.now() < transientUntil)
        overlay = transientMessage;
    const auto capsFont = fonts::ui (11.0f, fonts::Weight::semibold).withExtraKerningFactor (0.08f);
    const float headerEnd = r.getX() + 8.0f + (overlay.isNotEmpty() ? fonts::textWidth (capsFont, overlay.toUpperCase()) : 0.0f);

    if (hasAudio)
    {
        const std::size_t endBucket = summary.lastActiveBucket;
        const float step = std::max (1.0f, colW);
        float lastX = -100.0f;
        for (std::size_t i = 0; i < valid; ++i)
        {
            const float x = plot.getRight() - static_cast<float> (valid - 1 - i) * colW;
            if (x - lastX < step * 0.999f && i + 1 < valid)
                continue;
            lastX = x;
            const float lo = summary.minPeak[i];
            const float hi = summary.maxPeak[i];
            const float peak = std::max (std::abs (lo), std::abs (hi));
            const bool dim = i > endBucket;
            juce::Colour c = peak > 0.5f ? colours::textSecondary : colours::textTertiary.withAlpha (0.7f);
            if (dim)
                c = c.withMultipliedAlpha (0.35f);
            g.setColour (c);
            if (peak < 0.001f)
            {
                g.fillRect (juce::Rectangle<float> (x, mid - 0.5f, step, 1.0f));
                continue;
            }
            const float top = mid - half * std::clamp (hi, 0.0f, 1.0f) * 0.96f;
            const float bottom = mid - half * std::clamp (lo, -1.0f, 0.0f) * 0.96f;
            g.fillRect (juce::Rectangle<float> (x, top, step, std::max (1.0f, bottom - top)));
        }

        const auto& meta = ctx.state().meta;
        if (ctx.state().previewActive && meta.analyzedWindowEndS > meta.analyzedWindowStartS && summary.windowSeconds > 0.0)
        {
            const float perSecond = static_cast<float> (total) / static_cast<float> (summary.windowSeconds);
            const float endB = static_cast<float> (endBucket);
            const float startB = endB - static_cast<float> (summary.activeSeconds) * perSecond;
            const float x0 = plot.getRight() - (static_cast<float> (valid - 1) - (startB + meta.analyzedWindowStartS * perSecond)) * colW;
            const float x1 = plot.getRight() - (static_cast<float> (valid - 1) - (startB + meta.analyzedWindowEndS * perSecond)) * colW;
            const float bandTop = r.getY() + 17.0f;
            const auto band = juce::Rectangle<float> (std::max (x0, plot.getX()), bandTop,
                                                      std::max (4.0f, std::min (x1, plot.getRight()) - std::max (x0, plot.getX())),
                                                      r.getBottom() - 3.0f - bandTop);
            g.setColour (colours::info.withAlpha (0.10f));
            g.fillRect (band);
            g.setColour (colours::info.withAlpha (0.8f));
            for (const auto corner : { 0, 1 })
            {
                const float x = corner == 0 ? band.getX() : band.getRight() - 1.0f;
                g.fillRect (juce::Rectangle<float> (x, band.getY(), 1.0f, band.getHeight()));
                g.fillRect (juce::Rectangle<float> (corner == 0 ? x : x - 5.0f, band.getY(), 6.0f, 1.0f));
                g.fillRect (juce::Rectangle<float> (corner == 0 ? x : x - 5.0f, band.getBottom() - 1.0f, 6.0f, 1.0f));
            }
            const float labelW = fonts::textWidth (capsFont, "ANALYSED") + 2.0f;
            const float labelX = std::min (std::max (band.getRight() - labelW, headerEnd + 10.0f), r.getRight() - 8.0f - labelW);
            drawCaps (g, "analysed", { labelX, r.getY() + 2.0f, labelW, 13.0f }, colours::info, juce::Justification::centredRight);
        }

        if (endBucket + 1 < valid)
        {
            const float ex = plot.getRight() - static_cast<float> (valid - 1 - endBucket) * colW;
            g.setColour (colours::rose);
            g.fillRect (juce::Rectangle<float> (ex, r.getY() + 4.0f, 1.0f, r.getHeight() - 8.0f));
            drawText (g, "end", { ex + 3.0f, r.getY() + 2.0f, 30.0f, 12.0f }, fonts::ui (11.0f), colours::rose);
        }
    }
    else
    {
        g.setColour (colours::lineHair);
        g.fillRect (juce::Rectangle<float> (plot.getX(), mid - 0.5f, plot.getWidth(), 1.0f));
        const juce::String waiting = ctx.state().standalone
                                         ? juce::String::fromUTF8 ("WAITING FOR AUDIO \xe2\x80\x94 press play or turn on input")
                                         : juce::String::fromUTF8 ("WAITING FOR AUDIO \xe2\x80\x94 play something");
        auto label = r.withTrimmedTop (10.0f);
        g.setColour (colours::well);
        const float tw = fonts::textWidth (fonts::ui (11.0f, fonts::Weight::semibold), waiting) + 24.0f;
        g.fillRect (label.withSizeKeepingCentre (tw, 16.0f));
        drawCaps (g, waiting, label, colours::textTertiary, juce::Justification::centred);
    }

    if (overlay.isNotEmpty())
        drawCaps (g, overlay, { r.getX() + 8.0f, r.getY() + 2.0f, r.getWidth() - 16.0f, 13.0f },
                  summary.pinned ? colours::rose : colours::textTertiary);

    if (snapshotted)
    {
        g.setColour (colours::info);
        g.drawRoundedRectangle (r.reduced (0.5f), 6.0f, 1.0f);
    }
}

MicKey::MicKey (UiContext& context) : juce::Button ("Live input"), ctx (context)
{
    setWantsKeyboardFocus (true);
    setTooltip ("Live input. Off by default to avoid feedback.");
}

void MicKey::paintButton (juce::Graphics& g, bool highlighted, bool down)
{
    const bool on = ctx.processor.getAuditionPlayer().isLiveMicEnabled();
    auto r = getLocalBounds().toFloat().reduced (0.5f);
    drawRaised (g, r, 6.0f, highlighted ? colours::raisedHover : colours::raised, down);
    const auto fg = on ? colours::danger : (highlighted ? colours::textPrimary : colours::textSecondary);
    auto content = r.reduced (6.0f, 2.0f);
    drawGlyph (g, on ? glyphs::mic() : glyphs::micStruck(), content.removeFromLeft (16.0f).withSizeKeepingCentre (16.0f, 16.0f), fg, 1.6f);
    content.removeFromLeft (3.0f);
    drawText (g, on ? "MIC ON" : "MIC OFF", content, fonts::ui (11.0f, fonts::Weight::semibold), fg);
    if (on)
    {
        const auto m = ctx.processor.getAudioTelemetry().getMeters();
        const float level = std::clamp ((std::max (m.inputRmsDb[0], m.inputRmsDb[1]) + 60.0f) / 54.0f, 0.0f, 1.0f);
        g.setColour (colours::danger.withAlpha (0.25f + 0.75f * level));
        g.fillEllipse (juce::Rectangle<float> (5.0f, 5.0f).withCentre ({ r.getRight() - 6.0f, r.getY() + 6.0f }));
    }
    if (hasKeyboardFocus (false))
        drawFocusRing (g, r, 6.0f);
}

CaptureStrip::CaptureStrip (UiContext& context)
    : ctx (context),
      standalone (context.processor.isStandaloneMode()),
      well (context),
      micKey (context)
{
    addAndMakeVisible (well);

    pinKey.setGlyph (glyphs::pin());
    pinKey.setAccent (colours::rose);
    pinKey.setClickingTogglesState (false);
    pinKey.setTooltip ("Pin this capture so new audio does not replace it");
    pinKey.onClick = [this] { togglePin(); };
    addAndMakeVisible (pinKey);

    recaptureKey.setGlyph (glyphs::recapture());
    recaptureKey.setTooltip ("Take a fresh capture now");
    recaptureKey.onClick = [this] { recapture(); };
    addAndMakeVisible (recaptureKey);

    if (standalone)
    {
        source.setFont (fonts::ui (12.0f, fonts::Weight::medium));
        source.onChange = [this] (int i) { selectSource (i); };
        source.onPress = [this] (int i)
        {
            if (i == 3)
                chooseFile();
        };
        addAndMakeVisible (source);

        playKey.setStyle (RaisedKey::Style::neutral);
        playKey.onClick = [this] { togglePlay(); };
        addAndMakeVisible (playKey);

        micKey.onClick = [this] { toggleMic(); };
        addAndMakeVisible (micKey);

        audioKey.setTooltip ("Audio device settings");
        audioKey.setLabelFont (fonts::ui (12.0f, fonts::Weight::medium));
        audioKey.onClick = [this]
        {
            if (onOpenAudioSettings)
                onOpenAudioSettings();
        };
        addAndMakeVisible (audioKey);

        const int loop = ctx.processor.getAuditionPlayer().getSelectedLoopIndex();
        source.setSelected (std::clamp (loop, 0, 3));
        ctx.processor.ensureCaptureReadyForStandalone();
    }

    ctx.addListener (this);
    ctx.clock.add (this);
    syncControls();
    well.update (true);
}

CaptureStrip::~CaptureStrip()
{
    ctx.clock.remove (this);
    ctx.removeListener (this);
}

void CaptureStrip::resized()
{
    pinKey.setBounds (980, 12, 36, 32);
    recaptureKey.setBounds (1024, 12, 36, 32);
    if (standalone)
    {
        source.setBounds (20, 12, 232, 32);
        playKey.setBounds (260, 12, 36, 32);
        micKey.setBounds (304, 12, 84, 32);
        audioKey.setBounds (396, 12, 64, 32);
        well.setBounds (472, 8, 496, 40);
    }
    else
    {
        well.setBounds (20, 8, 948, 40);
    }
}

void CaptureStrip::paint (juce::Graphics& g)
{
    g.fillAll (colours::chassis);
}

void CaptureStrip::syncControls()
{
    const bool pinned = ctx.processor.getCaptureBuffer().isPinned();
    pinKey.setToggleState (pinned, juce::dontSendNotification);
    pinKey.setTooltip (pinned ? (ctx.autoPinned ? "Pinned automatically for Refine. Click to unpin." : "Unpin capture")
                              : "Pin this capture so new audio does not replace it");
    if (! standalone)
        return;
    auto& player = ctx.processor.getAuditionPlayer();
    const bool playing = player.isPlaying();
    playKey.setGlyph (playing ? glyphs::stop() : glyphs::play(), true);
    playKey.setAccent (colours::lilac);
    playKey.setToggleState (playing, juce::dontSendNotification);
    playKey.setTooltip (playing ? "Stop loop" : "Play loop");
    const auto loopIdx = player.getSelectedLoopIndex();
    if (loopIdx != source.getSelected() && loopIdx >= 0 && loopIdx <= 3)
        source.setSelected (loopIdx);
    well.loadedName = loopIdx == engine::AuditionPlayer::kUserLoopSlot
                          ? juce::String (player.getCurrentLoopName())
                          : juce::String (player.getCurrentLoopName()) + " loop";
    micKey.repaint();
}

void CaptureStrip::uiStateChanged()
{
    syncControls();
    well.update (true);
}

void CaptureStrip::animationTick (double, bool liveFrame)
{
    if (! liveFrame)
        return;
    well.update (false);
    if (standalone && ctx.processor.getAuditionPlayer().isLiveMicEnabled())
        micKey.repaint();
    const bool pinned = ctx.processor.getCaptureBuffer().isPinned();
    if (pinned != pinKey.getToggleState())
        syncControls();
}

void CaptureStrip::refreshCaptureFromLoop()
{
    auto& cap = ctx.processor.getCaptureBuffer();
    if (cap.isPinned() || ctx.state().request.active)
        return;
    ctx.processor.clearCapture();
    ctx.processor.ensureCaptureReadyForStandalone();
}

void CaptureStrip::selectSource (int index)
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

void CaptureStrip::chooseFile()
{
    chooser = std::make_unique<juce::FileChooser> ("Load a loop", lastUserFile.existsAsFile() ? lastUserFile : juce::File(),
                                                   "*.wav;*.aif;*.aiff;*.flac");
    juce::Component::SafePointer<CaptureStrip> safe (this);
    chooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
                          [safe] (const juce::FileChooser& fc)
                          {
                              if (safe == nullptr)
                                  return;
                              const auto f = fc.getResult();
                              if (f.existsAsFile())
                                  safe->loadAudioFile (f);
                              else
                                  safe->syncControls();
                          });
}

bool CaptureStrip::loadAudioFile (const juce::File& file)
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
        well.transientMessage = juce::String (error).toUpperCase();
        well.transientUntil = ctx.clock.now() + 4.0;
    }
    syncControls();
    ctx.refresh (true);
    well.update (true);
    return ok;
}

void CaptureStrip::togglePlay()
{
    auto& player = ctx.processor.getAuditionPlayer();
    if (! player.isPlaying() && player.isLiveMicEnabled())
        player.setLiveMicEnabled (false);
    player.togglePlaying();
    syncControls();
    ctx.refresh (true);
}

void CaptureStrip::toggleMic()
{
    auto& player = ctx.processor.getAuditionPlayer();
    if (player.isLiveMicEnabled())
    {
        player.setLiveMicEnabled (false);
        syncControls();
        ctx.refresh (true);
        return;
    }
    juce::Component::SafePointer<CaptureStrip> safe (this);
    ctx.overlay.show (std::make_unique<MicConfirmSheet> (ctx.overlay,
                                                         [safe]
                                                         {
                                                             if (safe != nullptr)
                                                                 safe->confirmMic();
                                                         }),
                      boundsInOverlay (ctx.overlay, micKey), PopoverOverlay::Placement::centred, {}, true);
}

void CaptureStrip::confirmMic()
{
    auto& player = ctx.processor.getAuditionPlayer();
    player.setPlaying (false);
    player.setLiveMicEnabled (true);
    if (! ctx.processor.getCaptureBuffer().isPinned())
        ctx.processor.clearCapture();
    syncControls();
    ctx.refresh (true);
}

void CaptureStrip::togglePin()
{
    auto& cap = ctx.processor.getCaptureBuffer();
    if (cap.isPinned())
    {
        if (ctx.autoPinned)
        {
            ctx.autoPinned = false;
            syncControls();
            well.update (true);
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
    well.update (true);
}

void CaptureStrip::recapture()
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
    well.update (true);
}
}
