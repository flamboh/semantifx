#include "PluginEditor.h"

#if defined(JucePlugin_Build_Standalone) && JucePlugin_Build_Standalone
#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_audio_plugin_client/Standalone/juce_StandaloneFilterWindow.h>
#define SEMANTIFX_HAS_STANDALONE_HOLDER 1
#else
#define SEMANTIFX_HAS_STANDALONE_HOLDER 0
#endif

namespace semantifx
{
namespace
{
#if SEMANTIFX_HAS_STANDALONE_HOLDER
class AudioSettingsSheet final : public juce::Component
{
public:
    AudioSettingsSheet (juce::AudioDeviceManager& manager, ui::PopoverOverlay& o)
        : overlay (o),
          selector (manager, 0, 2, 0, 2, false, false, true, false)
    {
        addAndMakeVisible (selector);
        done.onClick = [this] { overlay.dismiss(); };
        addAndMakeVisible (done);
        setWantsKeyboardFocus (true);
        setSize (480, 380);
    }

    void paint (juce::Graphics& g) override
    {
        const auto& c = ui::pal();
        ui::drawText (g, "Audio device", { 4.0f, 0.0f, 300.0f, 24.0f }, ui::fonts::ui (15.0f, ui::fonts::Weight::semibold), c.onSurface);
        ui::drawText (g, "Live input stays off until you turn on the mic.", { 4.0f, 22.0f, 400.0f, 18.0f }, ui::fonts::ui (12.0f),
                      c.onSurfaceVariant);
    }

    void resized() override
    {
        selector.setBounds (0, 46, getWidth(), getHeight() - 46 - 44);
        const int w = static_cast<int> (std::ceil (done.idealWidth()));
        done.setBounds (getWidth() - w, getHeight() - 34, w, 34);
    }

private:
    ui::PopoverOverlay& overlay;
    juce::AudioDeviceSelectorComponent selector;
    ui::TextPill done { "Done", ui::TextPill::Style::primary };
};
#endif
}

void SemantiFXAudioProcessorEditor::ScaledRoot::paint (juce::Graphics& g)
{
    g.fillAll (ui::pal().surface);
}

SemantiFXAudioProcessorEditor::SemantiFXAudioProcessorEditor (SemantiFXAudioProcessor& p, bool connectToEngine)
    : juce::AudioProcessorEditor (p),
      audioProcessor (p),
      context (p, clock, overlay),
      header (context),
      inspector (context),
      chainRail (context),
      footer (context)
{
    setLookAndFeel (&lookAndFeel);
    setOpaque (true);
    setWantsKeyboardFocus (true);

    root.setBounds (0, 0, kDesignWidth, kDesignHeight);
    root.setOpaque (true);
    addAndMakeVisible (root);

    header.setBounds (0, 0, kDesignWidth, ui::HeaderBar::kHeight);
    inspector.setBounds (0, kInspectorTop, kDesignWidth, kInspectorHeight);
    chainRail.setBounds (0, kRailTop, kDesignWidth, ui::ChainRail::kHeight);
    footer.setBounds (0, kFooterTop, kDesignWidth, ui::FooterBar::kHeight);
    root.addAndMakeVisible (inspector);
    root.addAndMakeVisible (header);
    root.addAndMakeVisible (chainRail);
    root.addAndMakeVisible (footer);
    overlay.setBounds (root.getLocalBounds());
    root.addChildComponent (overlay);

    header.onEscape = [this] { handleEscape(); };
    context.onFocusPrompt = [this] { header.focusPrompt(); };
    context.onScaleRequested = [this] (float s) { setUiScale (s); };
    context.onTooltipsToggled = [this] (bool on) { setTooltipsEnabled (on); };
    context.onThemeChanged = [this] { applyTheme(); };
    context.onOpenAudioSettings = [this] { openAudioSettings(); };
    footer.onOpenAudioSettings = [this] { openAudioSettings(); };

#if SEMANTIFX_HAS_STANDALONE_HOLDER
    if (auto* holder = juce::StandalonePluginHolder::getInstance())
        holder->getMuteInputValue().setValue (false);
#endif

    setTooltipsEnabled (true);
    clock.add (this);
    clock.attachTo (*this);
    audioProcessor.addChangeListener (this);

    const auto maxSize = maximumSize();
    setResizable (true, true);
    setResizeLimits (900, 567, maxSize.getWidth(), maxSize.getHeight());
    if (auto* constrainer = getConstrainer())
        constrainer->setFixedAspectRatio (static_cast<double> (kDesignWidth) / static_cast<double> (kDesignHeight));
    setSize (kDesignWidth, kDesignHeight);

    context.refresh (true);
    const auto& items = context.state().audible.composition.items;
    if (context.state().selectedSlot < 0 && ! items.empty())
        context.selectSlot (slots::slotIndex (items.front()));

    if (connectToEngine)
        audioProcessor.checkEngineHealth();
}

SemantiFXAudioProcessorEditor::~SemantiFXAudioProcessorEditor()
{
    overlay.closeNow();
    audioProcessor.removeChangeListener (this);
    clock.remove (this);
    clock.detach();
    tooltipWindow.reset();
    setLookAndFeel (nullptr);
}

juce::Rectangle<int> SemantiFXAudioProcessorEditor::maximumSize() const
{
    int w = 1620;
    int h = 1020;
    if (auto* display = juce::Desktop::getInstance().getDisplays().getPrimaryDisplay())
    {
        const auto area = display->userArea;
        const double s = std::min (area.getWidth() * 0.92 / kDesignWidth, area.getHeight() * 0.92 / kDesignHeight);
        if (s > 0.0)
        {
            w = std::min (w, static_cast<int> (std::floor (kDesignWidth * s)));
            h = std::min (h, static_cast<int> (std::floor (kDesignHeight * s)));
        }
    }
    return { std::max (w, 900), std::max (h, 567) };
}

void SemantiFXAudioProcessorEditor::setUiScale (float scale)
{
    const auto maxSize = maximumSize();
    const float maxScale = std::min (static_cast<float> (maxSize.getWidth()) / kDesignWidth,
                                     static_cast<float> (maxSize.getHeight()) / kDesignHeight);
    const float s = std::clamp (scale, 900.0f / kDesignWidth, maxScale);
    setSize (juce::roundToInt (kDesignWidth * s), juce::roundToInt (kDesignHeight * s));
}

void SemantiFXAudioProcessorEditor::setThemeMode (ui::ThemeMode mode)
{
    if (mode == context.themeMode())
        applyTheme();
    else
        context.setThemeMode (mode);
}

void SemantiFXAudioProcessorEditor::applyTheme()
{
    lookAndFeel.applyTheme();
    sendLookAndFeelChange();
    repaint();
    root.repaint();
}

void SemantiFXAudioProcessorEditor::setTooltipsEnabled (bool enabled)
{
    if (enabled && tooltipWindow == nullptr)
    {
        tooltipWindow = std::make_unique<juce::TooltipWindow> (nullptr, 650);
        tooltipWindow->setLookAndFeel (&lookAndFeel);
    }
    else if (! enabled && tooltipWindow != nullptr)
    {
        tooltipWindow->setLookAndFeel (nullptr);
        tooltipWindow.reset();
    }
}

void SemantiFXAudioProcessorEditor::paint (juce::Graphics& g)
{
    g.fillAll (ui::pal().surface);
}

void SemantiFXAudioProcessorEditor::paintOverChildren (juce::Graphics& g)
{
    if (! dropHover)
        return;
    const auto& c = ui::pal();
    const auto r = getLocalBounds().toFloat().reduced (3.0f);
    g.setColour (c.primary.withAlpha (0.08f));
    g.fillRoundedRectangle (r, 14.0f);
    g.setColour (c.primary);
    g.drawRoundedRectangle (r, 14.0f, 2.0f);
    const float s = static_cast<float> (getWidth()) / kDesignWidth;
    ui::drawText (g, "Drop to load this audio as the loop", r.withSizeKeepingCentre (r.getWidth(), 40.0f * s),
                  ui::fonts::ui (16.0f * s, ui::fonts::Weight::semibold), c.onSurface, juce::Justification::centred);
}

void SemantiFXAudioProcessorEditor::resized()
{
    const float s = static_cast<float> (getWidth()) / static_cast<float> (kDesignWidth);
    context.uiScale = s;
    root.setTransform (juce::AffineTransform::scale (s));
    root.setBounds (0, 0, kDesignWidth, kDesignHeight);
}

void SemantiFXAudioProcessorEditor::changeListenerCallback (juce::ChangeBroadcaster*)
{
    if (context.refresh())
    {
        const auto& items = context.state().audible.composition.items;
        if (context.state().selectedSlot < 0 && ! items.empty())
            context.selectSlot (slots::slotIndex (items.front()));
    }
}

void SemantiFXAudioProcessorEditor::animationTick (double, bool liveFrame)
{
    if (liveFrame)
        changeListenerCallback (nullptr);
}

bool SemantiFXAudioProcessorEditor::handleEscape()
{
    if (overlay.isOpen())
    {
        overlay.dismiss();
        return true;
    }
    if (chainRail.cancelDrag() || inspector.cancelActiveDrag())
        return true;
    const auto& s = context.state();
    if (s.request.active || s.previewActive)
    {
        context.cancelPreviewOrRequest();
        return true;
    }
    if (context.promptText.isNotEmpty())
    {
        context.promptText.clear();
        header.setPromptText ({});
        context.notifyLocalChange();
        return true;
    }
    return false;
}

bool SemantiFXAudioProcessorEditor::togglePlayback()
{
    if (! footer.isStandalone())
        return false;
    auto& player = audioProcessor.getAuditionPlayer();
    player.setPlaying (! player.isPlaying());
    context.notifyLocalChange();
    return true;
}

bool SemantiFXAudioProcessorEditor::keyPressed (const juce::KeyPress& key)
{
    const auto mods = key.getModifiers();
    if (key == juce::KeyPress::escapeKey)
        return handleEscape();
    if (key.getKeyCode() == juce::KeyPress::returnKey)
    {
        if (mods.isCommandDown() && context.previewReady())
        {
            context.acceptPreview();
            return true;
        }
        if (! mods.isAnyModifierKeyDown() && context.varyReady())
        {
            context.submitPrompt();
            return true;
        }
        if (! mods.isAnyModifierKeyDown() && context.previewReady()
            && context.promptText.trim() == context.submittedPromptText.trim())
        {
            context.acceptPreview();
            return true;
        }
        return false;
    }
    if (mods.isCommandDown() && (key.getKeyCode() == 'L' || key.getKeyCode() == 'l'))
    {
        header.focusPrompt();
        return true;
    }
    if (mods.isCommandDown() && (key.getKeyCode() == 'Z' || key.getKeyCode() == 'z'))
    {
        if (context.editsLocked())
            return true;
        if (mods.isShiftDown())
            audioProcessor.redo();
        else
            audioProcessor.undo();
        context.refresh (true);
        return true;
    }
    if (header.isPromptFocused() || mods.isCommandDown() || mods.isCtrlDown() || mods.isAltDown())
        return false;
    if (key.getKeyCode() == juce::KeyPress::spaceKey)
    {
        if (togglePlayback())
            return true;
        const int slot = context.state().selectedSlot;
        if (slot >= 0 && context.isInAudible (slot))
        {
            context.toggleBypass (slot);
            return true;
        }
        return false;
    }
    const auto ch = juce::CharacterFunctions::toUpperCase (key.getTextCharacter());
    if (ch == 'A' || ch == 'B')
    {
        audioProcessor.setAbDry (ch == 'B');
        context.refresh (true);
        return true;
    }
    return false;
}

bool SemantiFXAudioProcessorEditor::isAudioFile (const juce::String& path)
{
    const auto ext = juce::File (path).getFileExtension().toLowerCase();
    return ext == ".wav" || ext == ".aif" || ext == ".aiff" || ext == ".flac";
}

bool SemantiFXAudioProcessorEditor::isInterestedInFileDrag (const juce::StringArray& files)
{
    if (! footer.isStandalone())
        return false;
    for (const auto& f : files)
        if (isAudioFile (f))
            return true;
    return false;
}

void SemantiFXAudioProcessorEditor::fileDragEnter (const juce::StringArray&, int, int)
{
    dropHover = true;
    repaint();
}

void SemantiFXAudioProcessorEditor::fileDragExit (const juce::StringArray&)
{
    dropHover = false;
    repaint();
}

void SemantiFXAudioProcessorEditor::filesDropped (const juce::StringArray& files, int, int)
{
    dropHover = false;
    repaint();
    for (const auto& f : files)
        if (isAudioFile (f))
        {
            footer.loadAudioFile (juce::File (f));
            return;
        }
}

void SemantiFXAudioProcessorEditor::openAudioSettings()
{
#if SEMANTIFX_HAS_STANDALONE_HOLDER
    if (auto* holder = juce::StandalonePluginHolder::getInstance())
        overlay.show (std::make_unique<AudioSettingsSheet> (holder->deviceManager, overlay), {}, ui::PopoverOverlay::Placement::centred,
                      {}, true);
#endif
}
}
