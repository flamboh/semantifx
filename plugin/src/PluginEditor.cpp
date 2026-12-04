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
        done.setStyle (ui::RaisedKey::Style::primary);
        done.onClick = [this] { overlay.dismiss(); };
        addAndMakeVisible (done);
        setWantsKeyboardFocus (true);
        setSize (480, 380);
    }

    void paint (juce::Graphics& g) override
    {
        ui::drawText (g, "Audio device", { 4.0f, 0.0f, 300.0f, 24.0f }, ui::fonts::ui (15.0f, ui::fonts::Weight::semibold),
                      ui::colours::textPrimary);
        ui::drawText (g, "Live input stays off until you turn on MIC.", { 4.0f, 22.0f, 400.0f, 18.0f }, ui::fonts::ui (12.0f),
                      ui::colours::textTertiary);
    }

    void resized() override
    {
        selector.setBounds (0, 46, getWidth(), getHeight() - 46 - 40);
        done.setBounds (getWidth() - 88, getHeight() - 32, 88, 32);
    }

private:
    ui::PopoverOverlay& overlay;
    juce::AudioDeviceSelectorComponent selector;
    ui::RaisedKey done { "Done" };
};
#endif
}

void SemantiFXAudioProcessorEditor::ScaledRoot::paint (juce::Graphics& g)
{
    g.fillAll (ui::colours::chassis);
    const auto panel = juce::Rectangle<float> (20.0f, 236.0f, 1040.0f, 388.0f);
    g.setColour (ui::colours::panel);
    g.fillRoundedRectangle (panel, 10.0f);
}

SemantiFXAudioProcessorEditor::SemantiFXAudioProcessorEditor (SemantiFXAudioProcessor& p, bool connectToEngine)
    : juce::AudioProcessorEditor (p),
      audioProcessor (p),
      context (p, clock, overlay),
      topBar (context),
      captureStrip (context),
      inspector (context),
      chainStrip (context),
      footer (context)
{
    setLookAndFeel (&lookAndFeel);
    setOpaque (true);
    setWantsKeyboardFocus (true);

    root.setBounds (0, 0, kDesignWidth, kDesignHeight);
    addAndMakeVisible (root);

    topBar.setBounds (0, 0, kDesignWidth, 64);
    captureStrip.setBounds (0, 64, kDesignWidth, 56);
    inspector.setBounds (20, 236, 1040, 388);
    chainStrip.setBounds (0, 120, kDesignWidth, 120);
    footer.setBounds (0, 628, kDesignWidth, 52);
    root.addAndMakeVisible (topBar);
    root.addAndMakeVisible (captureStrip);
    root.addAndMakeVisible (inspector);
    root.addAndMakeVisible (chainStrip);
    root.addAndMakeVisible (footer);
    topBar.getTray().setBounds (56, 54, 560, 36);
    root.addChildComponent (topBar.getTray());
    overlay.setBounds (root.getLocalBounds());
    root.addChildComponent (overlay);

    topBar.onEscape = [this] { handleEscape(); };
    context.onFocusPrompt = [this] { topBar.focusPrompt(); };
    context.onScaleRequested = [this] (float s) { setUiScale (s); };
    context.onTooltipsToggled = [this] (bool on) { setTooltipsEnabled (on); };
    captureStrip.onOpenAudioSettings = [this] { openAudioSettings(); };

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
    g.fillAll (ui::colours::chassis);
}

void SemantiFXAudioProcessorEditor::paintOverChildren (juce::Graphics& g)
{
    if (! dropHover)
        return;
    const auto r = getLocalBounds().toFloat().reduced (3.0f);
    g.setColour (ui::colours::lilac.withAlpha (0.08f));
    g.fillRoundedRectangle (r, 10.0f);
    g.setColour (ui::colours::lilac);
    g.drawRoundedRectangle (r, 10.0f, 2.0f);
    const float s = static_cast<float> (getWidth()) / kDesignWidth;
    ui::drawText (g, "Drop to load this audio as the loop", r.withSizeKeepingCentre (r.getWidth(), 40.0f * s),
                  ui::fonts::ui (16.0f * s, ui::fonts::Weight::semibold), ui::colours::textPrimary, juce::Justification::centred);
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
    if (chainStrip.cancelDrag() || inspector.cancelActiveDrag())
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
        topBar.setPromptText ({});
        context.notifyLocalChange();
        return true;
    }
    return false;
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
        topBar.focusPrompt();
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
    return false;
}

bool SemantiFXAudioProcessorEditor::isAudioFile (const juce::String& path)
{
    const auto ext = juce::File (path).getFileExtension().toLowerCase();
    return ext == ".wav" || ext == ".aif" || ext == ".aiff" || ext == ".flac";
}

bool SemantiFXAudioProcessorEditor::isInterestedInFileDrag (const juce::StringArray& files)
{
    if (! captureStrip.isStandalone())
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
            captureStrip.loadAudioFile (juce::File (f));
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
