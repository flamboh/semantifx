#include "PluginEditor.h"
#include "PluginProcessor.h"

#include <juce_gui_basics/juce_gui_basics.h>

#include <iostream>
#include <memory>

using namespace semantifx;

namespace
{
constexpr double kSampleRate = 48000.0;
constexpr int kFrameSamples = 1600;
constexpr double kFrameSeconds = 1.0 / 30.0;

struct ChainBuilder
{
    engine::ChainState state = engine::ChainState::makeDefault();

    int add (int type, int ordinal = 1)
    {
        const slots::Slot slot { type, ordinal };
        state.composition.items.push_back (slot);
        return slots::slotIndex (slot);
    }

    void set (int slot, int param, float value)
    {
        state.params[static_cast<std::size_t> (slot)][static_cast<std::size_t> (param)] = value;
    }
};

class Harness
{
public:
    Harness()
    {
        juce::AudioProcessor::setTypeOfNextNewPlugin (juce::AudioProcessor::wrapperType_Standalone);
        processor = std::make_unique<SemantiFXAudioProcessor>();
        juce::AudioProcessor::setTypeOfNextNewPlugin (juce::AudioProcessor::wrapperType_Undefined);
        processor->setPlayConfigDetails (2, 2, kSampleRate, kFrameSamples);
        processor->prepareToPlay (kSampleRate, kFrameSamples);
        editor = std::make_unique<SemantiFXAudioProcessorEditor> (*processor, false);
        editor->setSize (SemantiFXAudioProcessorEditor::kDesignWidth, SemantiFXAudioProcessorEditor::kDesignHeight);
        editor->setVisible (true);
        processor->injectEngineStatusForTesting (engine::EngineStatus::Ready, "Local engine ready", 21.0f);
        processor->injectEngineStatusForTesting (engine::EngineStatus::Ready, "Local engine ready", 70.0f);
        processor->injectEngineStatusForTesting (engine::EngineStatus::Ready, "Local engine ready", 149.0f);
    }

    ~Harness()
    {
        editor.reset();
        processor->releaseResources();
        processor.reset();
    }

    void commitChain (const engine::ChainState& chain, const std::string& prompt, const std::string& note)
    {
        engine::PreviewMeta meta;
        meta.prompt = prompt;
        meta.engineerNote = note;
        meta.isFinal = true;
        processor->injectPreviewForTesting (chain, meta, true);
        sync();
        editor->getUiContext().acceptPreview();
        sync();
    }

    void setPrompt (const juce::String& text)
    {
        auto& uiContext = editor->getUiContext();
        uiContext.promptText = text;
        uiContext.submittedPromptText = text;
        editor->getHeaderBar().setPromptText (text);
        uiContext.notifyLocalChange();
    }

    void rememberTake()
    {
        editor->getUiContext().rememberTakeForTesting();
    }

    void setExplore (int index)
    {
        editor->getUiContext().setExploreIndex (index);
    }

    void select (int slot)
    {
        editor->getUiContext().selectSlot (slot);
        sync();
    }

    void sync()
    {
        processor->rebuildReverbsNow();
        processor->snapAudioEngineForTesting();
        editor->getUiContext().refresh (true);
    }

    void run (int frames)
    {
        juce::AudioBuffer<float> buffer (2, kFrameSamples);
        juce::MidiBuffer midi;
        for (int i = 0; i < frames; ++i)
        {
            buffer.clear();
            processor->processBlock (buffer, midi);
            editor->getAnimationClock().advance (kFrameSeconds);
        }
        editor->getUiContext().refresh (true);
    }

    bool save (const juce::File& dir, const juce::String& name)
    {
        juce::Image image (juce::Image::ARGB, 2160, 1360, true);
        {
            juce::Graphics g (image);
            g.addTransform (juce::AffineTransform::scale (2.0f));
            editor->paintEntireComponent (g, true);
        }
        const auto file = dir.getChildFile (name);
        file.deleteFile();
        juce::FileOutputStream out (file);
        if (! out.openedOk())
            return false;
        juce::PNGImageFormat png;
        const bool ok = png.writeImageToStream (image, out);
        std::cout << (ok ? "wrote " : "FAILED ") << file.getFullPathName() << std::endl;
        return ok;
    }

    std::unique_ptr<SemantiFXAudioProcessor> processor;
    std::unique_ptr<SemantiFXAudioProcessorEditor> editor;
};

ChainBuilder baseChain (int& filter, int& eq, int& saturation, int& compressor, int& reverb)
{
    ChainBuilder b;
    filter = b.add (0);
    eq = b.add (1);
    saturation = b.add (2);
    compressor = b.add (3);
    reverb = b.add (6);

    b.set (filter, 0, 70.0f);
    b.set (filter, 1, 0.8f);
    b.set (filter, 2, 15500.0f);
    b.set (filter, 3, 0.75f);

    b.set (eq, 0, 2.0f);
    b.set (eq, 1, 110.0f);
    b.set (eq, 3, -3.5f);
    b.set (eq, 4, 260.0f);
    b.set (eq, 5, 1.4f);
    b.set (eq, 6, -0.8f);
    b.set (eq, 7, 900.0f);
    b.set (eq, 8, 1.2f);
    b.set (eq, 9, 3.0f);
    b.set (eq, 10, 3200.0f);
    b.set (eq, 11, 1.1f);
    b.set (eq, 12, -1.5f);
    b.set (eq, 13, 7500.0f);
    b.set (eq, 14, 2.5f);
    b.set (eq, 15, -2.0f);
    b.set (eq, 16, 12000.0f);

    b.set (saturation, 0, 16.0f);
    b.set (saturation, 1, 0.5f);
    b.set (saturation, 2, 0.12f);
    b.set (saturation, 3, 9200.0f);
    b.set (saturation, 4, 0.25f);
    b.set (saturation, 5, 0.12f);
    b.set (saturation, 6, 0.7f);

    b.set (compressor, 0, -26.0f);
    b.set (compressor, 1, 4.5f);
    b.set (compressor, 2, 8.0f);
    b.set (compressor, 3, 140.0f);
    b.set (compressor, 4, 6.0f);
    b.set (compressor, 5, 3.0f);
    b.set (compressor, 6, 1.0f);

    b.set (reverb, 0, 18.0f);
    b.set (reverb, 1, 0.55f);
    b.set (reverb, 2, 1.4f);
    b.set (reverb, 3, 0.4f);
    b.set (reverb, 4, 0.85f);
    b.set (reverb, 5, 0.18f);
    return b;
}

struct CreativeChain
{
    ChainBuilder builder;
    int filter { 0 };
    int saturation { 0 };
    int crusher { 0 };
    int tremolo { 0 };
    int resonator { 0 };
    int shifter { 0 };
    int delay { 0 };
    int reverb { 0 };
};

CreativeChain creativeChain (const engine::ChainState& seed)
{
    CreativeChain c;
    auto& b = c.builder;
    b.state = seed;
    b.state.composition.items.clear();
    c.filter = b.add (0);
    c.saturation = b.add (2);
    c.crusher = b.add (7);
    c.tremolo = b.add (8);
    c.resonator = b.add (9);
    c.shifter = b.add (10);
    c.delay = b.add (5);
    c.reverb = b.add (6);

    b.set (c.filter, 0, 140.0f);
    b.set (c.filter, 1, 0.7f);
    b.set (c.filter, 2, 9800.0f);
    b.set (c.filter, 3, 0.8f);

    b.set (c.crusher, 0, 5.0f);
    b.set (c.crusher, 1, 9.0f);
    b.set (c.crusher, 2, 0.22f);
    b.set (c.crusher, 3, 7200.0f);
    b.set (c.crusher, 4, 0.82f);

    b.set (c.tremolo, 0, 2.6f);
    b.set (c.tremolo, 1, 0.72f);
    b.set (c.tremolo, 2, 0.48f);
    b.set (c.tremolo, 3, 90.0f);
    b.set (c.tremolo, 4, 0.42f);

    b.set (c.resonator, 0, 196.0f);
    b.set (c.resonator, 1, 0.5f);
    b.set (c.resonator, 2, 0.72f);
    b.set (c.resonator, 3, 0.6f);
    b.set (c.resonator, 4, 0.45f);
    b.set (c.resonator, 5, 0.6f);

    b.set (c.shifter, 0, 140.0f);
    b.set (c.shifter, 1, 14.0f);
    b.set (c.shifter, 2, 0.42f);
    b.set (c.shifter, 3, 9000.0f);
    b.set (c.shifter, 4, 0.62f);

    b.set (c.delay, 0, 280.0f);
    b.set (c.delay, 1, 0.35f);
    b.set (c.delay, 2, 1.0f);
    b.set (c.delay, 3, 5200.0f);
    b.set (c.delay, 4, 220.0f);
    b.set (c.delay, 5, 0.2f);
    return c;
}

const juce::String kCreativePrompt ("crunchy lo-fi robot choir in a broken radio");
const std::string kCreativeNote = "Crush to 5 bit at 9x, tremolo chop at 2.6 Hz, formant resonance at 196 Hz, shift up 140 Hz with 42% feedback.";

const juce::String kPrompt ("warm vintage cassette tape, slightly wobbly");
const std::string kNote = "Cut 260 Hz mud by 3.5 dB, lifted presence 3 dB at 3.2 kHz, tape drive at 16 dB, hall 1.4 s at 18%.";
}

int main (int argc, char** argv)
{
    juce::ScopedJuceInitialiser_GUI gui;
    const juce::File outDir (argc > 1 ? juce::String (argv[1]) : juce::String ("/tmp/ui_screenshots"));
    outDir.createDirectory();
    bool ok = true;

    {
        Harness h;
        auto& player = h.processor->getAuditionPlayer();
        player.selectBuiltinLoop (0);
        player.setPlaying (true);
        auto& uiContext = h.editor->getUiContext();

        int filter = 0, eq = 0, saturation = 0, compressor = 0, reverb = 0;
        auto chain = baseChain (filter, eq, saturation, compressor, reverb);
        h.commitChain (chain.state, kPrompt.toStdString(), kNote);
        h.setPrompt (kPrompt);
        h.rememberTake();

        h.select (eq);
        uiContext.eqSelectedBand[static_cast<std::size_t> (eq)] = 1;
        uiContext.focusParam[static_cast<std::size_t> (eq)] = 3;
        uiContext.notifyLocalChange();
        h.run (110);
        ok &= h.save (outDir, "01_eq_dark_committed.png");

        auto preview = chain;
        preview.set (eq, 3, -6.0f);
        preview.set (eq, 4, 240.0f);
        preview.set (eq, 5, 1.6f);
        preview.set (eq, 9, 4.5f);
        preview.set (eq, 10, 3600.0f);
        preview.set (saturation, 0, 12.0f);
        engine::PreviewMeta meta;
        meta.prompt = kPrompt.toStdString();
        meta.mode = "shape";
        meta.engineerNote = "Cut 240 Hz mud by 6 dB, presence up 4.5 dB at 3.6 kHz, tape drive down to 12 dB, hall 1.4 s at 18%.";
        meta.isFinal = true;
        meta.latencyMs = 70.0f;
        h.processor->injectPreviewForTesting (preview.state, meta, true);
        h.sync();
        h.setPrompt (kPrompt);
        h.select (eq);
        h.run (40);
        ok &= h.save (outDir, "02_eq_dark_preview.png");

        uiContext.cancelPreviewOrRequest();
        h.sync();
        h.setPrompt (kPrompt);
        h.select (eq);
        h.editor->setThemeMode (ui::ThemeMode::Light);
        h.run (40);
        ok &= h.save (outDir, "03_eq_light_committed.png");
        h.editor->setThemeMode (ui::ThemeMode::Dark);
        h.run (2);

        h.select (saturation);
        h.run (60);
        ok &= h.save (outDir, "04_saturation_dark.png");

        h.select (reverb);
        h.run (40);
        ok &= h.save (outDir, "05_reverb_dark.png");

        h.select (compressor);
        h.run (260);
        ok &= h.save (outDir, "06_compressor_dark.png");

        ChainBuilder seven;
        seven.state = chain.state;
        seven.state.composition.items.clear();
        seven.add (0);
        seven.add (1);
        seven.add (2);
        seven.add (3);
        const int mod = seven.add (4);
        const int delay = seven.add (5);
        seven.add (6);
        seven.set (mod, 0, 7.5f);
        seven.set (mod, 1, 1.2f);
        seven.set (mod, 2, 18.0f);
        seven.set (mod, 3, 0.35f);
        seven.set (mod, 4, 0.5f);
        seven.set (mod, 5, 0.5f);
        seven.set (delay, 0, 340.0f);
        seven.set (delay, 1, 0.42f);
        seven.set (delay, 2, 1.0f);
        seven.set (delay, 3, 5200.0f);
        seven.set (delay, 4, 220.0f);
        seven.set (delay, 5, 0.22f);
        h.commitChain (seven.state, "wide dub echoes on a wobbly tape",
                       "Ping-pong echo at 340 ms with 42% feedback, chorus wobble at 1.2 Hz, hall 1.4 s at 18%.");
        h.setPrompt ("wide dub echoes on a wobbly tape");
        h.setExplore (1);
        h.rememberTake();
        h.select (delay);
        h.run (60);
        ok &= h.save (outDir, "07_delay_7fx_dark.png");

        h.setExplore (0);
        h.commitChain (chain.state, kPrompt.toStdString(), kNote);
        h.setPrompt (kPrompt);
        h.select (eq);
        h.run (20);
        h.editor->getHeaderBar().openSettings();
        h.run (12);
        ok &= h.save (outDir, "08_settings_popover_dark.png");
        h.editor->getOverlay().closeNow();

        auto creative = creativeChain (chain.state);
        h.setExplore (1);
        h.commitChain (creative.builder.state, kCreativePrompt.toStdString(), kCreativeNote);
        h.setPrompt (kCreativePrompt);
        h.rememberTake();

        h.select (creative.crusher);
        h.run (40);
        ok &= h.save (outDir, "09_bitcrusher_dark.png");

        h.select (creative.tremolo);
        h.run (40);
        ok &= h.save (outDir, "10_tremolo_dark.png");

        h.select (creative.resonator);
        h.run (60);
        ok &= h.save (outDir, "11_resonator_dark.png");

        h.select (creative.shifter);
        h.run (40);
        ok &= h.save (outDir, "12_shifter_dark.png");

        ChainBuilder ten;
        ten.state = creative.builder.state;
        ten.state.composition.items.clear();
        ten.add (0);
        ten.add (1);
        ten.add (2);
        ten.add (3);
        ten.add (7);
        ten.add (8);
        ten.add (9);
        const int tenShift = ten.add (10);
        ten.add (5);
        const int delayTwo = ten.add (5, 2);
        ten.set (delayTwo, 0, 120.0f);
        ten.set (delayTwo, 1, 0.2f);
        ten.set (delayTwo, 5, 0.18f);
        h.setExplore (2);
        h.commitChain (ten.state, "alien radio transmission from a melting satellite",
                       "Shift up 140 Hz into barberpole feedback, formant resonance, crushed 5 bit, slap and dub echoes.");
        h.setPrompt ("alien radio transmission from a melting satellite");
        h.rememberTake();
        h.select (tenShift);
        h.run (30);
        h.editor->getChainRail().setScrollFractionForTesting (0.55f);
        h.run (4);
        h.editor->getChainRail().openAddPalette (-1);
        h.run (12);
        ok &= h.save (outDir, "13_add_popover_11fx_dark.png");
        h.editor->getOverlay().closeNow();
        player.setPlaying (false);
    }

    return ok ? 0 : 1;
}
