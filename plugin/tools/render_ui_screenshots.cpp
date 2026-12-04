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
        processor->injectEngineStatusForTesting (engine::EngineStatus::Ready, "Local engine ready", 1420.0f);
        processor->injectEngineStatusForTesting (engine::EngineStatus::Ready, "Local engine ready", 1810.0f);
        processor->injectEngineStatusForTesting (engine::EngineStatus::Ready, "Local engine ready", 1260.0f);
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

    b.set (eq, 0, 2.5f);
    b.set (eq, 1, 110.0f);
    b.set (eq, 3, -3.5f);
    b.set (eq, 4, 260.0f);
    b.set (eq, 5, 1.4f);
    b.set (eq, 6, 1.0f);
    b.set (eq, 7, 900.0f);
    b.set (eq, 9, 3.0f);
    b.set (eq, 10, 3200.0f);
    b.set (eq, 11, 1.1f);
    b.set (eq, 12, -2.0f);
    b.set (eq, 13, 7500.0f);
    b.set (eq, 14, 2.5f);
    b.set (eq, 15, 2.0f);
    b.set (eq, 16, 11000.0f);

    b.set (saturation, 0, 16.0f);
    b.set (saturation, 1, 0.45f);
    b.set (saturation, 2, 0.12f);
    b.set (saturation, 3, 9000.0f);
    b.set (saturation, 4, 0.25f);
    b.set (saturation, 5, 0.12f);
    b.set (saturation, 6, 0.65f);

    b.set (compressor, 0, -26.0f);
    b.set (compressor, 1, 4.5f);
    b.set (compressor, 2, 8.0f);
    b.set (compressor, 3, 140.0f);
    b.set (compressor, 4, 6.0f);
    b.set (compressor, 5, 3.0f);
    b.set (compressor, 6, 1.0f);

    b.set (reverb, 0, 18.0f);
    b.set (reverb, 1, 0.5f);
    b.set (reverb, 2, 1.4f);
    b.set (reverb, 3, 0.45f);
    b.set (reverb, 4, 0.8f);
    b.set (reverb, 5, 0.18f);
    return b;
}
}

int main()
{
    juce::ScopedJuceInitialiser_GUI gui;
    const juce::File outDir ("/tmp/ui_screenshots");
    outDir.createDirectory();
    bool ok = true;

    {
        Harness h;
        auto& player = h.processor->getAuditionPlayer();
        player.selectBuiltinLoop (0);
        player.setPlaying (true);

        int filter = 0, eq = 0, saturation = 0, compressor = 0, reverb = 0;
        auto chain = baseChain (filter, eq, saturation, compressor, reverb);
        h.commitChain (chain.state, "warm vintage guitar",
                       "Cut 260 Hz mud -3.5 dB · +3.0 dB presence 3.2 kHz · tape drive 16 dB · plate 1.4 s 18 %");

        h.select (eq);
        h.editor->getUiContext().eqSelectedBand[static_cast<std::size_t> (eq)] = 3;
        h.run (110);
        ok &= h.save (outDir, "01_standalone_eq.png");

        h.select (saturation);
        h.run (60);
        ok &= h.save (outDir, "02_saturation_inspector.png");

        h.select (compressor);
        h.run (130);
        ok &= h.save (outDir, "03_compressor_inspector.png");

        auto preview = chain;
        const int delay = preview.add (5);
        preview.state.composition.items.erase (preview.state.composition.items.end() - 2, preview.state.composition.items.end());
        preview.state.composition.items.push_back ({ 5, 1 });
        preview.state.composition.items.push_back ({ 6, 1 });
        preview.set (delay, 0, 340.0f);
        preview.set (delay, 1, 0.42f);
        preview.set (delay, 2, 0.6f);
        preview.set (delay, 3, 5200.0f);
        preview.set (delay, 4, 220.0f);
        preview.set (delay, 5, 0.22f);
        preview.set (reverb, 0, 42.0f);
        preview.set (reverb, 1, 0.82f);
        preview.set (reverb, 2, 3.2f);
        preview.set (reverb, 3, 0.62f);
        preview.set (reverb, 4, 0.95f);
        preview.set (reverb, 5, 0.34f);
        preview.set (saturation, 0, 10.0f);
        preview.state.amount = 0.75f;

        engine::PreviewMeta meta;
        meta.prompt = "big dreamy plate with echoes";
        meta.mode = "shape";
        meta.engineerNote = "Plate 1.4 → 3.2 s · mix 18 → 34 % · pre-delay 42 ms · new echo 340 ms 42 % · drive 16 → 10 dB";
        meta.isFinal = true;
        meta.analyzedWindowStartS = 1.5f;
        meta.analyzedWindowEndS = 6.0f;
        meta.latencyMs = 1840.0f;
        auto& ui = h.editor->getUiContext();
        ui.promptText = juce::String (meta.prompt);
        ui.submittedPromptText = ui.promptText;
        h.editor->getTopBar().setPromptText (ui.promptText);
        h.processor->injectPreviewForTesting (preview.state, meta, true);
        h.sync();
        h.select (reverb);
        h.run (60);
        ok &= h.save (outDir, "04_reverb_preview_ghost.png");

        ui.acceptPreview();
        h.sync();
        h.select (delay);
        h.run (60);
        ok &= h.save (outDir, "05_delay_inspector.png");

        const auto added = h.processor->addSlot (4);
        if (added.has_value())
        {
            const int mod = slots::slotIndex (*added);
            h.sync();
            h.processor->setSlotParameter (mod, 0, 7.5f);
            h.processor->setSlotParameter (mod, 1, 1.2f);
            h.processor->setSlotParameter (mod, 2, 18.0f);
            h.processor->setSlotParameter (mod, 3, 0.35f);
            h.processor->setSlotParameter (mod, 4, 0.5f);
            h.processor->setSlotParameter (mod, 5, 0.5f);
            h.sync();
            h.select (mod);
        }
        h.run (60);
        h.editor->getChainStrip().openPaletteFromAddTile();
        h.run (4);
        ok &= h.save (outDir, "06_modulation_and_palette.png");
        h.editor->getOverlay().closeNow();

        h.processor->setSlotParameter (filter, 0, 900.0f);
        h.processor->setSlotParameter (filter, 1, 0.9f);
        h.processor->setSlotParameter (filter, 2, 1000.0f);
        h.processor->setSlotParameter (filter, 3, 1.2f);
        h.sync();
        h.select (filter);
        h.run (90);
        ok &= h.save (outDir, "07_filter_inspector.png");
        player.setPlaying (false);
    }

    return ok ? 0 : 1;
}
