#include "ModuleInspector.h"

#include "BitcrusherView.h"
#include "CompressorView.h"
#include "DelayView.h"
#include "FilterView.h"
#include "ModulationView.h"
#include "ResonatorView.h"
#include "ReverbView.h"
#include "SaturationView.h"
#include "ShifterView.h"
#include "TremoloView.h"

namespace semantifx::ui
{
namespace
{
constexpr float kFullColumn = 146.0f;
constexpr float kCompactColumn = 88.0f;
constexpr float kAccessoryGap = 12.0f;
constexpr float kGroupGap = 40.0f;

const juce::StringArray& starterPrompts()
{
    static const juce::StringArray prompts { "warm tape", "telephone", "big hall", "airy vocal", "slapback echo" };
    return prompts;
}

std::unique_ptr<EffectView> makeView (UiContext& ctx, int typeIndex)
{
    switch (typeIndex)
    {
        case 0: return std::make_unique<FilterView> (ctx);
        case 1: return std::make_unique<EqView> (ctx);
        case 2: return std::make_unique<SaturationView> (ctx);
        case 3: return std::make_unique<CompressorView> (ctx);
        case 4: return std::make_unique<ModulationView> (ctx);
        case 5: return std::make_unique<DelayView> (ctx);
        case 6: return std::make_unique<ReverbView> (ctx);
        case 7: return std::make_unique<BitcrusherView> (ctx);
        case 8: return std::make_unique<TremoloView> (ctx);
        case 9: return std::make_unique<ResonatorView> (ctx);
        case 10: return std::make_unique<ShifterView> (ctx);
        default: return nullptr;
    }
}
}

ModuleInspector::ModuleInspector (UiContext& context)
    : ctx (context)
{
    setOpaque (false);

    bandShapes.onSelect = [this] (int band)
    {
        if (auto* eq = dynamic_cast<EqView*> (view.get()))
            eq->selectBand (band);
    };
    topologyPill.onChange = [this] (int i)
    {
        if (shownSlot >= 0 && ! ctx.editsLocked())
            ctx.setParamDiscrete (shownSlot, 1, SaturationView::topologyValue (i));
    };
    characterPill.onChange = [this] (int i) { applyModulationCharacter (i); };
    delayModePill.onChange = [this] (int i)
    {
        if (shownSlot >= 0 && ! ctx.editsLocked())
            ctx.setParamDiscrete (shownSlot, 2, i == 1 ? 1.0f : 0.0f);
    };
    syncPill.onChange = [this] (int i)
    {
        if (shownSlot < 0)
            return;
        ctx.delaySync[static_cast<std::size_t> (shownSlot)] = i == 1;
        if (i == 1 && ! ctx.editsLocked())
            ctx.setParamDiscrete (shownSlot, 0, DelayView::snapToDivision (ctx.paramValue (shownSlot, 0), ctx.processor.getHostBpm()));
        ctx.notifyLocalChange();
    };
    resonatorPill.onChange = [this] (int i)
    {
        if (shownSlot >= 0 && ! ctx.editsLocked() && i >= 0)
            ctx.setParamDiscrete (shownSlot, 1, ResonatorView::characterValue (i));
    };
    resonatorPill.setSegmentTooltip (0, "Harmonic string modes");
    resonatorPill.setSegmentTooltip (1, "Vocal formant modes");
    resonatorPill.setSegmentTooltip (2, "Metallic bell modes");
    syncPill.setSegmentTooltip (0, "Set the echo time in milliseconds");
    syncPill.setSegmentTooltip (1, "Lock the echo time to note lengths at the host tempo");
    for (auto* pill : { &topologyPill, &characterPill, &delayModePill, &syncPill, &resonatorPill })
    {
        pill->setFontSize (12.5f);
        addChildComponent (*pill);
    }
    addChildComponent (bandShapes);

    for (const auto& text : starterPrompts())
    {
        auto chip = std::make_unique<TextPill> (text, TextPill::Style::outline);
        chip->setFontSize (13.0f);
        chip->onClick = [this, text]
        {
            ctx.promptText = text;
            ctx.refineMode = false;
            ctx.notifyLocalChange();
            if (ctx.onFocusPrompt)
                ctx.onFocusPrompt();
        };
        addChildComponent (*chip);
        starters.push_back (std::move (chip));
    }

    ctx.addListener (this);
    syncSlot();
}

ModuleInspector::~ModuleInspector()
{
    ctx.removeListener (this);
}

int ModuleInspector::currentSlot() const noexcept
{
    const int s = ctx.state().selectedSlot;
    if (s >= 0 && ctx.isInAudible (s))
        return s;
    return -1;
}

juce::Rectangle<int> ModuleInspector::canvasBounds() const noexcept
{
    return { 0, kCanvasTop, getWidth(), kCanvasHeight };
}

juce::Rectangle<int> ModuleInspector::rowBounds() const noexcept
{
    return { 0, kRowTop, getWidth(), std::max (0, getHeight() - kRowTop) };
}

std::vector<ModuleInspector::RingItem> ModuleInspector::ringsFor (int typeIndex) const
{
    using S = RingKnob::Size;
    switch (typeIndex)
    {
        case 0: return { { 0, "Low cut", S::full }, { 1, "Low Q", S::full }, { 2, "High cut", S::full }, { 3, "High Q", S::full } };
        case 1:
        {
            const int band = shownSlot >= 0 ? std::clamp (ctx.eqSelectedBand[static_cast<std::size_t> (shownSlot)], 0, 5) : 0;
            return { { band * 3 + 1, "Freq", S::full }, { band * 3, "Gain", S::full }, { band * 3 + 2, "Q", S::full } };
        }
        case 2: return { { 0, "Drive", S::full }, { 3, "Tone", S::full }, { 6, "Mix", S::full },
                         { 2, "Bias", S::compact }, { 4, "Grit", S::compact }, { 5, "Hiss", S::compact } };
        case 3: return { { 0, "Threshold", S::full }, { 1, "Ratio", S::full }, { 4, "Knee", S::full }, { 2, "Attack", S::full },
                         { 3, "Release", S::full }, { 5, "Makeup", S::full }, { 6, "Mix", S::full } };
        case 4: return { { 0, "Delay", S::full }, { 1, "Rate", S::full }, { 2, "Depth", S::full }, { 3, "Drift", S::full },
                         { 4, "Stereo", S::full }, { 5, "Mix", S::full } };
        case 5: return { { 0, "Time", S::full }, { 1, "Feedback", S::full }, { 4, "Low cut", S::full }, { 3, "Damping", S::full },
                         { 5, "Mix", S::full } };
        case 6: return { { 2, "Decay", S::full }, { 1, "Size", S::full }, { 3, "Damping", S::full }, { 0, "Predelay", S::full },
                         { 4, "Width", S::full }, { 5, "Mix", S::full } };
        case 7: return { { 0, "Bits", S::full }, { 1, "Rate", S::full }, { 4, "Mix", S::full },
                         { 2, "Jitter", S::compact }, { 3, "Tone", S::compact } };
        case 8: return { { 0, "Rate", S::full }, { 1, "Depth", S::full }, { 2, "Shape", S::full },
                         { 3, "Stereo", S::compact }, { 4, "Skew", S::compact } };
        case 9: return { { 0, "Root", S::full }, { 2, "Decay", S::full }, { 5, "Mix", S::full },
                         { 3, "Tone", S::compact }, { 4, "Spread", S::compact } };
        case 10: return { { 0, "Shift", S::full }, { 2, "Feedback", S::full }, { 4, "Mix", S::full },
                          { 1, "Stereo", S::compact }, { 3, "Tone", S::compact } };
        default: return {};
    }
}

std::vector<juce::Component*> ModuleInspector::accessoriesFor (int typeIndex)
{
    switch (typeIndex)
    {
        case 1: return { &bandShapes };
        case 2: return { &topologyPill };
        case 4: return { &characterPill };
        case 5: return { &delayModePill, &syncPill };
        case 9: return { &resonatorPill };
        default: return {};
    }
}

void ModuleInspector::syncSlot()
{
    const int s = currentSlot();
    const int type = s >= 0 ? slots::slotAt (s).typeIndex : -1;
    if (type != viewType)
    {
        if (view != nullptr)
            removeChildComponent (view.get());
        view = type >= 0 ? makeView (ctx, type) : nullptr;
        viewType = type;
        if (view != nullptr)
        {
            addAndMakeVisible (*view);
            view->toBack();
        }
        shownSlot = -2;
    }
    if (s != shownSlot)
    {
        seedFocus (s);
        shownSlot = s;
        if (view != nullptr)
            view->setSlot (s);
        buildControls();
    }
    else if (type == 1 && s >= 0 && ctx.eqSelectedBand[static_cast<std::size_t> (s)] != builtBand)
    {
        buildControls();
    }

    for (auto& chip : starters)
        chip->setVisible (s < 0 && ! (ctx.state().selectedSlot >= 0 && ctx.state().previewActive));
    resized();
    repaint();
}

void ModuleInspector::seedFocus (int slotIndex)
{
    if (slotIndex < 0 || focusSeeded[static_cast<std::size_t> (slotIndex)])
        return;
    focusSeeded[static_cast<std::size_t> (slotIndex)] = true;
    auto& f = ctx.focusParam[static_cast<std::size_t> (slotIndex)];
    if (f != 0)
        return;
    switch (slots::slotAt (slotIndex).typeIndex)
    {
        case 1: f = std::clamp (ctx.eqSelectedBand[static_cast<std::size_t> (slotIndex)], 0, 5) * 3; break;
        case 6: f = 2; break;
        default: break;
    }
}

void ModuleInspector::buildControls()
{
    for (auto& k : rings)
        removeChildComponent (k.get());
    rings.clear();
    ringParams.clear();
    for (auto* acc : { static_cast<juce::Component*> (&bandShapes), static_cast<juce::Component*> (&topologyPill),
                       static_cast<juce::Component*> (&characterPill), static_cast<juce::Component*> (&delayModePill),
                       static_cast<juce::Component*> (&syncPill), static_cast<juce::Component*> (&resonatorPill) })
        acc->setVisible (false);

    const int s = shownSlot;
    if (s < 0)
    {
        builtBand = -1;
        return;
    }
    const int type = slots::slotAt (s).typeIndex;
    builtBand = type == 1 ? ctx.eqSelectedBand[static_cast<std::size_t> (s)] : -1;
    for (auto* acc : accessoriesFor (type))
        acc->setVisible (true);

    const auto& typeSpec = protocol::effectTypes[static_cast<std::size_t> (type)];
    for (const auto& item : ringsFor (type))
    {
        auto knob = std::make_unique<RingKnob>();
        knob->bind (&protocol::parameters[typeSpec.firstParameter + static_cast<std::size_t> (item.param)], item.label, item.size);
        knob->setOverlay (&ctx.overlay);
        const int p = item.param;
        knob->onTouched = [this, p]
        {
            if (shownSlot < 0)
                return;
            auto& f = ctx.focusParam[static_cast<std::size_t> (shownSlot)];
            if (f != p)
            {
                f = p;
                ctx.notifyLocalChange();
            }
        };
        knob->onGestureBegin = [this] { ctx.beginParamGesture(); };
        knob->onValueChange = [this, p] (float v)
        {
            if (shownSlot >= 0)
                ctx.setParam (shownSlot, p, v);
        };
        knob->onGestureEnd = [this] { ctx.endParamGesture(); };
        if (type == 5 && p == 0)
        {
            knob->setDragSnapper ([this] (float v)
            {
                if (shownSlot >= 0 && ctx.delaySync[static_cast<std::size_t> (shownSlot)])
                    return DelayView::snapToDivision (v, ctx.processor.getHostBpm());
                return v;
            });
            knob->setValueFormatter ([this] (float v)
            {
                if (shownSlot >= 0 && ctx.delaySync[static_cast<std::size_t> (shownSlot)])
                    return DelayView::divisionLabel (v, ctx.processor.getHostBpm());
                return format::ms (v);
            });
        }
        addAndMakeVisible (*knob);
        ringParams.push_back (p);
        rings.push_back (std::move (knob));
    }
    layoutControls();
    updateControls();
}

void ModuleInspector::layoutControls()
{
    const auto row = rowBounds().toFloat();
    const float cy = row.getY() + 40.0f;
    float x = kGutter;
    const float right = static_cast<float> (getWidth()) - kGutter;
    if (viewType >= 0)
    {
        bool any = false;
        for (auto* acc : accessoriesFor (viewType))
        {
            float w = 0.0f;
            if (auto* shapes = dynamic_cast<EqBandShapes*> (acc))
                w = shapes->idealWidth();
            else if (auto* pill = dynamic_cast<PillSegments*> (acc))
                w = pill->idealWidth() + 8.0f;
            acc->setBounds (juce::Rectangle<float> (x, cy - 16.0f, w, 32.0f).toNearestInt());
            x += w + kAccessoryGap;
            any = true;
        }
        if (any)
            x += kGroupGap - kAccessoryGap;
    }

    int fullCount = 0;
    int compactCount = 0;
    const auto items = ringsFor (viewType);
    for (std::size_t i = 0; i < rings.size(); ++i)
    {
        if (i < items.size() && items[i].size == RingKnob::Size::compact)
            ++compactCount;
        else
            ++fullCount;
    }
    const float available = right - x - static_cast<float> (compactCount) * kCompactColumn;
    const float column = fullCount > 0 ? std::min (kFullColumn, available / static_cast<float> (fullCount)) : kFullColumn;
    bool compactStarted = false;
    for (std::size_t i = 0; i < rings.size(); ++i)
    {
        const bool compact = i < items.size() && items[i].size == RingKnob::Size::compact;
        if (compact && ! compactStarted)
        {
            compactStarted = true;
            x += 24.0f;
        }
        const float w = compact ? kCompactColumn : column;
        const float h = compact ? 32.0f : 46.0f;
        rings[i]->setBounds (juce::Rectangle<float> (x, cy - h * 0.5f, w - 8.0f, h).toNearestInt());
        x += w;
    }
}

void ModuleInspector::updateControls()
{
    const int s = shownSlot;
    if (s < 0)
        return;
    const bool lockedNow = ctx.editsLocked();
    const int focus = ctx.focusParam[static_cast<std::size_t> (s)];
    for (std::size_t i = 0; i < rings.size(); ++i)
    {
        const int p = ringParams[i];
        auto& k = *rings[i];
        k.setValue (ctx.paramValue (s, p));
        k.setGhost (ctx.committedGhostValue (s, p));
        k.setEditLocked (lockedNow);
        k.setHot (focus == p);
    }
    const float* params = ctx.slotParams (s);
    if (params == nullptr)
        return;
    switch (viewType)
    {
        case 1:
        {
            std::array<float, 6> gains {};
            for (int b = 0; b < 6; ++b)
                gains[static_cast<std::size_t> (b)] = params[b * 3];
            bandShapes.setState (std::clamp (ctx.eqSelectedBand[static_cast<std::size_t> (s)], 0, 5), gains);
            break;
        }
        case 2:
            topologyPill.setSelected (SaturationView::topologyIndex (params[1]));
            topologyPill.setEnabled (! lockedNow);
            break;
        case 4:
            characterPill.setSelected (ModulationView::characterIndex (params));
            characterPill.setEnabled (! lockedNow);
            break;
        case 5:
            delayModePill.setSelected (params[2] >= 0.5f ? 1 : 0);
            syncPill.setSelected (ctx.delaySync[static_cast<std::size_t> (s)] ? 1 : 0);
            delayModePill.setEnabled (! lockedNow);
            syncPill.setEnabled (! lockedNow);
            break;
        case 9:
            resonatorPill.setSelected (ResonatorView::characterIndex (params[1]));
            resonatorPill.setEnabled (! lockedNow);
            break;
        default:
            break;
    }
    if (view != nullptr)
        view->setAlpha (ctx.isBypassed (s) ? 0.45f : 1.0f);
    for (auto& k : rings)
        k->setAlpha (ctx.isBypassed (s) ? 0.55f : 1.0f);
}

void ModuleInspector::applyModulationCharacter (int index)
{
    if (shownSlot < 0 || ctx.editsLocked())
        return;
    const auto preset = ModulationView::characterPreset (index);
    ctx.beginParamGesture();
    for (int p = 0; p < 4; ++p)
        ctx.setParam (shownSlot, p, preset[static_cast<std::size_t> (p)]);
    ctx.endParamGesture();
}

void ModuleInspector::uiStateChanged()
{
    syncSlot();
    updateControls();
    if (view != nullptr)
        view->refreshFromState();
}

bool ModuleInspector::cancelActiveDrag()
{
    return view != nullptr && view->cancelActiveDrag();
}

void ModuleInspector::resized()
{
    if (view != nullptr)
        view->setBounds (canvasBounds());
    layoutControls();

    const auto canvas = canvasBounds();
    const int gap = 10;
    int total = 0;
    for (auto& chip : starters)
        total += static_cast<int> (std::ceil (chip->idealWidth())) + gap;
    total -= gap;
    int x = canvas.getCentreX() - total / 2;
    const int y = canvas.getCentreY() + 30;
    for (auto& chip : starters)
    {
        const int w = static_cast<int> (std::ceil (chip->idealWidth()));
        chip->setBounds (x, y, w, 34);
        x += w + gap;
    }
}

void ModuleInspector::paint (juce::Graphics& g)
{
    if (currentSlot() >= 0)
        return;
    const auto& c = pal();
    const auto canvas = canvasBounds().toFloat();
    const float w = canvas.getWidth();

    juce::Path wave;
    const float mid = canvas.getCentreY() - 64.0f;
    for (int i = 0; i <= 200; ++i)
    {
        const float t = static_cast<float> (i) / 200.0f;
        const float env = std::sin (t * juce::MathConstants<float>::pi);
        const float y = mid + 10.0f * env * env * std::sin (t * 38.0f);
        const float x = kGutter + (w - 2.0f * kGutter) * t;
        if (i == 0)
            wave.startNewSubPath (x, y);
        else
            wave.lineTo (x, y);
    }
    g.setColour (c.outlineVariant);
    g.strokePath (wave, juce::PathStrokeType (1.4f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));

    const bool removed = ctx.state().selectedSlot >= 0 && ctx.state().previewActive && ! ctx.isInAudible (ctx.state().selectedSlot);
    const juce::String title = removed ? "This effect is removed in the suggestion" : "Describe a sound to start";
    const juce::String detail = removed ? "Accept to drop it, or cancel to keep your current chain."
                                        : "Type a prompt above, or add an effect with the plus tile below.";
    drawText (g, title, { 0.0f, canvas.getCentreY() - 34.0f, w, 30.0f }, fonts::ui (22.0f, fonts::Weight::medium), c.onSurface,
              juce::Justification::centred);
    drawText (g, detail, { 0.0f, canvas.getCentreY() - 2.0f, w, 20.0f }, fonts::ui (13.0f), c.onSurfaceVariant,
              juce::Justification::centred);
}
}
