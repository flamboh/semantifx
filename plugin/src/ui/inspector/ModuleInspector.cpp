#include "ModuleInspector.h"

#include "CompressorView.h"
#include "DelayView.h"
#include "EqView.h"
#include "FilterView.h"
#include "ModulationView.h"
#include "ReverbView.h"
#include "SaturationView.h"

namespace semantifx::ui
{
namespace
{
constexpr float kColumn = 88.0f;
constexpr float kDividerPad = 16.0f;

const juce::StringArray& shapeChips()
{
    static const juce::StringArray chips { "warm tape", "telephone", "lo-fi cassette", "big hall",
                                           "tight punchy drums", "airy vocal", "dreamy chorus", "slapback" };
    return chips;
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
        default: return nullptr;
    }
}
}

juce::Rectangle<float> EqBandSelector::chipBounds (int band) const
{
    return { static_cast<float> (band) * 48.0f, 0.0f, 44.0f, 28.0f };
}

void EqBandSelector::setSelected (int band)
{
    if (band != selected)
    {
        selected = band;
        repaint();
    }
}

void EqBandSelector::paint (juce::Graphics& g)
{
    for (int b = 0; b < 6; ++b)
    {
        const auto r = chipBounds (b).translated (0.0f, (static_cast<float> (getHeight()) - 28.0f) * 0.5f);
        const auto c = eqBandColour (b);
        const bool on = b == selected;
        if (on)
        {
            drawRaised (g, r, 6.0f, c);
        }
        else
        {
            g.setColour (c.withAlpha (0.12f));
            g.fillRoundedRectangle (r, 6.0f);
            g.setColour (c.withAlpha (0.5f));
            g.drawRoundedRectangle (r.reduced (0.5f), 6.0f, hairline (g));
        }
        const auto numFont = fonts::mono (10.0f, fonts::Weight::medium);
        const auto nameFont = fonts::ui (11.0f, fonts::Weight::semibold);
        const juce::String num (b + 1);
        const juce::String name (eqBandShortName (b));
        const float nw = fonts::textWidth (numFont, num);
        const float tw = nw + 3.0f + fonts::textWidth (nameFont, name);
        const float x0 = r.getCentreX() - tw * 0.5f;
        const auto fg = on ? colours::ink : c;
        drawText (g, num, { x0, r.getY(), nw + 1.0f, r.getHeight() }, numFont, fg.withMultipliedAlpha (0.7f));
        drawText (g, name, { x0 + nw + 3.0f, r.getY(), tw - nw, r.getHeight() }, nameFont, fg);
    }
    drawCaps (g, "Band", { 0.0f, static_cast<float> (getHeight()) * 0.5f + 18.0f, 284.0f, 14.0f },
              colours::textTertiary, juce::Justification::centred);
}

void EqBandSelector::mouseDown (const juce::MouseEvent& e)
{
    for (int b = 0; b < 6; ++b)
    {
        const auto r = chipBounds (b).translated (0.0f, (static_cast<float> (getHeight()) - 28.0f) * 0.5f);
        if (r.expanded (3.0f).contains (e.position))
        {
            setSelected (b);
            if (onSelect)
                onSelect (b);
            return;
        }
    }
}

bool EqBandSelector::keyPressed (const juce::KeyPress& key)
{
    if (key == juce::KeyPress::leftKey || key == juce::KeyPress::rightKey)
    {
        const int next = std::clamp (selected + (key == juce::KeyPress::rightKey ? 1 : -1), 0, 5);
        setSelected (next);
        if (onSelect)
            onSelect (next);
        return true;
    }
    return false;
}

ModuleInspector::ModuleInspector (UiContext& context)
    : ctx (context)
{
    setOpaque (false);
    resetKey.setStyle (RaisedKey::Style::neutral);
    resetKey.setTooltip ("Reset module to neutral (undoable)");
    resetKey.onClick = [this]
    {
        const int s = currentSlot();
        if (s < 0 || ctx.editsLocked())
            return;
        const auto slot = slots::slotAt (s);
        const auto& type = protocol::effectTypes[static_cast<std::size_t> (slot.typeIndex)];
        ctx.beginParamGesture();
        for (std::size_t p = 0; p < type.parameterCount; ++p)
            ctx.setParam (s, static_cast<int> (p), protocol::parameters[type.firstParameter + p].neutralValue);
        ctx.endParamGesture();
    };
    addAndMakeVisible (resetKey);

    menuKey.setGlyph (glyphs::dots(), true);
    menuKey.setButtonText ({});
    menuKey.setTitle ("Module actions");
    menuKey.setTooltip ("Module actions");
    menuKey.onClick = [this] { openHeaderMenu(); };
    addAndMakeVisible (menuKey);

    bandSelector.setWantsKeyboardFocus (true);
    bandSelector.setTitle ("EQ band");
    bandSelector.onSelect = [this] (int band)
    {
        const int s = currentSlot();
        if (s < 0)
            return;
        ctx.eqSelectedBand[static_cast<std::size_t> (s)] = band;
        ctx.notifyLocalChange();
    };
    addChildComponent (bandSelector);

    for (const auto& text : shapeChips())
    {
        auto chip = std::make_unique<RaisedKey> (text);
        chip->setButtonText (text);
        chip->setStyle (RaisedKey::Style::neutral);
        chip->setCornerRadius (15.0f);
        chip->setLabelFont (fonts::ui (13.0f, fonts::Weight::medium));
        chip->onClick = [this, text]
        {
            ctx.promptText = text;
            ctx.refineMode = false;
            ctx.notifyLocalChange();
            if (ctx.onFocusPrompt)
                ctx.onFocusPrompt();
        };
        addChildComponent (*chip);
        chips.push_back (std::move (chip));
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

juce::Rectangle<int> ModuleInspector::headerArea() const
{
    return { 16, 8, getWidth() - 32, 28 };
}

juce::Rectangle<int> ModuleInspector::wellArea() const
{
    return { 16, 44, getWidth() - 32, 220 };
}

juce::Rectangle<int> ModuleInspector::railArea() const
{
    return { 16, 272, getWidth() - 32, 96 };
}

std::vector<ModuleInspector::RailItem> ModuleInspector::railSpecFor (int typeIndex) const
{
    switch (typeIndex)
    {
        case 0: return { { 0, "HPF Freq" }, { 1, "HPF Q" }, { -1, {}, true }, { 2, "LPF Freq" }, { 3, "LPF Q" } };
        case 2: return { { 0, "Drive" }, { 2, "Asym" }, { -1, {}, true }, { 3, "Tone" }, { -1, {}, true },
                         { 4, "Grit" }, { 5, "Hiss" }, { 6, "Mix" } };
        case 3: return { { 0, "Thresh" }, { 1, "Ratio" }, { 4, "Knee" }, { -1, {}, true }, { 2, "Attack" },
                         { 3, "Release" }, { -1, {}, true }, { 5, "Makeup" }, { 6, "Mix" } };
        case 4: return { { 0, "Delay" }, { 1, "Rate" }, { 2, "Depth" }, { -1, {}, true }, { 3, "Drift" },
                         { 4, "Stereo" }, { 5, "Mix" } };
        case 5: return { { 0, "Time" }, { 1, "Feedback" }, { -1, {}, true }, { 2, "Ping-Pong" }, { -1, {}, true },
                         { 4, "Low Cut" }, { 3, "Damping" }, { 5, "Mix" } };
        case 6: return { { 0, "Pre-Delay" }, { 1, "Size" }, { 2, "Decay" }, { -1, {}, true }, { 3, "Damping" },
                         { 4, "Width" }, { 5, "Mix" } };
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
            addAndMakeVisible (*view);
        shownSlot = -2;
    }
    if (s != shownSlot)
    {
        shownSlot = s;
        if (view != nullptr)
            view->setSlot (s);
        railBand = -1;
        buildRail();
    }
    else if (type == 1 && s >= 0 && ctx.eqSelectedBand[static_cast<std::size_t> (s)] != railBand)
    {
        buildRail();
    }

    for (auto& chip : chips)
        chip->setVisible (s < 0);
    resetKey.setVisible (s >= 0);
    menuKey.setVisible (s >= 0);
    resized();
    repaint();
}

void ModuleInspector::buildRail()
{
    for (auto& k : knobs)
        removeChildComponent (k.get());
    knobs.clear();
    knobParams.clear();
    dividerXs.clear();

    const int s = shownSlot;
    if (s < 0)
    {
        bandSelector.setVisible (false);
        return;
    }
    const int type = slots::slotAt (s).typeIndex;
    const auto& typeSpec = protocol::effectTypes[static_cast<std::size_t> (type)];
    std::vector<RailItem> items;
    juce::Colour colour = identityFor (type).colour;

    if (type == 1)
    {
        const int band = ctx.eqSelectedBand[static_cast<std::size_t> (s)];
        railBand = band;
        bandSelector.setSelected (band);
        bandSelector.setVisible (true);
        items = { { band * 3 + 1, "Freq" }, { band * 3, "Gain" }, { band * 3 + 2, "Q" } };
        colour = eqBandColour (band);
    }
    else
    {
        bandSelector.setVisible (false);
        items = railSpecFor (type);
    }

    for (const auto& item : items)
    {
        if (item.divider)
        {
            knobParams.push_back (-1);
            knobs.push_back (nullptr);
            continue;
        }
        auto knob = std::make_unique<TactileKnob>();
        KnobBinding b;
        b.spec = &protocol::parameters[typeSpec.firstParameter + static_cast<std::size_t> (item.param)];
        b.label = item.label;
        b.colour = colour;
        knob->setBinding (b);
        knob->setOverlay (&ctx.overlay);
        const int p = item.param;
        knob->onGestureBegin = [this] { ctx.beginParamGesture(); };
        knob->onValueChange = [this, p] (float v)
        {
            if (shownSlot >= 0)
                ctx.setParam (shownSlot, p, v);
        };
        knob->onGestureEnd = [this] { ctx.endParamGesture(); };
        addAndMakeVisible (*knob);
        knobParams.push_back (p);
        knobs.push_back (std::move (knob));
    }
    layoutRail();
    updateKnobs();
}

void ModuleInspector::layoutRail()
{
    dividerXs.clear();
    const auto rail = railArea().toFloat();
    float x = rail.getX();
    if (bandSelector.isVisible())
    {
        bandSelector.setBounds (juce::Rectangle<float> (x, rail.getY() + 8.0f, 286.0f, 64.0f).toNearestInt());
        x += 286.0f + kDividerPad;
        dividerXs.push_back (x);
        x += kDividerPad;
    }
    const int count = static_cast<int> (knobs.size());
    for (int i = 0; i < count; ++i)
    {
        auto* knob = knobs[static_cast<std::size_t> (i)].get();
        if (knob == nullptr)
        {
            x += kDividerPad * 0.5f;
            dividerXs.push_back (x);
            x += kDividerPad * 0.5f;
            continue;
        }
        const bool isMix = juce::String (knob->getSpec()->name) == "mix" && i == count - 1;
        if (isMix)
        {
            const float mx = rail.getRight() - kColumn;
            dividerXs.push_back (mx - kDividerPad * 0.5f);
            knob->setBounds (juce::Rectangle<float> (mx, rail.getY(), kColumn, rail.getHeight()).toNearestInt());
            continue;
        }
        knob->setBounds (juce::Rectangle<float> (x, rail.getY(), kColumn, rail.getHeight()).toNearestInt());
        x += kColumn;
    }
}

void ModuleInspector::updateKnobs()
{
    const int s = shownSlot;
    if (s < 0)
        return;
    const bool reduced = ctx.amountReduced();
    const bool lockedNow = ctx.editsLocked();
    for (std::size_t i = 0; i < knobs.size(); ++i)
    {
        auto* knob = knobs[i].get();
        if (knob == nullptr)
            continue;
        const int p = knobParams[i];
        knob->setValues (ctx.paramValue (s, p), ctx.effectiveValue (s, p), ctx.suggestedValue (s, p),
                         reduced && knob->getSpec()->morph != protocol::MorphCurve::None);
        knob->setEditLocked (lockedNow);
    }
}

void ModuleInspector::uiStateChanged()
{
    syncSlot();
    updateKnobs();
    if (view != nullptr)
        view->refreshFromState();
}

bool ModuleInspector::cancelActiveDrag()
{
    return view != nullptr && view->cancelActiveDrag();
}

void ModuleInspector::openHeaderMenu()
{
    const int s = currentSlot();
    if (s < 0)
        return;
    const auto& items = ctx.state().audible.composition.items;
    int pos = -1;
    for (int i = 0; i < static_cast<int> (items.size()); ++i)
        if (slots::slotIndex (items[static_cast<std::size_t> (i)]) == s)
            pos = i;
    const bool lockedNow = ctx.editsLocked();
    const bool bypassed = ctx.isBypassed (s);
    auto& proc = ctx.processor;
    auto* c = &ctx;
    std::vector<MenuItem> menu;
    menu.push_back ({ "Reset to neutral", {}, [this] { resetKey.triggerClick(); }, ! lockedNow });
    menu.push_back ({ bypassed ? "Enable module" : "Bypass module", "Space", [&proc, c, s] { proc.toggleSlotBypass (s); c->refresh(); }, true });
    menu.push_back ({ juce::String::fromUTF8 ("Move left  \xe2\x86\x90"), juce::String::fromUTF8 ("\xe2\x8c\xa5\xe2\x86\x90"),
                      [&proc, c, pos] { proc.moveSlot (pos, pos - 1); c->refresh(); }, ! lockedNow && pos > 0 });
    menu.push_back ({ juce::String::fromUTF8 ("Move right  \xe2\x86\x92"), juce::String::fromUTF8 ("\xe2\x8c\xa5\xe2\x86\x92"),
                      [&proc, c, pos] { proc.moveSlot (pos, pos + 1); c->refresh(); },
                      ! lockedNow && pos >= 0 && pos < static_cast<int> (items.size()) - 1 });
    if (ctx.state().previewActive && ctx.isInCommitted (s))
        menu.push_back ({ "Revert to committed", {}, [&proc, c, s] { proc.revertSlotToCommitted (s); c->refresh(); }, true });
    menu.back().separatorAfter = true;
    menu.push_back ({ "Remove module", "Delete", [&proc, c, s] { proc.removeSlot (s); c->refresh(); }, ! lockedNow, false, false, colours::danger });
    MenuPopover::open (ctx.overlay, menuKey, std::move (menu));
}

void ModuleInspector::resized()
{
    auto header = headerArea();
    menuKey.setBounds (header.removeFromRight (32).withSizeKeepingCentre (32, 26));
    header.removeFromRight (8);
    resetKey.setBounds (header.removeFromRight (64).withSizeKeepingCentre (64, 26));
    header.removeFromRight (12);
    if (view != nullptr)
    {
        view->setBounds (wellArea());
        if (auto* acc = view->headerAccessory())
        {
            if (acc->getParentComponent() != this)
                addAndMakeVisible (acc);
            acc->setBounds (header.removeFromRight (132).withSizeKeepingCentre (132, 26));
        }
    }

    const auto well = wellArea();
    const int chipH = 30;
    const int gap = 10;
    int totalW = 0;
    for (auto& chip : chips)
        totalW += static_cast<int> (fonts::textWidth (fonts::ui (13.0f, fonts::Weight::medium), chip->getButtonText())) + 32 + gap;
    totalW -= gap;
    const int rowY = well.getCentreY() + 26;
    int x = well.getCentreX() - totalW / 2;
    for (auto& chip : chips)
    {
        const int w = static_cast<int> (fonts::textWidth (fonts::ui (13.0f, fonts::Weight::medium), chip->getButtonText())) + 32;
        chip->setBounds (x, rowY, w, chipH);
        x += w + gap;
    }
    layoutRail();
}

void ModuleInspector::paint (juce::Graphics& g)
{
    auto panel = getLocalBounds().toFloat();
    g.setColour (colours::panel);
    g.fillRoundedRectangle (panel, 12.0f);
    g.setColour (colours::lineHair);
    g.drawRoundedRectangle (panel.reduced (0.5f), 12.0f, hairline (g));

    const int s = currentSlot();
    const auto header = headerArea().toFloat();
    if (s < 0)
    {
        const auto well = wellArea().toFloat();
        drawWell (g, well, 8.0f);
        juce::Path cable;
        const float cy = well.getCentreY() - 26.0f;
        cable.startNewSubPath (well.getX() + 120.0f, cy);
        cable.cubicTo (well.getCentreX() - 160.0f, cy + 18.0f, well.getCentreX() + 160.0f, cy - 18.0f, well.getRight() - 120.0f, cy);
        g.setColour (colours::cableIdle.withAlpha (0.6f));
        g.strokePath (cable, juce::PathStrokeType (2.0f));
        for (float x : { well.getX() + 120.0f, well.getRight() - 120.0f })
        {
            g.setColour (colours::well);
            g.fillEllipse (juce::Rectangle<float> (14.0f, 14.0f).withCentre ({ x, cy }));
            g.setColour (colours::cableIdle);
            g.drawEllipse (juce::Rectangle<float> (14.0f, 14.0f).withCentre ({ x, cy }), 2.0f);
        }
        const bool removed = ctx.state().selectedSlot >= 0 && ! ctx.isInAudible (ctx.state().selectedSlot);
        drawText (g, removed ? "This module is removed in the suggestion. Accept or cancel below."
                             : "Describe a sound above, or add an effect. Start from one of these:",
                  { well.getX(), well.getCentreY() - 4.0f, well.getWidth(), 22.0f },
                  fonts::ui (13.0f), colours::textSecondary, juce::Justification::centred);
        drawCaps (g, "Inspector", header, colours::textTertiary);
        const auto rail = railArea().toFloat();
        drawText (g, "Select a module card to edit it here.", rail, fonts::ui (12.0f), colours::textTertiary,
                  juce::Justification::centred);
        return;
    }

    const int type = slots::slotAt (s).typeIndex;
    auto h = header;
    drawMonogram (g, type, h.removeFromLeft (28.0f).withSizeKeepingCentre (28.0f, 22.0f));
    h.removeFromLeft (10.0f);
    const auto name = ctx.slotDisplayName (s);
    const auto nameFont = fonts::ui (14.0f, fonts::Weight::semibold);
    const float nw = fonts::textWidth (nameFont, name);
    drawText (g, name, h.removeFromLeft (nw + 8.0f), nameFont, colours::textPrimary);
    h.removeFromLeft (2.0f);
    const auto blurb = juce::String::fromUTF8 ("\xc2\xb7 ") + identityFor (type).blurb;
    const float bw = fonts::textWidth (fonts::ui (12.0f), blurb);
    drawText (g, blurb, h.removeFromLeft (bw + 4.0f), fonts::ui (12.0f), colours::textTertiary);

    const auto diff = ctx.diffFor (s);
    if (diff == SlotDiff::changed || diff == SlotDiff::added)
    {
        const juce::String badge = diff == SlotDiff::added ? "NEW" : juce::String::fromUTF8 ("\xce\x94 changed by suggestion");
        const auto f = fonts::ui (11.0f, fonts::Weight::semibold);
        auto b = juce::Rectangle<float> (fonts::textWidth (f, badge) + 16.0f, 20.0f)
                     .withPosition (h.getX() + 16.0f, header.getCentreY() - 10.0f);
        g.setColour (colours::lilac.withAlpha (0.18f));
        g.fillRoundedRectangle (b, 10.0f);
        drawText (g, badge, b, f, colours::lilac, juce::Justification::centred);
    }
    if (ctx.isBypassed (s))
    {
        const auto f = fonts::ui (11.0f, fonts::Weight::semibold);
        auto b = juce::Rectangle<float> (74.0f, 20.0f).withPosition (header.getRight() - 300.0f, header.getCentreY() - 10.0f);
        g.setColour (colours::warn.withAlpha (0.14f));
        g.fillRoundedRectangle (b, 10.0f);
        drawText (g, "BYPASSED", b, f, colours::warn, juce::Justification::centred);
    }

    g.setColour (colours::lineHair);
    const auto rail = railArea().toFloat();
    for (const float x : dividerXs)
        g.fillRect (juce::Rectangle<float> (snapToPixel (g, x), rail.getY() + 10.0f, hairline (g), rail.getHeight() - 20.0f));
}
}
