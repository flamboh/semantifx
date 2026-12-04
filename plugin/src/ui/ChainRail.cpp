#include "ChainRail.h"

#include <cmath>

namespace semantifx::ui
{
namespace
{
constexpr float kMeterWidth = 8.0f;
constexpr float kMeterInset = 26.0f;
constexpr float kRadius = 14.0f;
constexpr float kDragThreshold = 4.0f;
constexpr float kClipDb = -0.3f;

float meterNorm (float db) noexcept
{
    return std::clamp ((db + 60.0f) / 60.0f, 0.0f, 1.0f);
}

juce::String meterText (float db)
{
    if (db <= -119.0f)
        return juce::String::fromUTF8 ("\xe2\x88\x92\xe2\x88\x9e");
    return format::db (db, false, 1);
}
}

ChainRail::ChainRail (UiContext& context)
    : ctx (context)
{
    setOpaque (false);
    setWantsKeyboardFocus (true);
    setMouseClickGrabsKeyboardFocus (true);
    setTitle ("Effect chain");
    ctx.addListener (this);
    ctx.clock.add (this);
    rebuild();
}

ChainRail::~ChainRail()
{
    ctx.clock.remove (this);
    ctx.removeListener (this);
}

void ChainRail::uiStateChanged()
{
    if (! dragging)
        rebuild();
    repaint();
}

void ChainRail::animationTick (double dtSeconds, bool liveFrame)
{
    if (! liveFrame)
        return;
    updateMeters (dtSeconds);
    repaint();
}

void ChainRail::updateMeters (double dt)
{
    const auto m = ctx.processor.getAudioTelemetry().getMeters();
    const float fall = static_cast<float> (std::clamp (dt, 0.0, 0.25) * 3.0);
    auto apply = [fall] (MeterState& s, const std::array<float, 2>& peak, const std::array<bool, 2>& clipped)
    {
        for (std::size_t ch = 0; ch < 2; ++ch)
        {
            const float target = meterNorm (peak[ch]);
            s.level[ch] = target >= s.level[ch] ? target : std::max (target, s.level[ch] - fall);
            s.peakDb[ch] = peak[ch];
            s.clip[ch] = clipped[ch] || peak[ch] >= kClipDb;
        }
    };
    apply (inMeter, m.inputPeakDb, m.inputClipped);
    apply (outMeter, m.outputPeakDb, m.outputClipped);
}

void ChainRail::rebuild()
{
    tiles.clear();
    const auto& items = ctx.state().audible.composition.items;
    for (std::size_t i = 0; i < items.size(); ++i)
    {
        Tile t;
        t.slot = slots::slotIndex (items[i]);
        t.chainIndex = static_cast<int> (i);
        tiles.push_back (t);
    }
    layoutTiles();
}

void ChainRail::resized()
{
    layoutTiles();
}

void ChainRail::layoutTiles()
{
    const float w = static_cast<float> (getWidth());
    const float left = kGutter + kMeterInset;
    const float right = w - kGutter - kMeterInset;
    const float area = std::max (0.0f, right - left);
    const int n = static_cast<int> (tiles.size());
    showAdd = n < slots::kMaxChainLength;

    density = n <= 6 ? Density::normal : (n <= 10 ? Density::compact : Density::mini);
    gap = density == Density::normal ? 10.0f : (density == Density::compact ? 8.0f : 6.0f);
    const float addW = density == Density::normal ? 52.0f : (density == Density::compact ? 44.0f : 36.0f);
    const float addSpace = showAdd ? addW + (n > 0 ? gap : 0.0f) : 0.0f;
    tileWidth = n > 0 ? std::min (184.0f, (area - addSpace - gap * static_cast<float> (n - 1)) / static_cast<float> (n)) : 0.0f;
    if (density == Density::normal && tileWidth < 118.0f)
        density = Density::compact;
    if (density == Density::compact && tileWidth < 74.0f)
        density = Density::mini;

    float x = left;
    for (auto& t : tiles)
    {
        t.bounds = { x, kTileTop, tileWidth, kTileHeight };
        x += tileWidth + gap;
    }
    if (n == 0)
        x = left;
    addBounds = showAdd ? juce::Rectangle<float> (x, kTileTop, addW, kTileHeight) : juce::Rectangle<float>();
}

juce::Rectangle<float> ChainRail::meterBounds (bool input) const
{
    const float x = input ? kGutter : static_cast<float> (getWidth()) - kGutter - kMeterWidth;
    return { x, kTileTop, kMeterWidth, kTileHeight };
}

juce::Rectangle<float> ChainRail::powerBounds (const Tile& t) const
{
    const float s = 18.0f;
    if (density == Density::mini)
        return { t.bounds.getRight() - s - 1.0f, t.bounds.getY() + 2.0f, s, s };
    return { t.bounds.getRight() - s - 5.0f, t.bounds.getY() + 6.0f, s, s };
}

juce::Rectangle<float> ChainRail::removeBounds (const Tile& t) const
{
    const float s = 20.0f;
    if (density == Density::mini)
        return { t.bounds.getX() + 1.0f, t.bounds.getY() + 2.0f, s, s };
    return { t.bounds.getRight() - s - 4.0f, t.bounds.getBottom() - s - 5.0f, s, s };
}

juce::Rectangle<float> ChainRail::tileBoundsForSlot (int slotIndex) const
{
    for (const auto& t : tiles)
        if (t.slot == slotIndex)
            return t.bounds;
    return {};
}

ChainRail::Hit ChainRail::findTarget (juce::Point<float> p) const
{
    for (int i = 0; i < static_cast<int> (tiles.size()); ++i)
    {
        const auto& t = tiles[static_cast<std::size_t> (i)];
        if (! t.bounds.contains (p))
            continue;
        if (powerBounds (t).contains (p))
            return { Target::power, i };
        if (hover.tile == i && removeBounds (t).contains (p) && ! ctx.editsLocked())
            return { Target::remove, i };
        return { Target::tile, i };
    }
    if (showAdd && addBounds.contains (p))
        return { Target::add, -1 };
    if (meterBounds (true).expanded (4.0f, 0.0f).contains (p))
        return { Target::meterIn, -1 };
    if (meterBounds (false).expanded (4.0f, 0.0f).contains (p))
        return { Target::meterOut, -1 };
    return {};
}

float ChainRail::gapX (int gapIndex) const
{
    if (tiles.empty())
        return kGutter + kMeterInset;
    if (gapIndex <= 0)
        return tiles.front().bounds.getX() - gap * 0.5f;
    if (gapIndex >= static_cast<int> (tiles.size()))
        return tiles.back().bounds.getRight() + gap * 0.5f;
    return tiles[static_cast<std::size_t> (gapIndex)].bounds.getX() - gap * 0.5f;
}

int ChainRail::insertionGapFor (float centreX) const
{
    const int n = static_cast<int> (tiles.size());
    for (int i = 0; i < n; ++i)
        if (centreX < tiles[static_cast<std::size_t> (i)].bounds.getCentreX())
            return i;
    return n;
}

juce::String ChainRail::summaryFor (int slot) const
{
    const float* p = ctx.slotParams (slot);
    if (p == nullptr)
        return {};
    switch (slots::slotAt (slot).typeIndex)
    {
        case 0: return format::hz (p[0] > 22.0f || p[2] > 19000.0f ? p[0] : p[2]);
        case 1:
        {
            int best = 0;
            for (int b = 1; b < 6; ++b)
                if (std::abs (p[b * 3]) > std::abs (p[best * 3]))
                    best = b;
            if (std::abs (p[best * 3]) < 0.05f)
                return "Flat";
            return format::db (p[best * 3], true, 1);
        }
        case 2: return format::db (p[0], false, 0);
        case 3:
        {
            const float gr = std::abs (ctx.processor.getCompressorGainReductionDb (slot));
            if (ctx.isInAudible (slot) && ! ctx.isBypassed (slot) && gr > 0.05f)
                return format::db (-gr, false, 1);
            return format::db (p[0], false, 0);
        }
        case 4: return format::hz (p[1]);
        case 5: return format::ms (p[0]);
        case 6: return format::seconds (p[2]);
        default: return {};
    }
}

void ChainRail::paint (juce::Graphics& g)
{
    const auto& c = pal();
    const float midY = kTileTop + kTileHeight * 0.5f;
    drawHLine (g, midY, kGutter + kMeterWidth, static_cast<float> (getWidth()) - kGutter - kMeterWidth, c.outlineVariant);

    paintMeter (g, true, inMeter);
    paintMeter (g, false, outMeter);

    int heldIndex = -1;
    if (dragging && pressedTile >= 0)
        heldIndex = pressedTile;

    for (int i = 0; i < static_cast<int> (tiles.size()); ++i)
    {
        const auto& t = tiles[static_cast<std::size_t> (i)];
        if (i == heldIndex)
        {
            g.setColour (c.surface);
            g.fillRoundedRectangle (t.bounds, kRadius);
            juce::Path outline;
            outline.addRoundedRectangle (t.bounds.reduced (0.75f), kRadius);
            g.setColour (c.outlineVariant);
            drawDashedPath (g, outline, 1.5f, 4.0f, 3.0f);
            continue;
        }
        paintTile (g, t, t.bounds, false);
    }

    if (showAdd)
    {
        const bool hot = hover.target == Target::add && ! ctx.editsLocked();
        g.setColour (hot ? c.surfaceContainer : c.surfaceContainerLow);
        g.fillRoundedRectangle (addBounds, kRadius);
        juce::Path outline;
        outline.addRoundedRectangle (addBounds.reduced (0.75f), kRadius);
        g.setColour (c.outlineVariant);
        drawDashedPath (g, outline, 1.5f, 4.0f, 3.0f);
        const auto fg = ctx.editsLocked() ? c.outline.withAlpha (0.6f) : (hot ? c.onSurface : c.onSurfaceVariant);
        drawGlyph (g, glyphs::plus(), addBounds.withSizeKeepingCentre (18.0f, 18.0f), fg, 1.5f);
    }

    if (dragging && heldIndex >= 0)
    {
        if (dropGap >= 0)
        {
            const float x = gapX (dropGap);
            g.setColour (c.primary);
            g.fillRoundedRectangle (juce::Rectangle<float> (x - 1.0f, kTileTop - 4.0f, 2.0f, kTileHeight + 8.0f), 1.0f);
        }
        const auto& t = tiles[static_cast<std::size_t> (heldIndex)];
        auto lifted = t.bounds.withX (dragX - grabOffset).translated (0.0f, -6.0f);
        juce::DropShadow (c.shadow.withAlpha (currentThemeMode() == ThemeMode::Dark ? 0.55f : 0.22f), 18, { 0, 8 })
            .drawForRectangle (g, lifted.toNearestInt());
        paintTile (g, t, lifted, true);
    }

    if (hasKeyboardFocus (false))
    {
        const int sel = ctx.state().selectedSlot;
        const auto r = tileBoundsForSlot (sel);
        if (! r.isEmpty())
            drawFocusRing (g, r, kRadius);
    }
}

void ChainRail::paintTile (juce::Graphics& g, const Tile& t, juce::Rectangle<float> r, bool lifted)
{
    const auto& c = pal();
    const int typeIndex = slots::slotAt (t.slot).typeIndex;
    const bool selected = ctx.state().selectedSlot == t.slot;
    const bool bypassed = ctx.isBypassed (t.slot);
    const int index = static_cast<int> (&t - tiles.data());
    const bool hovered = hover.tile == index && ! dragging;
    const auto diff = ctx.diffFor (t.slot);

    juce::Colour bg = selected ? c.primaryContainer : (lifted ? c.surfaceContainerHigh : c.surfaceContainer);
    juce::Colour ink = selected ? c.onPrimaryContainer : c.onSurface;
    juce::Colour dim = selected ? c.onPrimaryContainer.withAlpha (0.82f) : c.onSurfaceVariant;
    if (bypassed)
    {
        ink = ink.withMultipliedAlpha (0.5f);
        dim = dim.withMultipliedAlpha (0.5f);
    }

    g.setColour (bg);
    g.fillRoundedRectangle (r, kRadius);
    if (hovered && ! selected)
    {
        g.setColour (c.onSurface.withAlpha (0.04f));
        g.fillRoundedRectangle (r, kRadius);
    }
    if (lifted)
    {
        g.setColour (c.onSurface.withAlpha (0.22f));
        g.drawRoundedRectangle (r.reduced (0.5f), kRadius, 1.0f);
    }
    else if (diff == SlotDiff::added || diff == SlotDiff::changed)
    {
        g.setColour (c.tertiary.withAlpha (selected ? 0.9f : 0.7f));
        if (diff == SlotDiff::added)
        {
            juce::Path outline;
            outline.addRoundedRectangle (r.reduced (0.75f), kRadius);
            drawDashedPath (g, outline, 1.5f, 4.0f, 3.0f);
        }
        else
        {
            g.drawRoundedRectangle (r.reduced (0.75f), kRadius, 1.5f);
        }
    }

    const auto name = ctx.slotShortName (t.slot);
    const auto value = summaryFor (t.slot);
    const auto power = powerBounds (Tile { t.slot, t.chainIndex, false, r });
    const bool powerHot = hover.target == Target::power && hover.tile == index && ! lifted;
    const float dotSize = density == Density::mini ? 5.0f : 6.0f;
    const auto dot = juce::Rectangle<float> (dotSize, dotSize).withCentre (power.getCentre());
    if (powerHot)
    {
        g.setColour ((selected ? c.onPrimaryContainer : c.onSurface).withAlpha (0.1f));
        g.fillEllipse (power);
    }
    if (bypassed)
    {
        g.setColour (selected ? c.onPrimaryContainer.withAlpha (0.7f) : c.outline);
        g.drawEllipse (dot.reduced (0.5f), 1.2f);
    }
    else
    {
        g.setColour (selected ? c.primary : c.onSurfaceVariant);
        if (selected && currentThemeMode() == ThemeMode::Light)
            g.setColour (c.primary);
        g.fillEllipse (dot);
    }

    if (density == Density::mini)
    {
        auto iconBox = juce::Rectangle<float> (16.0f, 16.0f).withCentre ({ r.getCentreX(), r.getY() + 19.0f });
        drawGlyph (g, glyphs::effect (typeIndex), iconBox, selected ? ink : dim, 1.4f);
        drawText (g, value, { r.getX() + 2.0f, r.getY() + 31.0f, r.getWidth() - 4.0f, 16.0f },
                  fonts::ui (10.5f, fonts::Weight::medium), selected ? ink : dim, juce::Justification::centred);
    }
    else
    {
        const bool normal = density == Density::normal;
        float x = r.getX() + (normal ? 10.0f : 10.0f);
        if (normal)
        {
            drawGlyph (g, glyphs::grip(), { x - 2.0f, r.getCentreY() - 8.0f, 16.0f, 16.0f },
                       lifted ? ink : (selected ? ink.withAlpha (0.55f) : c.outline), 1.0f, true);
            x += 19.0f;
        }
        drawGlyph (g, glyphs::effect (typeIndex), { x, r.getCentreY() - 8.0f, 16.0f, 16.0f }, selected ? ink : dim, 1.4f);
        x += normal ? 27.0f : 24.0f;
        const float textRight = power.getX() - 2.0f;
        const auto nameFont = fonts::ui (normal ? 13.0f : 12.5f, fonts::Weight::medium);
        const auto valueFont = fonts::ui (normal ? 12.0f : 11.5f);
        drawText (g, name, { x, r.getCentreY() - 18.0f, textRight - x, 17.0f }, nameFont, ink);
        const bool showRemove = hovered && ! ctx.editsLocked() && ! lifted;
        const float valueRight = showRemove ? removeBounds (Tile { t.slot, t.chainIndex, false, r }).getX() - 2.0f
                                            : r.getRight() - 10.0f;
        drawText (g, value, { x, r.getCentreY() + 2.0f, valueRight - x, 16.0f }, valueFont, selected ? ink : dim);
    }

    if (hovered && ! ctx.editsLocked() && ! lifted)
    {
        const auto rb = removeBounds (Tile { t.slot, t.chainIndex, false, r });
        const bool hot = hover.target == Target::remove;
        if (hot)
        {
            g.setColour ((selected ? c.onPrimaryContainer : c.danger).withAlpha (0.14f));
            g.fillEllipse (rb);
        }
        drawGlyph (g, glyphs::close(), rb.withSizeKeepingCentre (11.0f, 11.0f),
                   hot ? (selected ? ink : c.danger) : dim, 1.6f);
    }
}

void ChainRail::paintMeter (juce::Graphics& g, bool input, const MeterState& m)
{
    const auto& c = pal();
    const auto r = meterBounds (input);
    g.setColour (c.surface);
    g.fillRect (r.expanded (2.0f, 0.0f));
    const float barW = (r.getWidth() - 2.0f) * 0.5f;
    for (std::size_t ch = 0; ch < 2; ++ch)
    {
        const auto bar = juce::Rectangle<float> (r.getX() + static_cast<float> (ch) * (barW + 2.0f), r.getY(), barW, r.getHeight());
        g.setColour (c.surfaceContainerHighest);
        g.fillRoundedRectangle (bar, 1.0f);
        const float h = bar.getHeight() * m.level[ch];
        if (h > 0.5f)
        {
            g.setColour (m.clip[ch] ? c.danger : c.tertiary);
            g.fillRoundedRectangle (bar.withTop (bar.getBottom() - h), 1.0f);
        }
    }
}

void ChainRail::mouseMove (const juce::MouseEvent& e)
{
    auto h = findTarget (e.position);
    if (h.target == Target::none || h.tile != hover.tile || h.target != hover.target)
    {
        if (h.tile != hover.tile)
        {
            hover = { Target::none, h.tile };
            h = findTarget (e.position);
        }
        hover = h;
        setMouseCursor (h.target == Target::tile && ! ctx.editsLocked() ? juce::MouseCursor::DraggingHandCursor
                                                                         : juce::MouseCursor::NormalCursor);
        repaint();
    }
}

void ChainRail::mouseExit (const juce::MouseEvent&)
{
    if (dragging)
        return;
    hover = {};
    setMouseCursor (juce::MouseCursor::NormalCursor);
    repaint();
}

void ChainRail::mouseDown (const juce::MouseEvent& e)
{
    const auto h = findTarget (e.position);
    pressedTarget = h.target;
    pressedTile = h.tile;
    dragging = false;
    dropGap = -1;
    if (h.target == Target::tile)
    {
        const auto& t = tiles[static_cast<std::size_t> (h.tile)];
        grabOffset = e.position.x - t.bounds.getX();
        dragX = e.position.x;
        if (e.mods.isPopupMenu())
        {
            openTileMenu (t.slot);
            pressedTarget = Target::none;
            return;
        }
        ctx.selectSlot (t.slot);
    }
    else if (h.target == Target::meterIn || h.target == Target::meterOut)
    {
        ctx.processor.getAudioTelemetry().clearClips();
    }
}

void ChainRail::mouseDrag (const juce::MouseEvent& e)
{
    if (pressedTarget != Target::tile || pressedTile < 0 || ctx.editsLocked())
        return;
    if (! dragging && static_cast<float> (e.getDistanceFromDragStart()) < kDragThreshold)
        return;
    dragging = true;
    const float left = kGutter + kMeterInset;
    const float right = static_cast<float> (getWidth()) - kGutter - kMeterInset;
    dragX = std::clamp (e.position.x, left + grabOffset, right - tileWidth + grabOffset);
    const float centre = dragX - grabOffset + tileWidth * 0.5f;
    const int g = insertionGapFor (centre);
    dropGap = (g == pressedTile || g == pressedTile + 1) ? -1 : g;
    setMouseCursor (juce::MouseCursor::DraggingHandCursor);
    repaint();
}

void ChainRail::mouseUp (const juce::MouseEvent& e)
{
    const auto target = pressedTarget;
    const int tileIndex = pressedTile;
    pressedTarget = Target::none;
    pressedTile = -1;

    if (dragging)
    {
        dragging = false;
        const int gIndex = dropGap;
        dropGap = -1;
        if (gIndex >= 0 && tileIndex >= 0)
        {
            const int to = gIndex > tileIndex ? gIndex - 1 : gIndex;
            ctx.reorderChain (tileIndex, to);
        }
        rebuild();
        repaint();
        return;
    }

    const auto h = findTarget (e.position);
    if (h.target != target || h.tile != tileIndex)
        return;
    switch (target)
    {
        case Target::power:
            ctx.toggleBypass (tiles[static_cast<std::size_t> (tileIndex)].slot);
            break;
        case Target::remove:
            ctx.removeEffect (tiles[static_cast<std::size_t> (tileIndex)].slot);
            hover = {};
            break;
        case Target::add:
            if (! ctx.editsLocked())
                openAddPalette (-1);
            break;
        case Target::tile:
        case Target::meterIn:
        case Target::meterOut:
        case Target::none:
            break;
    }
}

bool ChainRail::cancelDrag()
{
    if (! dragging)
        return false;
    dragging = false;
    pressedTarget = Target::none;
    pressedTile = -1;
    dropGap = -1;
    repaint();
    return true;
}

void ChainRail::simulateDragForTesting (int fromIndex, float pointerX)
{
    if (fromIndex < 0 || fromIndex >= static_cast<int> (tiles.size()))
        return;
    pressedTarget = Target::tile;
    pressedTile = fromIndex;
    grabOffset = tileWidth * 0.5f;
    dragging = true;
    dragX = pointerX;
    const int g = insertionGapFor (pointerX);
    dropGap = (g == fromIndex || g == fromIndex + 1) ? -1 : g;
    repaint();
}

void ChainRail::openAddPalette (int insertIndex)
{
    std::vector<MenuItem> items;
    auto* c = &ctx;
    for (int type = 0; type < static_cast<int> (protocol::kEffectTypeCount); ++type)
    {
        MenuItem item;
        item.text = identityFor (type).name;
        item.detail = identityFor (type).blurb;
        item.icon = type;
        item.enabled = ctx.canAddType (type);
        item.action = [c, type, insertIndex] { c->addEffect (type, insertIndex); };
        items.push_back (std::move (item));
    }
    auto anchor = showAdd ? addBounds : (tiles.empty() ? getLocalBounds().toFloat() : tiles.back().bounds);
    const auto inOverlay = boundsInOverlay (ctx.overlay, *this);
    MenuPopover::openAt (ctx.overlay, anchor.toNearestInt().translated (inOverlay.getX(), inOverlay.getY()), std::move (items),
                         PopoverOverlay::Placement::above);
}

void ChainRail::openTileMenu (int slotIndex)
{
    const int pos = ctx.chainPosition (slotIndex);
    if (pos < 0)
        return;
    const int n = static_cast<int> (tiles.size());
    const bool locked = ctx.editsLocked();
    auto* c = &ctx;
    juce::Component::SafePointer<ChainRail> self (this);
    std::vector<MenuItem> items;
    items.push_back ({ ctx.isBypassed (slotIndex) ? "Turn on" : "Bypass", "Space", [c, slotIndex] { c->toggleBypass (slotIndex); } });
    items.push_back ({ "Reset to neutral", {}, [c, slotIndex] { c->resetSlot (slotIndex); }, ! locked });
    items.push_back ({ "Move left", {}, [c, pos] { c->reorderChain (pos, pos - 1); }, ! locked && pos > 0 });
    items.push_back ({ "Move right", {}, [c, pos] { c->reorderChain (pos, pos + 1); }, ! locked && pos < n - 1 });
    if (ctx.state().previewActive && ctx.isInCommitted (slotIndex))
        items.push_back ({ "Revert to committed", {}, [c, slotIndex] { c->processor.revertSlotToCommitted (slotIndex); c->refresh (true); } });
    items.push_back ({ "Add effect after", {}, [self, pos]
                       {
                           if (self != nullptr)
                               juce::MessageManager::callAsync ([self, pos]
                                                                {
                                                                    if (self != nullptr)
                                                                        self->openAddPalette (pos + 1);
                                                                });
                       },
                       ! locked && n < slots::kMaxChainLength });
    items.back().separatorAfter = true;
    MenuItem remove { "Remove", "Delete", [c, slotIndex] { c->removeEffect (slotIndex); }, ! locked };
    remove.destructive = true;
    items.push_back (std::move (remove));
    const auto r = tileBoundsForSlot (slotIndex);
    const auto inOverlay = boundsInOverlay (ctx.overlay, *this);
    MenuPopover::openAt (ctx.overlay, r.toNearestInt().translated (inOverlay.getX(), inOverlay.getY()), std::move (items),
                         PopoverOverlay::Placement::above);
}

bool ChainRail::keyPressed (const juce::KeyPress& key)
{
    const int sel = ctx.state().selectedSlot;
    const int pos = ctx.chainPosition (sel);
    const int n = static_cast<int> (tiles.size());
    const auto mods = key.getModifiers();
    if (key == juce::KeyPress::leftKey || key == juce::KeyPress::rightKey)
    {
        const int dir = key == juce::KeyPress::rightKey ? 1 : -1;
        if (n == 0)
            return true;
        if (mods.isAltDown() && pos >= 0)
        {
            ctx.reorderChain (pos, std::clamp (pos + dir, 0, n - 1));
            return true;
        }
        const int next = std::clamp (pos < 0 ? 0 : pos + dir, 0, n - 1);
        ctx.selectSlot (tiles[static_cast<std::size_t> (next)].slot);
        return true;
    }
    if (pos >= 0 && key == juce::KeyPress::spaceKey)
    {
        ctx.toggleBypass (sel);
        return true;
    }
    if (pos >= 0 && (key == juce::KeyPress::deleteKey || key == juce::KeyPress::backspaceKey))
    {
        ctx.removeEffect (sel);
        return true;
    }
    return false;
}

juce::String ChainRail::getTooltip()
{
    const auto h = findTarget (getMouseXYRelative().toFloat());
    switch (h.target)
    {
        case Target::tile:
        {
            const int slot = tiles[static_cast<std::size_t> (h.tile)].slot;
            juce::String tip = ctx.slotDisplayName (slot) + ", " + summaryFor (slot);
            if (ctx.isBypassed (slot))
                tip << ", bypassed";
            return tip + ". Drag to reorder, right-click for more.";
        }
        case Target::power: return "Bypass or turn on";
        case Target::remove: return "Remove effect";
        case Target::add: return ctx.editsLocked() ? "Wait for the suggestion to finish" : "Add effect";
        case Target::meterIn:
            return "Input peak " + meterText (std::max (inMeter.peakDb[0], inMeter.peakDb[1])) + ". Click to clear clip.";
        case Target::meterOut:
            return "Output peak " + meterText (std::max (outMeter.peakDb[0], outMeter.peakDb[1])) + ". Click to clear clip.";
        case Target::none: break;
    }
    return {};
}
}
