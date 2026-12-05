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

constexpr float kMinTileWidth = 100.0f;
constexpr float kMaxTileWidth = 184.0f;
constexpr float kEdgeFade = 40.0f;
constexpr float kAutoScrollZone = 44.0f;
constexpr float kAutoScrollMaxSpeed = 720.0f;

juce::Font tileNameFont (bool normal)
{
    return fonts::ui (normal ? 13.0f : 12.5f, fonts::Weight::medium);
}

class AddEffectPopover final : public juce::Component,
                               public juce::TooltipClient
{
public:
    static constexpr int kWidth = 320;
    static constexpr float kLabelH = 26.0f;
    static constexpr float kCellH = 34.0f;
    static constexpr float kCellGap = 4.0f;
    static constexpr float kSectionGap = 10.0f;

    AddEffectPopover (UiContext& context, int insert) : ctx (context), insertIndex (insert)
    {
        setWantsKeyboardFocus (true);
        setTitle ("Add effect");
        for (int type = 0; type < static_cast<int> (protocol::kEffectTypeCount); ++type)
            cells.push_back ({ type, {} });
        layoutCells();
        setSize (kWidth, static_cast<int> (std::ceil (contentHeight)));
    }

    void paint (juce::Graphics& g) override
    {
        const auto& c = pal();
        const auto labelFont = fonts::ui (12.0f, fonts::Weight::medium);
        drawText (g, "Studio", studioLabel, labelFont, c.onSurfaceVariant);
        drawText (g, "Creative", creativeLabel, labelFont, c.onSurfaceVariant);
        drawHLine (g, creativeLabel.getY() - kSectionGap * 0.5f, 0.0f, static_cast<float> (getWidth()), c.outlineVariant);
        for (int i = 0; i < static_cast<int> (cells.size()); ++i)
        {
            const auto& cell = cells[static_cast<std::size_t> (i)];
            const bool enabled = ctx.canAddType (cell.type);
            const bool hot = enabled && i == hovered;
            if (hot)
            {
                g.setColour (c.onSurface.withAlpha (0.08f));
                g.fillRoundedRectangle (cell.bounds, 12.0f);
            }
            if (i == focused && hasKeyboardFocus (false))
                drawFocusRing (g, cell.bounds.reduced (2.0f), 10.0f);
            const auto ink = enabled ? c.onSurface : c.onSurface.withAlpha (0.38f);
            const auto iconInk = enabled ? (hot ? c.onSurface : c.onSurfaceVariant) : c.onSurfaceVariant.withAlpha (0.38f);
            drawGlyph (g, glyphs::effect (cell.type), { cell.bounds.getX() + 12.0f, cell.bounds.getCentreY() - 8.0f, 16.0f, 16.0f },
                       iconInk, 1.4f);
            drawText (g, identityFor (cell.type).name, cell.bounds.withTrimmedLeft (38.0f).withTrimmedRight (8.0f),
                      fonts::ui (13.0f, fonts::Weight::medium), ink);
        }
    }

    void mouseMove (const juce::MouseEvent& e) override
    {
        const int i = cellAt (e.position);
        if (i != hovered)
        {
            hovered = i;
            setMouseCursor (i >= 0 && ctx.canAddType (cells[static_cast<std::size_t> (i)].type)
                                ? juce::MouseCursor::PointingHandCursor
                                : juce::MouseCursor::NormalCursor);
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
        trigger (cellAt (e.position));
    }

    bool keyPressed (const juce::KeyPress& key) override
    {
        const int n = static_cast<int> (cells.size());
        int next = focused < 0 ? 0 : focused;
        if (key == juce::KeyPress::rightKey)
            next = std::min (n - 1, next + 1);
        else if (key == juce::KeyPress::leftKey)
            next = std::max (0, next - 1);
        else if (key == juce::KeyPress::downKey)
            next = std::min (n - 1, next + 2);
        else if (key == juce::KeyPress::upKey)
            next = std::max (0, next - 2);
        else if (key == juce::KeyPress::returnKey || key == juce::KeyPress::spaceKey)
        {
            trigger (focused);
            return true;
        }
        else
            return false;
        focused = next;
        repaint();
        return true;
    }

    juce::String getTooltip() override
    {
        const int i = cellAt (getMouseXYRelative().toFloat());
        if (i < 0)
            return {};
        const int type = cells[static_cast<std::size_t> (i)].type;
        if (! ctx.canAddType (type))
            return juce::String ("Two ") + juce::String (identityFor (type).name).toLowerCase() + " effects are already in the chain";
        return identityFor (type).blurb;
    }

private:
    struct Cell
    {
        int type;
        juce::Rectangle<float> bounds;
    };

    void layoutCells()
    {
        const float w = static_cast<float> (kWidth);
        const float colW = (w - kCellGap) * 0.5f;
        float y = 0.0f;
        studioLabel = { 10.0f, y, w - 20.0f, kLabelH };
        y += kLabelH;
        auto place = [&] (int first, int count)
        {
            for (int k = 0; k < count; ++k)
            {
                const int col = k % 2;
                const int row = k / 2;
                cells[static_cast<std::size_t> (first + k)].bounds
                    = { static_cast<float> (col) * (colW + kCellGap), y + static_cast<float> (row) * (kCellH + kCellGap), colW, kCellH };
            }
            const int rows = (count + 1) / 2;
            y += static_cast<float> (rows) * kCellH + static_cast<float> (rows - 1) * kCellGap;
        };
        place (0, 7);
        y += kSectionGap + 2.0f;
        creativeLabel = { 10.0f, y, w - 20.0f, kLabelH };
        y += kLabelH;
        place (7, static_cast<int> (protocol::kEffectTypeCount) - 7);
        contentHeight = y + 2.0f;
    }

    int cellAt (juce::Point<float> p) const
    {
        for (int i = 0; i < static_cast<int> (cells.size()); ++i)
            if (cells[static_cast<std::size_t> (i)].bounds.contains (p))
                return i;
        return -1;
    }

    void trigger (int index)
    {
        if (index < 0 || index >= static_cast<int> (cells.size()))
            return;
        const int type = cells[static_cast<std::size_t> (index)].type;
        if (! ctx.canAddType (type) || ctx.editsLocked())
            return;
        auto* c = &ctx;
        const int insert = insertIndex;
        c->overlay.dismiss();
        c->addEffect (type, insert);
    }

    UiContext& ctx;
    int insertIndex { -1 };
    std::vector<Cell> cells;
    juce::Rectangle<float> studioLabel;
    juce::Rectangle<float> creativeLabel;
    float contentHeight { 0.0f };
    int hovered { -1 };
    int focused { -1 };
};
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
    const int sel = ctx.state().selectedSlot;
    if (sel != revealedSlot)
    {
        revealedSlot = sel;
        revealSlot (sel, ctx.reducedMotion);
    }
    repaint();
}

void ChainRail::animationTick (double dtSeconds, bool liveFrame)
{
    const float dt = static_cast<float> (std::clamp (dtSeconds, 0.0, 0.1));
    bool moved = false;
    if (dragging && std::abs (autoScrollSpeed) > 0.0f)
        setScrollTarget (scrollTarget + autoScrollSpeed * dt, false);
    if (std::abs (scrollTarget - scrollX) > 0.25f)
    {
        scrollX = ctx.reducedMotion ? scrollTarget : scrollX + (scrollTarget - scrollX) * std::min (1.0f, dt * 16.0f);
        moved = true;
    }
    else if (std::abs (scrollTarget - scrollX) > 0.0f)
    {
        scrollX = scrollTarget;
        moved = true;
    }
    if (moved)
    {
        layoutTiles();
        if (dragging)
            updateDropGap();
    }
    if (! liveFrame)
    {
        if (moved)
            repaint();
        return;
    }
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

float ChainRail::minimumTileWidth() const
{
    float widest = 0.0f;
    for (const auto& t : tiles)
        widest = std::max (widest, fonts::textWidth (tileNameFont (false), ctx.slotShortName (t.slot)));
    return std::clamp (std::ceil (widest) + 52.0f, kMinTileWidth, 150.0f);
}

juce::Rectangle<float> ChainRail::viewport() const noexcept
{
    return viewArea;
}

void ChainRail::layoutTiles()
{
    const float w = static_cast<float> (getWidth());
    const float left = kGutter + kMeterInset;
    const float right = w - kGutter - kMeterInset;
    const int n = static_cast<int> (tiles.size());
    showAdd = n < slots::kMaxChainLength;

    gap = n <= 6 ? 10.0f : 7.0f;
    const float addW = n <= 6 ? 52.0f : 44.0f;
    const float addSpace = showAdd ? addW + (n > 0 ? gap : 0.0f) : 0.0f;
    const float viewW = std::max (0.0f, right - left - addSpace);
    const float natural = n > 0 ? (viewW - gap * static_cast<float> (n - 1)) / static_cast<float> (n) : 0.0f;
    tileWidth = n > 0 ? std::clamp (natural, minimumTileWidth(), kMaxTileWidth) : 0.0f;
    const float content = n > 0 ? tileWidth * static_cast<float> (n) + gap * static_cast<float> (n - 1) : 0.0f;
    maxScroll = std::max (0.0f, content - viewW);
    scrollTarget = std::clamp (scrollTarget, 0.0f, maxScroll);
    scrollX = std::clamp (scrollX, 0.0f, maxScroll);

    float widest = 0.0f;
    for (const auto& t : tiles)
        widest = std::max (widest, fonts::textWidth (tileNameFont (true), ctx.slotShortName (t.slot)));
    density = tileWidth >= std::max (118.0f, std::ceil (widest) + 82.0f) ? Density::normal : Density::compact;
    viewArea = { left, 0.0f, viewW, static_cast<float> (getHeight()) };

    float x = left - scrollX;
    for (auto& t : tiles)
    {
        t.bounds = { x, kTileTop, tileWidth, kTileHeight };
        x += tileWidth + gap;
    }
    float addX = left;
    if (n > 0)
        addX = maxScroll > 0.5f ? right - addW : left + content + gap;
    addBounds = showAdd ? juce::Rectangle<float> (addX, kTileTop, addW, kTileHeight) : juce::Rectangle<float>();
}

void ChainRail::setScrollTarget (float target, bool immediate)
{
    scrollTarget = std::clamp (target, 0.0f, maxScroll);
    if (immediate)
    {
        scrollX = scrollTarget;
        layoutTiles();
        if (dragging)
            updateDropGap();
        repaint();
    }
}

void ChainRail::setScrollFractionForTesting (float fraction)
{
    setScrollTarget (maxScroll * std::clamp (fraction, 0.0f, 1.0f), true);
}

void ChainRail::revealSlot (int slotIndex, bool immediate)
{
    if (maxScroll <= 0.5f)
        return;
    for (std::size_t i = 0; i < tiles.size(); ++i)
    {
        if (tiles[i].slot != slotIndex)
            continue;
        const float start = static_cast<float> (i) * (tileWidth + gap);
        const float end = start + tileWidth;
        const float pad = i == 0 || i + 1 == tiles.size() ? 0.0f : kEdgeFade;
        float target = scrollTarget;
        if (start - pad < target)
            target = start - pad;
        else if (end + pad > target + viewArea.getWidth())
            target = end + pad - viewArea.getWidth();
        setScrollTarget (target, immediate);
        return;
    }
}

void ChainRail::updateDropGap()
{
    if (! dragging || pressedTile < 0)
        return;
    const float centre = dragX - grabOffset + tileWidth * 0.5f;
    const int g = insertionGapFor (centre);
    dropGap = (g == pressedTile || g == pressedTile + 1) ? -1 : g;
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
        if (! t.bounds.contains (p) || p.x < viewArea.getX() || p.x > viewArea.getRight())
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
        case 7:
        case 8:
        case 9:
        case 10:
        {
            const auto& type = protocol::effectTypes[static_cast<std::size_t> (slots::slotAt (slot).typeIndex)];
            return format::parameter (protocol::parameters[type.firstParameter], p[0]);
        }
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

    g.saveState();
    g.reduceClipRegion (viewArea.toNearestInt());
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
    if (dragging && heldIndex >= 0 && dropGap >= 0)
    {
        const float x = gapX (dropGap);
        g.setColour (c.primary);
        g.fillRoundedRectangle (juce::Rectangle<float> (x - 1.0f, kTileTop - 4.0f, 2.0f, kTileHeight + 8.0f), 1.0f);
    }
    paintEdgeFades (g);
    g.restoreState();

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

void ChainRail::paintEdgeFades (juce::Graphics& g)
{
    if (maxScroll <= 0.5f)
        return;
    const auto bg = pal().surface;
    const float top = kTileTop - 6.0f;
    const float h = kTileHeight + 12.0f;
    if (scrollX > 0.5f)
    {
        const float x0 = viewArea.getX();
        g.setGradientFill (juce::ColourGradient (bg, x0, 0.0f, bg.withAlpha (0.0f), x0 + kEdgeFade, 0.0f, false));
        g.fillRect (juce::Rectangle<float> (x0, top, kEdgeFade, h));
    }
    if (scrollX < maxScroll - 0.5f)
    {
        const float x1 = viewArea.getRight();
        g.setGradientFill (juce::ColourGradient (bg.withAlpha (0.0f), x1 - kEdgeFade, 0.0f, bg, x1, 0.0f, false));
        g.fillRect (juce::Rectangle<float> (x1 - kEdgeFade, top, kEdgeFade, h));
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
        x += normal ? 27.0f : 21.0f;
        const float textRight = power.getX() + 3.0f;
        const auto nameFont = tileNameFont (normal);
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
    const float left = viewArea.getX();
    const float right = viewArea.getRight();
    dragX = std::clamp (e.position.x, left + grabOffset, std::max (left + grabOffset, right - tileWidth + grabOffset));
    lastDragPointerX = e.position.x;
    autoScrollSpeed = 0.0f;
    if (maxScroll > 0.5f)
    {
        if (e.position.x < left + kAutoScrollZone)
            autoScrollSpeed = -kAutoScrollMaxSpeed * std::clamp ((left + kAutoScrollZone - e.position.x) / kAutoScrollZone, 0.0f, 1.0f);
        else if (e.position.x > right - kAutoScrollZone)
            autoScrollSpeed = kAutoScrollMaxSpeed * std::clamp ((e.position.x - (right - kAutoScrollZone)) / kAutoScrollZone, 0.0f, 1.0f);
    }
    updateDropGap();
    setMouseCursor (juce::MouseCursor::DraggingHandCursor);
    repaint();
}

void ChainRail::mouseUp (const juce::MouseEvent& e)
{
    const auto target = pressedTarget;
    const int tileIndex = pressedTile;
    pressedTarget = Target::none;
    pressedTile = -1;

    autoScrollSpeed = 0.0f;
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
    autoScrollSpeed = 0.0f;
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

void ChainRail::mouseWheelMove (const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel)
{
    if (maxScroll <= 0.5f)
    {
        juce::Component::mouseWheelMove (e, wheel);
        return;
    }
    const float d = std::abs (wheel.deltaX) > std::abs (wheel.deltaY) ? wheel.deltaX : wheel.deltaY;
    setScrollTarget (scrollTarget - d * (wheel.isSmooth ? 320.0f : 160.0f), wheel.isSmooth || ctx.reducedMotion);
}

void ChainRail::openAddPalette (int insertIndex)
{
    auto anchor = showAdd ? addBounds : (tiles.empty() ? getLocalBounds().toFloat() : tiles.back().bounds);
    auto place = PopoverOverlay::Placement::aboveRight;
    if (insertIndex >= 0 && insertIndex < static_cast<int> (tiles.size()))
    {
        const auto& t = tiles[static_cast<std::size_t> (insertIndex)].bounds;
        anchor = juce::Rectangle<float> (t.getX() - gap, t.getY(), gap, t.getHeight());
        place = PopoverOverlay::Placement::above;
    }
    else
    {
        anchor = juce::Rectangle<float> (anchor.getX(), anchor.getY(),
                                         static_cast<float> (getWidth()) - kGutter - anchor.getX(), anchor.getHeight());
    }
    const auto inOverlay = boundsInOverlay (ctx.overlay, *this);
    ctx.overlay.show (std::make_unique<AddEffectPopover> (ctx, insertIndex),
                      anchor.toNearestInt().translated (inOverlay.getX(), inOverlay.getY()), place);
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
