#include "Primitives.h"

#include <cmath>

namespace semantifx::ui
{
namespace
{
juce::Path ringArc (juce::Point<float> c, float r, float a0, float a1)
{
    juce::Path p;
    p.addCentredArc (c.x, c.y, r, r, 0.0f, std::min (a0, a1), std::max (a0, a1), true);
    return p;
}

juce::Point<float> polar (juce::Point<float> c, float r, float angle)
{
    return { c.x + r * std::sin (angle), c.y - r * std::cos (angle) };
}

constexpr float kRingStart = -0.75f * juce::MathConstants<float>::pi;
constexpr float kRingEnd = 0.75f * juce::MathConstants<float>::pi;

juce::Colour stateLayer (float alpha)
{
    return pal().onSurface.withAlpha (alpha);
}
}

void AnimationClock::attachTo (juce::Component& host)
{
    attachment = std::make_unique<juce::VBlankAttachment> (&host, [this] (double ts) { onVBlank (ts); });
}

void AnimationClock::detach()
{
    attachment.reset();
}

void AnimationClock::add (Client* client)
{
    if (client != nullptr && std::find (clients.begin(), clients.end(), client) == clients.end())
        clients.push_back (client);
}

void AnimationClock::remove (Client* client)
{
    clients.erase (std::remove (clients.begin(), clients.end(), client), clients.end());
}

void AnimationClock::onVBlank (double timestampSeconds)
{
    if (lastTimestamp < 0.0)
    {
        lastTimestamp = timestampSeconds;
        return;
    }
    const double dt = std::clamp (timestampSeconds - lastTimestamp, 0.0, 0.1);
    lastTimestamp = timestampSeconds;
    advance (dt);
}

void AnimationClock::advance (double dtSeconds)
{
    elapsed += dtSeconds;
    liveAccumulator += dtSeconds;
    const bool live = liveAccumulator >= kLiveFrameSeconds - 1.0e-4;
    if (live)
        liveAccumulator = std::min (liveAccumulator - kLiveFrameSeconds, kLiveFrameSeconds);
    const auto snapshot = clients;
    for (auto* client : snapshot)
        if (std::find (clients.begin(), clients.end(), client) != clients.end())
            client->animationTick (dtSeconds, live);
}

SemantiLookAndFeel::SemantiLookAndFeel()
{
    applyTheme();
}

void SemantiLookAndFeel::applyTheme()
{
    const auto& c = pal();
    setColour (juce::TextEditor::backgroundColourId, c.surfaceContainer);
    setColour (juce::TextEditor::textColourId, c.onSurface);
    setColour (juce::TextEditor::highlightColourId, c.primary.withAlpha (0.3f));
    setColour (juce::TextEditor::highlightedTextColourId, c.onSurface);
    setColour (juce::TextEditor::outlineColourId, c.outlineVariant);
    setColour (juce::TextEditor::focusedOutlineColourId, c.primary);
    setColour (juce::TextEditor::shadowColourId, juce::Colours::transparentBlack);
    setColour (juce::CaretComponent::caretColourId, c.primary);
    setColour (juce::Label::textColourId, c.onSurfaceVariant);
    setColour (juce::ComboBox::backgroundColourId, c.surfaceContainer);
    setColour (juce::ComboBox::textColourId, c.onSurface);
    setColour (juce::ComboBox::outlineColourId, c.outlineVariant);
    setColour (juce::ComboBox::arrowColourId, c.onSurfaceVariant);
    setColour (juce::PopupMenu::backgroundColourId, c.surfaceContainerHigh);
    setColour (juce::PopupMenu::textColourId, c.onSurface);
    setColour (juce::PopupMenu::highlightedBackgroundColourId, c.surfaceContainerHighest);
    setColour (juce::PopupMenu::highlightedTextColourId, c.onSurface);
    setColour (juce::TextButton::buttonColourId, c.surfaceContainerHighest);
    setColour (juce::TextButton::buttonOnColourId, c.primary);
    setColour (juce::TextButton::textColourOffId, c.onSurface);
    setColour (juce::TextButton::textColourOnId, c.onPrimary);
    setColour (juce::ToggleButton::textColourId, c.onSurfaceVariant);
    setColour (juce::ToggleButton::tickColourId, c.primary);
    setColour (juce::ToggleButton::tickDisabledColourId, c.outline);
    setColour (juce::ListBox::backgroundColourId, c.surfaceContainer);
    setColour (juce::ListBox::textColourId, c.onSurface);
    setColour (juce::ScrollBar::thumbColourId, c.outlineVariant);
    setColour (juce::Slider::thumbColourId, c.primary);
    setColour (juce::Slider::trackColourId, c.primary);
    setColour (juce::Slider::backgroundColourId, c.surfaceContainerHighest);
    setColour (juce::TooltipWindow::backgroundColourId, c.onSurface);
    setColour (juce::TooltipWindow::textColourId, c.surface);
    setColour (juce::TooltipWindow::outlineColourId, juce::Colours::transparentBlack);
    setColour (juce::ResizableWindow::backgroundColourId, c.surfaceContainerHigh);
    setColour (juce::AlertWindow::backgroundColourId, c.surfaceContainerHigh);
    setColour (juce::AlertWindow::textColourId, c.onSurface);
}

void SemantiLookAndFeel::drawTooltip (juce::Graphics& g, const juce::String& text, int width, int height)
{
    const auto& c = pal();
    auto r = juce::Rectangle<float> (0.0f, 0.0f, static_cast<float> (width), static_cast<float> (height));
    g.setColour (c.onSurface);
    g.fillRoundedRectangle (r, 6.0f);
    drawText (g, text, r.reduced (10.0f, 2.0f), fonts::ui (12.0f), c.surface, juce::Justification::centredLeft);
}

juce::Rectangle<int> SemantiLookAndFeel::getTooltipBounds (const juce::String& tipText, juce::Point<int> screenPos,
                                                           juce::Rectangle<int> parentArea)
{
    const int w = static_cast<int> (std::ceil (fonts::textWidth (fonts::ui (12.0f), tipText))) + 22;
    const int h = 26;
    return juce::Rectangle<int> (screenPos.x > parentArea.getCentreX() ? screenPos.x - (w + 12) : screenPos.x + 12,
                                 screenPos.y > parentArea.getCentreY() ? screenPos.y - (h + 8) : screenPos.y + 18,
                                 w, h)
        .constrainedWithin (parentArea);
}

juce::Font SemantiLookAndFeel::getLabelFont (juce::Label&)
{
    return fonts::ui (12.5f);
}

juce::Font SemantiLookAndFeel::getComboBoxFont (juce::ComboBox&)
{
    return fonts::ui (12.5f);
}

juce::Font SemantiLookAndFeel::getTextButtonFont (juce::TextButton&, int)
{
    return fonts::ui (12.5f, fonts::Weight::medium);
}

juce::Font SemantiLookAndFeel::getPopupMenuFont()
{
    return fonts::ui (13.0f);
}

void SemantiLookAndFeel::fillTextEditorBackground (juce::Graphics& g, int width, int height, juce::TextEditor& editor)
{
    const auto c = editor.findColour (juce::TextEditor::backgroundColourId);
    if (c.isTransparent())
        return;
    g.setColour (c);
    g.fillRoundedRectangle (juce::Rectangle<float> (0.0f, 0.0f, static_cast<float> (width), static_cast<float> (height)), 8.0f);
}

void SemantiLookAndFeel::drawTextEditorOutline (juce::Graphics& g, int width, int height, juce::TextEditor& editor)
{
    if (! editor.isEnabled())
        return;
    const bool focused = editor.hasKeyboardFocus (true) && ! editor.isReadOnly();
    const auto c = editor.findColour (focused ? juce::TextEditor::focusedOutlineColourId : juce::TextEditor::outlineColourId);
    if (c.isTransparent())
        return;
    g.setColour (c);
    g.drawRoundedRectangle (juce::Rectangle<float> (0.0f, 0.0f, static_cast<float> (width), static_cast<float> (height)).reduced (0.5f),
                            8.0f, focused ? 1.5f : 1.0f);
}

void SemantiLookAndFeel::drawCornerResizer (juce::Graphics& g, int w, int h, bool isMouseOver, bool isMouseDragging)
{
    const auto& c = pal();
    g.setColour ((isMouseOver || isMouseDragging) ? c.onSurfaceVariant : c.outlineVariant);
    const float fw = static_cast<float> (w);
    const float fh = static_cast<float> (h);
    const float stroke = 1.1f;
    for (const float offset : { 4.5f, 8.5f })
        g.drawLine (fw - offset, fh - 2.0f, fw - 2.0f, fh - offset, stroke);
}

class PopoverOverlay::Frame final : public juce::Component
{
public:
    static constexpr int kPad = 8;

    explicit Frame (std::unique_ptr<juce::Component> c)
        : content (std::move (c))
    {
        addAndMakeVisible (*content);
        setSize (content->getWidth() + 2 * kPad, content->getHeight() + 2 * kPad);
    }

    void resized() override
    {
        content->setBounds (getLocalBounds().reduced (kPad));
    }

    void childBoundsChanged (juce::Component* child) override
    {
        if (child != content.get())
            return;
        const auto wanted = content->getBounds().expanded (kPad).withPosition (0, 0);
        if (wanted.getWidth() == getWidth() && wanted.getHeight() == getHeight())
            return;
        setSize (wanted.getWidth(), wanted.getHeight());
        if (auto* parent = getParentComponent())
            parent->resized();
    }

    void paint (juce::Graphics& g) override
    {
        g.setColour (pal().surfaceContainerHigh);
        g.fillRoundedRectangle (getLocalBounds().toFloat(), 16.0f);
    }

    void mouseDown (const juce::MouseEvent&) override {}

    juce::Component* getContent() const noexcept { return content.get(); }

private:
    std::unique_ptr<juce::Component> content;
};

PopoverOverlay::PopoverOverlay()
{
    setVisible (false);
    setWantsKeyboardFocus (true);
    setAlwaysOnTop (true);
}

PopoverOverlay::~PopoverOverlay()
{
    frame.reset();
}

void PopoverOverlay::show (std::unique_ptr<juce::Component> content,
                           juce::Rectangle<int> anchorInOverlay,
                           Placement newPlacement,
                           std::function<void()> onDismissed,
                           bool modalScrim)
{
    if (frame != nullptr)
        dismiss();

    previousFocus = juce::Component::getCurrentlyFocusedComponent();
    anchor = anchorInOverlay;
    placement = newPlacement;
    dismissCallback = std::move (onDismissed);
    scrim = modalScrim;
    frame = std::make_unique<Frame> (std::move (content));
    addAndMakeVisible (*frame);
    setVisible (true);
    toFront (false);
    layoutFrame();
    repaint();

    if (isShowing())
    {
        auto* c = frame->getContent();
        if (c != nullptr && c->getWantsKeyboardFocus())
            c->grabKeyboardFocus();
        else
            grabKeyboardFocus();
    }
}

void PopoverOverlay::dismiss()
{
    if (frame == nullptr)
        return;
    auto callback = std::move (dismissCallback);
    dismissCallback = nullptr;
    removeChildComponent (frame.get());
    auto doomed = std::shared_ptr<Frame> (frame.release());
    juce::MessageManager::callAsync ([doomed] {});
    setVisible (false);
    scrim = false;
    if (previousFocus != nullptr && previousFocus->isShowing())
        previousFocus->grabKeyboardFocus();
    previousFocus = nullptr;
    if (callback)
        callback();
}

void PopoverOverlay::closeNow()
{
    dismissCallback = nullptr;
    previousFocus = nullptr;
    if (frame != nullptr)
        removeChildComponent (frame.get());
    frame.reset();
    scrim = false;
    setVisible (false);
}

juce::Component* PopoverOverlay::getContent() const noexcept
{
    return frame != nullptr ? frame->getContent() : nullptr;
}

juce::Rectangle<int> PopoverOverlay::getContentBoundsInOverlay() const
{
    return frame != nullptr ? frame->getBounds() : juce::Rectangle<int>();
}

void PopoverOverlay::paint (juce::Graphics& g)
{
    if (frame == nullptr)
        return;
    const auto& c = pal();
    if (scrim)
        g.fillAll (c.scrim);
    const bool light = currentThemeMode() == ThemeMode::Light;
    const auto fb = frame->getBounds();
    juce::Path shape;
    shape.addRoundedRectangle (fb.toFloat(), 16.0f);
    juce::DropShadow (c.shadow.withAlpha (light ? 0.16f : 0.42f), 24, { 0, 8 }).drawForPath (g, shape);
    juce::DropShadow (c.shadow.withAlpha (light ? 0.10f : 0.3f), 4, { 0, 1 }).drawForPath (g, shape);
}

void PopoverOverlay::resized()
{
    layoutFrame();
}

void PopoverOverlay::layoutFrame()
{
    if (frame == nullptr)
        return;
    const int w = frame->getWidth();
    const int h = frame->getHeight();
    const auto area = getLocalBounds().reduced (12);
    constexpr int gap = 8;
    juce::Rectangle<int> r;

    switch (placement)
    {
        case Placement::below:
            r = { anchor.getCentreX() - w / 2, anchor.getBottom() + gap, w, h };
            if (r.getBottom() > area.getBottom() && anchor.getY() - gap - h >= area.getY())
                r.setY (anchor.getY() - gap - h);
            break;
        case Placement::belowRight:
            r = { anchor.getRight() - w, anchor.getBottom() + gap, w, h };
            break;
        case Placement::above:
            r = { anchor.getCentreX() - w / 2, anchor.getY() - gap - h, w, h };
            if (r.getY() < area.getY())
                r.setY (anchor.getBottom() + gap);
            break;
        case Placement::aboveLeft:
            r = { anchor.getX(), anchor.getY() - gap - h, w, h };
            if (r.getY() < area.getY())
                r.setY (anchor.getBottom() + gap);
            break;
        case Placement::aboveRight:
            r = { anchor.getRight() - w, anchor.getY() - gap - h, w, h };
            if (r.getY() < area.getY())
                r.setY (anchor.getBottom() + gap);
            break;
        case Placement::right:
            r = { anchor.getRight() + gap, anchor.getCentreY() - h / 2, w, h };
            if (r.getRight() > area.getRight())
                r.setX (anchor.getX() - gap - w);
            break;
        case Placement::left:
            r = { anchor.getX() - gap - w, anchor.getCentreY() - h / 2, w, h };
            if (r.getX() < area.getX())
                r.setX (anchor.getRight() + gap);
            break;
        case Placement::centred:
            r = juce::Rectangle<int> (w, h).withCentre (getLocalBounds().getCentre());
            break;
    }
    frame->setBounds (r.constrainedWithin (area));
}

void PopoverOverlay::mouseDown (const juce::MouseEvent& e)
{
    if (frame != nullptr && frame->getBounds().contains (e.getPosition()))
        return;
    dismiss();
}

bool PopoverOverlay::keyPressed (const juce::KeyPress& key)
{
    if (key == juce::KeyPress::escapeKey)
    {
        dismiss();
        return true;
    }
    return frame != nullptr;
}

juce::Rectangle<int> boundsInOverlay (PopoverOverlay& overlay, juce::Component& c)
{
    return overlay.getLocalArea (&c, c.getLocalBounds());
}

MenuPopover::MenuPopover (std::vector<MenuItem> menuItems, PopoverOverlay& owner, int minWidth)
    : items (std::move (menuItems)),
      overlay (owner)
{
    setWantsKeyboardFocus (true);
    float widest = static_cast<float> (minWidth);
    for (const auto& item : items)
        hasDetail = hasDetail || item.detail.isNotEmpty();
    int height = 0;
    for (int i = 0; i < static_cast<int> (items.size()); ++i)
    {
        const auto& item = items[static_cast<std::size_t> (i)];
        const float lead = item.icon >= 0 || item.ticked ? 30.0f : 0.0f;
        widest = std::max (widest, lead + std::max (fonts::textWidth (fonts::ui (13.0f), item.text),
                                                    fonts::textWidth (fonts::ui (11.5f), item.detail)) + 40.0f);
        height += rowHeight (i) + (item.separatorAfter ? 9 : 0);
    }
    setSize (static_cast<int> (std::ceil (widest)), height);
}

int MenuPopover::rowHeight (int index) const
{
    return items[static_cast<std::size_t> (index)].detail.isNotEmpty() ? 46 : 34;
}

int MenuPopover::rowAt (juce::Point<int> p) const
{
    int y = 0;
    for (int i = 0; i < static_cast<int> (items.size()); ++i)
    {
        const int h = rowHeight (i);
        if (p.y >= y && p.y < y + h)
            return i;
        y += h + (items[static_cast<std::size_t> (i)].separatorAfter ? 9 : 0);
    }
    return -1;
}

void MenuPopover::paint (juce::Graphics& g)
{
    const auto& c = pal();
    int y = 0;
    bool anyLead = false;
    for (const auto& item : items)
        anyLead = anyLead || item.icon >= 0 || item.ticked;
    for (int i = 0; i < static_cast<int> (items.size()); ++i)
    {
        const auto& item = items[static_cast<std::size_t> (i)];
        const int h = rowHeight (i);
        auto row = juce::Rectangle<float> (0.0f, static_cast<float> (y), static_cast<float> (getWidth()), static_cast<float> (h));
        if (i == hovered && item.enabled)
        {
            g.setColour (stateLayer (0.08f));
            g.fillRoundedRectangle (row, 10.0f);
        }
        auto inner = row.reduced (12.0f, 0.0f);
        const auto textColour = ! item.enabled ? c.outline.withAlpha (0.7f) : item.destructive ? c.danger : c.onSurface;
        if (anyLead)
        {
            auto lead = inner.removeFromLeft (20.0f);
            inner.removeFromLeft (10.0f);
            if (item.icon >= 0)
                drawGlyph (g, glyphs::effect (item.icon), lead.withSizeKeepingCentre (17.0f, 17.0f),
                           item.enabled ? c.onSurfaceVariant : c.outline.withAlpha (0.7f), 1.4f);
            else if (item.ticked)
                drawGlyph (g, glyphs::check(), lead.withSizeKeepingCentre (16.0f, 16.0f), c.primary, 1.7f);
        }
        if (item.detail.isNotEmpty())
        {
            auto top = inner.removeFromTop (inner.getHeight() * 0.54f);
            drawText (g, item.text, top.withTrimmedBottom (1.0f), fonts::ui (13.0f, fonts::Weight::medium), textColour,
                      juce::Justification::bottomLeft);
            drawText (g, item.detail, inner.withTrimmedTop (2.0f), fonts::ui (11.5f),
                      item.enabled ? c.onSurfaceVariant : c.outline.withAlpha (0.7f), juce::Justification::topLeft);
        }
        else
        {
            drawText (g, item.text, inner, fonts::ui (13.0f), textColour);
        }
        y += h;
        if (item.separatorAfter)
        {
            drawHLine (g, static_cast<float> (y) + 4.5f, 8.0f, static_cast<float> (getWidth()) - 8.0f, c.outlineVariant);
            y += 9;
        }
    }
}

void MenuPopover::mouseMove (const juce::MouseEvent& e)
{
    const int r = rowAt (e.getPosition());
    if (r != hovered)
    {
        hovered = r;
        repaint();
    }
}

void MenuPopover::mouseExit (const juce::MouseEvent&)
{
    hovered = -1;
    repaint();
}

void MenuPopover::mouseUp (const juce::MouseEvent& e)
{
    trigger (rowAt (e.getPosition()));
}

void MenuPopover::trigger (int row)
{
    if (row < 0 || row >= static_cast<int> (items.size()) || ! items[static_cast<std::size_t> (row)].enabled)
        return;
    auto action = items[static_cast<std::size_t> (row)].action;
    overlay.dismiss();
    if (action)
        action();
}

bool MenuPopover::keyPressed (const juce::KeyPress& key)
{
    const int n = static_cast<int> (items.size());
    if (n == 0)
        return false;
    if (key == juce::KeyPress::downKey || key == juce::KeyPress::upKey)
    {
        const int dir = key == juce::KeyPress::downKey ? 1 : -1;
        int next = hovered;
        for (int i = 0; i < n; ++i)
        {
            next = (next + dir + n) % n;
            if (items[static_cast<std::size_t> (next)].enabled)
                break;
        }
        hovered = next;
        repaint();
        return true;
    }
    if (key == juce::KeyPress::returnKey || key == juce::KeyPress::spaceKey)
    {
        trigger (hovered);
        return true;
    }
    return false;
}

void MenuPopover::open (PopoverOverlay& overlay, juce::Component& anchorComponent,
                        std::vector<MenuItem> items, PopoverOverlay::Placement placement)
{
    openAt (overlay, boundsInOverlay (overlay, anchorComponent), std::move (items), placement);
}

void MenuPopover::openAt (PopoverOverlay& overlay, juce::Rectangle<int> anchor,
                          std::vector<MenuItem> items, PopoverOverlay::Placement placement)
{
    overlay.show (std::make_unique<MenuPopover> (std::move (items), overlay), anchor, placement);
}

ValueEntryPopover::ValueEntryPopover (const protocol::ParameterSpec& s, const juce::String& labelText, float current,
                                      std::function<void (float)> onCommit, PopoverOverlay& owner)
    : spec (s),
      label (labelText),
      commit (std::move (onCommit)),
      overlay (owner)
{
    const auto& c = pal();
    editor.setFont (fonts::ui (14.0f, fonts::Weight::medium));
    editor.setJustification (juce::Justification::centred);
    editor.setColour (juce::TextEditor::backgroundColourId, c.surfaceContainerHighest);
    editor.setColour (juce::TextEditor::textColourId, c.onSurface);
    editor.setColour (juce::TextEditor::outlineColourId, juce::Colours::transparentBlack);
    editor.setColour (juce::TextEditor::focusedOutlineColourId, c.primary);
    editor.setText (format::parameter (spec, current), false);
    editor.setSelectAllWhenFocused (true);
    editor.setIndents (6, 6);
    editor.onReturnKey = [this]
    {
        float parsed = 0.0f;
        const bool ok = format::parseValue (spec, editor.getText(), parsed);
        auto cb = commit;
        overlay.dismiss();
        if (ok && cb)
            cb (parsed);
    };
    editor.onEscapeKey = [this] { overlay.dismiss(); };
    addAndMakeVisible (editor);
    setSize (150, 58);
}

void ValueEntryPopover::paint (juce::Graphics& g)
{
    drawText (g, label, getLocalBounds().toFloat().removeFromTop (18.0f), fonts::ui (11.5f), pal().onSurfaceVariant,
              juce::Justification::centred);
}

void ValueEntryPopover::resized()
{
    editor.setBounds (getLocalBounds().withTrimmedTop (24));
}

void ValueEntryPopover::parentHierarchyChanged()
{
    if (isShowing())
        editor.grabKeyboardFocus();
}

IconButton::IconButton (const juce::String& name, juce::Path g)
    : juce::Button (name),
      glyph (std::move (g))
{
    setWantsKeyboardFocus (true);
    setMouseClickGrabsKeyboardFocus (false);
    setTooltip (name);
}

void IconButton::setGlyph (juce::Path newGlyph, bool filled)
{
    glyph = std::move (newGlyph);
    glyphFilled = filled;
    repaint();
}

void IconButton::paintButton (juce::Graphics& g, bool highlighted, bool down)
{
    const auto& c = pal();
    auto r = getLocalBounds().toFloat();
    const float rad = radius >= 0.0f ? radius : std::min (r.getWidth(), r.getHeight()) * 0.5f;
    const bool enabled = isEnabled();
    juce::Colour fg = enabled ? c.onSurfaceVariant : c.outline.withAlpha (0.55f);
    if (style == Style::filled)
    {
        g.setColour (enabled ? c.primary : c.onSurface.withAlpha (0.12f));
        g.fillRoundedRectangle (r, rad);
        fg = enabled ? c.onPrimary : c.onSurface.withAlpha (0.38f);
        if (enabled && (highlighted || down))
        {
            g.setColour (c.onPrimary.withAlpha (down ? 0.14f : 0.08f));
            g.fillRoundedRectangle (r, rad);
        }
    }
    else
    {
        if (style == Style::tonal || active)
        {
            if (style == Style::tonal)
            {
                g.setColour (active ? c.secondaryContainer : c.surfaceContainer);
                g.fillRoundedRectangle (r, rad);
            }
        }
        if (enabled && (highlighted || down))
        {
            g.setColour (stateLayer (down ? 0.12f : 0.08f));
            g.fillRoundedRectangle (r, rad);
            fg = c.onSurface;
        }
        if (active)
            fg = hasActiveColour ? activeColour : (style == Style::tonal ? c.onSecondaryContainer : c.primary);
    }
    const float gs = glyphSize;
    drawGlyph (g, glyph, r.withSizeKeepingCentre (gs, gs), fg, glyphFilled ? 1.0f : 1.4f, glyphFilled);
    if (! dot.isTransparent())
    {
        const auto box = r.withSizeKeepingCentre (gs, gs);
        const auto dc = juce::Point<float> (box.getRight() - 0.5f, box.getY() + 1.5f);
        g.setColour (c.surface);
        g.fillEllipse (juce::Rectangle<float> (8.0f, 8.0f).withCentre (dc));
        g.setColour (dot);
        g.fillEllipse (juce::Rectangle<float> (5.0f, 5.0f).withCentre (dc));
    }
    if (hasKeyboardFocus (false))
        drawFocusRing (g, r, rad);
}

TextPill::TextPill (const juce::String& text, Style s)
    : juce::Button (text),
      style (s)
{
    setButtonText (text);
    setWantsKeyboardFocus (true);
    setMouseClickGrabsKeyboardFocus (false);
}

float TextPill::idealWidth() const
{
    const float tw = fonts::textWidth (fonts::ui (fontSize, fonts::Weight::semibold), getButtonText());
    return tw + (hasLeading ? 22.0f : 0.0f) + (hasTrailing ? 18.0f : 0.0f) + 28.0f;
}

void TextPill::paintButton (juce::Graphics& g, bool highlighted, bool down)
{
    const auto& c = pal();
    auto r = getLocalBounds().toFloat();
    const float rad = r.getHeight() * 0.5f;
    const bool enabled = isEnabled();
    juce::Colour bg = juce::Colours::transparentBlack;
    juce::Colour fg = c.onSurface;
    auto effective = style;
    if (style == Style::tonal && ! selectedLook)
        effective = Style::quiet;
    switch (effective)
    {
        case Style::tonal: bg = c.secondaryContainer; fg = c.onSecondaryContainer; break;
        case Style::tertiary: bg = c.tertiaryContainer; fg = c.onTertiaryContainer; break;
        case Style::primary: bg = c.primary; fg = c.onPrimary; break;
        case Style::outline: fg = c.onSurface; break;
        case Style::quiet: fg = c.onSurfaceVariant; break;
    }
    if (! enabled)
    {
        bg = bg.isTransparent() ? bg : c.onSurface.withAlpha (0.12f);
        fg = c.onSurface.withAlpha (0.38f);
    }
    if (! bg.isTransparent())
    {
        g.setColour (bg);
        g.fillRoundedRectangle (r, rad);
    }
    if (effective == Style::outline)
    {
        g.setColour (c.outlineVariant);
        g.drawRoundedRectangle (r.reduced (0.5f), rad, 1.0f);
    }
    if (enabled && (highlighted || down))
    {
        g.setColour (fg.withAlpha (down ? 0.12f : 0.08f));
        g.fillRoundedRectangle (r, rad);
        if (effective == Style::quiet)
            fg = c.onSurface;
    }
    const auto font = fonts::ui (fontSize, effective == Style::quiet || effective == Style::outline ? fonts::Weight::medium
                                                                                                     : fonts::Weight::semibold);
    const float tw = fonts::textWidth (font, getButtonText());
    const float total = tw + (hasLeading ? 22.0f : 0.0f) + (hasTrailing ? 18.0f : 0.0f);
    auto content = r.withSizeKeepingCentre (std::min (total, r.getWidth() - 8.0f), r.getHeight());
    if (hasLeading)
    {
        drawGlyph (g, leading, content.removeFromLeft (16.0f).withSizeKeepingCentre (16.0f, 16.0f), fg,
                   leadingFilled ? 1.0f : 1.7f, leadingFilled);
        content.removeFromLeft (6.0f);
    }
    if (hasTrailing)
    {
        auto t = content.removeFromRight (14.0f);
        content.removeFromRight (4.0f);
        drawGlyph (g, trailing, t.withSizeKeepingCentre (14.0f, 14.0f), c.onSurfaceVariant, 1.4f);
    }
    drawText (g, getButtonText(), content, font, fg, juce::Justification::centredLeft);
    if (hasKeyboardFocus (false))
        drawFocusRing (g, r, rad);
}

PillSegments::PillSegments (juce::StringArray l)
{
    setLabels (std::move (l));
    setWantsKeyboardFocus (true);
    setMouseClickGrabsKeyboardFocus (false);
}

void PillSegments::setLabels (juce::StringArray l)
{
    labels = std::move (l);
    enabled.assign (static_cast<std::size_t> (labels.size()), true);
    tooltips.assign (static_cast<std::size_t> (labels.size()), {});
    selected = std::clamp (selected, 0, std::max (0, labels.size() - 1));
    repaint();
}

void PillSegments::setSelected (int index, bool notify)
{
    const int clamped = std::clamp (index, -1, labels.size() - 1);
    if (clamped == selected)
        return;
    selected = clamped;
    repaint();
    if (notify && onChange)
        onChange (selected);
}

void PillSegments::setSegmentEnabled (int index, bool e)
{
    if (index >= 0 && index < labels.size())
    {
        enabled[static_cast<std::size_t> (index)] = e;
        repaint();
    }
}

void PillSegments::setSegmentTooltip (int index, const juce::String& tip)
{
    if (index >= 0 && index < labels.size())
        tooltips[static_cast<std::size_t> (index)] = tip;
}

juce::String PillSegments::getTooltipFor (juce::Point<int> p) const
{
    const int s = segmentAt (p.toFloat());
    return s >= 0 ? tooltips[static_cast<std::size_t> (s)] : juce::String();
}

std::vector<float> PillSegments::segmentWidths() const
{
    std::vector<float> w;
    const auto font = fonts::ui (fontSize, fonts::Weight::semibold);
    for (const auto& l : labels)
        w.push_back (fonts::textWidth (font, l) + 2.0f * segmentPad);
    return w;
}

float PillSegments::idealWidth() const
{
    float total = 6.0f;
    for (const float w : segmentWidths())
        total += w;
    return std::ceil (total);
}

juce::Rectangle<float> PillSegments::segmentBounds (int index) const
{
    const auto widths = segmentWidths();
    auto inner = getLocalBounds().toFloat().reduced (3.0f);
    float natural = 0.0f;
    for (const float w : widths)
        natural += w;
    const float extra = labels.isEmpty() ? 0.0f : std::max (0.0f, inner.getWidth() - natural) / static_cast<float> (labels.size());
    float x = inner.getX();
    for (int i = 0; i < index; ++i)
        x += widths[static_cast<std::size_t> (i)] + extra;
    return { x, inner.getY(), widths[static_cast<std::size_t> (index)] + extra, inner.getHeight() };
}

int PillSegments::segmentAt (juce::Point<float> p) const
{
    for (int i = 0; i < labels.size(); ++i)
        if (segmentBounds (i).contains (p))
            return i;
    return -1;
}

void PillSegments::paint (juce::Graphics& g)
{
    const auto& c = pal();
    auto r = getLocalBounds().toFloat();
    g.setColour (c.surfaceContainer);
    g.fillRoundedRectangle (r, r.getHeight() * 0.5f);
    for (int i = 0; i < labels.size(); ++i)
    {
        const auto seg = segmentBounds (i);
        const bool on = i == selected;
        const bool en = enabled[static_cast<std::size_t> (i)] && isEnabled();
        if (on)
        {
            g.setColour (c.secondaryContainer);
            g.fillRoundedRectangle (seg, seg.getHeight() * 0.5f);
        }
        else if (i == hovered && en)
        {
            g.setColour (stateLayer (0.06f));
            g.fillRoundedRectangle (seg, seg.getHeight() * 0.5f);
        }
        const auto fg = ! en ? c.outline.withAlpha (0.6f)
                       : on   ? c.onSecondaryContainer
                       : i == hovered ? c.onSurface
                                      : c.onSurfaceVariant;
        drawText (g, labels[i], seg, fonts::ui (fontSize, on ? fonts::Weight::semibold : fonts::Weight::medium), fg,
                  juce::Justification::centred);
    }
    if (hasKeyboardFocus (false))
        drawFocusRing (g, r, r.getHeight() * 0.5f);
}

void PillSegments::mouseDown (const juce::MouseEvent& e)
{
    const int s = segmentAt (e.position);
    if (s < 0 || ! enabled[static_cast<std::size_t> (s)] || ! isEnabled())
        return;
    if (s == selected)
    {
        if (onChange)
            onChange (s);
        return;
    }
    setSelected (s, true);
}

void PillSegments::mouseMove (const juce::MouseEvent& e)
{
    const int s = segmentAt (e.position);
    if (s != hovered)
    {
        hovered = s;
        repaint();
    }
}

void PillSegments::mouseExit (const juce::MouseEvent&)
{
    hovered = -1;
    repaint();
}

bool PillSegments::keyPressed (const juce::KeyPress& key)
{
    if (key == juce::KeyPress::leftKey || key == juce::KeyPress::rightKey)
    {
        const int dir = key == juce::KeyPress::rightKey ? 1 : -1;
        for (int next = selected + dir; next >= 0 && next < labels.size(); next += dir)
            if (enabled[static_cast<std::size_t> (next)])
            {
                setSelected (next, true);
                return true;
            }
        return true;
    }
    return false;
}

std::unique_ptr<juce::AccessibilityHandler> PillSegments::createAccessibilityHandler()
{
    return std::make_unique<juce::AccessibilityHandler> (*this, juce::AccessibilityRole::group);
}

RingKnob::RingKnob()
{
    setWantsKeyboardFocus (true);
    setMouseClickGrabsKeyboardFocus (false);
    setRepaintsOnMouseActivity (false);
}

void RingKnob::bind (const protocol::ParameterSpec* s, const juce::String& l, Size sz)
{
    spec = s;
    label = l;
    size = sz;
    setTitle (l);
    repaint();
}

void RingKnob::setValue (float v)
{
    if (dragging || std::abs (v - value) < 1.0e-7f)
        return;
    value = v;
    repaint();
}

void RingKnob::setGhost (std::optional<float> committed)
{
    if (committed.has_value() && spec != nullptr && std::abs (*committed - value) < 1.0e-5f * std::max (1.0f, std::abs (value)))
        committed.reset();
    if (committed != ghost)
    {
        ghost = committed;
        repaint();
    }
}

juce::String RingKnob::valueText() const
{
    if (spec == nullptr)
        return {};
    return formatter ? formatter (value) : format::parameter (*spec, value);
}

float RingKnob::idealWidth() const
{
    if (size == Size::compact)
        return 26.0f + 9.0f + std::max (fonts::textWidth (fonts::ui (11.5f), label), 36.0f) + 4.0f;
    const float tw = std::max (fonts::textWidth (fonts::ui (11.0f), label),
                               fonts::textWidth (fonts::ui (14.0f, fonts::Weight::medium), valueText()));
    return 40.0f + 11.0f + std::max (tw, 56.0f) + 4.0f;
}

juce::Rectangle<float> RingKnob::ringBounds() const noexcept
{
    const float s = ringSize();
    return { 0.0f, (static_cast<float> (getHeight()) - s) * 0.5f, s, s };
}

juce::Rectangle<float> RingKnob::valueBounds() const noexcept
{
    const auto rb = ringBounds();
    return { rb.getRight() + 6.0f, rb.getY(), static_cast<float> (getWidth()) - rb.getRight() - 6.0f, rb.getHeight() };
}

float RingKnob::originNorm() const noexcept
{
    if (spec == nullptr)
        return 0.0f;
    if (spec->minimum < 0.0f && spec->maximum > 0.0f)
        return paramToNorm (*spec, 0.0f);
    return 0.0f;
}

void RingKnob::paint (juce::Graphics& g)
{
    if (spec == nullptr)
        return;
    const auto& c = pal();
    const auto rb = ringBounds();
    const float s = ringSize();
    const auto centre = juce::Point<float> (rb.getCentreX(), rb.getCentreY() + 1.0f);
    const float r = s * 0.5f - 3.0f;
    const float stroke = size == Size::full ? 2.2f : 2.0f;
    const float alpha = locked ? 0.45f : 1.0f;
    const auto active = (hot || dragging ? c.primary : c.onSurface).withMultipliedAlpha (alpha);

    g.setColour (c.surfaceContainerHighest);
    g.strokePath (ringArc (centre, r, kRingStart, kRingEnd),
                  juce::PathStrokeType (stroke, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));

    const float n = paramToNorm (*spec, value);
    const float a = kRingStart + (kRingEnd - kRingStart) * n;
    const float from = kRingStart + (kRingEnd - kRingStart) * originNorm();
    if (std::abs (a - from) > 0.01f)
    {
        g.setColour (active);
        g.strokePath (ringArc (centre, r, from, a),
                      juce::PathStrokeType (stroke, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
    }

    if (ghost.has_value())
    {
        const float ga = kRingStart + (kRingEnd - kRingStart) * paramToNorm (*spec, *ghost);
        g.setColour (c.outline);
        g.fillEllipse (juce::Rectangle<float> (4.0f, 4.0f).withCentre (polar (centre, r, ga)));
    }

    juce::Path ptr;
    ptr.startNewSubPath (polar (centre, r * 0.3f, a));
    ptr.lineTo (polar (centre, r * 0.68f, a));
    g.setColour (active);
    g.strokePath (ptr, juce::PathStrokeType (1.6f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));

    const auto vb = valueBounds();
    if (size == Size::full)
    {
        const auto labelColour = c.onSurfaceVariant.withMultipliedAlpha (alpha);
        drawText (g, label, vb.withHeight (16.0f).translated (0.0f, 1.0f), fonts::ui (11.0f), labelColour);
        drawText (g, valueText(), juce::Rectangle<float> (vb.getX(), vb.getY() + 18.0f, vb.getWidth() + 8.0f, 22.0f),
                  fonts::ui (14.0f, fonts::Weight::medium), c.onSurface.withMultipliedAlpha (alpha));
    }
    else
    {
        const bool showValue = hovering || dragging;
        drawText (g, showValue ? valueText() : label, vb.withTrimmedLeft (3.0f), fonts::ui (11.5f, showValue ? fonts::Weight::medium : fonts::Weight::regular),
                  (showValue ? c.onSurface : c.onSurfaceVariant).withMultipliedAlpha (alpha));
    }
    if (hasKeyboardFocus (false))
        drawFocusRing (g, rb.reduced (1.0f), s * 0.5f);
}

void RingKnob::mouseEnter (const juce::MouseEvent&)
{
    hovering = true;
    if (spec != nullptr)
        setTooltip (label + "  " + valueText());
    repaint();
}

void RingKnob::mouseExit (const juce::MouseEvent&)
{
    hovering = false;
    repaint();
}

void RingKnob::mouseDown (const juce::MouseEvent& e)
{
    if (spec == nullptr || locked)
        return;
    if (e.mods.isPopupMenu())
    {
        openValueEntry();
        return;
    }
    dragging = true;
    dragMoved = false;
    dragNorm = paramToNorm (*spec, value);
    lastDragY = e.position.y;
    if (onTouched)
        onTouched();
    if (onGestureBegin)
        onGestureBegin();
    repaint();
}

void RingKnob::mouseDrag (const juce::MouseEvent& e)
{
    if (! dragging || spec == nullptr)
        return;
    const float dy = e.position.y - lastDragY;
    lastDragY = e.position.y;
    if (std::abs (e.getDistanceFromDragStartY()) > 2 || std::abs (e.getDistanceFromDragStartX()) > 2)
        dragMoved = true;
    const float sensitivity = e.mods.isShiftDown() ? 900.0f : 220.0f;
    dragNorm = std::clamp (dragNorm - dy / sensitivity, 0.0f, 1.0f);
    applyNorm (dragNorm);
}

void RingKnob::mouseUp (const juce::MouseEvent& e)
{
    if (! dragging)
        return;
    dragging = false;
    if (onGestureEnd)
        onGestureEnd();
    repaint();
    if (! dragMoved && e.getNumberOfClicks() == 1 && size == Size::full && valueBounds().withTrimmedTop (16.0f).contains (e.position))
        openValueEntry();
}

void RingKnob::mouseDoubleClick (const juce::MouseEvent&)
{
    if (spec != nullptr && ! locked)
        applyDiscrete (spec->defaultValue);
}

void RingKnob::mouseWheelMove (const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel)
{
    if (spec == nullptr || locked)
        return;
    const float delta = (std::abs (wheel.deltaY) > std::abs (wheel.deltaX) ? wheel.deltaY : -wheel.deltaX) * (wheel.isReversed ? -1.0f : 1.0f);
    if (std::abs (delta) < 1.0e-4f)
        return;
    const float step = e.mods.isShiftDown() ? 0.08f : 0.3f;
    const float n = std::clamp (paramToNorm (*spec, value) + delta * step, 0.0f, 1.0f);
    if (onTouched)
        onTouched();
    if (onGestureBegin)
        onGestureBegin();
    applyNorm (n);
    if (onGestureEnd)
        onGestureEnd();
}

bool RingKnob::keyPressed (const juce::KeyPress& key)
{
    if (spec == nullptr || locked)
        return false;
    const float step = key.getModifiers().isShiftDown() ? 0.005f : 0.02f;
    if (key == juce::KeyPress::upKey || key == juce::KeyPress::rightKey)
    {
        applyDiscrete (normToParam (*spec, paramToNorm (*spec, value) + step));
        return true;
    }
    if (key == juce::KeyPress::downKey || key == juce::KeyPress::leftKey)
    {
        applyDiscrete (normToParam (*spec, paramToNorm (*spec, value) - step));
        return true;
    }
    if (key == juce::KeyPress::returnKey)
    {
        openValueEntry();
        return true;
    }
    return false;
}

void RingKnob::applyNorm (float norm)
{
    if (spec == nullptr)
        return;
    float v = normToParam (*spec, norm);
    if (snapper)
        v = snapper (v);
    value = v;
    if (onValueChange)
        onValueChange (v);
    setTooltip (label + "  " + valueText());
    repaint();
}

void RingKnob::applyDiscrete (float newValue)
{
    if (spec == nullptr || locked)
        return;
    if (onTouched)
        onTouched();
    if (onGestureBegin)
        onGestureBegin();
    value = std::clamp (newValue, spec->minimum, spec->maximum);
    if (onValueChange)
        onValueChange (value);
    if (onGestureEnd)
        onGestureEnd();
    repaint();
}

void RingKnob::openValueEntry()
{
    if (overlay == nullptr || spec == nullptr || locked)
        return;
    juce::Component::SafePointer<RingKnob> safe (this);
    overlay->show (std::make_unique<ValueEntryPopover> (*spec, label, value,
                                                        [safe] (float v)
                                                        {
                                                            if (safe != nullptr)
                                                                safe->applyDiscrete (v);
                                                        },
                                                        *overlay),
                   boundsInOverlay (*overlay, *this), PopoverOverlay::Placement::above);
}

std::unique_ptr<juce::AccessibilityHandler> RingKnob::createAccessibilityHandler()
{
    class ValueInterface final : public juce::AccessibilityRangedNumericValueInterface
    {
    public:
        explicit ValueInterface (RingKnob& k) : knob (k) {}
        bool isReadOnly() const override { return knob.locked; }
        double getCurrentValue() const override { return knob.value; }
        void setValue (double v) override { knob.applyDiscrete (static_cast<float> (v)); }
        AccessibleValueRange getRange() const override
        {
            if (knob.spec == nullptr)
                return {};
            return { { knob.spec->minimum, knob.spec->maximum }, 0.0 };
        }

    private:
        RingKnob& knob;
    };
    return std::make_unique<juce::AccessibilityHandler> (*this, juce::AccessibilityRole::slider,
                                                         juce::AccessibilityActions {},
                                                         juce::AccessibilityHandler::Interfaces { std::make_unique<ValueInterface> (*this) });
}

HairSlider::HairSlider()
{
    setWantsKeyboardFocus (true);
    setMouseClickGrabsKeyboardFocus (false);
}

void HairSlider::setValue (float v)
{
    if (dragging)
        return;
    const float c = std::clamp (v, 0.0f, 1.0f);
    if (std::abs (c - value) > 1.0e-6f)
    {
        value = c;
        repaint();
    }
}

juce::Rectangle<float> HairSlider::track() const
{
    return getLocalBounds().toFloat().reduced (6.0f, 0.0f);
}

float HairSlider::valueAt (float x) const
{
    const auto t = track();
    return std::clamp ((x - t.getX()) / std::max (1.0f, t.getWidth()), 0.0f, 1.0f);
}

void HairSlider::paint (juce::Graphics& g)
{
    const auto& c = pal();
    const auto t = track();
    const float cy = t.getCentreY();
    const float alpha = locked ? 0.45f : 1.0f;
    g.setColour (c.surfaceContainerHighest);
    g.fillRoundedRectangle (juce::Rectangle<float> (t.getX(), cy - 1.0f, t.getWidth(), 2.0f), 1.0f);
    const float x = t.getX() + t.getWidth() * value;
    g.setColour (c.primary.withMultipliedAlpha (alpha));
    g.fillRoundedRectangle (juce::Rectangle<float> (t.getX(), cy - 1.0f, x - t.getX(), 2.0f), 1.0f);
    const float rad = dragging || hovering ? 6.0f : 5.0f;
    if (dragging)
    {
        g.setColour (c.wash);
        g.fillEllipse (juce::Rectangle<float> (22.0f, 22.0f).withCentre ({ x, cy }));
    }
    g.setColour (c.primary.withMultipliedAlpha (alpha));
    g.fillEllipse (juce::Rectangle<float> (rad * 2.0f, rad * 2.0f).withCentre ({ x, cy }));
    if (hasKeyboardFocus (false))
        drawFocusRing (g, juce::Rectangle<float> (12.0f, 12.0f).withCentre ({ x, cy }), 6.0f);
}

void HairSlider::apply (float v)
{
    value = std::clamp (v, 0.0f, 1.0f);
    if (onValueChange)
        onValueChange (value);
    repaint();
}

void HairSlider::mouseDown (const juce::MouseEvent& e)
{
    if (locked)
        return;
    dragging = true;
    if (onGestureBegin)
        onGestureBegin();
    apply (valueAt (e.position.x));
}

void HairSlider::mouseDrag (const juce::MouseEvent& e)
{
    if (! dragging)
        return;
    float v = valueAt (e.position.x);
    if (! e.mods.isShiftDown())
    {
        const float snapped = std::round (v * 20.0f) / 20.0f;
        if (std::abs (snapped - v) < 0.012f)
            v = snapped;
    }
    apply (v);
}

void HairSlider::mouseUp (const juce::MouseEvent&)
{
    if (! dragging)
        return;
    dragging = false;
    if (onGestureEnd)
        onGestureEnd();
    repaint();
}

void HairSlider::mouseDoubleClick (const juce::MouseEvent&)
{
    if (locked)
        return;
    if (onGestureBegin)
        onGestureBegin();
    apply (1.0f);
    if (onGestureEnd)
        onGestureEnd();
}

void HairSlider::mouseWheelMove (const juce::MouseEvent&, const juce::MouseWheelDetails& wheel)
{
    if (locked)
        return;
    const float delta = std::abs (wheel.deltaY) > std::abs (wheel.deltaX) ? wheel.deltaY : -wheel.deltaX;
    if (std::abs (delta) < 1.0e-4f)
        return;
    if (onGestureBegin)
        onGestureBegin();
    apply (value + delta * 0.25f);
    if (onGestureEnd)
        onGestureEnd();
}

bool HairSlider::keyPressed (const juce::KeyPress& key)
{
    if (locked)
        return false;
    const float step = key.getModifiers().isShiftDown() ? 0.01f : 0.05f;
    float next = value;
    if (key == juce::KeyPress::rightKey || key == juce::KeyPress::upKey)
        next += step;
    else if (key == juce::KeyPress::leftKey || key == juce::KeyPress::downKey)
        next -= step;
    else
        return false;
    if (onGestureBegin)
        onGestureBegin();
    apply (next);
    if (onGestureEnd)
        onGestureEnd();
    return true;
}

std::unique_ptr<juce::AccessibilityHandler> HairSlider::createAccessibilityHandler()
{
    class ValueInterface final : public juce::AccessibilityRangedNumericValueInterface
    {
    public:
        explicit ValueInterface (HairSlider& s) : slider (s) {}
        bool isReadOnly() const override { return slider.locked; }
        double getCurrentValue() const override { return slider.value; }
        void setValue (double v) override { slider.apply (static_cast<float> (v)); }
        AccessibleValueRange getRange() const override { return { { 0.0, 1.0 }, 0.01 }; }

    private:
        HairSlider& slider;
    };
    return std::make_unique<juce::AccessibilityHandler> (*this, juce::AccessibilityRole::slider,
                                                         juce::AccessibilityActions {},
                                                         juce::AccessibilityHandler::Interfaces { std::make_unique<ValueInterface> (*this) });
}

SwitchToggle::SwitchToggle (const juce::String& name)
    : juce::Button (name)
{
    setClickingTogglesState (true);
    setWantsKeyboardFocus (true);
    setMouseClickGrabsKeyboardFocus (false);
}

void SwitchToggle::paintButton (juce::Graphics& g, bool highlighted, bool)
{
    const auto& c = pal();
    const bool on = getToggleState();
    auto r = getLocalBounds().toFloat().withSizeKeepingCentre (36.0f, 20.0f);
    const float rad = r.getHeight() * 0.5f;
    if (on)
    {
        g.setColour (c.primary);
        g.fillRoundedRectangle (r, rad);
        const auto knob = juce::Rectangle<float> (14.0f, 14.0f).withCentre ({ r.getRight() - 10.0f, r.getCentreY() });
        g.setColour (c.onPrimary);
        g.fillEllipse (knob);
    }
    else
    {
        g.setColour (c.surfaceContainerHighest);
        g.fillRoundedRectangle (r, rad);
        g.setColour (c.outline);
        g.drawRoundedRectangle (r.reduced (0.75f), rad - 0.75f, 1.5f);
        const auto knob = juce::Rectangle<float> (10.0f, 10.0f).withCentre ({ r.getX() + 10.0f, r.getCentreY() });
        g.fillEllipse (knob);
    }
    if (highlighted)
    {
        g.setColour (stateLayer (0.06f));
        g.fillEllipse (juce::Rectangle<float> (28.0f, 28.0f).withCentre ({ on ? r.getRight() - 10.0f : r.getX() + 10.0f, r.getCentreY() }));
    }
    if (hasKeyboardFocus (false))
        drawFocusRing (g, r, rad);
}
}
