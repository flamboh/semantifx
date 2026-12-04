#include "Primitives.h"

#include <cmath>

namespace semantifx::ui
{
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
    setColour (juce::TextEditor::backgroundColourId, colours::raised);
    setColour (juce::TextEditor::textColourId, colours::textPrimary);
    setColour (juce::TextEditor::highlightColourId, colours::lilac.withAlpha (0.35f));
    setColour (juce::TextEditor::highlightedTextColourId, colours::textPrimary);
    setColour (juce::TextEditor::outlineColourId, colours::lineStrong);
    setColour (juce::TextEditor::focusedOutlineColourId, colours::lilac);
    setColour (juce::CaretComponent::caretColourId, colours::lilac);
    setColour (juce::Label::textColourId, colours::textSecondary);
    setColour (juce::ComboBox::backgroundColourId, colours::raised);
    setColour (juce::ComboBox::textColourId, colours::textPrimary);
    setColour (juce::ComboBox::outlineColourId, colours::lineStrong);
    setColour (juce::ComboBox::arrowColourId, colours::textSecondary);
    setColour (juce::PopupMenu::backgroundColourId, colours::panel);
    setColour (juce::PopupMenu::textColourId, colours::textPrimary);
    setColour (juce::PopupMenu::highlightedBackgroundColourId, colours::raisedHover);
    setColour (juce::PopupMenu::highlightedTextColourId, colours::textPrimary);
    setColour (juce::TextButton::buttonColourId, colours::raised);
    setColour (juce::TextButton::buttonOnColourId, colours::lilac);
    setColour (juce::TextButton::textColourOffId, colours::textPrimary);
    setColour (juce::TextButton::textColourOnId, colours::ink);
    setColour (juce::ToggleButton::textColourId, colours::textSecondary);
    setColour (juce::ToggleButton::tickColourId, colours::lilac);
    setColour (juce::ToggleButton::tickDisabledColourId, colours::textDisabled);
    setColour (juce::ListBox::backgroundColourId, colours::well);
    setColour (juce::ListBox::textColourId, colours::textPrimary);
    setColour (juce::ScrollBar::thumbColourId, colours::lineStrong);
    setColour (juce::Slider::thumbColourId, colours::lilac);
    setColour (juce::Slider::trackColourId, colours::lilac.withAlpha (0.6f));
    setColour (juce::Slider::backgroundColourId, colours::lineStrong);
    setColour (juce::TooltipWindow::backgroundColourId, colours::raised);
    setColour (juce::TooltipWindow::textColourId, colours::textPrimary);
    setColour (juce::TooltipWindow::outlineColourId, colours::lineStrong);
    setColour (juce::ResizableWindow::backgroundColourId, colours::panel);
    setColour (juce::AlertWindow::backgroundColourId, colours::panel);
    setColour (juce::AlertWindow::textColourId, colours::textPrimary);
}

void SemantiLookAndFeel::drawTooltip (juce::Graphics& g, const juce::String& text, int width, int height)
{
    auto r = juce::Rectangle<float> (0.0f, 0.0f, static_cast<float> (width), static_cast<float> (height));
    g.setColour (colours::raised);
    g.fillRoundedRectangle (r, 6.0f);
    g.setColour (colours::lineStrong);
    g.drawRoundedRectangle (r.reduced (0.5f), 6.0f, 1.0f);
    drawText (g, text, r.reduced (10.0f, 4.0f), fonts::ui (12.0f), colours::textPrimary,
              juce::Justification::centredLeft);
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
    return fonts::ui (12.0f);
}

juce::Font SemantiLookAndFeel::getComboBoxFont (juce::ComboBox&)
{
    return fonts::ui (12.0f);
}

juce::Font SemantiLookAndFeel::getTextButtonFont (juce::TextButton&, int)
{
    return fonts::ui (12.0f, fonts::Weight::medium);
}

juce::Font SemantiLookAndFeel::getPopupMenuFont()
{
    return fonts::ui (13.0f);
}

void SemantiLookAndFeel::fillTextEditorBackground (juce::Graphics& g, int width, int height, juce::TextEditor& editor)
{
    g.setColour (editor.findColour (juce::TextEditor::backgroundColourId));
    g.fillRoundedRectangle (juce::Rectangle<float> (0.0f, 0.0f, static_cast<float> (width),
                                                    static_cast<float> (height)), 6.0f);
}

void SemantiLookAndFeel::drawTextEditorOutline (juce::Graphics& g, int width, int height, juce::TextEditor& editor)
{
    if (! editor.isEnabled())
        return;
    const bool focused = editor.hasKeyboardFocus (true) && ! editor.isReadOnly();
    const auto c = editor.findColour (focused ? juce::TextEditor::focusedOutlineColourId
                                              : juce::TextEditor::outlineColourId);
    if (c.isTransparent())
        return;
    g.setColour (c);
    g.drawRoundedRectangle (juce::Rectangle<float> (0.0f, 0.0f, static_cast<float> (width),
                                                    static_cast<float> (height)).reduced (0.5f),
                            6.0f, focused ? 1.5f : 1.0f);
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

    void paint (juce::Graphics& g) override
    {
        auto r = getLocalBounds().toFloat().reduced (1.0f);
        g.setColour (colours::panel);
        g.fillRoundedRectangle (r, 10.0f);
        g.setColour (colours::lineStrong);
        g.drawRoundedRectangle (r.reduced (0.5f), 10.0f, hairline (g) * 1.5f);
        g.setColour (juce::Colours::white.withAlpha (0.04f));
        g.drawHorizontalLine (static_cast<int> (r.getY()) + 1, r.getX() + 10.0f, r.getRight() - 10.0f);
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
    g.fillAll (juce::Colours::black.withAlpha (0.45f));
    const auto fb = frame->getBounds().reduced (1);
    juce::DropShadow (juce::Colours::black.withAlpha (0.6f), 28, { 0, 10 }).drawForRectangle (g, fb);
    juce::DropShadow (juce::Colours::black.withAlpha (0.35f), 6, { 0, 2 }).drawForRectangle (g, fb);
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
    const auto area = getLocalBounds().reduced (8);
    constexpr int gap = 6;
    juce::Rectangle<int> r;

    switch (placement)
    {
        case Placement::below:
            r = { anchor.getCentreX() - w / 2, anchor.getBottom() + gap, w, h };
            if (r.getBottom() > area.getBottom() && anchor.getY() - gap - h >= area.getY())
                r.setY (anchor.getY() - gap - h);
            break;
        case Placement::above:
            r = { anchor.getCentreX() - w / 2, anchor.getY() - gap - h, w, h };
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

MenuPopover::MenuPopover (std::vector<MenuItem> menuItems, PopoverOverlay& owner)
    : items (std::move (menuItems)),
      overlay (owner)
{
    setWantsKeyboardFocus (true);
    float widest = 160.0f;
    int height = 0;
    for (const auto& item : items)
    {
        widest = std::max (widest, fonts::textWidth (fonts::ui (13.0f), item.text)
                                       + fonts::textWidth (fonts::mono (12.0f), item.shortcut) + 64.0f);
        height += kRowHeight + (item.separatorAfter ? 9 : 0);
    }
    setSize (static_cast<int> (std::ceil (widest)), height);
}

int MenuPopover::rowAt (juce::Point<int> p) const
{
    int y = 0;
    for (int i = 0; i < static_cast<int> (items.size()); ++i)
    {
        if (p.y >= y && p.y < y + kRowHeight)
            return i;
        y += kRowHeight + (items[static_cast<std::size_t> (i)].separatorAfter ? 9 : 0);
    }
    return -1;
}

void MenuPopover::paint (juce::Graphics& g)
{
    int y = 0;
    for (int i = 0; i < static_cast<int> (items.size()); ++i)
    {
        const auto& item = items[static_cast<std::size_t> (i)];
        auto row = juce::Rectangle<float> (0.0f, static_cast<float> (y), static_cast<float> (getWidth()),
                                           static_cast<float> (kRowHeight));
        if (i == hovered && item.enabled)
        {
            g.setColour (colours::raisedHover);
            g.fillRoundedRectangle (row, 6.0f);
        }
        auto inner = row.reduced (10.0f, 0.0f);
        auto tickBox = inner.removeFromLeft (18.0f);
        if (item.ticked)
        {
            juce::Path tick;
            tick.startNewSubPath (5.0f, 12.5f);
            tick.lineTo (10.0f, 17.0f);
            tick.lineTo (19.0f, 7.0f);
            drawGlyph (g, tick, tickBox.withSizeKeepingCentre (14.0f, 14.0f), colours::lilac, 1.8f);
        }
        const auto textColour = item.enabled ? item.accent : colours::textDisabled;
        drawText (g, item.text, inner, fonts::ui (13.0f), textColour);
        if (item.shortcut.isNotEmpty())
            drawText (g, item.shortcut, inner, fonts::mono (12.0f),
                      item.enabled ? colours::textTertiary : colours::textDisabled,
                      juce::Justification::centredRight);
        y += kRowHeight;
        if (item.separatorAfter)
        {
            g.setColour (colours::lineHair);
            g.fillRect (juce::Rectangle<float> (6.0f, static_cast<float> (y) + 4.0f,
                                                static_cast<float> (getWidth()) - 12.0f, hairline (g)));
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
    const auto anchor = boundsInOverlay (overlay, anchorComponent);
    overlay.show (std::make_unique<MenuPopover> (std::move (items), overlay), anchor, placement);
}

ValueEntryPopover::ValueEntryPopover (const protocol::ParameterSpec& s, float current,
                                      std::function<void (float)> onCommit, PopoverOverlay& owner)
    : spec (s),
      commit (std::move (onCommit)),
      overlay (owner)
{
    editor.setFont (fonts::mono (13.0f, fonts::Weight::medium));
    editor.setJustification (juce::Justification::centred);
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
    setSize (148, 52);
}

void ValueEntryPopover::paint (juce::Graphics& g)
{
    drawCaps (g, spec.displayName, getLocalBounds().toFloat().removeFromTop (16.0f), colours::textTertiary,
              juce::Justification::centred);
}

void ValueEntryPopover::resized()
{
    editor.setBounds (getLocalBounds().withTrimmedTop (20));
}

void ValueEntryPopover::parentHierarchyChanged()
{
    if (isShowing())
        editor.grabKeyboardFocus();
}

RaisedKey::RaisedKey (const juce::String& name)
    : juce::Button (name)
{
    setWantsKeyboardFocus (true);
    setMouseClickGrabsKeyboardFocus (false);
}

void RaisedKey::setGlyph (juce::Path g, bool filled, float strokeDu)
{
    glyph = std::move (g);
    glyphFilled = filled;
    glyphStroke = strokeDu;
    repaint();
}

void RaisedKey::setStyle (Style s)
{
    style = s;
    repaint();
}

void RaisedKey::setAccent (juce::Colour c)
{
    accent = c;
    repaint();
}

void RaisedKey::setCaption (const juce::String& c)
{
    caption = c;
    repaint();
}

void RaisedKey::setLabelFont (juce::Font f)
{
    labelFont = std::move (f);
    repaint();
}

void RaisedKey::setCornerRadius (float r)
{
    cornerRadius = r;
    repaint();
}

void RaisedKey::setUnderline (bool u)
{
    underline = u;
    repaint();
}

void RaisedKey::paintButton (juce::Graphics& g, bool highlighted, bool down)
{
    auto r = getLocalBounds().toFloat().reduced (0.5f);
    const bool enabled = isEnabled();
    const bool on = getToggleState();
    juce::Colour fill = colours::raised;
    juce::Colour fg = colours::textSecondary;

    switch (style)
    {
        case Style::primary:
            fill = ! enabled ? colours::raisedActive : (highlighted ? colours::lilacHover : colours::lilac);
            fg = enabled ? colours::ink : colours::textDisabled;
            break;
        case Style::neutral:
        case Style::flat:
            fill = on ? colours::raisedActive : (highlighted && enabled ? colours::raisedHover : colours::raised);
            fg = ! enabled ? colours::textDisabled : (on ? accent : (highlighted ? colours::textPrimary : colours::textSecondary));
            break;
        case Style::ghost:
            fill = highlighted && enabled ? colours::raisedHover : juce::Colours::transparentBlack;
            fg = ! enabled ? colours::textDisabled : (on ? accent : (highlighted ? colours::textPrimary : colours::textSecondary));
            break;
    }

    if (style == Style::ghost)
    {
        g.setColour (fill);
        g.fillRoundedRectangle (r, cornerRadius);
    }
    else if (style == Style::flat)
    {
        g.setColour (fill);
        g.fillRoundedRectangle (down ? r.translated (0.0f, 0.5f) : r, cornerRadius);
    }
    else
    {
        drawRaised (g, r, cornerRadius, fill, down && enabled);
    }

    auto content = (down && enabled ? r.translated (0.0f, 0.5f) : r).reduced (6.0f, 2.0f);
    const bool hasGlyph = ! glyph.isEmpty();
    const auto text = hasGlyph && getButtonText() == getName() ? juce::String() : getButtonText();

    if (caption.isNotEmpty())
    {
        auto top = content.removeFromTop (content.getHeight() * 0.55f);
        drawText (g, text, top, labelFont, fg, juce::Justification::centredBottom);
        drawText (g, caption, content, fonts::mono (11.0f), on ? fg : colours::textTertiary,
                  juce::Justification::centredTop);
    }
    else if (hasGlyph && text.isNotEmpty())
    {
        const float gs = std::min (18.0f, content.getHeight());
        const float tw = fonts::textWidth (labelFont, text);
        const float total = gs + 4.0f + tw;
        auto row = content.withSizeKeepingCentre (std::min (total, content.getWidth()), content.getHeight());
        drawGlyph (g, glyph, row.removeFromLeft (gs).withSizeKeepingCentre (gs, gs), fg, glyphStroke, glyphFilled);
        row.removeFromLeft (4.0f);
        drawText (g, text, row, labelFont, fg, juce::Justification::centredLeft);
    }
    else if (hasGlyph)
    {
        const float gs = std::min ({ 18.0f, r.getHeight() - 8.0f, r.getWidth() - 8.0f });
        drawGlyph (g, glyph, r.withSizeKeepingCentre (gs, gs).translated (0.0f, down && enabled ? 0.5f : 0.0f),
                   fg, glyphStroke, glyphFilled);
    }
    else
    {
        drawText (g, text, content, labelFont, fg, juce::Justification::centred);
    }

    if (underline && on)
    {
        g.setColour (accent);
        g.fillRoundedRectangle (juce::Rectangle<float> (r.getCentreX() - 9.0f, r.getBottom() - 4.0f, 18.0f, 2.0f), 1.0f);
    }

    if (hasKeyboardFocus (false))
        drawFocusRing (g, r, cornerRadius);
}

SegmentedControl::SegmentedControl (juce::StringArray l)
    : labels (std::move (l))
{
    fills.assign (static_cast<std::size_t> (labels.size()), colours::raisedActive);
    texts.assign (static_cast<std::size_t> (labels.size()), colours::textPrimary);
    enabled.assign (static_cast<std::size_t> (labels.size()), true);
    setWantsKeyboardFocus (true);
    setMouseClickGrabsKeyboardFocus (false);
}

void SegmentedControl::setSelected (int index, bool notify)
{
    const int clamped = juce::jlimit (0, labels.size() - 1, index);
    if (clamped == selected)
        return;
    selected = clamped;
    repaint();
    if (notify && onChange)
        onChange (selected);
}

void SegmentedControl::setSegmentColour (int index, juce::Colour fill, juce::Colour text)
{
    if (index < 0 || index >= labels.size())
        return;
    fills[static_cast<std::size_t> (index)] = fill;
    texts[static_cast<std::size_t> (index)] = text;
    repaint();
}

void SegmentedControl::setSegmentEnabled (int index, bool e)
{
    if (index < 0 || index >= labels.size())
        return;
    enabled[static_cast<std::size_t> (index)] = e;
    repaint();
}

void SegmentedControl::setFont (juce::Font f)
{
    font = std::move (f);
    repaint();
}

juce::Rectangle<float> SegmentedControl::segmentBounds (int index) const
{
    auto r = getLocalBounds().toFloat().reduced (2.0f);
    const float w = r.getWidth() / static_cast<float> (std::max (1, labels.size()));
    return { r.getX() + w * static_cast<float> (index), r.getY(), w, r.getHeight() };
}

int SegmentedControl::segmentAt (juce::Point<float> p) const
{
    for (int i = 0; i < labels.size(); ++i)
        if (segmentBounds (i).contains (p))
            return i;
    return -1;
}

void SegmentedControl::paint (juce::Graphics& g)
{
    auto r = getLocalBounds().toFloat();
    const float radius = compact ? 6.0f : r.getHeight() * 0.5f;
    g.setColour (colours::well);
    g.fillRoundedRectangle (r, radius);
    g.setColour (colours::lineHair);
    g.drawRoundedRectangle (r.reduced (0.5f), radius, hairline (g));

    for (int i = 0; i < labels.size(); ++i)
    {
        const auto idx = static_cast<std::size_t> (i);
        auto s = segmentBounds (i);
        const bool isSel = i == selected;
        if (isSel)
        {
            drawRaised (g, s, std::max (2.0f, radius - 2.0f), fills[idx]);
        }
        else if (i == hovered && enabled[idx])
        {
            g.setColour (colours::raisedHover.withAlpha (0.6f));
            g.fillRoundedRectangle (s, std::max (2.0f, radius - 2.0f));
        }
        const auto c = ! enabled[idx] ? colours::textDisabled
                     : isSel ? texts[idx]
                             : (i == hovered ? colours::textPrimary : colours::textSecondary);
        drawText (g, labels[i], s, font, c, juce::Justification::centred);
    }

    if (hasKeyboardFocus (false))
        drawFocusRing (g, r, radius);
}

void SegmentedControl::mouseDown (const juce::MouseEvent& e)
{
    const int s = segmentAt (e.position);
    if (s < 0 || ! enabled[static_cast<std::size_t> (s)])
        return;
    if (onPress)
        onPress (s);
    if (s != selected)
    {
        selected = s;
        repaint();
        if (onChange)
            onChange (selected);
    }
}

void SegmentedControl::mouseUp (const juce::MouseEvent& e)
{
    if (onRelease)
        onRelease (segmentAt (e.position));
}

void SegmentedControl::mouseMove (const juce::MouseEvent& e)
{
    const int s = segmentAt (e.position);
    if (s != hovered)
    {
        hovered = s;
        repaint();
    }
}

void SegmentedControl::mouseExit (const juce::MouseEvent&)
{
    hovered = -1;
    repaint();
}

bool SegmentedControl::keyPressed (const juce::KeyPress& key)
{
    if (key == juce::KeyPress::leftKey || key == juce::KeyPress::rightKey)
    {
        const int dir = key == juce::KeyPress::rightKey ? 1 : -1;
        int next = selected;
        for (int i = 0; i < labels.size(); ++i)
        {
            next = juce::jlimit (0, labels.size() - 1, next + dir);
            if (enabled[static_cast<std::size_t> (next)])
                break;
        }
        setSelected (next, true);
        return true;
    }
    return false;
}

std::unique_ptr<juce::AccessibilityHandler> SegmentedControl::createAccessibilityHandler()
{
    return std::make_unique<juce::AccessibilityHandler> (*this, juce::AccessibilityRole::group);
}

namespace
{
class KnobValueInterface final : public juce::AccessibilityRangedNumericValueInterface
{
public:
    explicit KnobValueInterface (TactileKnob& k) : knob (k) {}

    bool isReadOnly() const override { return knob.getSpec() == nullptr; }
    double getCurrentValue() const override { return knob.getValue(); }
    void setValue (double newValue) override { knob.applyDiscrete (static_cast<float> (newValue)); }

    AccessibleValueRange getRange() const override
    {
        const auto* s = knob.getSpec();
        if (s == nullptr)
            return { { 0.0, 1.0 }, 0.01 };
        const double step = s->step > 0.0f ? s->step : (s->maximum - s->minimum) / 100.0;
        return { { s->minimum, s->maximum }, step };
    }

private:
    TactileKnob& knob;
};

class FaderValueInterface final : public juce::AccessibilityRangedNumericValueInterface
{
public:
    FaderValueInterface (std::function<double()> g, std::function<void (double)> s)
        : getter (std::move (g)), setter (std::move (s)) {}

    bool isReadOnly() const override { return false; }
    double getCurrentValue() const override { return getter(); }
    void setValue (double v) override { setter (v); }
    AccessibleValueRange getRange() const override { return { { 0.0, 1.0 }, 0.01 }; }

private:
    std::function<double()> getter;
    std::function<void (double)> setter;
};

const protocol::ParameterSpec kAmountSpec {
    "amount", "ratio", "Amount", 0.0f, 1.0f, 1.0f, 0.0f, 0.001f, false, protocol::MorphCurve::Linear, false
};

constexpr float kArcStart = -0.75f * juce::MathConstants<float>::pi;
constexpr float kArcEnd = 0.75f * juce::MathConstants<float>::pi;
}

TactileKnob::TactileKnob()
{
    setWantsKeyboardFocus (true);
    setMouseClickGrabsKeyboardFocus (true);
    setRepaintsOnMouseActivity (false);
}

void TactileKnob::setBinding (const KnobBinding& b)
{
    binding = b;
    setTitle (b.label);
    repaint();
}

void TactileKnob::setValues (float setValue, float effectiveValue, float suggestedValue, bool showEffective)
{
    if (dragging)
    {
        effective = effectiveValue;
        suggested = suggestedValue;
        showEffectiveArc = showEffective;
        repaint();
        return;
    }
    const bool changed = ! juce::approximatelyEqual (value, setValue)
                      || ! juce::approximatelyEqual (effective, effectiveValue)
                      || showEffective != showEffectiveArc
                      || (std::isnan (suggested) != std::isnan (suggestedValue))
                      || (! std::isnan (suggested) && ! juce::approximatelyEqual (suggested, suggestedValue));
    value = setValue;
    effective = effectiveValue;
    suggested = suggestedValue;
    showEffectiveArc = showEffective;
    if (changed)
        repaint();
}

void TactileKnob::setEditLocked (bool l)
{
    if (locked != l)
    {
        locked = l;
        setMouseCursor (l ? juce::MouseCursor::NormalCursor : juce::MouseCursor::UpDownResizeCursor);
        repaint();
    }
}

juce::Point<float> TactileKnob::centre() const noexcept
{
    return { static_cast<float> (getWidth()) * 0.5f, 34.0f };
}

float TactileKnob::originNorm() const noexcept
{
    if (binding.spec == nullptr)
        return 0.0f;
    if (binding.spec->morph == protocol::MorphCurve::None)
        return 0.0f;
    return paramToNorm (*binding.spec, binding.spec->neutralValue);
}

void TactileKnob::paint (juce::Graphics& g)
{
    if (binding.spec == nullptr)
        return;
    const auto& spec = *binding.spec;
    const auto c = centre();
    const float bodyR = 22.0f;
    const float trackR = 28.5f;
    const float alpha = locked ? 0.55f : 1.0f;
    const auto idColour = binding.colour.withMultipliedAlpha (alpha);

    juce::Path track;
    track.addCentredArc (c.x, c.y, trackR, trackR, 0.0f, kArcStart, kArcEnd, true);
    g.setColour (hovering && ! locked ? colours::lineStrong.brighter (0.25f) : colours::lineStrong);
    g.strokePath (track, juce::PathStrokeType (3.0f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));

    const float vNorm = paramToNorm (spec, value);
    const float oNorm = originNorm();
    auto angleFor = [] (float n) { return kArcStart + n * (kArcEnd - kArcStart); };

    if (std::abs (vNorm - oNorm) > 0.0005f)
    {
        juce::Path arc;
        arc.addCentredArc (c.x, c.y, trackR, trackR, 0.0f, angleFor (std::min (vNorm, oNorm)),
                           angleFor (std::max (vNorm, oNorm)), true);
        g.setColour (idColour);
        g.strokePath (arc, juce::PathStrokeType (3.0f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
    }
    else
    {
        const float a = angleFor (oNorm);
        g.setColour (idColour);
        g.fillEllipse (juce::Rectangle<float> (3.0f, 3.0f).withCentre (
            { c.x + trackR * std::sin (a), c.y - trackR * std::cos (a) }));
    }

    if (showEffectiveArc && spec.morph != protocol::MorphCurve::None)
    {
        const float eNorm = paramToNorm (spec, effective);
        const float innerR = trackR - 4.0f;
        if (std::abs (eNorm - oNorm) > 0.0005f)
        {
            juce::Path eff;
            eff.addCentredArc (c.x, c.y, innerR, innerR, 0.0f, angleFor (std::min (eNorm, oNorm)),
                               angleFor (std::max (eNorm, oNorm)), true);
            g.setColour (colours::rose.withMultipliedAlpha (0.9f * alpha));
            g.strokePath (eff, juce::PathStrokeType (1.5f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
        }
    }

    if (! std::isnan (suggested))
    {
        const float a = angleFor (paramToNorm (spec, suggested));
        const juce::Point<float> dir { std::sin (a), -std::cos (a) };
        g.setColour (colours::rose);
        g.drawLine ({ c + dir * (trackR - 3.0f), c + dir * (trackR + 3.5f) }, 2.0f);
    }

    const auto body = juce::Rectangle<float> (bodyR * 2.0f, bodyR * 2.0f).withCentre (c);
    g.setColour (colours::shadow.withAlpha (0.5f));
    g.fillEllipse (body.translated (0.0f, 1.5f));
    juce::ColourGradient grad (colours::raisedHover, c.x, body.getY(), colours::raised, c.x, body.getBottom(), false);
    g.setGradientFill (grad);
    g.fillEllipse (body);
    g.setColour (juce::Colours::white.withAlpha (0.06f));
    g.drawEllipse (body.reduced (0.5f), hairline (g));

    const float a = angleFor (vNorm);
    const juce::Point<float> dir { std::sin (a), -std::cos (a) };
    g.setColour (colours::textPrimary.withMultipliedAlpha (alpha));
    g.drawLine ({ c + dir * 7.0f, c + dir * (bodyR - 4.0f) }, 2.0f);

    if (! spec.clapOptimizable)
    {
        const float la = 0.75f * juce::MathConstants<float>::pi;
        const juce::Point<float> lp { c.x + (trackR + 2.0f) * std::sin (la), c.y - (trackR + 2.0f) * std::cos (la) };
        drawGlyph (g, glyphs::padlock(), juce::Rectangle<float> (11.0f, 11.0f).withCentre (lp.translated (6.0f, 2.0f)),
                   colours::textSecondary.withMultipliedAlpha (0.9f * alpha), 1.5f);
    }

    auto labelRow = juce::Rectangle<float> (0.0f, 65.0f, static_cast<float> (getWidth()), 13.0f);
    drawCaps (g, binding.label, labelRow, colours::textSecondary.withMultipliedAlpha (alpha),
              juce::Justification::centred);

    auto valueRow = juce::Rectangle<float> (0.0f, 79.0f, static_cast<float> (getWidth()), 15.0f);
    const auto parts = format::parameterSplit (spec, value);
    const auto numFont = fonts::mono (12.0f, fonts::Weight::medium);
    const auto unitFont = fonts::ui (11.0f);
    const float nw = fonts::textWidth (numFont, parts.first);
    const float uw = parts.second.isNotEmpty() ? fonts::textWidth (unitFont, parts.second) + 3.0f : 0.0f;
    const float x0 = valueRow.getCentreX() - 0.5f * (nw + uw);
    drawText (g, parts.first, { x0, valueRow.getY(), nw + 1.0f, valueRow.getHeight() }, numFont,
              (dragging ? colours::textPrimary : colours::textPrimary.withAlpha (0.88f)).withMultipliedAlpha (alpha));
    if (uw > 0.0f)
        drawText (g, parts.second, { x0 + nw + 3.0f, valueRow.getY(), uw, valueRow.getHeight() }, unitFont,
                  colours::textTertiary.withMultipliedAlpha (alpha));
    if (dragging)
    {
        g.setColour (binding.colour);
        g.fillRoundedRectangle (juce::Rectangle<float> (x0, valueRow.getBottom(), nw + uw, 2.0f), 1.0f);
    }

    if (hasKeyboardFocus (false))
    {
        g.setColour (colours::lilac);
        g.drawEllipse (body.expanded (9.0f), 1.5f);
    }
}

void TactileKnob::mouseEnter (const juce::MouseEvent&)
{
    hovering = true;
    repaint();
}

void TactileKnob::mouseExit (const juce::MouseEvent&)
{
    hovering = false;
    repaint();
}

void TactileKnob::applyNorm (float norm)
{
    if (binding.spec == nullptr)
        return;
    const float v = normToParam (*binding.spec, norm);
    if (juce::approximatelyEqual (v, value))
        return;
    value = v;
    repaint();
    if (onValueChange)
        onValueChange (v);
}

void TactileKnob::applyDiscrete (float newValue)
{
    if (binding.spec == nullptr || locked)
        return;
    const float v = std::clamp (newValue, binding.spec->minimum, binding.spec->maximum);
    if (onGestureBegin)
        onGestureBegin();
    value = v;
    if (onValueChange)
        onValueChange (v);
    if (onGestureEnd)
        onGestureEnd();
    repaint();
}

void TactileKnob::openValueEntry()
{
    if (overlay == nullptr || binding.spec == nullptr || locked)
        return;
    juce::Component::SafePointer<TactileKnob> safe (this);
    overlay->show (std::make_unique<ValueEntryPopover> (*binding.spec, value,
                                                        [safe] (float v)
                                                        {
                                                            if (safe != nullptr)
                                                                safe->applyDiscrete (v);
                                                        },
                                                        *overlay),
                   boundsInOverlay (*overlay, *this), PopoverOverlay::Placement::below);
}

void TactileKnob::openContextMenu()
{
    if (overlay == nullptr || binding.spec == nullptr)
        return;
    juce::Component::SafePointer<TactileKnob> safe (this);
    const auto neutral = binding.spec->neutralValue;
    const auto sugg = suggested;
    std::vector<MenuItem> items;
    items.push_back ({ "Reset to neutral", "dbl-click", [safe, neutral] { if (safe) safe->applyDiscrete (neutral); }, ! locked });
    items.push_back ({ "Type value", juce::String::fromUTF8 ("\xe2\x8c\xa5 click"), [safe] { if (safe) safe->openValueEntry(); }, ! locked });
    items.push_back ({ "Revert to suggestion", {}, [safe, sugg] { if (safe) safe->applyDiscrete (sugg); },
                       ! locked && ! std::isnan (sugg) });
    MenuPopover::open (*overlay, *this, std::move (items));
}

void TactileKnob::mouseDown (const juce::MouseEvent& e)
{
    if (binding.spec == nullptr)
        return;
    if (e.mods.isPopupMenu())
    {
        openContextMenu();
        return;
    }
    if (locked)
        return;
    if (e.mods.isAltDown())
    {
        openValueEntry();
        return;
    }
    dragging = true;
    dragNorm = paramToNorm (*binding.spec, value);
    lastDragY = e.position.y;
    if (onGestureBegin)
        onGestureBegin();
    repaint();
}

void TactileKnob::mouseDrag (const juce::MouseEvent& e)
{
    if (! dragging || binding.spec == nullptr)
        return;
    const float dy = lastDragY - e.position.y;
    lastDragY = e.position.y;
    const float scale = e.mods.isShiftDown() ? 0.1f : 1.0f;
    dragNorm = std::clamp (dragNorm + dy / 200.0f * scale, 0.0f, 1.0f);
    applyNorm (dragNorm);
}

void TactileKnob::mouseUp (const juce::MouseEvent&)
{
    if (! dragging)
        return;
    dragging = false;
    if (onGestureEnd)
        onGestureEnd();
    repaint();
}

void TactileKnob::mouseDoubleClick (const juce::MouseEvent& e)
{
    if (binding.spec == nullptr || locked || e.mods.isPopupMenu())
        return;
    applyDiscrete (binding.spec->neutralValue);
}

void TactileKnob::mouseWheelMove (const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel)
{
    if (wheel.isInertial || binding.spec == nullptr || locked)
        return;
    const float raw = std::abs (wheel.deltaY) > std::abs (wheel.deltaX) ? wheel.deltaY : -wheel.deltaX;
    if (juce::approximatelyEqual (raw, 0.0f))
        return;
    const float fine = e.mods.isShiftDown() ? 0.1f : 1.0f;
    const float delta = wheel.isSmooth ? raw * 0.35f * fine : (raw > 0.0f ? 0.01f : -0.01f) * fine;
    if (! wheelGesture)
    {
        wheelGesture = true;
        if (onGestureBegin)
            onGestureBegin();
    }
    applyNorm (std::clamp (paramToNorm (*binding.spec, value) + delta, 0.0f, 1.0f));
    startTimer (450);
}

void TactileKnob::timerCallback()
{
    stopTimer();
    if (wheelGesture)
    {
        wheelGesture = false;
        if (onGestureEnd)
            onGestureEnd();
    }
}

bool TactileKnob::keyPressed (const juce::KeyPress& key)
{
    if (binding.spec == nullptr)
        return false;
    if (key == juce::KeyPress::returnKey)
    {
        openValueEntry();
        return true;
    }
    const bool up = key.getKeyCode() == juce::KeyPress::upKey || key.getKeyCode() == juce::KeyPress::rightKey;
    const bool down = key.getKeyCode() == juce::KeyPress::downKey || key.getKeyCode() == juce::KeyPress::leftKey;
    if (! up && ! down)
        return false;
    if (key.getModifiers().isAltDown() || key.getModifiers().isCommandDown())
        return false;
    const float step = key.getModifiers().isShiftDown() ? 0.001f : 0.01f;
    const float n = std::clamp (paramToNorm (*binding.spec, value) + (up ? step : -step), 0.0f, 1.0f);
    applyDiscrete (normToParam (*binding.spec, n));
    return true;
}

std::unique_ptr<juce::AccessibilityHandler> TactileKnob::createAccessibilityHandler()
{
    return std::make_unique<juce::AccessibilityHandler> (
        *this, juce::AccessibilityRole::slider, juce::AccessibilityActions {},
        juce::AccessibilityHandler::Interfaces { std::make_unique<KnobValueInterface> (*this) });
}

AmountFader::AmountFader()
{
    setWantsKeyboardFocus (true);
    setMouseClickGrabsKeyboardFocus (false);
    setTitle ("Amount");
}

void AmountFader::setValue (float v)
{
    if (dragging)
        return;
    const float c = std::clamp (v, 0.0f, 1.0f);
    if (! juce::approximatelyEqual (c, value))
    {
        value = c;
        repaint();
    }
}

void AmountFader::setEditLocked (bool l)
{
    if (locked != l)
    {
        locked = l;
        repaint();
    }
}

juce::Rectangle<float> AmountFader::trackBounds() const
{
    return { 8.0f, 25.0f, static_cast<float> (getWidth()) - 16.0f, 4.0f };
}

float AmountFader::snap (float v) const noexcept
{
    for (const float d : { 0.0f, 0.5f, 1.0f })
        if (std::abs (v - d) <= 0.02f)
            return d;
    return v;
}

void AmountFader::apply (float v)
{
    const float c = std::clamp (v, 0.0f, 1.0f);
    if (juce::approximatelyEqual (c, value))
        return;
    value = c;
    repaint();
    if (onValueChange)
        onValueChange (c);
}

void AmountFader::paint (juce::Graphics& g)
{
    const bool reduced = value < 0.995f;
    const auto accent = reduced ? colours::rose : colours::lilac;
    const float alpha = locked ? 0.55f : 1.0f;
    auto r = getLocalBounds().toFloat();
    auto label = r.removeFromTop (16.0f).reduced (2.0f, 0.0f);
    drawCaps (g, "Amount", label, colours::textSecondary.withMultipliedAlpha (alpha));
    drawText (g, juce::String (juce::roundToInt (value * 100.0f)) + " %", label, fonts::mono (12.0f, fonts::Weight::medium),
              (reduced ? colours::rose : colours::textPrimary).withMultipliedAlpha (alpha), juce::Justification::centredRight);

    const auto t = trackBounds();
    g.setColour (colours::lineStrong);
    g.fillRoundedRectangle (t, 2.0f);
    g.setColour (accent.withMultipliedAlpha (alpha));
    g.fillRoundedRectangle (t.withWidth (t.getWidth() * value), 2.0f);

    for (const float d : { 0.0f, 0.5f, 1.0f })
    {
        const float x = t.getX() + t.getWidth() * d;
        g.setColour (colours::textTertiary.withAlpha (0.8f));
        g.fillRect (juce::Rectangle<float> (x - 0.5f, t.getBottom() + 4.0f, 1.0f, 3.0f));
    }

    const auto thumb = juce::Rectangle<float> (14.0f, 14.0f).withCentre ({ t.getX() + t.getWidth() * value, t.getCentreY() });
    g.setColour (colours::shadow.withAlpha (0.5f));
    g.fillEllipse (thumb.translated (0.0f, 1.0f));
    g.setColour (dragging ? colours::textPrimary : colours::raisedHover.brighter (0.35f));
    g.fillEllipse (thumb);
    g.setColour (accent.withMultipliedAlpha (alpha));
    g.drawEllipse (thumb.reduced (1.0f), 1.5f);

    if (hasKeyboardFocus (false))
        drawFocusRing (g, getLocalBounds().toFloat().reduced (2.0f), 6.0f);
}

void AmountFader::mouseDown (const juce::MouseEvent& e)
{
    if (locked)
        return;
    if (e.mods.isAltDown() && overlay != nullptr)
    {
        juce::Component::SafePointer<AmountFader> safe (this);
        overlay->show (std::make_unique<ValueEntryPopover> (kAmountSpec, value,
                                                            [safe] (float v)
                                                            {
                                                                if (safe == nullptr)
                                                                    return;
                                                                if (safe->onGestureBegin) safe->onGestureBegin();
                                                                safe->apply (v);
                                                                if (safe->onGestureEnd) safe->onGestureEnd();
                                                            },
                                                            *overlay),
                       boundsInOverlay (*overlay, *this), PopoverOverlay::Placement::below);
        return;
    }
    dragging = true;
    if (onGestureBegin)
        onGestureBegin();
    const auto t = trackBounds();
    const float thumbX = t.getX() + t.getWidth() * value;
    if (std::abs (e.position.x - thumbX) > 9.0f)
        apply ((e.position.x - t.getX()) / t.getWidth());
    dragValue = value;
    lastX = e.position.x;
    repaint();
}

void AmountFader::mouseDrag (const juce::MouseEvent& e)
{
    if (! dragging)
        return;
    const auto t = trackBounds();
    const float dx = e.position.x - lastX;
    lastX = e.position.x;
    dragValue = std::clamp (dragValue + dx / t.getWidth() * (e.mods.isShiftDown() ? 0.1f : 1.0f), 0.0f, 1.0f);
    apply (e.mods.isShiftDown() ? dragValue : snap (dragValue));
}

void AmountFader::mouseUp (const juce::MouseEvent&)
{
    if (! dragging)
        return;
    dragging = false;
    if (onGestureEnd)
        onGestureEnd();
    repaint();
}

void AmountFader::mouseDoubleClick (const juce::MouseEvent&)
{
    if (locked)
        return;
    if (onGestureBegin)
        onGestureBegin();
    apply (1.0f);
    if (onGestureEnd)
        onGestureEnd();
}

void AmountFader::mouseWheelMove (const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel)
{
    if (wheel.isInertial || locked)
        return;
    const float raw = std::abs (wheel.deltaX) > std::abs (wheel.deltaY) ? -wheel.deltaX : wheel.deltaY;
    if (juce::approximatelyEqual (raw, 0.0f))
        return;
    const float fine = e.mods.isShiftDown() ? 0.1f : 1.0f;
    const float delta = wheel.isSmooth ? raw * 0.35f * fine : (raw > 0.0f ? 0.01f : -0.01f) * fine;
    if (! wheelGesture)
    {
        wheelGesture = true;
        if (onGestureBegin)
            onGestureBegin();
    }
    apply (value + delta);
    startTimer (450);
}

void AmountFader::timerCallback()
{
    stopTimer();
    if (wheelGesture)
    {
        wheelGesture = false;
        if (onGestureEnd)
            onGestureEnd();
    }
}

bool AmountFader::keyPressed (const juce::KeyPress& key)
{
    const int code = key.getKeyCode();
    if (code != juce::KeyPress::leftKey && code != juce::KeyPress::rightKey
        && code != juce::KeyPress::upKey && code != juce::KeyPress::downKey)
        return false;
    if (locked)
        return true;
    const float step = key.getModifiers().isShiftDown() ? 0.001f : 0.01f;
    const bool up = code == juce::KeyPress::rightKey || code == juce::KeyPress::upKey;
    if (onGestureBegin)
        onGestureBegin();
    apply (value + (up ? step : -step));
    if (onGestureEnd)
        onGestureEnd();
    return true;
}

std::unique_ptr<juce::AccessibilityHandler> AmountFader::createAccessibilityHandler()
{
    juce::Component::SafePointer<AmountFader> safe (this);
    return std::make_unique<juce::AccessibilityHandler> (
        *this, juce::AccessibilityRole::slider, juce::AccessibilityActions {},
        juce::AccessibilityHandler::Interfaces { std::make_unique<FaderValueInterface> (
            [safe] { return safe != nullptr ? static_cast<double> (safe->getValue()) : 0.0; },
            [safe] (double v)
            {
                if (safe == nullptr)
                    return;
                if (safe->onGestureBegin) safe->onGestureBegin();
                safe->apply (static_cast<float> (v));
                if (safe->onGestureEnd) safe->onGestureEnd();
            }) });
}

void LedMeter::setLevels (float lit, float flicker, juce::Colour colour, bool active)
{
    litFraction = std::clamp (lit, 0.0f, 1.0f);
    flickerAmount = std::clamp (flicker, 0.0f, 1.0f);
    ledColour = colour;
    isActive = active;
    repaint();
}

void LedMeter::paint (juce::Graphics& g)
{
    auto r = getLocalBounds().toFloat();
    drawWell (g, r, 5.0f);
    constexpr int kSteps = 16;
    auto inner = r.reduced (5.0f, 5.0f);
    const float gap = 2.0f;
    const float w = (inner.getWidth() - gap * static_cast<float> (kSteps - 1)) / static_cast<float> (kSteps);
    const int litCount = juce::roundToInt (litFraction * static_cast<float> (kSteps));
    for (int i = 0; i < kSteps; ++i)
    {
        const auto cell = juce::Rectangle<float> (inner.getX() + static_cast<float> (i) * (w + gap), inner.getY(), w, inner.getHeight());
        const bool lit = i < litCount && isActive;
        float a = 0.1f;
        if (lit)
        {
            const float hash = std::fmod (std::sin (static_cast<float> (i) * 12.9898f + flickerAmount * 78.233f) * 43758.5453f, 1.0f);
            a = 0.55f + 0.45f * (1.0f - flickerAmount * std::abs (hash));
        }
        else if (i < litCount)
        {
            a = 0.22f;
        }
        g.setColour (ledColour.withAlpha (a));
        g.fillRoundedRectangle (cell, 1.5f);
    }
}
}
