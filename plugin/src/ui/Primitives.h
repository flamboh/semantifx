#pragma once

#include "Theme.h"

#include <juce_gui_basics/juce_gui_basics.h>

#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

namespace semantifx::ui
{
class AnimationClock final
{
public:
    static constexpr double kLiveFrameSeconds = 1.0 / 30.0;

    struct Client
    {
        virtual ~Client() = default;
        virtual void animationTick (double dtSeconds, bool liveFrame) = 0;
    };

    void attachTo (juce::Component& host);
    void detach();
    void add (Client* client);
    void remove (Client* client);
    void advance (double dtSeconds);
    double now() const noexcept { return elapsed; }
    void setReducedMotion (bool shouldReduce) noexcept { reducedMotion = shouldReduce; }
    bool isReducedMotion() const noexcept { return reducedMotion; }

private:
    void onVBlank (double timestampSeconds);

    std::unique_ptr<juce::VBlankAttachment> attachment;
    std::vector<Client*> clients;
    double lastTimestamp { -1.0 };
    double liveAccumulator { 0.0 };
    double elapsed { 0.0 };
    bool reducedMotion { false };
};

class SemantiLookAndFeel final : public juce::LookAndFeel_V4
{
public:
    SemantiLookAndFeel();

    void applyTheme();
    void drawTooltip (juce::Graphics& g, const juce::String& text, int width, int height) override;
    juce::Rectangle<int> getTooltipBounds (const juce::String& tipText, juce::Point<int> screenPos,
                                           juce::Rectangle<int> parentArea) override;
    juce::Font getLabelFont (juce::Label&) override;
    juce::Font getComboBoxFont (juce::ComboBox&) override;
    juce::Font getTextButtonFont (juce::TextButton&, int buttonHeight) override;
    juce::Font getPopupMenuFont() override;
    void fillTextEditorBackground (juce::Graphics& g, int width, int height, juce::TextEditor& editor) override;
    void drawTextEditorOutline (juce::Graphics& g, int width, int height, juce::TextEditor& editor) override;
    void drawCornerResizer (juce::Graphics& g, int w, int h, bool isMouseOver, bool isMouseDragging) override;
};

class PopoverOverlay final : public juce::Component
{
public:
    enum class Placement
    {
        below,
        above,
        right,
        left,
        centred,
        belowRight,
        aboveLeft,
        aboveRight,
    };

    PopoverOverlay();
    ~PopoverOverlay() override;

    void show (std::unique_ptr<juce::Component> content,
               juce::Rectangle<int> anchorInOverlay,
               Placement placement,
               std::function<void()> onDismissed = {},
               bool modalScrim = false);
    void dismiss();
    void closeNow();
    bool isOpen() const noexcept { return frame != nullptr; }
    juce::Component* getContent() const noexcept;
    juce::Rectangle<int> getContentBoundsInOverlay() const;

    void paint (juce::Graphics& g) override;
    void resized() override;
    void mouseDown (const juce::MouseEvent& e) override;
    bool keyPressed (const juce::KeyPress& key) override;

private:
    class Frame;

    void layoutFrame();

    std::unique_ptr<Frame> frame;
    juce::Rectangle<int> anchor;
    Placement placement { Placement::below };
    std::function<void()> dismissCallback;
    juce::Component::SafePointer<juce::Component> previousFocus;
    bool scrim { false };
};

juce::Rectangle<int> boundsInOverlay (PopoverOverlay& overlay, juce::Component& c);

struct MenuItem
{
    juce::String text;
    juce::String detail;
    std::function<void()> action;
    bool enabled { true };
    bool ticked { false };
    bool separatorAfter { false };
    bool destructive { false };
    int icon { -1 };
};

class MenuPopover final : public juce::Component
{
public:
    MenuPopover (std::vector<MenuItem> items, PopoverOverlay& overlay, int minWidth = 168);

    void paint (juce::Graphics& g) override;
    void mouseMove (const juce::MouseEvent& e) override;
    void mouseExit (const juce::MouseEvent& e) override;
    void mouseUp (const juce::MouseEvent& e) override;
    bool keyPressed (const juce::KeyPress& key) override;

    static void open (PopoverOverlay& overlay, juce::Component& anchorComponent,
                      std::vector<MenuItem> items,
                      PopoverOverlay::Placement placement = PopoverOverlay::Placement::below);
    static void openAt (PopoverOverlay& overlay, juce::Rectangle<int> anchorInOverlay,
                        std::vector<MenuItem> items,
                        PopoverOverlay::Placement placement = PopoverOverlay::Placement::below);

private:
    int rowAt (juce::Point<int> p) const;
    int rowHeight (int index) const;
    void trigger (int row);

    std::vector<MenuItem> items;
    PopoverOverlay& overlay;
    int hovered { -1 };
    bool hasDetail { false };
};

class ValueEntryPopover final : public juce::Component
{
public:
    ValueEntryPopover (const protocol::ParameterSpec& spec, const juce::String& label, float current,
                       std::function<void (float)> onCommit, PopoverOverlay& overlay);

    void paint (juce::Graphics& g) override;
    void resized() override;
    void parentHierarchyChanged() override;

private:
    const protocol::ParameterSpec& spec;
    juce::String label;
    std::function<void (float)> commit;
    PopoverOverlay& overlay;
    juce::TextEditor editor;
};

class IconButton : public juce::Button
{
public:
    enum class Style
    {
        plain,
        tonal,
        filled,
    };

    explicit IconButton (const juce::String& name, juce::Path glyph = {});

    void setGlyph (juce::Path newGlyph, bool filled = false);
    void setStyle (Style s) noexcept { style = s; repaint(); }
    void setActive (bool a) noexcept { active = a; repaint(); }
    bool isActive() const noexcept { return active; }
    void setGlyphSize (float s) noexcept { glyphSize = s; repaint(); }
    void setCornerRadius (float r) noexcept { radius = r; repaint(); }
    void setDot (juce::Colour c) noexcept { dot = c; repaint(); }
    void setActiveColour (juce::Colour c) noexcept { activeColour = c; hasActiveColour = true; repaint(); }

    void paintButton (juce::Graphics& g, bool highlighted, bool down) override;

protected:
    juce::Path glyph;
    bool glyphFilled { false };
    Style style { Style::plain };
    bool active { false };
    float glyphSize { 16.0f };
    float radius { -1.0f };
    juce::Colour dot { juce::Colours::transparentBlack };
    juce::Colour activeColour;
    bool hasActiveColour { false };
};

class TextPill : public juce::Button
{
public:
    enum class Style
    {
        tonal,
        tertiary,
        primary,
        outline,
        quiet,
    };

    explicit TextPill (const juce::String& text, Style style = Style::tonal);

    void setStyle (Style s) noexcept { style = s; repaint(); }
    void setLeadingGlyph (juce::Path p, bool filled = false) { leading = std::move (p); leadingFilled = filled; hasLeading = true; repaint(); }
    void setTrailingGlyph (juce::Path p) { trailing = std::move (p); hasTrailing = true; repaint(); }
    void setFontSize (float s) noexcept { fontSize = s; repaint(); }
    void setSelectedLook (bool on) noexcept { selectedLook = on; repaint(); }
    float idealWidth() const;

    void paintButton (juce::Graphics& g, bool highlighted, bool down) override;

private:
    Style style;
    juce::Path leading;
    juce::Path trailing;
    bool leadingFilled { false };
    bool hasLeading { false };
    bool hasTrailing { false };
    bool selectedLook { false };
    float fontSize { 12.5f };
};

class PillSegments final : public juce::Component,
                           public juce::TooltipClient
{
public:
    explicit PillSegments (juce::StringArray labels);

    void setLabels (juce::StringArray labels);
    void setSelected (int index, bool notify = false);
    int getSelected() const noexcept { return selected; }
    void setSegmentEnabled (int index, bool enabled);
    void setFontSize (float s) noexcept { fontSize = s; repaint(); }
    void setSegmentPadding (float p) noexcept { segmentPad = p; repaint(); }
    void setSegmentTooltip (int index, const juce::String& tip);
    float idealWidth() const;

    std::function<void (int)> onChange;

    void paint (juce::Graphics& g) override;
    void mouseDown (const juce::MouseEvent& e) override;
    void mouseMove (const juce::MouseEvent& e) override;
    void mouseExit (const juce::MouseEvent& e) override;
    bool keyPressed (const juce::KeyPress& key) override;
    juce::String getTooltipFor (juce::Point<int> p) const;
    juce::String getTooltip() override { return getTooltipFor (getMouseXYRelative()); }
    std::unique_ptr<juce::AccessibilityHandler> createAccessibilityHandler() override;

private:
    int segmentAt (juce::Point<float> p) const;
    juce::Rectangle<float> segmentBounds (int index) const;
    std::vector<float> segmentWidths() const;

    juce::StringArray labels;
    std::vector<bool> enabled;
    std::vector<juce::String> tooltips;
    float fontSize { 12.5f };
    float segmentPad { 11.0f };
    int selected { 0 };
    int hovered { -1 };
};

class RingKnob final : public juce::Component,
                       public juce::SettableTooltipClient
{
public:
    enum class Size
    {
        full,
        compact,
    };

    RingKnob();

    void bind (const protocol::ParameterSpec* spec, const juce::String& label, Size size);
    void setValue (float v);
    void setGhost (std::optional<float> committed);
    void setHot (bool h) noexcept { hot = h; repaint(); }
    void setEditLocked (bool l) noexcept { locked = l; repaint(); }
    void setOverlay (PopoverOverlay* o) noexcept { overlay = o; }
    void setValueFormatter (std::function<juce::String (float)> f) { formatter = std::move (f); repaint(); }
    void setDragSnapper (std::function<float (float)> f) { snapper = std::move (f); }
    const protocol::ParameterSpec* getSpec() const noexcept { return spec; }
    float getValue() const noexcept { return value; }
    float idealWidth() const;
    juce::String valueText() const;

    std::function<void()> onGestureBegin;
    std::function<void (float)> onValueChange;
    std::function<void()> onGestureEnd;
    std::function<void()> onTouched;

    void paint (juce::Graphics& g) override;
    void mouseEnter (const juce::MouseEvent& e) override;
    void mouseExit (const juce::MouseEvent& e) override;
    void mouseDown (const juce::MouseEvent& e) override;
    void mouseDrag (const juce::MouseEvent& e) override;
    void mouseUp (const juce::MouseEvent& e) override;
    void mouseDoubleClick (const juce::MouseEvent& e) override;
    void mouseWheelMove (const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel) override;
    bool keyPressed (const juce::KeyPress& key) override;
    void focusGained (FocusChangeType) override { repaint(); }
    void focusLost (FocusChangeType) override { repaint(); }
    std::unique_ptr<juce::AccessibilityHandler> createAccessibilityHandler() override;

    void openValueEntry();
    void applyDiscrete (float newValue);

private:
    float ringSize() const noexcept { return size == Size::full ? 40.0f : 26.0f; }
    juce::Rectangle<float> ringBounds() const noexcept;
    juce::Rectangle<float> valueBounds() const noexcept;
    float originNorm() const noexcept;
    void applyNorm (float norm);

    const protocol::ParameterSpec* spec { nullptr };
    juce::String label;
    Size size { Size::full };
    PopoverOverlay* overlay { nullptr };
    std::function<juce::String (float)> formatter;
    std::function<float (float)> snapper;
    float value { 0.0f };
    std::optional<float> ghost;
    bool hot { false };
    bool locked { false };
    bool hovering { false };
    bool dragging { false };
    bool dragMoved { false };
    float dragNorm { 0.0f };
    float lastDragY { 0.0f };
};

class HairSlider final : public juce::Component
{
public:
    HairSlider();

    void setValue (float v);
    float getValue() const noexcept { return value; }
    void setEditLocked (bool l) noexcept { locked = l; repaint(); }

    std::function<void()> onGestureBegin;
    std::function<void (float)> onValueChange;
    std::function<void()> onGestureEnd;

    void paint (juce::Graphics& g) override;
    void mouseDown (const juce::MouseEvent& e) override;
    void mouseDrag (const juce::MouseEvent& e) override;
    void mouseUp (const juce::MouseEvent& e) override;
    void mouseDoubleClick (const juce::MouseEvent& e) override;
    void mouseWheelMove (const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel) override;
    void mouseEnter (const juce::MouseEvent&) override { hovering = true; repaint(); }
    void mouseExit (const juce::MouseEvent&) override { hovering = false; repaint(); }
    bool keyPressed (const juce::KeyPress& key) override;
    std::unique_ptr<juce::AccessibilityHandler> createAccessibilityHandler() override;

private:
    juce::Rectangle<float> track() const;
    float valueAt (float x) const;
    void apply (float v);

    float value { 1.0f };
    bool dragging { false };
    bool locked { false };
    bool hovering { false };
};

class SwitchToggle final : public juce::Button
{
public:
    explicit SwitchToggle (const juce::String& name);
    void paintButton (juce::Graphics& g, bool highlighted, bool down) override;
};
}
