#pragma once

#include "Theme.h"

#include <juce_gui_basics/juce_gui_basics.h>

#include <functional>
#include <limits>
#include <memory>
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

    void drawTooltip (juce::Graphics& g, const juce::String& text, int width, int height) override;
    juce::Rectangle<int> getTooltipBounds (const juce::String& tipText, juce::Point<int> screenPos,
                                           juce::Rectangle<int> parentArea) override;
    juce::Font getLabelFont (juce::Label&) override;
    juce::Font getComboBoxFont (juce::ComboBox&) override;
    juce::Font getTextButtonFont (juce::TextButton&, int buttonHeight) override;
    juce::Font getPopupMenuFont() override;
    void fillTextEditorBackground (juce::Graphics& g, int width, int height, juce::TextEditor& editor) override;
    void drawTextEditorOutline (juce::Graphics& g, int width, int height, juce::TextEditor& editor) override;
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

struct MenuItem
{
    juce::String text;
    juce::String shortcut;
    std::function<void()> action;
    bool enabled { true };
    bool ticked { false };
    bool separatorAfter { false };
    juce::Colour accent { colours::textPrimary };
};

class MenuPopover final : public juce::Component
{
public:
    explicit MenuPopover (std::vector<MenuItem> items, PopoverOverlay& overlay);

    void paint (juce::Graphics& g) override;
    void mouseMove (const juce::MouseEvent& e) override;
    void mouseExit (const juce::MouseEvent& e) override;
    void mouseUp (const juce::MouseEvent& e) override;
    bool keyPressed (const juce::KeyPress& key) override;

    static void open (PopoverOverlay& overlay, juce::Component& anchorComponent,
                      std::vector<MenuItem> items,
                      PopoverOverlay::Placement placement = PopoverOverlay::Placement::below);

private:
    int rowAt (juce::Point<int> p) const;
    void trigger (int row);

    std::vector<MenuItem> items;
    PopoverOverlay& overlay;
    int hovered { -1 };
    static constexpr int kRowHeight = 28;
};

class ValueEntryPopover final : public juce::Component
{
public:
    ValueEntryPopover (const protocol::ParameterSpec& spec, float current,
                       std::function<void (float)> onCommit, PopoverOverlay& overlay);

    void paint (juce::Graphics& g) override;
    void resized() override;
    void parentHierarchyChanged() override;

private:
    const protocol::ParameterSpec& spec;
    std::function<void (float)> commit;
    PopoverOverlay& overlay;
    juce::TextEditor editor;
};

juce::Rectangle<int> boundsInOverlay (PopoverOverlay& overlay, juce::Component& c);

class RaisedKey : public juce::Button
{
public:
    enum class Style
    {
        neutral,
        primary,
        ghost,
        flat,
    };

    explicit RaisedKey (const juce::String& name = {});

    void setGlyph (juce::Path glyph, bool filled = false, float strokeDu = 1.6f);
    void setStyle (Style newStyle);
    void setAccent (juce::Colour colour);
    void setCaption (const juce::String& captionText);
    void setLabelFont (juce::Font font);
    void setCornerRadius (float radius);
    void setUnderline (bool shouldShow);

    void paintButton (juce::Graphics& g, bool highlighted, bool down) override;

protected:
    juce::Path glyph;
    bool glyphFilled { false };
    float glyphStroke { 1.6f };
    Style style { Style::neutral };
    juce::Colour accent { colours::lilac };
    juce::String caption;
    juce::Font labelFont { fonts::ui (12.0f, fonts::Weight::medium) };
    float cornerRadius { 8.0f };
    bool underline { false };
};

class SegmentedControl final : public juce::Component
{
public:
    explicit SegmentedControl (juce::StringArray labels);

    void setSelected (int index, bool notify = false);
    int getSelected() const noexcept { return selected; }
    void setSegmentColour (int index, juce::Colour fill, juce::Colour text);
    void setSegmentEnabled (int index, bool enabled);
    void setFont (juce::Font f);
    void setCompact (bool c) noexcept { compact = c; repaint(); }

    std::function<void (int)> onChange;
    std::function<void (int)> onPress;
    std::function<void (int)> onRelease;

    void paint (juce::Graphics& g) override;
    void mouseDown (const juce::MouseEvent& e) override;
    void mouseUp (const juce::MouseEvent& e) override;
    void mouseMove (const juce::MouseEvent& e) override;
    void mouseExit (const juce::MouseEvent& e) override;
    bool keyPressed (const juce::KeyPress& key) override;
    std::unique_ptr<juce::AccessibilityHandler> createAccessibilityHandler() override;

private:
    int segmentAt (juce::Point<float> p) const;
    juce::Rectangle<float> segmentBounds (int index) const;

    juce::StringArray labels;
    std::vector<juce::Colour> fills;
    std::vector<juce::Colour> texts;
    std::vector<bool> enabled;
    juce::Font font { fonts::ui (12.0f, fonts::Weight::medium) };
    int selected { 0 };
    int hovered { -1 };
    bool compact { false };
};

struct KnobBinding
{
    const protocol::ParameterSpec* spec { nullptr };
    juce::String label;
    juce::Colour colour { colours::lilac };
};

class TactileKnob final : public juce::Component,
                          private juce::Timer
{
public:
    TactileKnob();

    void setBinding (const KnobBinding& binding);
    void setValues (float setValue, float effectiveValue, float suggestedValue, bool showEffective);
    void setEditLocked (bool locked);
    void setOverlay (PopoverOverlay* popoverOverlay) noexcept { overlay = popoverOverlay; }
    const protocol::ParameterSpec* getSpec() const noexcept { return binding.spec; }
    float getValue() const noexcept { return value; }

    std::function<void()> onGestureBegin;
    std::function<void (float)> onValueChange;
    std::function<void()> onGestureEnd;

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

    void applyDiscrete (float newValue);
    void openValueEntry();

private:
    void timerCallback() override;
    float originNorm() const noexcept;
    juce::Point<float> centre() const noexcept;
    void applyNorm (float norm);
    void openContextMenu();

    KnobBinding binding;
    PopoverOverlay* overlay { nullptr };
    float value { 0.0f };
    float effective { 0.0f };
    float suggested { std::numeric_limits<float>::quiet_NaN() };
    bool showEffectiveArc { false };
    bool locked { false };
    bool hovering { false };
    bool dragging { false };
    bool wheelGesture { false };
    float dragNorm { 0.0f };
    float lastDragY { 0.0f };
};

class AmountFader final : public juce::Component,
                          private juce::Timer
{
public:
    AmountFader();

    void setValue (float newValue);
    float getValue() const noexcept { return value; }
    void setOverlay (PopoverOverlay* popoverOverlay) noexcept { overlay = popoverOverlay; }
    void setEditLocked (bool isLocked);

    std::function<void()> onGestureBegin;
    std::function<void (float)> onValueChange;
    std::function<void()> onGestureEnd;

    void paint (juce::Graphics& g) override;
    void mouseDown (const juce::MouseEvent& e) override;
    void mouseDrag (const juce::MouseEvent& e) override;
    void mouseUp (const juce::MouseEvent& e) override;
    void mouseDoubleClick (const juce::MouseEvent& e) override;
    void mouseWheelMove (const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel) override;
    bool keyPressed (const juce::KeyPress& key) override;
    std::unique_ptr<juce::AccessibilityHandler> createAccessibilityHandler() override;

private:
    void timerCallback() override;
    juce::Rectangle<float> trackBounds() const;
    float snap (float v) const noexcept;
    void apply (float v);

    PopoverOverlay* overlay { nullptr };
    float value { 1.0f };
    float dragValue { 1.0f };
    float lastX { 0.0f };
    bool dragging { false };
    bool wheelGesture { false };
    bool locked { false };
};

class LedMeter final : public juce::Component
{
public:
    void setLevels (float lit, float flicker, juce::Colour colour, bool active);
    void paint (juce::Graphics& g) override;

private:
    float litFraction { 0.0f };
    float flickerAmount { 0.0f };
    juce::Colour ledColour { colours::lilac };
    bool isActive { true };
};
}
