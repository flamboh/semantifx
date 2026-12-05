#include "UiContext.h"

#include <cmath>

namespace semantifx::ui
{
namespace
{
const protocol::ParameterSpec& specFor (int slotIndex, int paramIndex) noexcept
{
    const auto slot = slots::slotAt (slotIndex);
    const auto& type = protocol::effectTypes[static_cast<std::size_t> (slot.typeIndex)];
    return protocol::parameters[type.firstParameter + static_cast<std::size_t> (paramIndex)];
}

bool validParam (int slotIndex, int paramIndex) noexcept
{
    if (slotIndex < 0 || slotIndex >= slots::kSlotCount || paramIndex < 0)
        return false;
    const auto slot = slots::slotAt (slotIndex);
    return paramIndex < static_cast<int> (protocol::effectTypes[static_cast<std::size_t> (slot.typeIndex)].parameterCount);
}

bool containsSlot (const engine::ChainState& s, int slotIndex) noexcept
{
    const auto target = slots::slotAt (slotIndex);
    for (const auto item : s.composition.items)
        if (item == target)
            return true;
    return false;
}
}

UiContext::UiContext (SemantiFXAudioProcessor& p, AnimationClock& c, PopoverOverlay& o)
    : processor (p),
      clock (c),
      overlay (o)
{
    eqSelectedBand.fill (1);
    focusParam.fill (0);
    delaySync.fill (false);
    refresh (true);
}

bool UiContext::refresh (bool force)
{
    const auto rev = processor.getUiRevision();
    if (! force && rev == lastRevision)
        return false;
    lastRevision = rev;

    UiState s;
    s.audible = processor.getAudibleChainState();
    s.committed = processor.getCommittedChainState();
    s.previewActive = processor.isPreviewActive();
    s.meta = processor.getPreviewMeta();
    s.request = processor.getActiveRequest();
    s.history = processor.getHistorySnapshot();
    s.latencyMs = processor.getLatencyHistorySnapshot();
    s.selectedSlot = processor.getSelectedSlotIndex();
    s.engineMode = processor.getEngineMode();
    s.engineStatus = processor.getEngineStatus();
    s.statusDetail = processor.getStatusDetail();
    s.lastError = processor.getLastError();
    s.serverUrl = processor.getServerUrl();
    s.uploadConsent = processor.getUploadConsent();
    s.fallbackToLocal = processor.getFallbackToLocal();
    s.explore = processor.getExplore();
    s.deepPolish = processor.getDeepPolish();
    s.captureEpoch = processor.getCaptureSourceEpoch();
    s.tasteLoggingEnabled = processor.isTasteLoggingEnabled();
    s.tasteEditsCollected = processor.getTasteEditsCollected();
    s.tasteEditsTrained = processor.getTasteEditsTrained();
    s.tasteAdapterActive = processor.isTasteAdapterActive();
    s.abDry = processor.isAbDry();
    s.limiterEnabled = processor.isLimiterEnabled();
    s.limiterCeilingDb = processor.getLimiterCeilingDb();
    s.canUndo = processor.canUndo();
    s.canRedo = processor.canRedo();
    s.standalone = processor.isStandaloneMode();
    s.sampleRate = processor.getSampleRate() > 0.0 ? processor.getSampleRate() : 48000.0;
    s.revision = rev;

    if (s.selectedSlot >= 0 && ! containsSlot (s.audible, s.selectedSlot) && ! containsSlot (s.committed, s.selectedSlot))
        s.selectedSlot = -1;

    current = std::move (s);
    notifyListeners();
    return true;
}

void UiContext::addListener (Listener* l)
{
    if (l != nullptr && std::find (listeners.begin(), listeners.end(), l) == listeners.end())
        listeners.push_back (l);
}

void UiContext::removeListener (Listener* l)
{
    listeners.erase (std::remove (listeners.begin(), listeners.end(), l), listeners.end());
}

void UiContext::notifyLocalChange()
{
    notifyListeners();
}

void UiContext::notifyListeners()
{
    syncTake();
    const auto snapshot = listeners;
    for (auto* l : snapshot)
        if (std::find (listeners.begin(), listeners.end(), l) != listeners.end())
            l->uiStateChanged();
}

const float* UiContext::slotParams (int slotIndex) const noexcept
{
    if (slotIndex < 0 || slotIndex >= slots::kSlotCount)
        return nullptr;
    return current.audible.params[static_cast<std::size_t> (slotIndex)].data();
}

const float* UiContext::committedParams (int slotIndex) const noexcept
{
    if (slotIndex < 0 || slotIndex >= slots::kSlotCount)
        return nullptr;
    return current.committed.params[static_cast<std::size_t> (slotIndex)].data();
}

float UiContext::paramValue (int slotIndex, int paramIndex) const noexcept
{
    if (! validParam (slotIndex, paramIndex))
        return 0.0f;
    return current.audible.params[static_cast<std::size_t> (slotIndex)][static_cast<std::size_t> (paramIndex)];
}

float UiContext::effectiveValue (int slotIndex, int paramIndex) const noexcept
{
    if (! validParam (slotIndex, paramIndex))
        return 0.0f;
    return slots::morphParameterValue (specFor (slotIndex, paramIndex), paramValue (slotIndex, paramIndex),
                                       current.audible.amount);
}

std::array<float, engine::ChainState::kMaxParamsPerSlot> UiContext::effectiveParams (int slotIndex) const noexcept
{
    std::array<float, engine::ChainState::kMaxParamsPerSlot> out {};
    if (slotIndex < 0 || slotIndex >= slots::kSlotCount)
        return out;
    const auto slot = slots::slotAt (slotIndex);
    slots::morphSlotParameters (slot.typeIndex, slotParams (slotIndex), out.data(), current.audible.amount);
    return out;
}

bool UiContext::hasCommittedGhost (int slotIndex) const noexcept
{
    if (! current.previewActive || slotIndex < 0 || slotIndex >= slots::kSlotCount)
        return false;
    if (! containsSlot (current.committed, slotIndex))
        return false;
    const auto idx = static_cast<std::size_t> (slotIndex);
    const auto& a = current.audible.params[idx];
    const auto& c = current.committed.params[idx];
    for (std::size_t p = 0; p < a.size(); ++p)
        if (std::abs (a[p] - c[p]) > 1.0e-5f)
            return true;
    return std::abs (current.audible.amount - current.committed.amount) > 1.0e-5f;
}

std::optional<float> UiContext::committedGhostValue (int slotIndex, int paramIndex) const noexcept
{
    if (! hasCommittedGhost (slotIndex) || ! validParam (slotIndex, paramIndex))
        return std::nullopt;
    return current.committed.params[static_cast<std::size_t> (slotIndex)][static_cast<std::size_t> (paramIndex)];
}

float UiContext::suggestedValue (int slotIndex, int paramIndex) const noexcept
{
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    if (current.previewActive || current.history.empty() || ! validParam (slotIndex, paramIndex))
        return nan;
    const auto& entry = current.history.front();
    if (! entry.edited || ! containsSlot (entry.chain, slotIndex))
        return nan;
    const float s = entry.chain.params[static_cast<std::size_t> (slotIndex)][static_cast<std::size_t> (paramIndex)];
    if (std::abs (s - paramValue (slotIndex, paramIndex)) <= 1.0e-4f * std::max (1.0f, std::abs (s)))
        return nan;
    return s;
}

bool UiContext::isInAudible (int slotIndex) const noexcept
{
    return slotIndex >= 0 && slotIndex < slots::kSlotCount && containsSlot (current.audible, slotIndex);
}

bool UiContext::isInCommitted (int slotIndex) const noexcept
{
    return slotIndex >= 0 && slotIndex < slots::kSlotCount && containsSlot (current.committed, slotIndex);
}

SlotDiff UiContext::diffFor (int slotIndex) const noexcept
{
    if (! current.previewActive)
        return SlotDiff::none;
    const bool inA = isInAudible (slotIndex);
    const bool inC = isInCommitted (slotIndex);
    if (inA && ! inC)
        return SlotDiff::added;
    if (! inA && inC)
        return SlotDiff::removed;
    if (! inA)
        return SlotDiff::none;
    const auto idx = static_cast<std::size_t> (slotIndex);
    if (current.audible.bypassed[idx] != current.committed.bypassed[idx])
        return SlotDiff::changed;
    const auto& a = current.audible.params[idx];
    const auto& c = current.committed.params[idx];
    for (std::size_t p = 0; p < a.size(); ++p)
        if (std::abs (a[p] - c[p]) > 1.0e-5f)
            return SlotDiff::changed;
    return SlotDiff::none;
}

bool UiContext::isBypassed (int slotIndex) const noexcept
{
    if (slotIndex < 0 || slotIndex >= slots::kSlotCount)
        return false;
    return current.audible.bypassed[static_cast<std::size_t> (slotIndex)];
}

int UiContext::typeCount (int typeIndex) const noexcept
{
    int n = 0;
    for (const auto item : current.audible.composition.items)
        if (item.typeIndex == typeIndex)
            ++n;
    return n;
}

int UiContext::instanceDisplayIndex (int slotIndex) const noexcept
{
    const auto slot = slots::slotAt (slotIndex);
    int count = 0;
    for (const auto item : current.audible.composition.items)
        if (item.typeIndex == slot.typeIndex)
            ++count;
    for (const auto item : current.committed.composition.items)
        if (item.typeIndex == slot.typeIndex && ! containsSlot (current.audible, slots::slotIndex (item)))
            ++count;
    return count > 1 ? slot.ordinal : 0;
}

int UiContext::chainPosition (int slotIndex) const noexcept
{
    const auto& items = current.audible.composition.items;
    for (std::size_t i = 0; i < items.size(); ++i)
        if (slots::slotIndex (items[i]) == slotIndex)
            return static_cast<int> (i);
    return -1;
}

bool UiContext::reorderChain (int fromIndex, int toIndex)
{
    const int n = static_cast<int> (current.audible.composition.items.size());
    if (editsLocked() || fromIndex < 0 || fromIndex >= n || toIndex < 0 || toIndex >= n || fromIndex == toIndex)
        return false;
    const bool ok = processor.moveSlot (fromIndex, toIndex);
    refresh (true);
    return ok;
}

bool UiContext::canAddType (int typeIndex) const noexcept
{
    return ! editsLocked()
        && typeCount (typeIndex) < static_cast<int> (protocol::kMaxInstancesPerType)
        && static_cast<int> (current.audible.composition.items.size()) < slots::kMaxChainLength;
}

std::optional<int> UiContext::addEffect (int typeIndex, int insertIndex)
{
    if (! canAddType (typeIndex))
        return std::nullopt;
    const auto added = processor.addSlot (typeIndex);
    if (! added.has_value())
    {
        refresh (true);
        return std::nullopt;
    }
    const int last = static_cast<int> (processor.getAudibleChainState().composition.items.size()) - 1;
    if (insertIndex >= 0 && insertIndex < last)
        processor.moveSlot (last, insertIndex);
    const int slot = slots::slotIndex (*added);
    processor.setSelectedSlotIndex (slot);
    refresh (true);
    return slot;
}

void UiContext::removeEffect (int slotIndex)
{
    if (editsLocked())
        return;
    processor.removeSlot (slotIndex);
    refresh (true);
}

void UiContext::toggleBypass (int slotIndex)
{
    processor.toggleSlotBypass (slotIndex);
    refresh (true);
}

void UiContext::resetSlot (int slotIndex)
{
    if (editsLocked() || slotIndex < 0 || slotIndex >= slots::kSlotCount)
        return;
    const auto slot = slots::slotAt (slotIndex);
    const auto& type = protocol::effectTypes[static_cast<std::size_t> (slot.typeIndex)];
    beginParamGesture();
    for (std::size_t p = 0; p < type.parameterCount; ++p)
        setParam (slotIndex, static_cast<int> (p), protocol::parameters[type.firstParameter + p].defaultValue);
    endParamGesture();
}

juce::String UiContext::slotShortName (int slotIndex) const
{
    const auto slot = slots::slotAt (slotIndex);
    juce::String name = identityFor (slot.typeIndex).shortName;
    const int inst = instanceDisplayIndex (slotIndex);
    if (inst > 1)
        name << " " << inst;
    return name;
}

void UiContext::setThemeMode (ThemeMode mode)
{
    if (mode == currentThemeMode())
        return;
    setCurrentThemeMode (mode);
    if (onThemeChanged)
        onThemeChanged();
    notifyListeners();
}

juce::String UiContext::slotDisplayName (int slotIndex) const
{
    const auto slot = slots::slotAt (slotIndex);
    juce::String name = identityFor (slot.typeIndex).name;
    const int inst = instanceDisplayIndex (slotIndex);
    if (inst > 1)
        name << " " << inst;
    return name;
}

void UiContext::beginParamGesture()
{
    if (gestureDepth++ == 0)
        processor.beginEditGesture();
}

void UiContext::setParam (int slotIndex, int paramIndex, float value)
{
    if (! validParam (slotIndex, paramIndex) || editsLocked())
        return;
    processor.setSlotParameter (slotIndex, paramIndex, value, true);
    refresh();
}

void UiContext::endParamGesture()
{
    if (gestureDepth <= 0)
        return;
    if (--gestureDepth == 0)
        processor.endEditGesture();
    refresh();
}

void UiContext::setParamDiscrete (int slotIndex, int paramIndex, float value)
{
    if (editsLocked())
        return;
    beginParamGesture();
    setParam (slotIndex, paramIndex, value);
    endParamGesture();
}

void UiContext::selectSlot (int slotIndex)
{
    processor.setSelectedSlotIndex (slotIndex);
    refresh();
}

bool UiContext::hasCaptureAudio() const
{
    if (current.standalone)
        return true;
    return processor.getCaptureBuffer().hasAudio();
}

bool UiContext::canSubmit (juce::String* reason) const
{
    if (current.request.active)
    {
        if (reason != nullptr)
            *reason = "Working on it";
        return false;
    }
    if (promptText.trim().isEmpty())
    {
        if (reason != nullptr)
            *reason = "Describe a sound first";
        return false;
    }
    if (! hasCaptureAudio())
    {
        if (reason != nullptr)
            *reason = "No signal captured yet. Play something through the plugin";
        return false;
    }
    if (refineMode && current.audible.composition.items.empty())
    {
        if (reason != nullptr)
            *reason = "Refine needs a chain. Add an effect or Shape first";
        return false;
    }
    return true;
}

float UiContext::exploreValueFor (int index) noexcept
{
    return static_cast<float> (std::clamp (index, 0, kExploreLevels - 1)) * 0.5f;
}

int UiContext::exploreIndex() const noexcept
{
    return std::clamp (static_cast<int> (std::lround (current.explore * 2.0f)), 0, kExploreLevels - 1);
}

void UiContext::setExploreIndex (int index)
{
    processor.setExplore (exploreValueFor (index));
    refresh (true);
}

void UiContext::setDeepPolish (bool enabled)
{
    processor.setDeepPolish (enabled);
    refresh (true);
}

bool UiContext::takeMatches (const Take& take) const
{
    return take.valid && ! refineMode && promptText.trim().isNotEmpty() && promptText.trim() == take.prompt
           && take.captureEpoch == current.captureEpoch && take.explore == exploreIndex();
}

void UiContext::syncTake()
{
    if (lastTake.valid && ! takeMatches (lastTake))
    {
        lastTake = {};
        avoidChains.clear();
    }
}

bool UiContext::varyReady() const
{
    return takeMatches (lastTake) && ! current.request.active;
}

void UiContext::submitPrompt()
{
    if (! canSubmit())
        return;
    syncTake();
    const auto text = promptText.trim().toStdString();
    const bool vary = varyReady();
    if (refineMode && ! processor.getCaptureBuffer().isPinned())
    {
        processor.pinCurrentCapture();
        autoPinned = true;
    }
    if (current.standalone)
        processor.ensureCaptureReadyForStandalone();
    std::vector<engine::ChainState> avoid;
    if (vary)
    {
        avoid = avoidChains;
        if (! current.audible.composition.items.empty())
            avoid.push_back (current.audible);
        if (avoid.size() > engine::AnalyzeRequest::kMaxAvoidChains)
            avoid.erase (avoid.begin(), avoid.end() - static_cast<std::ptrdiff_t> (engine::AnalyzeRequest::kMaxAvoidChains));
    }
    const bool ok = refineMode ? processor.requestRefine (text) : processor.requestShape (text, avoid);
    if (ok)
    {
        submittedPromptText = promptText;
        historyCursor = -1;
        avoidChains = refineMode ? std::vector<engine::ChainState> {} : std::move (avoid);
        lastTake = {};
        if (! refineMode)
            rememberTake();
    }
    refresh (true);
}

void UiContext::rememberTake()
{
    lastTake.prompt = promptText.trim();
    lastTake.captureEpoch = processor.getCaptureSourceEpoch();
    lastTake.explore = exploreIndex();
    lastTake.valid = true;
}

void UiContext::rememberTakeForTesting()
{
    refresh (true);
    avoidChains.clear();
    rememberTake();
    notifyListeners();
}

void UiContext::acceptPreview()
{
    if (! current.previewActive)
        return;
    const auto prompt = juce::String (current.meta.prompt);
    const auto note = juce::String (current.meta.engineerNote);
    if (processor.commitPreview())
    {
        lastAppliedPrompt = prompt;
        lastAppliedNote = note;
        historyCursor = -1;
    }
    refresh (true);
}

void UiContext::cancelPreviewOrRequest()
{
    if (current.request.active)
        processor.cancelActiveRequest();
    else if (current.previewActive)
        processor.discardPreview();
    historyCursor = -1;
    refresh (true);
}
}
