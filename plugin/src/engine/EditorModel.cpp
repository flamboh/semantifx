#include "EditorModel.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>

namespace semantifx::engine
{
ChainState ChainState::makeDefault() noexcept
{
    ChainState state;
    state.amount = 1.0f;
    state.abMakeupDb = 0.0f;
    state.bypassed.fill (false);
    for (int slotIdx = 0; slotIdx < slots::kSlotCount; ++slotIdx)
    {
        const auto slot = slots::slotAt (slotIdx);
        const auto& typeSpec = protocol::effectTypes[static_cast<std::size_t> (slot.typeIndex)];
        state.params[static_cast<std::size_t> (slotIdx)].fill (0.0f);
        for (std::size_t p = 0; p < typeSpec.parameterCount; ++p)
        {
            state.params[static_cast<std::size_t> (slotIdx)][p] =
                protocol::parameters[typeSpec.firstParameter + p].defaultValue;
        }
    }
    return state;
}

bool ChainState::operator== (const ChainState& other) const noexcept
{
    if (composition != other.composition)
        return false;
    if (bypassed != other.bypassed)
        return false;
    if (std::abs (amount - other.amount) > 1e-6f)
        return false;
    if (std::abs (abMakeupDb - other.abMakeupDb) > 1e-5f)
        return false;
    for (std::size_t s = 0; s < static_cast<std::size_t> (slots::kSlotCount); ++s)
    {
        for (std::size_t p = 0; p < kMaxParamsPerSlot; ++p)
        {
            if (std::abs (params[s][p] - other.params[s][p]) > 1e-5f)
                return false;
        }
    }
    return true;
}

EditorModel::EditorModel()
    : committed (ChainState::makeDefault())
{
}

ActiveRequest EditorModel::beginRequest (const std::string& prompt,
                                         const std::string& mode,
                                         std::uint64_t captureId,
                                         const std::string& engineBadge)
{
    const std::uint64_t attempt = nextAttemptId++;
    ActiveRequest req;
    req.attemptId = attempt;
    req.requestId = "req-" + std::to_string (attempt);
    req.captureId = captureId;
    req.baseRevision = currentRevision;
    req.prompt = prompt;
    req.mode = mode;
    req.engineBadge = engineBadge;
    req.baseChain = audibleState();
    req.active = true;
    req.hasPreview = false;
    req.stage = "connecting";

    activeRequest = req;
    lastError.clear();
    return activeRequest;
}

bool EditorModel::matchesActiveRequest (std::uint64_t attemptId,
                                        const std::string& requestId) const noexcept
{
    if (! activeRequest.active)
        return false;
    if (attemptId != activeRequest.attemptId)
        return false;
    if (! requestId.empty() && requestId != activeRequest.requestId)
        return false;
    return true;
}

bool EditorModel::matchesActiveRequestFull (std::uint64_t attemptId,
                                            const std::string& requestId,
                                            std::uint64_t captureId,
                                            std::uint64_t baseRevision) const noexcept
{
    if (! matchesActiveRequest (attemptId, requestId))
        return false;
    if (captureId != activeRequest.captureId)
        return false;
    if (baseRevision != activeRequest.baseRevision || baseRevision != currentRevision)
        return false;
    return true;
}

bool EditorModel::acceptStage (std::uint64_t attemptId,
                               const std::string& requestId,
                               const std::string& stage)
{
    if (! matchesActiveRequest (attemptId, requestId))
        return false;
    activeRequest.stage = stage;
    if (stage == "queued")
        engineStatus = EngineStatus::Queued;
    return true;
}

bool EditorModel::acceptProgress (std::uint64_t attemptId,
                                  const std::string& requestId,
                                  int step,
                                  int totalSteps,
                                  float fraction,
                                  float score)
{
    if (! matchesActiveRequest (attemptId, requestId))
        return false;
    activeRequest.progressStep = step;
    activeRequest.progressTotal = totalSteps;
    activeRequest.progressFraction = std::clamp (fraction, 0.0f, 1.0f);
    activeRequest.progressScore = score;
    return true;
}

bool EditorModel::acceptPreview (std::uint64_t attemptId,
                                 const std::string& requestId,
                                 std::uint64_t captureId,
                                 std::uint64_t baseRevision,
                                 const ChainState& chain,
                                 const PreviewMeta& meta)
{
    if (! matchesActiveRequestFull (attemptId, requestId, captureId, baseRevision))
        return false;

    preview = chain;
    previewMeta = meta;
    previewMeta.prompt = activeRequest.prompt;
    previewMeta.mode = activeRequest.mode;
    if (previewMeta.engineBadge.empty())
        previewMeta.engineBadge = activeRequest.engineBadge;
    previewMeta.isFinal = false;
    activeRequest.hasPreview = true;
    return true;
}

bool EditorModel::acceptFinal (std::uint64_t attemptId,
                               const std::string& requestId,
                               std::uint64_t captureId,
                               std::uint64_t baseRevision,
                               const ChainState& chain,
                               const PreviewMeta& meta,
                               std::int64_t timestampMs)
{
    if (! matchesActiveRequestFull (attemptId, requestId, captureId, baseRevision))
        return false;

    preview = chain;
    previewMeta = meta;
    previewMeta.prompt = activeRequest.prompt;
    previewMeta.mode = activeRequest.mode;
    if (previewMeta.engineBadge.empty())
        previewMeta.engineBadge = activeRequest.engineBadge;
    previewMeta.isFinal = true;

    activeRequest.active = false;
    activeRequest.hasPreview = true;
    activeRequest.progressFraction = 1.0f;
    activeRequest.stage = "ready";

    if (meta.latencyMs > 0.0f)
        recordLatencyMs (meta.latencyMs);

    HistoryEntry entry;
    entry.id = nextHistoryId++;
    entry.prompt = previewMeta.prompt;
    entry.mode = previewMeta.mode;
    entry.engineBadge = previewMeta.engineBadge;
    entry.timestampMs = timestampMs;
    entry.chain = chain;
    entry.engineerNote = previewMeta.engineerNote;
    entry.qwenIntent = previewMeta.qwenIntent;
    entry.abMakeupDb = chain.abMakeupDb;
    entry.analyzedWindowStartS = previewMeta.analyzedWindowStartS;
    entry.analyzedWindowEndS = previewMeta.analyzedWindowEndS;
    entry.edited = false;

    activeHistoryId = entry.id;
    history.insert (history.begin(), std::move (entry));
    if (history.size() > kMaxHistoryEntries)
        history.resize (kMaxHistoryEntries);
    return true;
}

bool EditorModel::acceptError (std::uint64_t attemptId,
                               const std::string& requestId,
                               const std::string& error)
{
    if (! matchesActiveRequest (attemptId, requestId))
        return false;
    activeRequest.active = false;
    activeRequest.stage = "error";
    lastError = error;
    return true;
}

void EditorModel::cancelRequest()
{
    const bool wasActive = activeRequest.active;
    activeRequest.active = false;
    activeRequest.stage.clear();
    if (wasActive && preview.has_value() && ! previewMeta.isFinal)
    {
        preview.reset();
        previewMeta = PreviewMeta {};
    }
    ++currentRevision;
}

bool EditorModel::commitPreview()
{
    if (! preview.has_value())
        return false;
    pushUndoSnapshot (committed);
    committed = *preview;
    preview.reset();
    redoStack.clear();
    activeRequest.active = false;
    ++currentRevision;
    return true;
}

bool EditorModel::discardPreview()
{
    if (! preview.has_value())
        return false;
    preview.reset();
    previewMeta = PreviewMeta {};
    activeRequest.active = false;
    ++currentRevision;
    return true;
}

void EditorModel::commitPreviewIfReadyForEdit()
{
    if (! preview.has_value())
        return;
    pushUndoSnapshot (committed);
    committed = *preview;
    preview.reset();
    redoStack.clear();
    activeRequest.active = false;
    ++currentRevision;
}

void EditorModel::markLatestHistoryEdited()
{
    if (activeHistoryId == 0ull)
        return;
    for (auto& entry : history)
    {
        if (entry.id == activeHistoryId)
        {
            entry.edited = true;
            break;
        }
    }
}

void EditorModel::beginEditGesture()
{
    commitPreviewIfReadyForEdit();
    if (! inEditGesture)
    {
        pushUndoSnapshot (committed);
        redoStack.clear();
        inEditGesture = true;
    }
}

void EditorModel::endEditGesture()
{
    inEditGesture = false;
}

bool EditorModel::setSlotParameter (int slotIndex, int paramIndex, float value, bool pushUndo)
{
    if (slotIndex < 0 || slotIndex >= slots::kSlotCount)
        return false;
    const auto slot = slots::slotAt (slotIndex);
    const auto& typeSpec = protocol::effectTypes[static_cast<std::size_t> (slot.typeIndex)];
    if (paramIndex < 0 || paramIndex >= static_cast<int> (typeSpec.parameterCount))
        return false;
    const auto& pSpec = protocol::parameters[typeSpec.firstParameter + static_cast<std::size_t> (paramIndex)];
    const float clamped = std::clamp (value, pSpec.minimum, pSpec.maximum);

    commitPreviewIfReadyForEdit();
    auto& target = committed.params[static_cast<std::size_t> (slotIndex)][static_cast<std::size_t> (paramIndex)];
    if (std::abs (target - clamped) <= 1e-6f)
        return false;

    if (pushUndo && ! inEditGesture)
    {
        pushUndoSnapshot (committed);
        redoStack.clear();
    }
    target = clamped;
    ++currentRevision;
    markLatestHistoryEdited();
    return true;
}

bool EditorModel::setAmount (float value, bool pushUndo)
{
    const float clamped = std::clamp (value, 0.0f, 1.0f);
    commitPreviewIfReadyForEdit();
    if (std::abs (committed.amount - clamped) <= 1e-6f)
        return false;
    if (pushUndo && ! inEditGesture)
    {
        pushUndoSnapshot (committed);
        redoStack.clear();
    }
    committed.amount = clamped;
    ++currentRevision;
    markLatestHistoryEdited();
    return true;
}

std::optional<slots::Slot> EditorModel::addSlot (int typeIndex)
{
    commitPreviewIfReadyForEdit();
    const auto freeSlot = slots::freeSlotFor (typeIndex, committed.composition);
    if (! freeSlot.has_value())
        return std::nullopt;

    pushUndoSnapshot (committed);
    redoStack.clear();

    const int slotIdx = slots::slotIndex (*freeSlot);
    const auto& typeSpec = protocol::effectTypes[static_cast<std::size_t> (typeIndex)];
    for (std::size_t p = 0; p < typeSpec.parameterCount; ++p)
    {
        committed.params[static_cast<std::size_t> (slotIdx)][p] =
            protocol::parameters[typeSpec.firstParameter + p].defaultValue;
    }
    committed.bypassed[static_cast<std::size_t> (slotIdx)] = false;
    committed.composition.items.push_back (*freeSlot);
    selectedSlotIndex = slotIdx;
    ++currentRevision;
    markLatestHistoryEdited();
    return freeSlot;
}

bool EditorModel::removeSlot (int slotIndex)
{
    if (slotIndex < 0 || slotIndex >= slots::kSlotCount)
        return false;
    commitPreviewIfReadyForEdit();
    const auto targetSlot = slots::slotAt (slotIndex);
    auto& items = committed.composition.items;
    auto it = std::find (items.begin(), items.end(), targetSlot);
    if (it == items.end())
        return false;

    pushUndoSnapshot (committed);
    redoStack.clear();
    items.erase (it);
    if (selectedSlotIndex == slotIndex)
    {
        selectedSlotIndex = items.empty() ? -1 : slots::slotIndex (items.front());
    }
    ++currentRevision;
    markLatestHistoryEdited();
    return true;
}

bool EditorModel::moveSlot (int fromIndex, int toIndex)
{
    commitPreviewIfReadyForEdit();
    auto& items = committed.composition.items;
    const int count = static_cast<int> (items.size());
    if (fromIndex < 0 || fromIndex >= count || toIndex < 0 || toIndex >= count || fromIndex == toIndex)
        return false;

    pushUndoSnapshot (committed);
    redoStack.clear();

    const auto slot = items[static_cast<std::size_t> (fromIndex)];
    items.erase (items.begin() + fromIndex);
    items.insert (items.begin() + toIndex, slot);
    ++currentRevision;
    markLatestHistoryEdited();
    return true;
}

bool EditorModel::toggleSlotBypass (int slotIndex)
{
    if (slotIndex < 0 || slotIndex >= slots::kSlotCount)
        return false;
    if (preview.has_value())
    {
        auto& flag = preview->bypassed[static_cast<std::size_t> (slotIndex)];
        flag = ! flag;
        return true;
    }
    pushUndoSnapshot (committed);
    redoStack.clear();
    auto& flag = committed.bypassed[static_cast<std::size_t> (slotIndex)];
    flag = ! flag;
    ++currentRevision;
    markLatestHistoryEdited();
    return true;
}

bool EditorModel::revertSlotToCommitted (int slotIndex)
{
    if (slotIndex < 0 || slotIndex >= slots::kSlotCount || ! preview.has_value())
        return false;
    const auto idx = static_cast<std::size_t> (slotIndex);
    preview->params[idx] = committed.params[idx];
    preview->bypassed[idx] = committed.bypassed[idx];
    return true;
}

void EditorModel::clearChain()
{
    commitPreviewIfReadyForEdit();
    if (committed.composition.items.empty())
        return;
    pushUndoSnapshot (committed);
    redoStack.clear();
    committed.composition.items.clear();
    committed.abMakeupDb = 0.0f;
    selectedSlotIndex = -1;
    ++currentRevision;
    markLatestHistoryEdited();
}

void EditorModel::pushUndoSnapshot (const ChainState& snap)
{
    if (! undoStack.empty() && undoStack.back() == snap)
        return;
    undoStack.push_back (snap);
    if (undoStack.size() > kMaxUndoDepth)
        undoStack.erase (undoStack.begin());
}

bool EditorModel::undo()
{
    if (preview.has_value())
        return discardPreview();
    if (undoStack.empty())
        return false;
    redoStack.push_back (committed);
    if (redoStack.size() > kMaxUndoDepth)
        redoStack.erase (redoStack.begin());
    committed = undoStack.back();
    undoStack.pop_back();
    activeRequest.active = false;
    ++currentRevision;
    return true;
}

bool EditorModel::redo()
{
    if (redoStack.empty())
        return false;
    preview.reset();
    pushUndoSnapshot (committed);
    committed = redoStack.back();
    redoStack.pop_back();
    activeRequest.active = false;
    ++currentRevision;
    return true;
}

bool EditorModel::recallHistoryEntry (std::size_t index)
{
    if (index >= history.size())
        return false;
    pushUndoSnapshot (committed);
    redoStack.clear();
    preview.reset();
    activeRequest.active = false;
    committed = history[index].chain;
    activeHistoryId = history[index].id;
    ++currentRevision;
    return true;
}

void EditorModel::setHistory (std::vector<HistoryEntry> entries)
{
    if (entries.size() > kMaxHistoryEntries)
        entries.resize (kMaxHistoryEntries);
    history = std::move (entries);
    for (const auto& e : history)
        nextHistoryId = std::max (nextHistoryId, e.id + 1ull);
}

void EditorModel::loadRestoredState (const ChainState& restored)
{
    committed = restored;
    preview.reset();
    previewMeta = PreviewMeta {};
    activeRequest.active = false;
    undoStack.clear();
    redoStack.clear();
    if (! committed.composition.items.empty())
        selectedSlotIndex = slots::slotIndex (committed.composition.items.front());
    else
        selectedSlotIndex = -1;
    ++currentRevision;
}

void EditorModel::setEngineStatus (EngineStatus status, const std::string& detail)
{
    engineStatus = status;
    statusDetail = detail;
}

void EditorModel::recordLatencyMs (float latencyMs)
{
    if (! std::isfinite (latencyMs) || latencyMs < 0.0f)
        return;
    latencyHistoryMs.push_back (latencyMs);
    if (latencyHistoryMs.size() > kMaxLatencySamples)
        latencyHistoryMs.erase (latencyHistoryMs.begin());
}

std::string EditorModel::escapeJsonString (std::string_view s)
{
    std::string out;
    out.reserve (s.size() + 8u);
    for (unsigned char ch : s)
    {
        switch (ch)
        {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (ch < 0x20u)
                {
                    char buf[8];
                    std::snprintf (buf, sizeof (buf), "\\u%04x", static_cast<unsigned int> (ch));
                    out += buf;
                }
                else
                {
                    out.push_back (static_cast<char> (ch));
                }
                break;
        }
    }
    return out;
}

std::string EditorModel::serializeChainJson (const ChainState& state)
{
    std::ostringstream os;
    os.imbue (std::locale::classic());
    os << "[";
    for (std::size_t i = 0; i < state.composition.items.size(); ++i)
    {
        if (i > 0)
            os << ",";
        const auto slot = state.composition.items[i];
        const int slotIdx = slots::slotIndex (slot);
        const auto& typeSpec = protocol::effectTypes[static_cast<std::size_t> (slot.typeIndex)];
        os << "{\"instance_id\":\"" << slots::slotName (slot) << "\""
           << ",\"effect_type\":\"" << typeSpec.name << "\""
           << ",\"bypassed\":" << (state.bypassed[static_cast<std::size_t> (slotIdx)] ? "true" : "false")
           << ",\"parameters\":{";
        for (std::size_t p = 0; p < typeSpec.parameterCount; ++p)
        {
            if (p > 0)
                os << ",";
            const auto& pSpec = protocol::parameters[typeSpec.firstParameter + p];
            const float val = state.params[static_cast<std::size_t> (slotIdx)][p];
            os << "\"" << pSpec.name << "\":" << (std::isfinite (val) ? val : pSpec.defaultValue);
        }
        os << "}}";
    }
    os << "]";
    return os.str();
}

std::string EditorModel::buildAnalyzeRequestJson (const ActiveRequest& req,
                                                  const std::string& audioB64,
                                                  int sampleRate,
                                                  int channels,
                                                  bool optimize,
                                                  int steps)
{
    std::ostringstream os;
    os << "{"
       << "\"request_id\":\"" << escapeJsonString (req.requestId) << "\","
       << "\"capture_id\":\"" << req.captureId << "\","
       << "\"base_revision\":" << req.baseRevision << ","
       << "\"mode\":\"" << escapeJsonString (req.mode) << "\","
       << "\"prompt\":\"" << escapeJsonString (req.prompt) << "\","
       << "\"audio_b64\":\"" << audioB64 << "\","
       << "\"audio_format\":\"wav\","
       << "\"sample_rate\":" << sampleRate << ","
       << "\"channels\":" << channels << ","
       << "\"optimize\":" << (optimize ? "true" : "false");
    if (steps > 0)
        os << ",\"steps\":" << steps;
    if (req.mode == "refine")
        os << ",\"current_chain\":" << serializeChainJson (req.baseChain);
    os << "}";
    return os.str();
}

ParsedAnalyzeResponse EditorModel::parseAnalyzeResponseJson (std::string_view jsonText,
                                                             const ChainState& baseState)
{
    ParsedAnalyzeResponse out;
    try
    {
        const auto root = json::parse (jsonText);
        if (! root.isObject())
        {
            out.error = "Response JSON is not an object";
            return out;
        }

        if (root.contains ("request_id") && root.at ("request_id").isString())
            out.requestId = root.at ("request_id").asString();
        if (root.contains ("capture_id"))
        {
            const auto& cid = root.at ("capture_id");
            if (cid.isString() && ! cid.asString().empty())
                out.captureId = static_cast<std::uint64_t> (std::strtoull (cid.asString().c_str(), nullptr, 10));
            else if (cid.isNumber())
                out.captureId = static_cast<std::uint64_t> (std::max (0.0, cid.asNumber()));
        }
        if (root.contains ("base_revision") && root.at ("base_revision").isNumber())
            out.baseRevision = static_cast<std::uint64_t> (std::max (0.0, root.at ("base_revision").asNumber()));

        out.chain = baseState;
        out.chain.composition.items.clear();
        out.chain.amount = 1.0f;
        out.chain.abMakeupDb = 0.0f;

        if (! root.contains ("chain") || ! root.at ("chain").isArray())
        {
            out.error = "Response missing chain array";
            return out;
        }

        std::array<bool, slots::kSlotCount> seen {};
        for (const auto& slotVal : root.at ("chain").asArray())
        {
            if (! slotVal.isObject())
                continue;

            std::optional<slots::Slot> slot;
            if (slotVal.contains ("instance_id") && slotVal.at ("instance_id").isString())
                slot = slots::parseSlotName (slotVal.at ("instance_id").asString());

            if (! slot.has_value() && slotVal.contains ("effect_type") && slotVal.at ("effect_type").isString())
            {
                const int typeIdx = slots::findEffectTypeIndex (slotVal.at ("effect_type").asString());
                if (typeIdx >= 0)
                    slot = slots::freeSlotFor (typeIdx, out.chain.composition);
            }

            if (! slot.has_value() || ! slots::isValid (*slot))
                continue;

            const int slotIdx = slots::slotIndex (*slot);
            if (seen[static_cast<std::size_t> (slotIdx)])
            {
                auto alt = slots::freeSlotFor (slot->typeIndex, out.chain.composition);
                if (! alt.has_value())
                    continue;
                slot = alt;
            }

            const int finalIdx = slots::slotIndex (*slot);
            seen[static_cast<std::size_t> (finalIdx)] = true;
            out.chain.composition.items.push_back (*slot);

            const bool isBypassed = (slotVal.contains ("bypassed") && slotVal.at ("bypassed").isBool())
                ? slotVal.at ("bypassed").asBool()
                : false;
            out.chain.bypassed[static_cast<std::size_t> (finalIdx)] = isBypassed;

            const auto& typeSpec = protocol::effectTypes[static_cast<std::size_t> (slot->typeIndex)];
            for (std::size_t p = 0; p < typeSpec.parameterCount; ++p)
            {
                const auto& pSpec = protocol::parameters[typeSpec.firstParameter + p];
                out.chain.params[static_cast<std::size_t> (finalIdx)][p] = pSpec.defaultValue;
            }

            if (slotVal.contains ("parameters") && slotVal.at ("parameters").isObject())
            {
                const auto& pObj = slotVal.at ("parameters");
                for (std::size_t p = 0; p < typeSpec.parameterCount; ++p)
                {
                    const auto& pSpec = protocol::parameters[typeSpec.firstParameter + p];
                    if (pObj.contains (pSpec.name) && pObj.at (pSpec.name).isNumber())
                    {
                        const float v = static_cast<float> (pObj.at (pSpec.name).asNumber());
                        out.chain.params[static_cast<std::size_t> (finalIdx)][p] =
                            std::clamp (v, pSpec.minimum, pSpec.maximum);
                    }
                }
            }
        }

        if (root.contains ("ab_makeup_db") && root.at ("ab_makeup_db").isNumber())
        {
            const float db = std::clamp (static_cast<float> (root.at ("ab_makeup_db").asNumber()), -18.0f, 18.0f);
            out.chain.abMakeupDb = db;
            out.meta.abMakeupDb = db;
        }
        if (root.contains ("engineer_note") && root.at ("engineer_note").isString())
            out.meta.engineerNote = root.at ("engineer_note").asString();
        if (root.contains ("qwen_intent") && root.at ("qwen_intent").isString())
            out.meta.qwenIntent = root.at ("qwen_intent").asString();
        if (root.contains ("source") && root.at ("source").isString())
            out.meta.source = root.at ("source").asString();
        if (root.contains ("feedback_token") && root.at ("feedback_token").isString())
            out.meta.feedbackToken = root.at ("feedback_token").asString();
        if (root.contains ("mode") && root.at ("mode").isString())
            out.meta.mode = root.at ("mode").asString();
        if (root.contains ("accepted_optimization") && root.at ("accepted_optimization").isBool())
            out.meta.acceptedOptimization = root.at ("accepted_optimization").asBool();
        if (root.contains ("qwen_used") && root.at ("qwen_used").isBool())
            out.meta.qwenUsed = root.at ("qwen_used").asBool();
        if (root.contains ("analyzed_window_start_s") && root.at ("analyzed_window_start_s").isNumber())
            out.meta.analyzedWindowStartS = static_cast<float> (root.at ("analyzed_window_start_s").asNumber());
        if (root.contains ("analyzed_window_end_s") && root.at ("analyzed_window_end_s").isNumber())
            out.meta.analyzedWindowEndS = static_cast<float> (root.at ("analyzed_window_end_s").asNumber());
        if (root.contains ("preview_latency_ms") && root.at ("preview_latency_ms").isNumber())
            out.meta.previewLatencyMs = static_cast<float> (root.at ("preview_latency_ms").asNumber());
        if (root.contains ("latency_ms") && root.at ("latency_ms").isNumber())
            out.meta.latencyMs = static_cast<float> (root.at ("latency_ms").asNumber());

        if (root.contains ("scores") && root.at ("scores").isObject())
        {
            const auto& sc = root.at ("scores");
            if (sc.contains ("fx_clap_cos") && sc.at ("fx_clap_cos").isNumber())
                out.meta.fxClapCos = static_cast<float> (sc.at ("fx_clap_cos").asNumber());
            if (sc.contains ("vanilla_clap_cos") && sc.at ("vanilla_clap_cos").isNumber())
                out.meta.vanillaClapCos = static_cast<float> (sc.at ("vanilla_clap_cos").asNumber());
            if (sc.contains ("ensemble_score") && sc.at ("ensemble_score").isNumber())
                out.meta.ensembleScore = static_cast<float> (sc.at ("ensemble_score").asNumber());
        }

        out.valid = true;
        return out;
    }
    catch (const std::exception& exc)
    {
        out.error = exc.what();
        return out;
    }
}
}
