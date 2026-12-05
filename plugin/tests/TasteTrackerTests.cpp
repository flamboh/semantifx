#include "engine/TasteTracker.h"

#include <cassert>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>

using namespace semantifx;
using namespace semantifx::engine;

namespace
{
int findParamIndex (int typeIndex, std::string_view name)
{
    const auto& spec = protocol::effectTypes[static_cast<std::size_t> (typeIndex)];
    for (std::size_t p = 0; p < spec.parameterCount; ++p)
        if (name == protocol::parameters[spec.firstParameter + p].name)
            return static_cast<int> (p);
    return -1;
}

ChainState makeTwoEffectChain (float driveDb, float revMix)
{
    ChainState st = ChainState::makeDefault();
    const int satType = slots::findEffectTypeIndex ("saturation");
    const int revType = slots::findEffectTypeIndex ("reverb");
    assert (satType >= 0 && revType >= 0);

    const slots::Slot satSlot { satType, 1 };
    const slots::Slot revSlot { revType, 1 };
    st.composition.items = { satSlot, revSlot };

    const int driveIdx = findParamIndex (satType, "drive_db");
    const int mixIdx = findParamIndex (revType, "mix");
    assert (driveIdx >= 0 && mixIdx >= 0);

    st.params[static_cast<std::size_t> (slots::slotIndex (satSlot))][static_cast<std::size_t> (driveIdx)] = driveDb;
    st.params[static_cast<std::size_t> (slots::slotIndex (revSlot))][static_cast<std::size_t> (mixIdx)] = revMix;
    return st;
}

void tickPlay (TasteTracker& tracker,
               std::int64_t& nowMs,
               int count,
               std::int64_t stepMs,
               bool blocksAdvanced,
               bool wetActive,
               bool abDry,
               bool nonRealtime,
               std::optional<TasteEvent>& outEv)
{
    for (int i = 0; i < count; ++i)
    {
        nowMs += stepMs;
        auto ev = tracker.onAudioActivityTick (blocksAdvanced, wetActive, abDry, nonRealtime, stepMs, nowMs);
        if (ev.has_value())
        {
            assert (! outEv.has_value());
            outEv = std::move (ev);
        }
    }
}

void testSettledEditAfterDwellAndPostEditPlay()
{
    TasteTracker tracker;
    const auto pre = ChainState::makeDefault();
    const auto sug = makeTwoEffectChain (10.0f, 0.35f);
    const auto edited = makeTwoEffectChain (24.0f, 0.15f);

    std::int64_t now = 1000;
    tracker.onPreviewFinalArrived ("req-1", 1, "tok-abc", "http://127.0.0.1:8421",
                                   "warm tape", "shape", false, pre, sug, now);
    assert (tracker.state() == TasteTrackerState::Previewing);

    tracker.onPreviewAccepted (now + 500);
    assert (tracker.state() == TasteTrackerState::Tracking);

    now = 2000;
    tracker.onEdit (edited, EditOrigin::User, now);
    assert (tracker.editCount() == 1);
    assert (tracker.postEditPlayMs() == 0);

    std::optional<TasteEvent> ev;
    tickPlay (tracker, now, 30, 50, false, true, false, false, ev);
    assert (! ev.has_value());
    assert (tracker.postEditPlayMs() == 0);

    tickPlay (tracker, now, 30, 50, true, true, true, false, ev);
    assert (! ev.has_value());
    assert (tracker.postEditPlayMs() == 0);

    tickPlay (tracker, now, 30, 50, true, true, false, true, ev);
    assert (! ev.has_value());
    assert (tracker.postEditPlayMs() == 0);

    tickPlay (tracker, now, 70, 50, true, true, false, false, ev);
    assert (! ev.has_value());
    assert (tracker.postEditPlayMs() >= 3000);

    tickPlay (tracker, now, 260, 50, true, false, false, false, ev);
    assert (ev.has_value());
    assert (ev->signalType == TasteSignalType::SettledEdit);
    assert (ev->feedbackToken == "tok-abc");
    assert (ev->editDeltaL2 > 0.1f);
    assert (tracker.state() == TasteTrackerState::Idle);

    const std::string payload = TasteTracker::serializeFeedbackJson (*ev);
    const auto parsed = json::parse (payload);
    assert (parsed.isObject());
    assert (parsed.at ("signal_type").asString() == "settled_edit");
    assert (parsed.at ("feedback_token").asString() == "tok-abc");
    assert (parsed.at ("settled_chain").isArray());
}

void testAcceptedAsIsRequiresFullPlaytime()
{
    TasteTracker tracker;
    const auto pre = ChainState::makeDefault();
    const auto sug = makeTwoEffectChain (12.0f, 0.30f);

    std::int64_t now = 1000;
    tracker.onPreviewFinalArrived ("req-2", 2, "tok-asis", "http://127.0.0.1:8421",
                                   "clean room", "shape", false, pre, sug, now);
    tracker.onPreviewAccepted (now);

    std::optional<TasteEvent> ev;
    tickPlay (tracker, now, 390, 50, true, true, false, false, ev);
    assert (! ev.has_value());
    assert (tracker.state() == TasteTrackerState::Tracking);

    tickPlay (tracker, now, 20, 50, true, true, false, false, ev);
    assert (ev.has_value());
    assert (ev->signalType == TasteSignalType::AcceptedAsIs);
    assert (ev->editDeltaL2 == 0.0f);
    assert (tracker.state() == TasteTrackerState::Idle);
}

void testRejectedPreviewAndImplicitEditCommit()
{
    TasteTracker tracker;
    const auto pre = ChainState::makeDefault();
    const auto sug = makeTwoEffectChain (12.0f, 0.30f);

    tracker.onPreviewFinalArrived ("req-3", 3, "tok-rej", "http://127.0.0.1:8421",
                                   "harsh fuzz", "shape", false, pre, sug, 1000);
    auto rej = tracker.onPreviewRejected (4500);
    assert (rej.has_value());
    assert (rej->signalType == TasteSignalType::RejectedPreview);
    assert (std::abs (rej->dwellSeconds - 3.5f) < 0.01f);
    assert (tracker.state() == TasteTrackerState::Idle);

    tracker.onPreviewFinalArrived ("req-4", 4, "tok-reprompt", "http://127.0.0.1:8421",
                                   "fuzz", "shape", false, pre, sug, 5000);
    auto repromptRej = tracker.onNewPromptSubmitted ("warm clean", "shape", 7000);
    assert (repromptRej.has_value());
    assert (repromptRej->signalType == TasteSignalType::RejectedPreview);
    assert (tracker.state() == TasteTrackerState::Idle);

    tracker.onPreviewFinalArrived ("req-5", 5, "tok-implicit", "http://127.0.0.1:8421",
                                   "warm", "shape", false, pre, sug, 8000);
    tracker.onEdit (makeTwoEffectChain (20.0f, 0.20f), EditOrigin::User, 9000);
    assert (tracker.state() == TasteTrackerState::Tracking);
    assert (tracker.editCount() == 1);
}

void testGuardrailsRejectNoisySessions()
{
    const auto pre = makeTwoEffectChain (4.0f, 0.50f);
    const auto sug = makeTwoEffectChain (12.0f, 0.35f);
    const TasteTrackerConfig cfg;

    ChainState emptyChain = sug;
    emptyChain.composition.items.clear();
    assert (! TasteTracker::passesGuardrails (pre, sug, emptyChain, cfg));

    ChainState mutedChain = sug;
    mutedChain.amount = 0.01f;
    assert (! TasteTracker::passesGuardrails (pre, sug, mutedChain, cfg));

    ChainState bypassedAll = sug;
    for (const auto s : bypassedAll.composition.items)
        bypassedAll.bypassed[static_cast<std::size_t> (slots::slotIndex (s))] = true;
    assert (! TasteTracker::passesGuardrails (pre, sug, bypassedAll, cfg));

    ChainState undidPre = pre;
    undidPre.abMakeupDb = 3.5f;
    assert (! TasteTracker::passesGuardrails (pre, sug, undidPre, cfg));

    ChainState replaced = ChainState::makeDefault();
    const int fltType = slots::findEffectTypeIndex ("filter");
    const int dlyType = slots::findEffectTypeIndex ("delay");
    assert (fltType >= 0 && dlyType >= 0);
    replaced.composition.items = { slots::Slot { fltType, 1 }, slots::Slot { dlyType, 1 } };
    assert (! TasteTracker::passesGuardrails (pre, sug, replaced, cfg));

    const auto goodEdit = makeTwoEffectChain (22.0f, 0.15f);
    assert (TasteTracker::passesGuardrails (pre, sug, goodEdit, cfg));
}

void testUndoBackToSuggestedAndHostAutomationDropped()
{
    TasteTracker tracker;
    const auto pre = ChainState::makeDefault();
    const auto sug = makeTwoEffectChain (12.0f, 0.35f);
    const auto edited = makeTwoEffectChain (22.0f, 0.20f);

    std::int64_t now = 1000;
    tracker.onPreviewFinalArrived ("req-6", 6, "tok-undo", "http://127.0.0.1:8421",
                                   "warm", "shape", false, pre, sug, now);
    tracker.onPreviewAccepted (now);
    tracker.onEdit (edited, EditOrigin::User, now + 500);
    now += 1000;
    tracker.onEdit (sug, EditOrigin::User, now);

    std::optional<TasteEvent> ev;
    tickPlay (tracker, now, 420, 50, true, true, false, false, ev);
    assert (! ev.has_value());
    assert (tracker.state() == TasteTrackerState::Idle);
    assert (tracker.droppedCount() >= 1);

    tracker.onPreviewFinalArrived ("req-7", 7, "tok-auto", "http://127.0.0.1:8421",
                                   "warm", "shape", false, pre, sug, now);
    tracker.onPreviewAccepted (now);
    tracker.onEdit (edited, EditOrigin::HostAutomation, now + 100);
    assert (tracker.state() == TasteTrackerState::Idle);
}

void testStateSavedAndNewPromptFlushRules()
{
    TasteTracker tracker;
    const auto pre = ChainState::makeDefault();
    const auto sug = makeTwoEffectChain (10.0f, 0.35f);
    const auto edited = makeTwoEffectChain (22.0f, 0.15f);

    std::int64_t now = 1000;
    tracker.onPreviewFinalArrived ("req-8", 8, "tok-save", "http://127.0.0.1:8421",
                                   "warm", "shape", false, pre, sug, now);
    tracker.onPreviewAccepted (now);
    tracker.onEdit (edited, EditOrigin::User, now);

    std::optional<TasteEvent> ev;
    tickPlay (tracker, now, 70, 50, true, true, false, false, ev);
    assert (! ev.has_value());

    assert (! tracker.onStateSaved (now).has_value());

    now += 5000;
    auto savedEv = tracker.onStateSaved (now);
    assert (savedEv.has_value());
    assert (savedEv->signalType == TasteSignalType::SettledEdit);
    assert (tracker.state() == TasteTrackerState::Idle);

    tracker.onPreviewFinalArrived ("req-9", 9, "tok-newp", "http://127.0.0.1:8421",
                                   "warm", "shape", false, pre, sug, now);
    tracker.onPreviewAccepted (now);
    tracker.onEdit (edited, EditOrigin::User, now);
    tickPlay (tracker, now, 110, 50, true, true, false, false, ev);
    assert (! ev.has_value());

    auto newPromptEv = tracker.onNewPromptSubmitted ("bright chorus", "shape", now);
    assert (newPromptEv.has_value());
    assert (newPromptEv->signalType == TasteSignalType::SettledEdit);
    assert (tracker.state() == TasteTrackerState::Idle);
}

void testLoopbackAndPreferences()
{
    assert (TasteTracker::isLoopbackUrl ("http://127.0.0.1:8421"));
    assert (TasteTracker::isLoopbackUrl ("http://localhost:8421"));
    assert (TasteTracker::isLoopbackUrl ("http://[::1]:8421"));
    assert (! TasteTracker::isLoopbackUrl ("http://192.168.1.5:8420"));
    assert (! TasteTracker::isLoopbackUrl ("http://0.0.0.0:8421"));

    const auto tmpDir = std::filesystem::temp_directory_path() / "semantifx_taste_prefs_test";
    std::filesystem::create_directories (tmpDir);
    const auto prefFile = tmpDir / "preferences.json";
    std::filesystem::remove (prefFile);
    ::setenv ("SEMANTIFX_PREFERENCES_PATH", prefFile.c_str(), 1);

    assert (TasteTracker::loadGlobalTasteLoggingEnabled());
    assert (TasteTracker::saveGlobalTasteLoggingEnabled (false));
    assert (! TasteTracker::loadGlobalTasteLoggingEnabled());
    assert (TasteTracker::saveGlobalTasteLoggingEnabled (true));
    assert (TasteTracker::loadGlobalTasteLoggingEnabled());

    std::filesystem::remove_all (tmpDir);
    ::unsetenv ("SEMANTIFX_PREFERENCES_PATH");
}
}

int main()
{
    testSettledEditAfterDwellAndPostEditPlay();
    testAcceptedAsIsRequiresFullPlaytime();
    testRejectedPreviewAndImplicitEditCommit();
    testGuardrailsRejectNoisySessions();
    testUndoBackToSuggestedAndHostAutomationDropped();
    testStateSavedAndNewPromptFlushRules();
    testLoopbackAndPreferences();
    std::cout << "All TasteTracker tests passed.\n";
    return 0;
}
