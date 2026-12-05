#pragma once

#include "EditorModel.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace semantifx::engine
{
struct HealthInfo
{
    bool reachable { false };
    bool ready { false };
    bool qwenReady { false };
    std::string mode;
    std::string status;
    std::vector<std::string> models;
    std::vector<std::string> gpuNames;
    double latencyMs { 0.0 };
    std::string error;
};

struct AnalyzeRequest
{
    static constexpr std::size_t kMaxAvoidChains = 4;

    float explore { 0.0f };
    bool deepPolish { true };
    std::vector<ChainState> avoidChains;
};

struct TasteStatsInfo
{
    bool ok { false };
    bool stored { false };
    int editsCollected { 0 };
    int editsTrained { 0 };
    bool adapterActive { false };
    bool loggingEnabled { true };
};

struct StreamCallbacks
{
    std::function<void (std::uint64_t attemptId, const std::string& requestId, const std::string& stage)> onStage;
    std::function<void (std::uint64_t attemptId, const std::string& jsonPayload)> onPreview;
    std::function<void (std::uint64_t attemptId, int step, int totalSteps, float fraction, float score)> onProgress;
    std::function<void (std::uint64_t attemptId, const std::string& jsonPayload)> onFinal;
    std::function<void (std::uint64_t attemptId, const std::string& requestId, const std::string& error)> onError;
    std::function<void (std::uint64_t attemptId, const std::string& requestId)> onCancelled;
};

class EngineClient final
{
public:
    EngineClient();
    ~EngineClient();

    EngineClient (const EngineClient&) = delete;
    EngineClient& operator= (const EngineClient&) = delete;

    void checkHealth (const std::string& baseUrl,
                      std::function<void (const HealthInfo&)> callback);

    void startAnalysis (std::uint64_t attemptId,
                        const std::string& requestId,
                        const std::string& baseUrl,
                        const std::string& requestJson,
                        StreamCallbacks callbacks);

    void cancelAnalysis (std::uint64_t attemptId);
    void cancelAll();

    void postTasteFeedback (const std::string& baseUrl,
                            const std::string& jsonBody,
                            std::function<void (const TasteStatsInfo&)> callback = {});
    void getTasteStats (const std::string& baseUrl,
                        std::function<void (const TasteStatsInfo&)> callback);
    void putTastePreferences (const std::string& baseUrl,
                              bool loggingEnabled,
                              std::function<void (const TasteStatsInfo&)> callback = {});
    void deleteTasteLog (const std::string& baseUrl,
                         std::function<void (const TasteStatsInfo&)> callback = {});

    bool ensureLocalWorkerRunning (const std::string& localUrl = "http://127.0.0.1:8421");

    static std::string appendAnalyzeOptions (const std::string& requestJson, const AnalyzeRequest& options);
    static std::string normalizeBaseUrl (const std::string& url);
    static std::string httpToWebSocketUrl (const std::string& baseUrl, const std::string& path);

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
}
