#import <Foundation/Foundation.h>

#include "EngineClient.h"
#include "MiniJson.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <locale>
#include <sstream>
#include <fcntl.h>
#include <map>
#include <mutex>
#include <spawn.h>
#include <sys/stat.h>
#include <unistd.h>

extern char** environ;

namespace semantifx::engine
{
namespace
{
std::string trimTrailingSlashes (std::string url)
{
    while (! url.empty() && url.back() == '/')
        url.pop_back();
    return url;
}

std::string nsStringToStd (NSString* str)
{
    if (str == nil)
        return {};
    const char* utf8 = [str UTF8String];
    return utf8 != nullptr ? std::string (utf8) : std::string {};
}

NSString* stdToNsString (const std::string& str)
{
    return [NSString stringWithUTF8String:str.c_str()];
}

std::string findServeLocalScript()
{
    std::vector<std::string> candidates;
#ifdef SEMANTIFX_DEVELOPMENT_REPO_PATH
    candidates.push_back (std::string (SEMANTIFX_DEVELOPMENT_REPO_PATH) + "/scripts/serve-local");
#endif
    const char* home = std::getenv ("HOME");
    if (home != nullptr)
        candidates.push_back (std::string (home) + "/Code/semantifx/scripts/serve-local");

    for (const auto& path : candidates)
    {
        if (::access (path.c_str(), X_OK) == 0)
            return path;
    }
    return {};
}

HealthInfo parseHealthJson (const std::string& body, double latencyMs)
{
    HealthInfo info;
    info.reachable = true;
    info.latencyMs = latencyMs;
    try
    {
        const auto root = json::parse (body);
        if (! root.isObject())
            return info;
        if (root.contains ("mode") && root.at ("mode").isString())
            info.mode = root.at ("mode").asString();
        if (root.contains ("status") && root.at ("status").isString())
            info.status = root.at ("status").asString();
        if (root.contains ("ready") && root.at ("ready").isBool())
            info.ready = root.at ("ready").asBool();
        else if (root.contains ("warm") && root.at ("warm").isBool())
            info.ready = root.at ("warm").asBool();
        if (root.contains ("qwen_ready") && root.at ("qwen_ready").isBool())
            info.qwenReady = root.at ("qwen_ready").asBool();
        if (root.contains ("models") && root.at ("models").isArray())
        {
            for (const auto& item : root.at ("models").asArray())
            {
                if (item.isString())
                {
                    info.models.push_back (item.asString());
                    if (item.asString().find ("Qwen") != std::string::npos)
                        info.qwenReady = true;
                }
            }
        }
        if (root.contains ("gpus") && root.at ("gpus").isArray())
        {
            for (const auto& gpu : root.at ("gpus").asArray())
            {
                if (gpu.isObject() && gpu.contains ("name") && gpu.at ("name").isString())
                    info.gpuNames.push_back (gpu.at ("name").asString());
            }
        }
    }
    catch (const std::exception& exc)
    {
        info.error = exc.what();
    }
    return info;
}

TasteStatsInfo parseTasteStatsJson (const std::string& body)
{
    TasteStatsInfo info;
    try
    {
        const auto root = json::parse (body);
        if (! root.isObject())
            return info;
        info.ok = true;
        if (root.contains ("stored") && root.at ("stored").isBool())
            info.stored = root.at ("stored").asBool();
        const auto& statsObj = (root.contains ("stats") && root.at ("stats").isObject()) ? root.at ("stats") : root;
        if (statsObj.contains ("edits_collected") && statsObj.at ("edits_collected").isNumber())
            info.editsCollected = static_cast<int> (statsObj.at ("edits_collected").asNumber());
        if (statsObj.contains ("edits_trained") && statsObj.at ("edits_trained").isNumber())
            info.editsTrained = static_cast<int> (statsObj.at ("edits_trained").asNumber());
        if (statsObj.contains ("adapter_active") && statsObj.at ("adapter_active").isBool())
            info.adapterActive = statsObj.at ("adapter_active").asBool();
        if (statsObj.contains ("logging_enabled") && statsObj.at ("logging_enabled").isBool())
            info.loggingEnabled = statsObj.at ("logging_enabled").asBool();
    }
    catch (const std::exception&)
    {
    }
    return info;
}
}

struct ActiveAttempt
{
    std::uint64_t attemptId {};
    std::string requestId;
    std::string baseUrl;
    std::string requestJson;
    StreamCallbacks callbacks;
    std::atomic<bool> cancelled { false };
    std::atomic<bool> completed { false };
    std::atomic<bool> receivedAnyFrame { false };
    NSURLSessionWebSocketTask* wsTask { nil };
    NSURLSessionDataTask* httpTask { nil };
};

struct EngineClient::Impl
{
    NSURLSession* healthSession { nil };
    NSURLSession* streamSession { nil };
    std::shared_ptr<std::atomic<bool>> alive { std::make_shared<std::atomic<bool>> (true) };
    std::mutex mutex;
    std::map<std::uint64_t, std::shared_ptr<ActiveAttempt>> attempts;
    std::atomic<bool> localWorkerSpawned { false };

    Impl()
    {
        NSURLSessionConfiguration* healthCfg = [NSURLSessionConfiguration ephemeralSessionConfiguration];
        healthCfg.timeoutIntervalForRequest = 2.5;
        healthCfg.timeoutIntervalForResource = 3.5;
        healthSession = [NSURLSession sessionWithConfiguration:healthCfg];

        NSURLSessionConfiguration* streamCfg = [NSURLSessionConfiguration ephemeralSessionConfiguration];
        streamCfg.timeoutIntervalForRequest = 60.0;
        streamCfg.timeoutIntervalForResource = 120.0;
        streamSession = [NSURLSession sessionWithConfiguration:streamCfg];
    }

    ~Impl()
    {
        alive->store (false, std::memory_order_release);
        cancelAllLocked();
        [healthSession invalidateAndCancel];
        [streamSession invalidateAndCancel];
    }

    void removeAttempt (std::uint64_t attemptId)
    {
        std::lock_guard<std::mutex> lock (mutex);
        attempts.erase (attemptId);
    }

    void cancelAllLocked()
    {
        std::lock_guard<std::mutex> lock (mutex);
        for (auto& [id, attempt] : attempts)
        {
            attempt->cancelled.store (true, std::memory_order_release);
            if (attempt->wsTask != nil)
            {
                [attempt->wsTask cancelWithCloseCode:NSURLSessionWebSocketCloseCodeNormalClosure reason:nil];
                attempt->wsTask = nil;
            }
            if (attempt->httpTask != nil)
            {
                [attempt->httpTask cancel];
                attempt->httpTask = nil;
            }
        }
        attempts.clear();
    }

    void startHttpFallback (const std::shared_ptr<ActiveAttempt>& attempt)
    {
        if (! alive->load (std::memory_order_acquire)
            || attempt->cancelled.load (std::memory_order_acquire)
            || attempt->completed.load (std::memory_order_acquire))
            return;

        const std::string fullUrl = EngineClient::normalizeBaseUrl (attempt->baseUrl) + "/v2/analyze";
        NSURL* url = [NSURL URLWithString:stdToNsString (fullUrl)];
        if (url == nil)
        {
            if (! attempt->completed.exchange (true, std::memory_order_acq_rel)
                && ! attempt->cancelled.load (std::memory_order_acquire)
                && attempt->callbacks.onError)
                attempt->callbacks.onError (attempt->attemptId, attempt->requestId, "Invalid server URL");
            removeAttempt (attempt->attemptId);
            return;
        }

        NSMutableURLRequest* req = [NSMutableURLRequest requestWithURL:url];
        req.HTTPMethod = @"POST";
        [req setValue:@"application/json" forHTTPHeaderField:@"Content-Type"];
        req.HTTPBody = [NSData dataWithBytes:attempt->requestJson.data() length:attempt->requestJson.size()];

        auto aliveFlag = alive;
        NSURLSessionDataTask* task = [streamSession dataTaskWithRequest:req
                                                      completionHandler:^(NSData* data, NSURLResponse* response, NSError* error)
        {
            if (! aliveFlag->load (std::memory_order_acquire))
                return;
            if (attempt->cancelled.load (std::memory_order_acquire))
            {
                removeAttempt (attempt->attemptId);
                return;
            }
            if (attempt->completed.exchange (true, std::memory_order_acq_rel))
            {
                removeAttempt (attempt->attemptId);
                return;
            }

            if (error != nil)
            {
                if (attempt->callbacks.onError)
                    attempt->callbacks.onError (attempt->attemptId, attempt->requestId,
                                                nsStringToStd (error.localizedDescription));
                removeAttempt (attempt->attemptId);
                return;
            }

            NSHTTPURLResponse* httpResp = [response isKindOfClass:[NSHTTPURLResponse class]]
                ? (NSHTTPURLResponse*) response
                : nil;
            const NSInteger statusCode = httpResp != nil ? httpResp.statusCode : 0;
            std::string bodyStr;
            if (data != nil && data.length > 0)
                bodyStr.assign (static_cast<const char*> (data.bytes), static_cast<std::size_t> (data.length));

            if (statusCode < 200 || statusCode >= 300 || bodyStr.empty())
            {
                const std::string errMsg = "HTTP " + std::to_string (statusCode)
                    + (bodyStr.empty() ? "" : (": " + bodyStr.substr (0, 200)));
                if (attempt->callbacks.onError)
                    attempt->callbacks.onError (attempt->attemptId, attempt->requestId, errMsg);
                removeAttempt (attempt->attemptId);
                return;
            }

            if (attempt->callbacks.onFinal)
                attempt->callbacks.onFinal (attempt->attemptId, bodyStr);
            removeAttempt (attempt->attemptId);
        }];

        {
            std::lock_guard<std::mutex> lock (mutex);
            if (attempt->cancelled.load (std::memory_order_acquire))
                return;
            attempt->httpTask = task;
        }
        [task resume];
    }

    void scheduleReceiveLoop (const std::shared_ptr<ActiveAttempt>& attempt,
                              NSURLSessionWebSocketTask* wsTask)
    {
        if (! alive->load (std::memory_order_acquire)
            || attempt->cancelled.load (std::memory_order_acquire)
            || attempt->completed.load (std::memory_order_acquire))
            return;

        auto aliveFlag = alive;
        [wsTask receiveMessageWithCompletionHandler:^(NSURLSessionWebSocketMessage* message, NSError* error)
        {
            if (! aliveFlag->load (std::memory_order_acquire))
                return;
            if (attempt->cancelled.load (std::memory_order_acquire))
            {
                removeAttempt (attempt->attemptId);
                return;
            }

            if (error != nil)
            {
                if (! attempt->receivedAnyFrame.load (std::memory_order_acquire))
                {
                    startHttpFallback (attempt);
                    return;
                }
                if (! attempt->completed.exchange (true, std::memory_order_acq_rel)
                    && attempt->callbacks.onError)
                {
                    attempt->callbacks.onError (attempt->attemptId, attempt->requestId,
                                                nsStringToStd (error.localizedDescription));
                }
                removeAttempt (attempt->attemptId);
                return;
            }

            std::string payload;
            if (message.type == NSURLSessionWebSocketMessageTypeString && message.string != nil)
            {
                payload = nsStringToStd (message.string);
            }
            else if (message.type == NSURLSessionWebSocketMessageTypeData && message.data != nil)
            {
                payload.assign (static_cast<const char*> (message.data.bytes),
                                static_cast<std::size_t> (message.data.length));
            }

            if (! payload.empty())
            {
                attempt->receivedAnyFrame.store (true, std::memory_order_release);
                handleWsFrame (attempt, payload, wsTask);
            }

            if (! attempt->completed.load (std::memory_order_acquire)
                && ! attempt->cancelled.load (std::memory_order_acquire))
            {
                scheduleReceiveLoop (attempt, wsTask);
            }
        }];
    }

    void handleWsFrame (const std::shared_ptr<ActiveAttempt>& attempt,
                        const std::string& payload,
                        NSURLSessionWebSocketTask* wsTask)
    {
        try
        {
            const auto root = json::parse (payload);
            if (! root.isObject() || ! root.contains ("type") || ! root.at ("type").isString())
                return;

            const std::string type = root.at ("type").asString();
            const std::string reqId = (root.contains ("request_id") && root.at ("request_id").isString())
                ? root.at ("request_id").asString()
                : attempt->requestId;

            if (type == "stage")
            {
                const std::string stage = (root.contains ("stage") && root.at ("stage").isString())
                    ? root.at ("stage").asString()
                    : std::string {};
                if (attempt->callbacks.onStage)
                    attempt->callbacks.onStage (attempt->attemptId, reqId, stage);
            }
            else if (type == "preview")
            {
                if (attempt->callbacks.onPreview)
                    attempt->callbacks.onPreview (attempt->attemptId, payload);
            }
            else if (type == "progress")
            {
                const int step = (root.contains ("step") && root.at ("step").isNumber())
                    ? static_cast<int> (root.at ("step").asNumber()) : 0;
                const int total = (root.contains ("total_steps") && root.at ("total_steps").isNumber())
                    ? static_cast<int> (root.at ("total_steps").asNumber()) : 0;
                const float frac = (root.contains ("fraction") && root.at ("fraction").isNumber())
                    ? static_cast<float> (root.at ("fraction").asNumber()) : 0.0f;
                const float score = (root.contains ("score") && root.at ("score").isNumber())
                    ? static_cast<float> (root.at ("score").asNumber()) : 0.0f;
                if (attempt->callbacks.onProgress)
                    attempt->callbacks.onProgress (attempt->attemptId, step, total, frac, score);
            }
            else if (type == "final")
            {
                if (! attempt->completed.exchange (true, std::memory_order_acq_rel))
                {
                    if (attempt->callbacks.onFinal)
                        attempt->callbacks.onFinal (attempt->attemptId, payload);
                }
                [wsTask cancelWithCloseCode:NSURLSessionWebSocketCloseCodeNormalClosure reason:nil];
                removeAttempt (attempt->attemptId);
            }
            else if (type == "cancelled")
            {
                attempt->completed.store (true, std::memory_order_release);
                if (attempt->callbacks.onCancelled)
                    attempt->callbacks.onCancelled (attempt->attemptId, reqId);
                [wsTask cancelWithCloseCode:NSURLSessionWebSocketCloseCodeNormalClosure reason:nil];
                removeAttempt (attempt->attemptId);
            }
            else if (type == "error")
            {
                const std::string err = (root.contains ("error") && root.at ("error").isString())
                    ? root.at ("error").asString()
                    : std::string ("Unknown server error");
                if (! attempt->completed.exchange (true, std::memory_order_acq_rel)
                    && attempt->callbacks.onError)
                {
                    attempt->callbacks.onError (attempt->attemptId, reqId, err);
                }
                [wsTask cancelWithCloseCode:NSURLSessionWebSocketCloseCodeNormalClosure reason:nil];
                removeAttempt (attempt->attemptId);
            }
        }
        catch (const std::exception&)
        {
        }
    }
};

EngineClient::EngineClient()
    : impl (std::make_unique<Impl>())
{
}

EngineClient::~EngineClient() = default;

std::string EngineClient::appendAnalyzeOptions (const std::string& requestJson, const AnalyzeRequest& options)
{
    const auto close = requestJson.find_last_of ('}');
    if (close == std::string::npos)
        return requestJson;
    const float explore = std::isfinite (options.explore) ? std::clamp (options.explore, 0.0f, 1.0f) : 0.0f;
    std::ostringstream os;
    os.imbue (std::locale::classic());
    os << requestJson.substr (0, close)
       << ",\"explore\":" << explore
       << ",\"deep_polish\":" << (options.deepPolish ? "true" : "false")
       << ",\"avoid_chains\":[";
    const std::size_t count = std::min (options.avoidChains.size(), AnalyzeRequest::kMaxAvoidChains);
    const std::size_t first = options.avoidChains.size() - count;
    for (std::size_t i = 0; i < count; ++i)
    {
        if (i > 0)
            os << ",";
        os << EditorModel::serializeChainJson (options.avoidChains[first + i]);
    }
    os << "]" << requestJson.substr (close);
    return os.str();
}

std::string EngineClient::normalizeBaseUrl (const std::string& url)
{
    std::string trimmed = url;
    while (! trimmed.empty() && std::isspace (static_cast<unsigned char> (trimmed.front())))
        trimmed.erase (trimmed.begin());
    while (! trimmed.empty() && std::isspace (static_cast<unsigned char> (trimmed.back())))
        trimmed.pop_back();
    if (trimmed.empty())
        return "http://127.0.0.1:8421";
    if (trimmed.rfind ("http://", 0) != 0 && trimmed.rfind ("https://", 0) != 0
        && trimmed.rfind ("ws://", 0) != 0 && trimmed.rfind ("wss://", 0) != 0)
        trimmed = "http://" + trimmed;
    return trimTrailingSlashes (trimmed);
}

std::string EngineClient::httpToWebSocketUrl (const std::string& baseUrl, const std::string& path)
{
    std::string norm = normalizeBaseUrl (baseUrl);
    if (norm.rfind ("https://", 0) == 0)
        norm = "wss://" + norm.substr (8);
    else if (norm.rfind ("http://", 0) == 0)
        norm = "ws://" + norm.substr (7);
    if (! path.empty() && path.front() != '/')
        return norm + "/" + path;
    return norm + path;
}

void EngineClient::checkHealth (const std::string& baseUrl,
                                std::function<void (const HealthInfo&)> callback)
{
    const std::string fullUrl = normalizeBaseUrl (baseUrl) + "/health";
    NSURL* url = [NSURL URLWithString:stdToNsString (fullUrl)];
    if (url == nil)
    {
        if (callback)
        {
            HealthInfo info;
            info.error = "Invalid URL";
            callback (info);
        }
        return;
    }

    const auto startTime = std::chrono::steady_clock::now();
    auto aliveFlag = impl->alive;
    NSURLRequest* req = [NSURLRequest requestWithURL:url];
    NSURLSessionDataTask* task = [impl->healthSession dataTaskWithRequest:req
                                                        completionHandler:^(NSData* data, NSURLResponse* response, NSError* error)
    {
        if (! aliveFlag->load (std::memory_order_acquire) || ! callback)
            return;

        const double elapsedMs = std::chrono::duration<double, std::milli> (
            std::chrono::steady_clock::now() - startTime).count();

        if (error != nil)
        {
            HealthInfo info;
            info.latencyMs = elapsedMs;
            info.error = nsStringToStd (error.localizedDescription);
            callback (info);
            return;
        }

        NSHTTPURLResponse* httpResp = [response isKindOfClass:[NSHTTPURLResponse class]]
            ? (NSHTTPURLResponse*) response
            : nil;
        const NSInteger code = httpResp != nil ? httpResp.statusCode : 0;
        std::string body;
        if (data != nil && data.length > 0)
            body.assign (static_cast<const char*> (data.bytes), static_cast<std::size_t> (data.length));

        if (code < 200 || code >= 300)
        {
            HealthInfo info;
            info.latencyMs = elapsedMs;
            info.error = "HTTP " + std::to_string (code);
            callback (info);
            return;
        }

        callback (parseHealthJson (body, elapsedMs));
    }];
    [task resume];
}

void EngineClient::startAnalysis (std::uint64_t attemptId,
                                  const std::string& requestId,
                                  const std::string& baseUrl,
                                  const std::string& requestJson,
                                  StreamCallbacks callbacks)
{
    auto attempt = std::make_shared<ActiveAttempt>();
    attempt->attemptId = attemptId;
    attempt->requestId = requestId;
    attempt->baseUrl = normalizeBaseUrl (baseUrl);
    attempt->requestJson = requestJson;
    attempt->callbacks = std::move (callbacks);

    const std::string wsUrlStr = httpToWebSocketUrl (attempt->baseUrl, "/v2/stream");
    NSURL* wsUrl = [NSURL URLWithString:stdToNsString (wsUrlStr)];
    if (wsUrl == nil)
    {
        if (attempt->callbacks.onError)
            attempt->callbacks.onError (attemptId, requestId, "Invalid WebSocket URL");
        return;
    }

    NSURLSessionWebSocketTask* wsTask = [impl->streamSession webSocketTaskWithURL:wsUrl];
    attempt->wsTask = wsTask;

    {
        std::lock_guard<std::mutex> lock (impl->mutex);
        impl->attempts[attemptId] = attempt;
    }

    [wsTask resume];
    impl->scheduleReceiveLoop (attempt, wsTask);

    NSURLSessionWebSocketMessage* msg = [[NSURLSessionWebSocketMessage alloc]
        initWithString:stdToNsString (attempt->requestJson)];
    auto aliveFlag = impl->alive;
    auto* implPtr = impl.get();
    [wsTask sendMessage:msg completionHandler:^(NSError* error)
    {
        if (! aliveFlag->load (std::memory_order_acquire))
            return;
        if (attempt->cancelled.load (std::memory_order_acquire))
            return;
        if (error != nil && ! attempt->receivedAnyFrame.load (std::memory_order_acquire))
        {
            [wsTask cancelWithCloseCode:NSURLSessionWebSocketCloseCodeNormalClosure reason:nil];
            implPtr->startHttpFallback (attempt);
        }
    }];
}

void EngineClient::cancelAnalysis (std::uint64_t attemptId)
{
    std::shared_ptr<ActiveAttempt> attempt;
    {
        std::lock_guard<std::mutex> lock (impl->mutex);
        auto it = impl->attempts.find (attemptId);
        if (it == impl->attempts.end())
            return;
        attempt = it->second;
        impl->attempts.erase (it);
    }

    attempt->cancelled.store (true, std::memory_order_release);
    if (attempt->wsTask != nil)
    {
        NSURLSessionWebSocketTask* wsTask = attempt->wsTask;
        attempt->wsTask = nil;
        const std::string cancelJson = "{\"type\":\"cancel\",\"request_id\":\"" + attempt->requestId + "\"}";
        NSURLSessionWebSocketMessage* msg = [[NSURLSessionWebSocketMessage alloc]
            initWithString:stdToNsString (cancelJson)];
        [wsTask sendMessage:msg completionHandler:^(NSError*)
        {
            [wsTask cancelWithCloseCode:NSURLSessionWebSocketCloseCodeNormalClosure reason:nil];
        }];
    }
    if (attempt->httpTask != nil)
    {
        [attempt->httpTask cancel];
        attempt->httpTask = nil;
    }
}

void EngineClient::cancelAll()
{
    impl->cancelAllLocked();
}

void EngineClient::postTasteFeedback (const std::string& baseUrl,
                                      const std::string& jsonBody,
                                      std::function<void (const TasteStatsInfo&)> callback)
{
    const std::string fullUrl = normalizeBaseUrl (baseUrl) + "/v2/taste/feedback";
    NSURL* url = [NSURL URLWithString:stdToNsString (fullUrl)];
    if (url == nil)
        return;
    NSMutableURLRequest* req = [NSMutableURLRequest requestWithURL:url];
    req.HTTPMethod = @"POST";
    [req setValue:@"application/json" forHTTPHeaderField:@"Content-Type"];
    req.HTTPBody = [NSData dataWithBytes:jsonBody.data() length:jsonBody.size()];
    auto aliveFlag = impl->alive;
    NSURLSessionDataTask* task = [impl->healthSession dataTaskWithRequest:req
                                                        completionHandler:^(NSData* data, NSURLResponse* response, NSError* error)
    {
        if (! aliveFlag->load (std::memory_order_acquire) || ! callback)
            return;
        if (error != nil)
            return;
        NSHTTPURLResponse* httpResp = [response isKindOfClass:[NSHTTPURLResponse class]]
            ? (NSHTTPURLResponse*) response
            : nil;
        const NSInteger code = httpResp != nil ? httpResp.statusCode : 0;
        if (code < 200 || code >= 300 || data == nil || data.length == 0)
            return;
        std::string body (static_cast<const char*> (data.bytes), static_cast<std::size_t> (data.length));
        callback (parseTasteStatsJson (body));
    }];
    [task resume];
}

void EngineClient::getTasteStats (const std::string& baseUrl,
                                  std::function<void (const TasteStatsInfo&)> callback)
{
    if (! callback)
        return;
    const std::string fullUrl = normalizeBaseUrl (baseUrl) + "/v2/taste/stats";
    NSURL* url = [NSURL URLWithString:stdToNsString (fullUrl)];
    if (url == nil)
        return;
    NSURLRequest* req = [NSURLRequest requestWithURL:url];
    auto aliveFlag = impl->alive;
    NSURLSessionDataTask* task = [impl->healthSession dataTaskWithRequest:req
                                                        completionHandler:^(NSData* data, NSURLResponse* response, NSError* error)
    {
        if (! aliveFlag->load (std::memory_order_acquire))
            return;
        if (error != nil)
            return;
        NSHTTPURLResponse* httpResp = [response isKindOfClass:[NSHTTPURLResponse class]]
            ? (NSHTTPURLResponse*) response
            : nil;
        const NSInteger code = httpResp != nil ? httpResp.statusCode : 0;
        if (code < 200 || code >= 300 || data == nil || data.length == 0)
            return;
        std::string body (static_cast<const char*> (data.bytes), static_cast<std::size_t> (data.length));
        callback (parseTasteStatsJson (body));
    }];
    [task resume];
}

void EngineClient::putTastePreferences (const std::string& baseUrl,
                                        bool loggingEnabled,
                                        std::function<void (const TasteStatsInfo&)> callback)
{
    const std::string fullUrl = normalizeBaseUrl (baseUrl) + "/v2/taste/preferences";
    NSURL* url = [NSURL URLWithString:stdToNsString (fullUrl)];
    if (url == nil)
        return;
    const std::string bodyJson = std::string ("{\"taste_logging_enabled\":")
        + (loggingEnabled ? "true}" : "false}");
    NSMutableURLRequest* req = [NSMutableURLRequest requestWithURL:url];
    req.HTTPMethod = @"PUT";
    [req setValue:@"application/json" forHTTPHeaderField:@"Content-Type"];
    req.HTTPBody = [NSData dataWithBytes:bodyJson.data() length:bodyJson.size()];
    auto aliveFlag = impl->alive;
    NSURLSessionDataTask* task = [impl->healthSession dataTaskWithRequest:req
                                                        completionHandler:^(NSData* data, NSURLResponse* response, NSError* error)
    {
        if (! aliveFlag->load (std::memory_order_acquire) || ! callback)
            return;
        if (error != nil)
            return;
        NSHTTPURLResponse* httpResp = [response isKindOfClass:[NSHTTPURLResponse class]]
            ? (NSHTTPURLResponse*) response
            : nil;
        const NSInteger code = httpResp != nil ? httpResp.statusCode : 0;
        if (code < 200 || code >= 300 || data == nil || data.length == 0)
            return;
        std::string body (static_cast<const char*> (data.bytes), static_cast<std::size_t> (data.length));
        callback (parseTasteStatsJson (body));
    }];
    [task resume];
}

void EngineClient::deleteTasteLog (const std::string& baseUrl,
                                   std::function<void (const TasteStatsInfo&)> callback)
{
    const std::string fullUrl = normalizeBaseUrl (baseUrl) + "/v2/taste/log";
    NSURL* url = [NSURL URLWithString:stdToNsString (fullUrl)];
    if (url == nil)
        return;
    NSMutableURLRequest* req = [NSMutableURLRequest requestWithURL:url];
    req.HTTPMethod = @"DELETE";
    auto aliveFlag = impl->alive;
    NSURLSessionDataTask* task = [impl->healthSession dataTaskWithRequest:req
                                                        completionHandler:^(NSData* data, NSURLResponse* response, NSError* error)
    {
        if (! aliveFlag->load (std::memory_order_acquire) || ! callback)
            return;
        if (error != nil)
            return;
        NSHTTPURLResponse* httpResp = [response isKindOfClass:[NSHTTPURLResponse class]]
            ? (NSHTTPURLResponse*) response
            : nil;
        const NSInteger code = httpResp != nil ? httpResp.statusCode : 0;
        if (code < 200 || code >= 300 || data == nil || data.length == 0)
            return;
        std::string body (static_cast<const char*> (data.bytes), static_cast<std::size_t> (data.length));
        callback (parseTasteStatsJson (body));
    }];
    [task resume];
}

bool EngineClient::ensureLocalWorkerRunning (const std::string& localUrl)
{
    const std::string fullUrl = normalizeBaseUrl (localUrl) + "/health";
    NSURL* url = [NSURL URLWithString:stdToNsString (fullUrl)];
    if (url != nil)
    {
        dispatch_semaphore_t sem = dispatch_semaphore_create (0);
        __block bool reachable = false;
        NSURLSessionConfiguration* cfg = [NSURLSessionConfiguration ephemeralSessionConfiguration];
        cfg.timeoutIntervalForRequest = 0.6;
        cfg.timeoutIntervalForResource = 0.8;
        NSURLSession* probeSession = [NSURLSession sessionWithConfiguration:cfg];
        NSURLSessionDataTask* task = [probeSession dataTaskWithURL:url
                                                 completionHandler:^(NSData*, NSURLResponse* response, NSError* error)
        {
            if (error == nil && [response isKindOfClass:[NSHTTPURLResponse class]])
            {
                const NSInteger code = ((NSHTTPURLResponse*) response).statusCode;
                reachable = (code >= 200 && code < 300);
            }
            dispatch_semaphore_signal (sem);
        }];
        [task resume];
        dispatch_semaphore_wait (sem, dispatch_time (DISPATCH_TIME_NOW, static_cast<int64_t> (900 * NSEC_PER_MSEC)));
        [probeSession invalidateAndCancel];
        if (reachable)
            return true;
    }

    if (impl->localWorkerSpawned.exchange (true, std::memory_order_acq_rel))
        return false;

    const std::string scriptPath = findServeLocalScript();
    if (scriptPath.empty())
        return false;

    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init (&actions);
    const int devNull = ::open ("/dev/null", O_RDONLY);
    const int logFd = ::open ("/tmp/semantifx-local-worker.log", O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (devNull >= 0)
        posix_spawn_file_actions_adddup2 (&actions, devNull, STDIN_FILENO);
    if (logFd >= 0)
    {
        posix_spawn_file_actions_adddup2 (&actions, logFd, STDOUT_FILENO);
        posix_spawn_file_actions_adddup2 (&actions, logFd, STDERR_FILENO);
    }

    std::string sh = "/bin/sh";
    std::string scriptCopy = scriptPath;
    char* argv[] = { sh.data(), scriptCopy.data(), nullptr };
    pid_t pid = 0;
    const int rc = posix_spawn (&pid, "/bin/sh", &actions, nullptr, argv, environ);
    posix_spawn_file_actions_destroy (&actions);
    if (devNull >= 0)
        ::close (devNull);
    if (logFd >= 0)
        ::close (logFd);
    return rc == 0;
}
}
