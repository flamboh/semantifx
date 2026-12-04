#include "SlotPool.h"
#include "engine/ChainEngine.h"
#include "engine/MiniJson.h"
#include "generated/EffectParameters.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
struct WavData
{
    int sampleRate {};
    int channels {};
    std::vector<std::vector<float>> samples;
};

std::uint32_t readU32LE (const unsigned char* bytes) noexcept
{
    return static_cast<std::uint32_t> (bytes[0])
         | (static_cast<std::uint32_t> (bytes[1]) << 8u)
         | (static_cast<std::uint32_t> (bytes[2]) << 16u)
         | (static_cast<std::uint32_t> (bytes[3]) << 24u);
}

std::uint16_t readU16LE (const unsigned char* bytes) noexcept
{
    return static_cast<std::uint16_t> (bytes[0])
         | (static_cast<std::uint16_t> (bytes[1]) << 8u);
}

void writeU32LE (std::ofstream& stream, std::uint32_t value)
{
    unsigned char bytes[4] = {
        static_cast<unsigned char> (value & 0xFFu),
        static_cast<unsigned char> ((value >> 8u) & 0xFFu),
        static_cast<unsigned char> ((value >> 16u) & 0xFFu),
        static_cast<unsigned char> ((value >> 24u) & 0xFFu),
    };
    stream.write (reinterpret_cast<char*> (bytes), 4);
}

void writeU16LE (std::ofstream& stream, std::uint16_t value)
{
    unsigned char bytes[2] = {
        static_cast<unsigned char> (value & 0xFFu),
        static_cast<unsigned char> ((value >> 8u) & 0xFFu),
    };
    stream.write (reinterpret_cast<char*> (bytes), 2);
}

WavData readWav (const std::string& path)
{
    std::ifstream stream (path, std::ios::binary);
    if (! stream)
        throw std::runtime_error ("Could not open input WAV: " + path);

    unsigned char riff[12];
    stream.read (reinterpret_cast<char*> (riff), 12);
    if (! stream || std::memcmp (riff, "RIFF", 4) != 0 || std::memcmp (riff + 8, "WAVE", 4) != 0)
        throw std::runtime_error ("Not a RIFF/WAVE file: " + path);

    int audioFormat = -1;
    int channels = 0;
    int sampleRate = 0;
    int bitsPerSample = 0;
    bool haveFormat = false;
    std::vector<unsigned char> audioBytes;

    while (stream)
    {
        unsigned char header[8];
        stream.read (reinterpret_cast<char*> (header), 8);
        if (! stream)
            break;
        const std::string chunkId (reinterpret_cast<char*> (header), 4);
        const std::uint32_t chunkSize = readU32LE (header + 4);
        const auto remaining = static_cast<std::streamsize> (chunkSize);
        const bool padded = (chunkSize % 2u) == 1u;

        if (chunkId == "fmt ")
        {
            std::vector<unsigned char> fmt (chunkSize);
            stream.read (reinterpret_cast<char*> (fmt.data()), remaining);
            if (! stream || chunkSize < 16u)
                throw std::runtime_error ("Truncated fmt chunk: " + path);
            audioFormat = readU16LE (fmt.data());
            channels = readU16LE (fmt.data() + 2);
            sampleRate = static_cast<int> (readU32LE (fmt.data() + 4));
            bitsPerSample = readU16LE (fmt.data() + 14);
            haveFormat = true;
        }
        else if (chunkId == "data")
        {
            audioBytes.resize (chunkSize);
            stream.read (reinterpret_cast<char*> (audioBytes.data()), remaining);
            if (! stream)
                throw std::runtime_error ("Truncated data chunk: " + path);
        }
        else
        {
            stream.ignore (remaining);
        }

        if (padded)
            stream.ignore (1);
    }

    if (! haveFormat || audioBytes.empty())
        throw std::runtime_error ("Incomplete WAV file: " + path);
    if (channels != 1 && channels != 2)
        throw std::runtime_error ("Only mono and stereo WAVs are supported");

    const std::size_t bytesPerSample = (audioFormat == 3 && bitsPerSample == 32)
        ? 4u
        : (audioFormat == 1 && (bitsPerSample == 16 || bitsPerSample == 24)
               ? static_cast<std::size_t> (bitsPerSample / 8)
               : 0u);
    if (bytesPerSample == 0u)
        throw std::runtime_error ("Unsupported WAV format; expected 16/24-bit PCM or 32-bit float");

    const std::size_t frameCount = audioBytes.size() / (bytesPerSample * static_cast<std::size_t> (channels));
    WavData data;
    data.sampleRate = sampleRate;
    data.channels = channels;
    data.samples.assign (static_cast<std::size_t> (channels), std::vector<float> (frameCount));

    const unsigned char* raw = audioBytes.data();
    for (std::size_t frame = 0; frame < frameCount; ++frame)
    {
        for (int ch = 0; ch < channels; ++ch)
        {
            const unsigned char* ptr = raw + (frame * static_cast<std::size_t> (channels)
                                              + static_cast<std::size_t> (ch)) * bytesPerSample;
            float value = 0.0f;
            if (audioFormat == 3)
            {
                std::memcpy (&value, ptr, 4);
            }
            else if (bitsPerSample == 16)
            {
                value = static_cast<float> (static_cast<std::int16_t> (readU16LE (ptr))) / 32768.0f;
            }
            else
            {
                std::int32_t word = static_cast<std::int32_t> (ptr[0])
                                  | (static_cast<std::int32_t> (ptr[1]) << 8)
                                  | (static_cast<std::int32_t> (ptr[2]) << 16);
                if ((word & 0x800000) != 0)
                    word |= ~0xFFFFFF;
                value = static_cast<float> (word) / 8388608.0f;
            }
            data.samples[static_cast<std::size_t> (ch)][frame] = value;
        }
    }
    return data;
}

void writeFloatWav (const std::string& path, const WavData& data)
{
    std::ofstream stream (path, std::ios::binary);
    if (! stream)
        throw std::runtime_error ("Could not open output WAV: " + path);

    const std::size_t frameCount = data.samples.empty() ? 0u : data.samples[0].size();
    const auto dataBytes = static_cast<std::uint32_t> (frameCount * static_cast<std::size_t> (data.channels) * 4u);

    stream.write ("RIFF", 4);
    writeU32LE (stream, 36u + dataBytes);
    stream.write ("WAVE", 4);
    stream.write ("fmt ", 4);
    writeU32LE (stream, 16u);
    writeU16LE (stream, 3u);
    writeU16LE (stream, static_cast<std::uint16_t> (data.channels));
    writeU32LE (stream, static_cast<std::uint32_t> (data.sampleRate));
    writeU32LE (stream, static_cast<std::uint32_t> (data.sampleRate * data.channels * 4));
    writeU16LE (stream, static_cast<std::uint16_t> (data.channels * 4));
    writeU16LE (stream, 32u);
    stream.write ("data", 4);
    writeU32LE (stream, dataBytes);

    for (std::size_t frame = 0; frame < frameCount; ++frame)
    {
        for (int ch = 0; ch < data.channels; ++ch)
        {
            const float value = data.samples[static_cast<std::size_t> (ch)][frame];
            stream.write (reinterpret_cast<const char*> (&value), 4);
        }
    }
    if (! stream)
        throw std::runtime_error ("Failed writing output WAV: " + path);
}

std::string readTextFile (const std::string& path)
{
    std::ifstream in (path);
    if (! in)
        throw std::runtime_error ("Could not open chain JSON: " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

void printUsage()
{
    std::cerr << "usage: semantifx_render_v2 <input.wav> <chain.json> <output.wav> "
                 "[--amount 1.0] [--limiter 0|1] [--block 512] [--constant-latency 0|1]\n";
}
}

int main (int argc, char** argv)
{
    if (argc < 4)
    {
        printUsage();
        return 2;
    }

    const std::string inputPath = argv[1];
    const std::string chainPath = argv[2];
    const std::string outputPath = argv[3];

    float amount = 1.0f;
    bool amountSetOnCli = false;
    bool limiterEnabled = false;
    bool constantLatency = false;
    int blockSize = 512;

    try
    {
        for (int i = 4; i < argc; ++i)
        {
            const std::string flag = argv[i];
            auto nextArg = [&]() -> std::string
            {
                if (i + 1 >= argc)
                    throw std::runtime_error ("Missing value for " + flag);
                return argv[++i];
            };

            if (flag == "--amount")
            {
                amount = std::stof (nextArg());
                amountSetOnCli = true;
            }
            else if (flag == "--limiter")
            {
                limiterEnabled = (std::stoi (nextArg()) != 0);
            }
            else if (flag == "--constant-latency")
            {
                constantLatency = (std::stoi (nextArg()) != 0);
            }
            else if (flag == "--block")
            {
                blockSize = std::max (1, std::stoi (nextArg()));
            }
            else
            {
                throw std::runtime_error ("Unknown option: " + flag);
            }
        }

        const auto root = semantifx::json::parse (readTextFile (chainPath));
        const semantifx::json::Array* chainArr = nullptr;
        if (root.isArray())
        {
            chainArr = &root.asArray();
        }
        else if (root.isObject() && root.contains ("chain"))
        {
            chainArr = &root.at ("chain").asArray();
            if (! amountSetOnCli && root.contains ("amount") && root.at ("amount").isNumber())
                amount = static_cast<float> (root.at ("amount").asNumber());
        }
        else
        {
            throw std::runtime_error ("chain.json must be an array or an object with a 'chain' array");
        }

        WavData audio = readWav (inputPath);
        const std::size_t frameCount = audio.samples.empty() ? 0u : audio.samples[0].size();

        semantifx::engine::ChainEngine engine;
        engine.setAmount (amount);
        engine.setLimiterEnabled (limiterEnabled);
        engine.setConstantLatencyEnabled (constantLatency);

        semantifx::slots::Composition comp;
        std::array<int, semantifx::slots::kEffectTypeCount> nextOrdinal {};
        nextOrdinal.fill (1);

        for (const auto& item : *chainArr)
        {
            const std::string typeName = item.at ("effect_type").asString();
            const int typeIndex = semantifx::slots::findEffectTypeIndex (typeName);
            if (typeIndex < 0)
                throw std::runtime_error ("Unknown effect type: " + typeName);
            const int ord = nextOrdinal[static_cast<std::size_t> (typeIndex)]++;
            if (ord > semantifx::slots::kSlotsPerType)
                throw std::runtime_error ("Exceeded max 2 instances for effect type: " + typeName);

            const semantifx::slots::Slot slot { typeIndex, ord };
            const int slotIdx = semantifx::slots::slotIndex (slot);
            comp.items.push_back (slot);

            const bool isBypassed = item.contains ("bypassed") && item.at ("bypassed").isBool()
                ? item.at ("bypassed").asBool()
                : false;
            engine.setSlotBypassed (slotIdx, isBypassed);

            const auto& typeSpec = semantifx::protocol::effectTypes[static_cast<std::size_t> (typeIndex)];
            std::array<float, 18> values {};
            for (std::size_t p = 0; p < typeSpec.parameterCount; ++p)
            {
                const auto& pSpec = semantifx::protocol::parameters[typeSpec.firstParameter + p];
                float val = pSpec.defaultValue;
                if (item.contains ("parameters") && item.at ("parameters").isObject())
                {
                    const auto& pObj = item.at ("parameters").asObject();
                    auto it = pObj.find (pSpec.name);
                    if (it != pObj.end() && it->second.isNumber())
                        val = static_cast<float> (it->second.asNumber());
                }
                values[p] = val;
            }
            engine.setSlotRawParameters (slotIdx, values.data());
        }

        engine.setComposition (comp);
        engine.prepare (static_cast<double> (audio.sampleRate), blockSize);
        engine.snapAll();
        engine.rebuildDirtyReverbs();

        std::array<float*, 2> ptrs { nullptr, nullptr };
        for (std::size_t offset = 0; offset < frameCount; offset += static_cast<std::size_t> (blockSize))
        {
            const std::size_t count = std::min (static_cast<std::size_t> (blockSize), frameCount - offset);
            for (int ch = 0; ch < audio.channels; ++ch)
                ptrs[static_cast<std::size_t> (ch)] = audio.samples[static_cast<std::size_t> (ch)].data() + offset;
            engine.process (ptrs.data(), audio.channels, static_cast<int> (count));
        }

        writeFloatWav (outputPath, audio);
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "semantifx_render_v2: error: " << error.what() << '\n';
        return 1;
    }
}
