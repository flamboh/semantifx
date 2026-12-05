#pragma once

#include "generated/EffectParameters.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace semantifx::slots
{
inline constexpr int kSlotsPerType = static_cast<int> (protocol::kMaxInstancesPerType);
inline constexpr int kEffectTypeCount = static_cast<int> (protocol::kEffectTypeCount);
inline constexpr int kSlotCount = static_cast<int> (protocol::kSlotCount);
inline constexpr int kMaxChainLength = kSlotCount;

static_assert (kEffectTypeCount == 11);
static_assert (kSlotCount == 22);
static_assert (kMaxChainLength == 22);
static_assert (std::atomic<std::uint64_t>::is_always_lock_free);

struct Slot
{
    int typeIndex {};
    int ordinal {};

    friend constexpr bool operator== (Slot left, Slot right) noexcept
    {
        return left.typeIndex == right.typeIndex && left.ordinal == right.ordinal;
    }
};

inline constexpr bool isValid (Slot slot) noexcept
{
    return slot.typeIndex >= 0 && slot.typeIndex < kEffectTypeCount
        && slot.ordinal >= 1 && slot.ordinal <= kSlotsPerType;
}

inline constexpr int slotIndex (Slot slot) noexcept
{
    return slot.typeIndex * kSlotsPerType + slot.ordinal - 1;
}

inline constexpr Slot slotAt (int index) noexcept
{
    return { index / kSlotsPerType, index % kSlotsPerType + 1 };
}

inline int findEffectTypeIndex (std::string_view typeName) noexcept
{
    for (int typeIndex = 0; typeIndex < kEffectTypeCount; ++typeIndex)
        if (typeName == protocol::effectTypes[static_cast<std::size_t> (typeIndex)].name)
            return typeIndex;
    return -1;
}

inline std::string slotName (Slot slot)
{
    if (! isValid (slot))
        return {};
    return std::string { protocol::effectTypes[static_cast<std::size_t> (slot.typeIndex)].name }
         + "-" + std::to_string (slot.ordinal);
}

inline std::optional<Slot> parseSlotName (std::string_view value)
{
    for (int typeIndex = 0; typeIndex < kEffectTypeCount; ++typeIndex)
    {
        const auto typeName = std::string_view {
            protocol::effectTypes[static_cast<std::size_t> (typeIndex)].name };
        const auto prefix = std::string { typeName } + "-";
        if (value.size() != prefix.size() + 1 || value.substr (0, prefix.size()) != prefix)
            continue;
        const auto ordinal = static_cast<int> (value.back() - '0');
        if (ordinal >= 1 && ordinal <= kSlotsPerType)
            return Slot { typeIndex, ordinal };
    }
    return std::nullopt;
}

inline std::string parameterId (Slot slot, int parameterIndexWithinType)
{
    if (! isValid (slot))
        return {};
    const auto& type = protocol::effectTypes[static_cast<std::size_t> (slot.typeIndex)];
    if (parameterIndexWithinType < 0
        || parameterIndexWithinType >= static_cast<int> (type.parameterCount))
        return {};
    const auto& parameter = protocol::parameters[type.firstParameter
                                                 + static_cast<std::size_t> (parameterIndexWithinType)];
    return std::string { type.name } + std::to_string (slot.ordinal) + "_" + parameter.name;
}

inline std::string bypassId (Slot slot)
{
    if (! isValid (slot))
        return {};
    return std::string { protocol::effectTypes[static_cast<std::size_t> (slot.typeIndex)].name }
         + std::to_string (slot.ordinal) + "_bypass";
}

inline std::string slotTitle (Slot slot)
{
    if (! isValid (slot))
        return {};
    std::string title { protocol::effectTypes[static_cast<std::size_t> (slot.typeIndex)].name };
    if (title == "eq")
        title = "EQ";
    else if (! title.empty())
        title[0] = static_cast<char> (title[0] - ('a' - 'A'));
    title += " " + std::to_string (slot.ordinal);
    return title;
}

struct Composition
{
    std::vector<Slot> items;

    friend bool operator== (const Composition& left, const Composition& right) noexcept
    {
        return left.items == right.items;
    }
};

inline bool isValidComposition (const Composition& composition) noexcept
{
    if (composition.items.size() > static_cast<std::size_t> (kMaxChainLength))
        return false;
    std::array<bool, kSlotCount> seen {};
    std::array<int, kEffectTypeCount> typeCounts {};
    for (const auto slot : composition.items)
    {
        if (! isValid (slot))
            return false;
        const auto idx = static_cast<std::size_t> (slotIndex (slot));
        if (seen[idx])
            return false;
        seen[idx] = true;
        const auto tIdx = static_cast<std::size_t> (slot.typeIndex);
        ++typeCounts[tIdx];
        if (typeCounts[tIdx] > kSlotsPerType)
            return false;
    }
    return true;
}

inline std::optional<Composition> parseComposition (std::string_view value)
{
    Composition result;
    if (value.empty())
        return result;

    std::size_t start = 0;
    while (start <= value.size())
    {
        const auto end = value.find (',', start);
        const auto token = value.substr (start, end == std::string_view::npos
                                                   ? value.size() - start : end - start);
        const auto parsed = parseSlotName (token);
        if (! parsed.has_value())
            return std::nullopt;
        for (const auto existing : result.items)
            if (existing == *parsed)
                return std::nullopt;
        result.items.push_back (*parsed);
        if (result.items.size() > static_cast<std::size_t> (kMaxChainLength))
            return std::nullopt;
        if (end == std::string_view::npos)
            break;
        start = end + 1;
        if (start == value.size())
            return std::nullopt;
    }
    if (! isValidComposition (result))
        return std::nullopt;
    return result;
}

inline std::string serializeComposition (const Composition& composition)
{
    std::string result;
    for (const auto slot : composition.items)
    {
        if (! result.empty())
            result += ',';
        result += slotName (slot);
    }
    return result;
}

struct PackedComposition
{
    std::uint64_t lo { 0ull };
    std::uint64_t hi { 0ull };

    friend constexpr bool operator== (PackedComposition left, PackedComposition right) noexcept
    {
        return left.lo == right.lo && left.hi == right.hi;
    }

    friend constexpr bool operator!= (PackedComposition left, PackedComposition right) noexcept
    {
        return ! (left == right);
    }
};

inline PackedComposition packComposition (const Composition& composition) noexcept
{
    PackedComposition packed {};
    std::array<bool, kSlotCount> seen {};
    std::size_t outPos = 0;
    for (const auto slot : composition.items)
    {
        if (outPos >= static_cast<std::size_t> (kMaxChainLength))
            break;
        if (! isValid (slot))
            continue;
        const auto idx = slotIndex (slot);
        if (seen[static_cast<std::size_t> (idx)])
            continue;
        seen[static_cast<std::size_t> (idx)] = true;
        const auto encoded = static_cast<std::uint64_t> (idx + 1) & 0x1full;
        if (outPos < 11u)
            packed.lo |= encoded << (outPos * 5u);
        else
            packed.hi |= encoded << ((outPos - 11u) * 5u);
        ++outPos;
    }
    return packed;
}

inline Composition unpackComposition (PackedComposition packed)
{
    Composition result;
    result.items.reserve (static_cast<std::size_t> (kMaxChainLength));
    for (int index = 0; index < kMaxChainLength; ++index)
    {
        const auto encoded = (index < 11)
            ? ((packed.lo >> (static_cast<unsigned> (index) * 5u)) & 0x1full)
            : ((packed.hi >> (static_cast<unsigned> (index - 11) * 5u)) & 0x1full);
        if (encoded == 0ull)
            break;
        if (encoded <= static_cast<std::uint64_t> (kSlotCount))
            result.items.push_back (slotAt (static_cast<int> (encoded - 1ull)));
    }
    return result;
}

inline int unpackSlotIndices (PackedComposition packed,
                              std::array<int, kMaxChainLength>& outIndices) noexcept
{
    int count = 0;
    for (int index = 0; index < kMaxChainLength; ++index)
    {
        const auto encoded = (index < 11)
            ? ((packed.lo >> (static_cast<unsigned> (index) * 5u)) & 0x1full)
            : ((packed.hi >> (static_cast<unsigned> (index - 11) * 5u)) & 0x1full);
        if (encoded == 0ull)
            break;
        if (encoded <= static_cast<std::uint64_t> (kSlotCount))
            outIndices[static_cast<std::size_t> (count++)] = static_cast<int> (encoded - 1ull);
    }
    return count;
}

class AtomicComposition final
{
public:
    static constexpr bool isAlwaysLockFree = std::atomic<std::uint64_t>::is_always_lock_free;
    static_assert (isAlwaysLockFree);

    void store (const Composition& composition) noexcept
    {
        storePacked (packComposition (composition));
    }

    void storePacked (PackedComposition value) noexcept
    {
        std::uint64_t expected = seq.load (std::memory_order_relaxed);
        for (;;)
        {
            expected &= ~1ull;
            if (seq.compare_exchange_weak (expected, expected + 1ull,
                                           std::memory_order_acquire,
                                           std::memory_order_relaxed))
                break;
        }
        std::atomic_thread_fence (std::memory_order_release);
        lo.store (value.lo, std::memory_order_relaxed);
        hi.store (value.hi, std::memory_order_relaxed);
        seq.store (expected + 2ull, std::memory_order_release);
    }

    bool tryLoadPacked (PackedComposition& out) const noexcept
    {
        const auto s1 = seq.load (std::memory_order_acquire);
        if ((s1 & 1ull) != 0ull)
            return false;
        const auto l = lo.load (std::memory_order_relaxed);
        const auto h = hi.load (std::memory_order_relaxed);
        std::atomic_thread_fence (std::memory_order_acquire);
        const auto s2 = seq.load (std::memory_order_relaxed);
        if (s1 != s2)
            return false;
        out = { l, h };
        return true;
    }

    PackedComposition loadPacked() const noexcept
    {
        PackedComposition out {};
        while (! tryLoadPacked (out))
        {
        }
        return out;
    }

    Composition load() const
    {
        return unpackComposition (loadPacked());
    }

private:
    std::atomic<std::uint64_t> seq { 0ull };
    std::atomic<std::uint64_t> lo { 0ull };
    std::atomic<std::uint64_t> hi { 0ull };
};

inline std::optional<Slot> freeSlotFor (int typeIndex, const Composition& composition)
{
    if (typeIndex < 0 || typeIndex >= kEffectTypeCount)
        return std::nullopt;
    for (int ordinal = 1; ordinal <= kSlotsPerType; ++ordinal)
    {
        const Slot candidate { typeIndex, ordinal };
        bool used = false;
        for (const auto item : composition.items)
            used = used || item == candidate;
        if (! used)
            return candidate;
    }
    return std::nullopt;
}

inline float morphParameterValue (const protocol::ParameterSpec& spec,
                                  float rawValue,
                                  float amount) noexcept
{
    const float a = std::clamp (amount, 0.0f, 1.0f);
    if (spec.morph == protocol::MorphCurve::None)
        return rawValue;
    const double neutral = static_cast<double> (spec.neutralValue);
    const double target = static_cast<double> (rawValue);
    if (spec.morph == protocol::MorphCurve::Linear)
        return static_cast<float> (neutral + static_cast<double> (a) * (target - neutral));
    const double safeNeutral = std::max (neutral, 1e-9);
    const double safeTarget = std::max (target, 1e-9);
    return static_cast<float> (safeNeutral * std::pow (safeTarget / safeNeutral,
                                                       static_cast<double> (a)));
}

inline void morphSlotParameters (int effectTypeIndex,
                                 const float* rawValues,
                                 float* morphedValues,
                                 float amount) noexcept
{
    if (effectTypeIndex < 0 || effectTypeIndex >= kEffectTypeCount
        || rawValues == nullptr || morphedValues == nullptr)
        return;
    const auto& type = protocol::effectTypes[static_cast<std::size_t> (effectTypeIndex)];
    for (std::size_t i = 0; i < type.parameterCount; ++i)
    {
        const auto& spec = protocol::parameters[type.firstParameter + i];
        morphedValues[i] = morphParameterValue (spec, rawValues[i], amount);
    }
}
}
