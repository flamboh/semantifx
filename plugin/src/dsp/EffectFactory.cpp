#include "EffectFactory.h"

#include "CompressorEffect.h"
#include "DelayEffect.h"
#include "EqEffect.h"
#include "FilterEffect.h"
#include "ModulationEffect.h"
#include "ReverbEffect.h"
#include "SaturationEffect.h"

#include "../generated/EffectParameters.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace semantifx::dsp
{
std::unique_ptr<Effect> makeEffect (std::string_view effectType,
                                    const ReverbResources& reverbResources)
{
    static_assert (semantifx::protocol::kEffectTypeCount == 7);

    if (effectType == "filter")
        return std::make_unique<FilterEffect>();
    if (effectType == "eq")
        return std::make_unique<EqEffect>();
    if (effectType == "saturation")
        return std::make_unique<SaturationEffect>();
    if (effectType == "compressor")
        return std::make_unique<CompressorEffect>();
    if (effectType == "modulation")
        return std::make_unique<ModulationEffect>();
    if (effectType == "delay")
        return std::make_unique<DelayEffect>();
    if (effectType == "reverb")
    {
        auto convolver = reverbResources.convolverFactory != nullptr
            ? reverbResources.convolverFactory()
            : std::make_unique<PartitionedFftConvolver>();
        return std::make_unique<ReverbEffect> (std::move (convolver));
    }
    throw std::invalid_argument ("Unknown SemantiFX effect type: " + std::string (effectType));
}
}
