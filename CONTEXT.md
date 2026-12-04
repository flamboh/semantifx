# SemantiFX

SemantiFX turns a natural-language description of a desired sound into an
editable, real-time audio-effect chain inside a DAW plugin.

## Language

**Target prompt**:
A natural-language description of how the processed audio should sound.
_Avoid_: Command, instruction (for Shape mode)

**Refinement prompt**:
A relative adjustment applied to the currently audible effect chain (e.g., *"warmer, less reverb, slightly cleaner"*).

**Effect type**:
One of the seven studio audio processors in the SemantiFX catalogue: `filter`, `eq`, `saturation`, `compressor`, `modulation`, `delay`, or `reverb`.
_Avoid_: Effect when the distinction between a kind and an occurrence matters

**Effect instance**:
One identifiable occurrence of an effect type in a chain (`eq-1`, `eq-2`, etc.). Up to two instances per effect type (14 fixed host-automatable slots total).

**Effect chain**:
An ordered sequence of effect instances through which stereo audio is processed.
_Avoid_: Model, preset

**Chain configuration**:
The complete parameter state of an effect chain at a point in time, including global Amount and limiter settings.
_Avoid_: Preset when the configuration has not been intentionally saved for reuse

**Chain assembly**:
The selection, count, and ordering of effect instances in an effect chain.

**Chain optimization**:
The search for parameter values whose processed audio aligns with a target prompt while effect instances and order remain fixed.

**Suggestion**:
A previewed chain configuration offered as an editable starting point (explicitly accepted or implicitly committed on edit) rather than an authoritative result.
_Avoid_: Answer, final result

**Amount**:
A non-destructive global morph (0–100%) scaling parameters between their protocol-defined `neutral` values and their set values without overwriting host parameters.
