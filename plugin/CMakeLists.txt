cmake_minimum_required(VERSION 3.22)

project(Semantifx VERSION 2.0.0 LANGUAGES C CXX)

if(APPLE)
  enable_language(OBJCXX)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(SEMANTIFX_DSP_ONLY "Build only the JUCE-free DSP and engine targets" OFF)
option(SEMANTIFX_BUILD_PLUGIN_UI "Build the JUCE plugin target" ON)

set(SEMANTIFX_DSP_SOURCES
  src/dsp/FilterEffect.cpp
  src/dsp/EqEffect.cpp
  src/dsp/SaturationEffect.cpp
  src/dsp/CompressorEffect.cpp
  src/dsp/ModulationEffect.cpp
  src/dsp/DelayEffect.cpp
  src/dsp/ReverbEffect.cpp
  src/dsp/BitcrusherEffect.cpp
  src/dsp/TremoloEffect.cpp
  src/dsp/ResonatorEffect.cpp
  src/dsp/ShifterEffect.cpp
  src/dsp/EffectFactory.cpp
  src/engine/ChainEngine.cpp
  src/engine/EditorModel.cpp
  src/engine/TasteTracker.cpp
)

add_library(semantifx_dsp STATIC ${SEMANTIFX_DSP_SOURCES})
target_include_directories(semantifx_dsp PUBLIC src)
if(NOT MSVC)
  target_compile_options(semantifx_dsp PRIVATE -Wall -Wextra -Wpedantic)
endif()

enable_testing()

add_executable(semantifx_slotpool_v2_tests tests/SlotPoolV2Tests.cpp)
target_link_libraries(semantifx_slotpool_v2_tests PRIVATE semantifx_dsp)
if(NOT MSVC)
  target_compile_options(semantifx_slotpool_v2_tests PRIVATE -UNDEBUG -Wall -Wextra -Wpedantic)
endif()
add_test(NAME semantifx_slotpool_v2_tests COMMAND semantifx_slotpool_v2_tests)

add_executable(semantifx_taste_tracker_tests tests/TasteTrackerTests.cpp)
target_link_libraries(semantifx_taste_tracker_tests PRIVATE semantifx_dsp)
if(NOT MSVC)
  target_compile_options(semantifx_taste_tracker_tests PRIVATE -UNDEBUG -Wall -Wextra -Wpedantic)
endif()
add_test(NAME semantifx_taste_tracker_tests COMMAND semantifx_taste_tracker_tests)

add_executable(semantifx_parity_v2_tests tests/ParityV2Tests.cpp)
target_link_libraries(semantifx_parity_v2_tests PRIVATE semantifx_dsp)
if(NOT MSVC)
  target_compile_options(semantifx_parity_v2_tests PRIVATE -UNDEBUG -Wall -Wextra -Wpedantic)
endif()
add_test(
  NAME semantifx_parity_v2_tests
  COMMAND semantifx_parity_v2_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/parity_v2"
)

add_executable(semantifx_render_v2 tools/render_v2.cpp)
target_link_libraries(semantifx_render_v2 PRIVATE semantifx_dsp)
if(NOT MSVC)
  target_compile_options(semantifx_render_v2 PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(NOT SEMANTIFX_DSP_ONLY)
  include(FetchContent)
  FetchContent_Declare(
    JUCE
    GIT_REPOSITORY https://github.com/juce-framework/JUCE.git
    GIT_TAG 8.0.8
    GIT_SHALLOW TRUE
  )
  FetchContent_MakeAvailable(JUCE)

  juce_add_binary_data(SemantifxAssets
    SOURCES
      assets/loops/dry_guitar.wav
      assets/loops/dry_drums.wav
      assets/loops/dry_piano.wav
      assets/fonts/Geist-Regular.ttf
      assets/fonts/Geist-Medium.ttf
      assets/fonts/Geist-SemiBold.ttf
  )
  set_target_properties(SemantifxAssets PROPERTIES POSITION_INDEPENDENT_CODE ON)

  if(APPLE)
    set_source_files_properties(
      src/engine/EngineClient.mm
      PROPERTIES COMPILE_FLAGS "-fobjc-arc"
    )
  endif()

  add_executable(semantifx_juce_convolver_v2_tests tests/JuceConvolverV2Tests.cpp)
  target_link_libraries(semantifx_juce_convolver_v2_tests PRIVATE
    semantifx_dsp
    juce::juce_dsp
    juce::juce_recommended_config_flags
    juce::juce_recommended_warning_flags
  )
  target_compile_definitions(semantifx_juce_convolver_v2_tests PRIVATE
    JUCE_USE_CURL=0
    JUCE_WEB_BROWSER=0
    JUCE_REPORT_APP_USAGE=0
  )
  if(NOT MSVC)
    target_compile_options(semantifx_juce_convolver_v2_tests PRIVATE -UNDEBUG)
  endif()
  add_test(NAME semantifx_juce_convolver_v2_tests COMMAND semantifx_juce_convolver_v2_tests)

  set(SEMANTIFX_PROCESSOR_SOURCES
    src/PluginProcessor.cpp
    src/PluginProcessor.h
    src/PluginEditor.cpp
    src/PluginEditor.h
    src/JuceConvolver.h
    src/SlotPool.h
    src/CaptureBuffer.h
    src/dsp/ResponseMath.h
    src/engine/AudioTelemetry.h
    src/engine/AuditionPlayer.h
    src/engine/EngineClient.h
    src/engine/EditorModel.h
    src/engine/TasteTracker.h
    src/generated/EffectParameters.h
    src/generated/DspConstants.h
  )
  if(APPLE)
    list(APPEND SEMANTIFX_PROCESSOR_SOURCES src/engine/EngineClient.mm)
  endif()

  file(GLOB_RECURSE SEMANTIFX_UI_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ui/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ui/*.h"
  )
  list(APPEND SEMANTIFX_PROCESSOR_SOURCES ${SEMANTIFX_UI_SOURCES})

  add_executable(semantifx_processor_v2_tests
    tests/ProcessorV2Tests.cpp
    ${SEMANTIFX_PROCESSOR_SOURCES}
  )
  target_link_libraries(semantifx_processor_v2_tests PRIVATE
    semantifx_dsp
    SemantifxAssets
    juce::juce_audio_utils
    juce::juce_dsp
    juce::juce_recommended_config_flags
    juce::juce_recommended_warning_flags
  )
  if(APPLE)
    target_link_libraries(semantifx_processor_v2_tests PRIVATE "-framework Foundation")
  endif()
  target_compile_definitions(semantifx_processor_v2_tests PRIVATE
    JUCE_USE_CURL=0
    JUCE_WEB_BROWSER=0
    JUCE_REPORT_APP_USAGE=0
    JUCE_STANDALONE_APPLICATION=0
    SEMANTIFX_DEVELOPMENT_REPO_PATH="${CMAKE_CURRENT_SOURCE_DIR}/.."
  )
  if(NOT MSVC)
    target_compile_options(semantifx_processor_v2_tests PRIVATE -UNDEBUG -Wall -Wextra)
  endif()
  add_test(NAME semantifx_processor_v2_tests COMMAND semantifx_processor_v2_tests)

  add_executable(semantifx_ui_screenshots
    tools/render_ui_screenshots.cpp
    ${SEMANTIFX_PROCESSOR_SOURCES}
  )
  target_link_libraries(semantifx_ui_screenshots PRIVATE
    semantifx_dsp
    SemantifxAssets
    juce::juce_audio_utils
    juce::juce_dsp
    juce::juce_recommended_config_flags
    juce::juce_recommended_warning_flags
  )
  if(APPLE)
    target_link_libraries(semantifx_ui_screenshots PRIVATE "-framework Foundation")
  endif()
  target_compile_definitions(semantifx_ui_screenshots PRIVATE
    JUCE_USE_CURL=0
    JUCE_WEB_BROWSER=0
    JUCE_REPORT_APP_USAGE=0
    JUCE_STANDALONE_APPLICATION=0
    SEMANTIFX_DEVELOPMENT_REPO_PATH="${CMAKE_CURRENT_SOURCE_DIR}/.."
  )

  if(SEMANTIFX_BUILD_PLUGIN_UI)
    set(SEMANTIFX_FORMATS Standalone VST3)
    if(APPLE)
      list(APPEND SEMANTIFX_FORMATS AU)
    endif()

    juce_add_plugin(Semantifx
      COMPANY_NAME "Semantifx"
      BUNDLE_ID "org.semantifx.plugin"
      PLUGIN_MANUFACTURER_CODE Smfx
      PLUGIN_CODE Smv2
      FORMATS ${SEMANTIFX_FORMATS}
      PRODUCT_NAME "Semantifx"
      DESCRIPTION "Prompt-driven audio effects"
      IS_SYNTH FALSE
      NEEDS_MIDI_INPUT FALSE
      NEEDS_MIDI_OUTPUT FALSE
      IS_MIDI_EFFECT FALSE
      EDITOR_WANTS_KEYBOARD_FOCUS TRUE
      MICROPHONE_PERMISSION_ENABLED TRUE
      MICROPHONE_PERMISSION_TEXT "Semantifx needs microphone access to capture audio for effect analysis."
      COPY_PLUGIN_AFTER_BUILD TRUE
    )

    target_sources(Semantifx PRIVATE ${SEMANTIFX_PROCESSOR_SOURCES})

    target_compile_definitions(Semantifx PUBLIC
      JUCE_REPORT_APP_USAGE=0
      JUCE_USE_CURL=0
      JUCE_WEB_BROWSER=0
      JUCE_VST3_CAN_REPLACE_VST2=0
    )

    target_compile_definitions(Semantifx PRIVATE
      SEMANTIFX_DEVELOPMENT_REPO_PATH="${CMAKE_CURRENT_SOURCE_DIR}/.."
    )

    target_link_libraries(Semantifx PRIVATE
      semantifx_dsp
      SemantifxAssets
      juce::juce_audio_utils
      juce::juce_dsp
      PUBLIC
      juce::juce_recommended_config_flags
      juce::juce_recommended_lto_flags
      juce::juce_recommended_warning_flags
    )
    if(APPLE)
      target_link_libraries(Semantifx PRIVATE "-framework Foundation")
    endif()
  endif()
endif()
