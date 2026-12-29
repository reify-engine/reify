# Extracts the Section 6.5 C++ asset registration example verbatim from docs/REIFY_SDK.md
# and generates a standalone C++23 compile-check TU compiled with -Wall -Wextra -Werror.

if(NOT DEFINED INPUT_DOC OR NOT DEFINED OUTPUT_CPP)
  message(FATAL_ERROR "extract_sdk_doc_snippet.cmake requires -DINPUT_DOC=... -DOUTPUT_CPP=...")
endif()

file(READ "${INPUT_DOC}" _doc_text)

set(_start_marker "// REIFY_SDK_DOC_SNIPPET: section_6_5_asset_registration")
set(_end_marker   "// REIFY_SDK_DOC_SNIPPET_END")

string(FIND "${_doc_text}" "${_start_marker}" _pos_start)
if(_pos_start EQUAL -1)
  message(FATAL_ERROR "Missing start marker '${_start_marker}' in ${INPUT_DOC}")
endif()

string(FIND "${_doc_text}" "${_end_marker}" _pos_end)
if(_pos_end EQUAL -1 OR _pos_end LESS _pos_start)
  message(FATAL_ERROR "Missing end marker '${_end_marker}' after start marker in ${INPUT_DOC}")
endif()

math(EXPR _snip_len "${_pos_end} - ${_pos_start}")
string(SUBSTRING "${_doc_text}" ${_pos_start} ${_snip_len} _snippet)

if("${_snippet}" STREQUAL "")
  message(FATAL_ERROR "Extracted Section 6.5 snippet is empty in ${INPUT_DOC}")
endif()

file(WRITE "${OUTPUT_CPP}"
"// AUTO-GENERATED from docs/REIFY_SDK.md Section 6.5 — DO NOT EDIT MANUALLY\n"
"#include \"ae/abi_v3.h\"\n"
"#include \"ae/gfx/t1_renderer.hpp\"\n"
"#include \"ae/ui/font_atlas.hpp\"\n"
"\n"
"#include <cstddef>\n"
"#include <cstdint>\n"
"#include <iostream>\n"
"\n"
"static_assert(offsetof(ae::gfx::T1PbrMaterial, tex_indices) == 48,\n"
"              \"T1PbrMaterial.tex_indices offset contract\");\n"
"static_assert(offsetof(AeFrameInstance3DV3, instance_id) == 0,\n"
"              \"AeFrameInstance3DV3.instance_id offset contract\");\n"
"\n"
"static void ae_verify_sdk_doc_6_5_snippet(\n"
"    ae::gfx::T1Renderer& renderer,\n"
"    const ae::gfx::ReifyVertex* verts, uint32_t vert_count,\n"
"    const uint32_t* indices, uint32_t index_count,\n"
"    const uint8_t* albedo_rgba8, uint32_t tex_w, uint32_t tex_h,\n"
"    const ae::ui::FontAtlas& atlas,\n"
"    const uint8_t* icon_rgba8, uint32_t icon_w, uint32_t icon_h,\n"
"    const AeFrameRecorderV3* rec, void* ctx,\n"
"    uint64_t cause_event_id) {\n"
"${_snippet}\n"
"}\n"
"\n"
"int main() {\n"
"    volatile auto fn_ptr = &ae_verify_sdk_doc_6_5_snippet;\n"
"    if (!fn_ptr) return 1;\n"
"    std::cout << \"[PASS] docs/REIFY_SDK.md Section 6.5 verbatim C++ example compiled with -Werror\\n\";\n"
"    return 0;\n"
"}\n"
)
