// src/cli/schemas.cpp — Self-describing JSON Schemas, complete ABI layout introspection & DAG build planner.

#include "ae/verify.hpp"
#include "ae/scene/scene_abi.h"
#include "ae/sha256.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <map>
#include <regex>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace ae {

namespace fs = std::filesystem;

Json buildAbiIntrospectionJson() {
    Json root = Json::object();
    root["engine"] = "Reify";
    root["version"] = kReifyVersionString;
    root["abi_version"] = static_cast<int64_t>(AE_ABI_VERSION_3);
    root["abi_v3_layout_hash"] = hexU64(ae_abi_v3_compute_layout_hash());
    root["abi_v2_layout_hash"] = hexU64(ae_abi_v2_compute_layout_hash());
    root["abi_v1_layout_hash"] = hexU64(ae_abi_compute_layout_hash());
    root["scene_abi_version"] = static_cast<int64_t>(AE_SCENE_PACKET_VERSION);
    root["scene_abi_layout_hash"] = hexU64(ae_scene_compute_layout_hash());
    root["layout_hash"] = hexU64(ae_abi_v3_compute_layout_hash());
    root["supported_entries"] = Json(Json::Array{
        Json("ae_game_v3_entry"),
        Json("ae_game_v2_entry"),
        Json("ae_game_v1_entry"),
        Json("ae_rules_get")
    });
    root["pipe_observation_bytes"] = static_cast<int64_t>(sizeof(AePipeObservation));
    root["v2_entity_obs_header_bytes"] = static_cast<int64_t>(sizeof(AeEntityObsHeader));
    root["v2_entity_obs_record_bytes"] = static_cast<int64_t>(sizeof(AeEntityObsRecord));
    root["implicit_padding_bytes"] = 0;

    size_t total_structs = 0;
    size_t total_offsets = 0;
    auto addStruct = [&](Json& structs, const std::string& name, size_t sz, size_t al,
                         std::initializer_list<std::pair<const char*, size_t>> fields) {
        Json s = Json::object();
        s["sizeof"] = static_cast<int64_t>(sz);
        s["alignof"] = static_cast<int64_t>(al);
        Json fo = Json::object();
        for (const auto& [fn, off] : fields) {
            fo[fn] = static_cast<int64_t>(off);
            ++total_offsets;
        }
        s["offsets"] = fo;
        structs[name] = s;
        ++total_structs;
    };

    // -------------------------------------------------------------------------
    // V1 ABI structs (13 structs, 163 fields)
    // -------------------------------------------------------------------------
    Json structs = Json::object();
    addStruct(structs, "AeGameSpec", sizeof(AeGameSpec), alignof(AeGameSpec), {
        {"abi_version", offsetof(AeGameSpec, abi_version)},
        {"tick_hz", offsetof(AeGameSpec, tick_hz)},
        {"sample_hz", offsetof(AeGameSpec, sample_hz)},
        {"block_frames", offsetof(AeGameSpec, block_frames)},
        {"layout_hash", offsetof(AeGameSpec, layout_hash)},
        {"default_seed", offsetof(AeGameSpec, default_seed)},
        {"max_entities", offsetof(AeGameSpec, max_entities)},
        {"max_hud_slots", offsetof(AeGameSpec, max_hud_slots)},
        {"state_bytes", offsetof(AeGameSpec, state_bytes)},
        {"flags", offsetof(AeGameSpec, flags)},
        {"game_id", offsetof(AeGameSpec, game_id)},
        {"genre", offsetof(AeGameSpec, genre)},
        {"version", offsetof(AeGameSpec, version)},
        {"render_width", offsetof(AeGameSpec, render_width)},
        {"render_height", offsetof(AeGameSpec, render_height)},
        {"l3_required_cells", offsetof(AeGameSpec, l3_required_cells)},
        {"_pad0", offsetof(AeGameSpec, _pad0)}
    });
    addStruct(structs, "AeInputFrame", sizeof(AeInputFrame), alignof(AeInputFrame), {
        {"tick", offsetof(AeInputFrame, tick)},
        {"move_x", offsetof(AeInputFrame, move_x)},
        {"move_z", offsetof(AeInputFrame, move_z)},
        {"buttons", offsetof(AeInputFrame, buttons)},
        {"cursor_x", offsetof(AeInputFrame, cursor_x)},
        {"cursor_y", offsetof(AeInputFrame, cursor_y)},
        {"action_arg", offsetof(AeInputFrame, action_arg)},
        {"_pad0", offsetof(AeInputFrame, _pad0)}
    });
    addStruct(structs, "AeStateFrame", sizeof(AeStateFrame), alignof(AeStateFrame), {
        {"tick", offsetof(AeStateFrame, tick)},
        {"phase", offsetof(AeStateFrame, phase)},
        {"seed", offsetof(AeStateFrame, seed)},
        {"rng_state", offsetof(AeStateFrame, rng_state)},
        {"state_hash_fnv64", offsetof(AeStateFrame, state_hash_fnv64)},
        {"actor0_pos_um", offsetof(AeStateFrame, actor0_pos_um)},
        {"actor0_yaw_mdeg", offsetof(AeStateFrame, actor0_yaw_mdeg)},
        {"actor1_pos_um", offsetof(AeStateFrame, actor1_pos_um)},
        {"actor1_yaw_mdeg", offsetof(AeStateFrame, actor1_yaw_mdeg)},
        {"actor0_hp", offsetof(AeStateFrame, actor0_hp)},
        {"actor0_max_hp", offsetof(AeStateFrame, actor0_max_hp)},
        {"actor0_stamina", offsetof(AeStateFrame, actor0_stamina)},
        {"actor0_state", offsetof(AeStateFrame, actor0_state)},
        {"actor1_hp", offsetof(AeStateFrame, actor1_hp)},
        {"actor1_max_hp", offsetof(AeStateFrame, actor1_max_hp)},
        {"actor1_stamina", offsetof(AeStateFrame, actor1_stamina)},
        {"actor1_state", offsetof(AeStateFrame, actor1_state)},
        {"hitstop_ticks", offsetof(AeStateFrame, hitstop_ticks)},
        {"combo_count", offsetof(AeStateFrame, combo_count)},
        {"reward_points", offsetof(AeStateFrame, reward_points)},
        {"status_flags", offsetof(AeStateFrame, status_flags)},
        {"contact_seq", offsetof(AeStateFrame, contact_seq)},
        {"audio_seq", offsetof(AeStateFrame, audio_seq)},
        {"hud_count", offsetof(AeStateFrame, hud_count)},
        {"violation_flags", offsetof(AeStateFrame, violation_flags)},
        {"custom_i32", offsetof(AeStateFrame, custom_i32)},
        {"l3_event_mask", offsetof(AeStateFrame, l3_event_mask)},
        {"_pad_tail", offsetof(AeStateFrame, _pad_tail)}
    });
    addStruct(structs, "AeContact", sizeof(AeContact), alignof(AeContact), {
        {"id", offsetof(AeContact, id)},
        {"tick", offsetof(AeContact, tick)},
        {"source_entity", offsetof(AeContact, source_entity)},
        {"target_entity", offsetof(AeContact, target_entity)},
        {"action_id", offsetof(AeContact, action_id)},
        {"hit_index", offsetof(AeContact, hit_index)},
        {"point_mm", offsetof(AeContact, point_mm)},
        {"damage", offsetof(AeContact, damage)},
        {"hitstop_ticks", offsetof(AeContact, hitstop_ticks)},
        {"flags", offsetof(AeContact, flags)}
    });
    addStruct(structs, "AeAudioEvent", sizeof(AeAudioEvent), alignof(AeAudioEvent), {
        {"id", offsetof(AeAudioEvent, id)},
        {"sample_offset", offsetof(AeAudioEvent, sample_offset)},
        {"tick", offsetof(AeAudioEvent, tick)},
        {"entity", offsetof(AeAudioEvent, entity)},
        {"cue", offsetof(AeAudioEvent, cue)},
        {"bus", offsetof(AeAudioEvent, bus)},
        {"sound_id", offsetof(AeAudioEvent, sound_id)},
        {"world_pos", offsetof(AeAudioEvent, world_pos)},
        {"gain", offsetof(AeAudioEvent, gain)},
        {"velocity", offsetof(AeAudioEvent, velocity)},
        {"intensity", offsetof(AeAudioEvent, intensity)}
    });
    addStruct(structs, "AeHudSlot", sizeof(AeHudSlot), alignof(AeHudSlot), {
        {"tick", offsetof(AeHudSlot, tick)},
        {"entity", offsetof(AeHudSlot, entity)},
        {"hp", offsetof(AeHudSlot, hp)},
        {"max_hp", offsetof(AeHudSlot, max_hp)},
        {"stamina", offsetof(AeHudSlot, stamina)},
        {"max_stamina", offsetof(AeHudSlot, max_stamina)},
        {"flags", offsetof(AeHudSlot, flags)},
        {"slot_id", offsetof(AeHudSlot, slot_id)},
        {"rect_xywh", offsetof(AeHudSlot, rect_xywh)},
        {"fg_rgba8", offsetof(AeHudSlot, fg_rgba8)},
        {"bg_rgba8", offsetof(AeHudSlot, bg_rgba8)},
        {"combo", offsetof(AeHudSlot, combo)},
        {"_pad0", offsetof(AeHudSlot, _pad0)}
    });
    addStruct(structs, "AeRenderTelemetry", sizeof(AeRenderTelemetry), alignof(AeRenderTelemetry), {
        {"frame_index", offsetof(AeRenderTelemetry, frame_index)},
        {"width", offsetof(AeRenderTelemetry, width)},
        {"height", offsetof(AeRenderTelemetry, height)},
        {"nan_pixels", offsetof(AeRenderTelemetry, nan_pixels)},
        {"inf_pixels", offsetof(AeRenderTelemetry, inf_pixels)},
        {"black_frames", offsetof(AeRenderTelemetry, black_frames)},
        {"white_frames", offsetof(AeRenderTelemetry, white_frames)},
        {"repeat_frame_mismatches", offsetof(AeRenderTelemetry, repeat_frame_mismatches)},
        {"frame_ms", offsetof(AeRenderTelemetry, frame_ms)},
        {"fixed_rgb_mae8", offsetof(AeRenderTelemetry, fixed_rgb_mae8)},
        {"worst_pixel_x", offsetof(AeRenderTelemetry, worst_pixel_x)},
        {"worst_pixel_y", offsetof(AeRenderTelemetry, worst_pixel_y)},
        {"max_pixel_err", offsetof(AeRenderTelemetry, max_pixel_err)},
        {"visible_id_count", offsetof(AeRenderTelemetry, visible_id_count)},
        {"frame_sha256", offsetof(AeRenderTelemetry, frame_sha256)}
    });
    addStruct(structs, "AeGateVerdict", sizeof(AeGateVerdict), alignof(AeGateVerdict), {
        {"abi_version", offsetof(AeGateVerdict, abi_version)},
        {"exit_code", offsetof(AeGateVerdict, exit_code)},
        {"gate_status", offsetof(AeGateVerdict, gate_status)},
        {"promotion_authorized", offsetof(AeGateVerdict, promotion_authorized)},
        {"failure_count", offsetof(AeGateVerdict, failure_count)},
        {"layout_hash", offsetof(AeGateVerdict, layout_hash)},
        {"elapsed_seconds", offsetof(AeGateVerdict, elapsed_seconds)},
        {"receipt_valid", offsetof(AeGateVerdict, receipt_valid)},
        {"report_sha256", offsetof(AeGateVerdict, report_sha256)},
        {"policy_sha256", offsetof(AeGateVerdict, policy_sha256)}
    });
    addStruct(structs, "AePipeHeader", sizeof(AePipeHeader), alignof(AePipeHeader), {
        {"magic", offsetof(AePipeHeader, magic)},
        {"abi_version", offsetof(AePipeHeader, abi_version)},
        {"obs_bytes", offsetof(AePipeHeader, obs_bytes)},
        {"layout_hash", offsetof(AePipeHeader, layout_hash)},
        {"seed", offsetof(AePipeHeader, seed)},
        {"tick_hz", offsetof(AePipeHeader, tick_hz)},
        {"input_bytes", offsetof(AePipeHeader, input_bytes)},
        {"hud_slots", offsetof(AePipeHeader, hud_slots)},
        {"_pad0", offsetof(AePipeHeader, _pad0)}
    });
    addStruct(structs, "AePipeObservation", sizeof(AePipeObservation), alignof(AePipeObservation), {
        {"state", offsetof(AePipeObservation, state)},
        {"hud", offsetof(AePipeObservation, hud)}
    });
    addStruct(structs, "AeInputTapeHeader", sizeof(AeInputTapeHeader), alignof(AeInputTapeHeader), {
        {"magic", offsetof(AeInputTapeHeader, magic)},
        {"version", offsetof(AeInputTapeHeader, version)},
        {"seed", offsetof(AeInputTapeHeader, seed)},
        {"tick_count", offsetof(AeInputTapeHeader, tick_count)},
        {"tick_hz", offsetof(AeInputTapeHeader, tick_hz)},
        {"layout_hash", offsetof(AeInputTapeHeader, layout_hash)},
        {"game_id", offsetof(AeInputTapeHeader, game_id)},
        {"inputs_sha256", offsetof(AeInputTapeHeader, inputs_sha256)}
    });
    addStruct(structs, "AeGeometryProbe", sizeof(AeGeometryProbe), alignof(AeGeometryProbe), {
        {"pose_index", offsetof(AeGeometryProbe, pose_index)},
        {"non_manifold_edges", offsetof(AeGeometryProbe, non_manifold_edges)},
        {"open_boundary_edges", offsetof(AeGeometryProbe, open_boundary_edges)},
        {"degenerate_triangles", offsetof(AeGeometryProbe, degenerate_triangles)},
        {"inverted_triangles", offsetof(AeGeometryProbe, inverted_triangles)},
        {"self_intersections", offsetof(AeGeometryProbe, self_intersections)},
        {"max_penetration_mm", offsetof(AeGeometryProbe, max_penetration_mm)},
        {"min_area_ratio", offsetof(AeGeometryProbe, min_area_ratio)},
        {"max_area_ratio", offsetof(AeGeometryProbe, max_area_ratio)},
        {"min_edge_ratio", offsetof(AeGeometryProbe, min_edge_ratio)},
        {"max_edge_ratio", offsetof(AeGeometryProbe, max_edge_ratio)},
        {"ik_foot_slide_um", offsetof(AeGeometryProbe, ik_foot_slide_um)},
        {"cancel_continuity_um", offsetof(AeGeometryProbe, cancel_continuity_um)}
    });
    addStruct(structs, "AeGameV1", sizeof(AeGameV1), alignof(AeGameV1), {
        {"abi_version", offsetof(AeGameV1, abi_version)},
        {"struct_size", offsetof(AeGameV1, struct_size)},
        {"layout_hash", offsetof(AeGameV1, layout_hash)},
        {"state_bytes", offsetof(AeGameV1, state_bytes)},
        {"l3_cell_count", offsetof(AeGameV1, l3_cell_count)},
        {"get_spec", offsetof(AeGameV1, get_spec)},
        {"create", offsetof(AeGameV1, create)},
        {"destroy", offsetof(AeGameV1, destroy)},
        {"step", offsetof(AeGameV1, step)},
        {"snapshot_save", offsetof(AeGameV1, snapshot_save)},
        {"snapshot_load", offsetof(AeGameV1, snapshot_load)},
        {"check_invariants", offsetof(AeGameV1, check_invariants)},
        {"get_l3_cell_name", offsetof(AeGameV1, get_l3_cell_name)},
        {"get_l3_required_mask", offsetof(AeGameV1, get_l3_required_mask)},
        {"generate_fuzz_input", offsetof(AeGameV1, generate_fuzz_input)},
        {"bot_policy", offsetof(AeGameV1, bot_policy)},
        {"render_cpu_frame", offsetof(AeGameV1, render_cpu_frame)},
        {"synth_audio_block", offsetof(AeGameV1, synth_audio_block)},
        {"probe_geometry", offsetof(AeGameV1, probe_geometry)}
    });
    root["structs"] = structs;

    // -------------------------------------------------------------------------
    // V2 ABI structs (12 structs, 137 fields)
    // -------------------------------------------------------------------------
    Json v2_structs = Json::object();
    addStruct(v2_structs, "AeCoordContract", sizeof(AeCoordContract), alignof(AeCoordContract), {
        {"handedness", offsetof(AeCoordContract, handedness)},
        {"up_axis", offsetof(AeCoordContract, up_axis)},
        {"camera_forward", offsetof(AeCoordContract, camera_forward)},
        {"quat_order", offsetof(AeCoordContract, quat_order)},
        {"length_unit", offsetof(AeCoordContract, length_unit)},
        {"matrix_layout", offsetof(AeCoordContract, matrix_layout)},
        {"_reserved0", offsetof(AeCoordContract, _reserved0)},
        {"_reserved1", offsetof(AeCoordContract, _reserved1)}
    });
    addStruct(v2_structs, "AeRationalClock", sizeof(AeRationalClock), alignof(AeRationalClock), {
        {"base_tick", offsetof(AeRationalClock, base_tick)},
        {"audio_epoch_sample", offsetof(AeRationalClock, audio_epoch_sample)},
        {"tick_num", offsetof(AeRationalClock, tick_num)},
        {"tick_den", offsetof(AeRationalClock, tick_den)},
        {"sub_sim_divisor", offsetof(AeRationalClock, sub_sim_divisor)},
        {"audio_sample_hz", offsetof(AeRationalClock, audio_sample_hz)},
        {"audio_block_frames", offsetof(AeRationalClock, audio_block_frames)},
        {"audio_lookahead_frames", offsetof(AeRationalClock, audio_lookahead_frames)},
        {"audio_samples_remainder", offsetof(AeRationalClock, audio_samples_remainder)},
        {"_pad0", offsetof(AeRationalClock, _pad0)}
    });
    addStruct(v2_structs, "AeGameSpecV2", sizeof(AeGameSpecV2), alignof(AeGameSpecV2), {
        {"abi_version", offsetof(AeGameSpecV2, abi_version)},
        {"struct_size", offsetof(AeGameSpecV2, struct_size)},
        {"layout_hash", offsetof(AeGameSpecV2, layout_hash)},
        {"default_seed", offsetof(AeGameSpecV2, default_seed)},
        {"state_bytes", offsetof(AeGameSpecV2, state_bytes)},
        {"state_align", offsetof(AeGameSpecV2, state_align)},
        {"max_entities", offsetof(AeGameSpecV2, max_entities)},
        {"max_hud_slots", offsetof(AeGameSpecV2, max_hud_slots)},
        {"render_width", offsetof(AeGameSpecV2, render_width)},
        {"render_height", offsetof(AeGameSpecV2, render_height)},
        {"l3_required_cells", offsetof(AeGameSpecV2, l3_required_cells)},
        {"hash_algorithm", offsetof(AeGameSpecV2, hash_algorithm)},
        {"endianness", offsetof(AeGameSpecV2, endianness)},
        {"flags", offsetof(AeGameSpecV2, flags)},
        {"coords", offsetof(AeGameSpecV2, coords)},
        {"clock", offsetof(AeGameSpecV2, clock)},
        {"game_id", offsetof(AeGameSpecV2, game_id)},
        {"version", offsetof(AeGameSpecV2, version)},
        {"_reserved0", offsetof(AeGameSpecV2, _reserved0)}
    });
    addStruct(v2_structs, "AeInputFrameV2", sizeof(AeInputFrameV2), alignof(AeInputFrameV2), {
        {"tick", offsetof(AeInputFrameV2, tick)},
        {"code", offsetof(AeInputFrameV2, code)},
        {"args", offsetof(AeInputFrameV2, args)},
        {"buttons", offsetof(AeInputFrameV2, buttons)},
        {"move_x", offsetof(AeInputFrameV2, move_x)},
        {"move_z", offsetof(AeInputFrameV2, move_z)}
    });
    addStruct(v2_structs, "AeEntityObsHeader", sizeof(AeEntityObsHeader), alignof(AeEntityObsHeader), {
        {"magic", offsetof(AeEntityObsHeader, magic)},
        {"version", offsetof(AeEntityObsHeader, version)},
        {"record_stride", offsetof(AeEntityObsHeader, record_stride)},
        {"entity_count", offsetof(AeEntityObsHeader, entity_count)},
        {"entity_capacity", offsetof(AeEntityObsHeader, entity_capacity)},
        {"coord_handedness", offsetof(AeEntityObsHeader, coord_handedness)},
        {"coord_up_axis", offsetof(AeEntityObsHeader, coord_up_axis)},
        {"coord_cam_fwd", offsetof(AeEntityObsHeader, coord_cam_fwd)},
        {"tick", offsetof(AeEntityObsHeader, tick)},
        {"total_byte_len", offsetof(AeEntityObsHeader, total_byte_len)},
        {"frame_digest_xxh3", offsetof(AeEntityObsHeader, frame_digest_xxh3)},
        {"state_hash_64", offsetof(AeEntityObsHeader, state_hash_64)}
    });
    addStruct(v2_structs, "AeEntityObsRecord", sizeof(AeEntityObsRecord), alignof(AeEntityObsRecord), {
        {"entity_id", offsetof(AeEntityObsRecord, entity_id)},
        {"generation", offsetof(AeEntityObsRecord, generation)},
        {"flags", offsetof(AeEntityObsRecord, flags)},
        {"group_id", offsetof(AeEntityObsRecord, group_id)},
        {"state_code", offsetof(AeEntityObsRecord, state_code)},
        {"pos_um", offsetof(AeEntityObsRecord, pos_um)},
        {"rot_xyzw", offsetof(AeEntityObsRecord, rot_xyzw)},
        {"vel_mm_s", offsetof(AeEntityObsRecord, vel_mm_s)},
        {"health", offsetof(AeEntityObsRecord, health)},
        {"max_health", offsetof(AeEntityObsRecord, max_health)},
        {"status_bits", offsetof(AeEntityObsRecord, status_bits)}
    });
    addStruct(v2_structs, "AeStepSummaryV2", sizeof(AeStepSummaryV2), alignof(AeStepSummaryV2), {
        {"tick", offsetof(AeStepSummaryV2, tick)},
        {"state_hash_64", offsetof(AeStepSummaryV2, state_hash_64)},
        {"audio_sample_cursor", offsetof(AeStepSummaryV2, audio_sample_cursor)},
        {"l3_event_mask", offsetof(AeStepSummaryV2, l3_event_mask)},
        {"phase", offsetof(AeStepSummaryV2, phase)},
        {"entity_count", offsetof(AeStepSummaryV2, entity_count)},
        {"audio_blocks_due", offsetof(AeStepSummaryV2, audio_blocks_due)},
        {"sub_sim_stepped", offsetof(AeStepSummaryV2, sub_sim_stepped)},
        {"violation_flags", offsetof(AeStepSummaryV2, violation_flags)},
        {"status_flags", offsetof(AeStepSummaryV2, status_flags)},
        {"elapsed_ms", offsetof(AeStepSummaryV2, elapsed_ms)},
        {"_pad0", offsetof(AeStepSummaryV2, _pad0)}
    });
    addStruct(v2_structs, "AeHudSlotV2", sizeof(AeHudSlotV2), alignof(AeHudSlotV2), {
        {"slot_id", offsetof(AeHudSlotV2, slot_id)},
        {"flags", offsetof(AeHudSlotV2, flags)},
        {"x_px", offsetof(AeHudSlotV2, x_px)},
        {"y_px", offsetof(AeHudSlotV2, y_px)},
        {"w_px", offsetof(AeHudSlotV2, w_px)},
        {"h_px", offsetof(AeHudSlotV2, h_px)},
        {"fg_rgba8", offsetof(AeHudSlotV2, fg_rgba8)},
        {"bg_rgba8", offsetof(AeHudSlotV2, bg_rgba8)},
        {"hp", offsetof(AeHudSlotV2, hp)},
        {"max_hp", offsetof(AeHudSlotV2, max_hp)},
        {"stamina", offsetof(AeHudSlotV2, stamina)},
        {"max_stamina", offsetof(AeHudSlotV2, max_stamina)},
        {"value0", offsetof(AeHudSlotV2, value0)},
        {"value1", offsetof(AeHudSlotV2, value1)},
        {"_pad0", offsetof(AeHudSlotV2, _pad0)},
        {"_pad1", offsetof(AeHudSlotV2, _pad1)}
    });
    addStruct(v2_structs, "AeContactEventV2", sizeof(AeContactEventV2), alignof(AeContactEventV2), {
        {"tick", offsetof(AeContactEventV2, tick)},
        {"attacker_id", offsetof(AeContactEventV2, attacker_id)},
        {"defender_id", offsetof(AeContactEventV2, defender_id)},
        {"flags", offsetof(AeContactEventV2, flags)},
        {"damage", offsetof(AeContactEventV2, damage)},
        {"knockback_um", offsetof(AeContactEventV2, knockback_um)},
        {"hit_x_um", offsetof(AeContactEventV2, hit_x_um)},
        {"hit_y_um", offsetof(AeContactEventV2, hit_y_um)}
    });
    addStruct(v2_structs, "AeAudioEventV2", sizeof(AeAudioEventV2), alignof(AeAudioEventV2), {
        {"sample_time", offsetof(AeAudioEventV2, sample_time)},
        {"cue_id", offsetof(AeAudioEventV2, cue_id)},
        {"bus_id", offsetof(AeAudioEventV2, bus_id)},
        {"gain", offsetof(AeAudioEventV2, gain)},
        {"pan", offsetof(AeAudioEventV2, pan)},
        {"pitch", offsetof(AeAudioEventV2, pitch)},
        {"flags", offsetof(AeAudioEventV2, flags)}
    });
    addStruct(v2_structs, "AeGameV2Ext", sizeof(AeGameV2Ext), alignof(AeGameV2Ext), {
        {"ext_version", offsetof(AeGameV2Ext, ext_version)},
        {"struct_size", offsetof(AeGameV2Ext, struct_size)},
        {"layout_hash", offsetof(AeGameV2Ext, layout_hash)},
        {"extract_step_events", offsetof(AeGameV2Ext, extract_step_events)},
        {"generate_fuzz_input", offsetof(AeGameV2Ext, generate_fuzz_input)},
        {"render_cpu_frame", offsetof(AeGameV2Ext, render_cpu_frame)},
        {"synth_audio_block", offsetof(AeGameV2Ext, synth_audio_block)},
        {"probe_geometry", offsetof(AeGameV2Ext, probe_geometry)}
    });
    addStruct(v2_structs, "AeGameV2", sizeof(AeGameV2), alignof(AeGameV2), {
        {"abi_version", offsetof(AeGameV2, abi_version)},
        {"struct_size", offsetof(AeGameV2, struct_size)},
        {"layout_hash", offsetof(AeGameV2, layout_hash)},
        {"state_bytes", offsetof(AeGameV2, state_bytes)},
        {"state_align", offsetof(AeGameV2, state_align)},
        {"max_entities", offsetof(AeGameV2, max_entities)},
        {"l3_cell_count", offsetof(AeGameV2, l3_cell_count)},
        {"get_spec", offsetof(AeGameV2, get_spec)},
        {"create", offsetof(AeGameV2, create)},
        {"destroy", offsetof(AeGameV2, destroy)},
        {"step", offsetof(AeGameV2, step)},
        {"extract_entities", offsetof(AeGameV2, extract_entities)},
        {"snapshot_save", offsetof(AeGameV2, snapshot_save)},
        {"snapshot_load", offsetof(AeGameV2, snapshot_load)},
        {"check_invariants", offsetof(AeGameV2, check_invariants)},
        {"get_l3_cell_name", offsetof(AeGameV2, get_l3_cell_name)},
        {"get_l3_required_mask", offsetof(AeGameV2, get_l3_required_mask)},
        {"bot_policy", offsetof(AeGameV2, bot_policy)},
        {"get_last_error", offsetof(AeGameV2, get_last_error)},
        {"ext", offsetof(AeGameV2, ext)}
    });
    root["v2_structs"] = v2_structs;

    // -------------------------------------------------------------------------
    // V3 ABI structs (15 structs — frozen C23/C++23 zero-padding contract)
    // -------------------------------------------------------------------------
    Json v3_structs = Json::object();
    addStruct(v3_structs, "AeHostSpeedV3", sizeof(AeHostSpeedV3), alignof(AeHostSpeedV3), {
        {"speed_num", offsetof(AeHostSpeedV3, speed_num)},
        {"speed_den", offsetof(AeHostSpeedV3, speed_den)},
        {"paused_flag", offsetof(AeHostSpeedV3, paused_flag)},
        {"_pad0", offsetof(AeHostSpeedV3, _pad0)}
    });
    addStruct(v3_structs, "AeInputEventV3", sizeof(AeInputEventV3), alignof(AeInputEventV3), {
        {"tick", offsetof(AeInputEventV3, tick)},
        {"source", offsetof(AeInputEventV3, source)},
        {"command_id", offsetof(AeInputEventV3, command_id)},
        {"action", offsetof(AeInputEventV3, action)},
        {"flags", offsetof(AeInputEventV3, flags)},
        {"v", offsetof(AeInputEventV3, v)},
        {"payload_offset", offsetof(AeInputEventV3, payload_offset)},
        {"payload_len", offsetof(AeInputEventV3, payload_len)}
    });
    addStruct(v3_structs, "AeCommandResultV3", sizeof(AeCommandResultV3), alignof(AeCommandResultV3), {
        {"command_id", offsetof(AeCommandResultV3, command_id)},
        {"status", offsetof(AeCommandResultV3, status)},
        {"reject_code", offsetof(AeCommandResultV3, reject_code)},
        {"_pad", offsetof(AeCommandResultV3, _pad)},
        {"diag_field", offsetof(AeCommandResultV3, diag_field)},
        {"diag_msg", offsetof(AeCommandResultV3, diag_msg)}
    });
    addStruct(v3_structs, "AeStepSummaryV3", sizeof(AeStepSummaryV3), alignof(AeStepSummaryV3), {
        {"tick", offsetof(AeStepSummaryV3, tick)},
        {"state_hash_64", offsetof(AeStepSummaryV3, state_hash_64)},
        {"audio_sample_cursor", offsetof(AeStepSummaryV3, audio_sample_cursor)},
        {"l3_event_mask", offsetof(AeStepSummaryV3, l3_event_mask)},
        {"config_xxh3_64", offsetof(AeStepSummaryV3, config_xxh3_64)},
        {"data_pack_xxh3_64", offsetof(AeStepSummaryV3, data_pack_xxh3_64)},
        {"exec_state", offsetof(AeStepSummaryV3, exec_state)},
        {"outcome_id", offsetof(AeStepSummaryV3, outcome_id)},
        {"entity_count", offsetof(AeStepSummaryV3, entity_count)},
        {"audio_blocks_due", offsetof(AeStepSummaryV3, audio_blocks_due)},
        {"sub_sim_stepped", offsetof(AeStepSummaryV3, sub_sim_stepped)},
        {"command_result_count", offsetof(AeStepSummaryV3, command_result_count)},
        {"violation_flags", offsetof(AeStepSummaryV3, violation_flags)},
        {"status_flags", offsetof(AeStepSummaryV3, status_flags)},
        {"speed_num", offsetof(AeStepSummaryV3, speed_num)},
        {"speed_den", offsetof(AeStepSummaryV3, speed_den)},
        {"elapsed_ms", offsetof(AeStepSummaryV3, elapsed_ms)},
        {"state_schema_version", offsetof(AeStepSummaryV3, state_schema_version)}
    });
    addStruct(v3_structs, "AeFrameCameraV3", sizeof(AeFrameCameraV3), alignof(AeFrameCameraV3), {
        {"position", offsetof(AeFrameCameraV3, position)},
        {"fov_y_deg", offsetof(AeFrameCameraV3, fov_y_deg)},
        {"target", offsetof(AeFrameCameraV3, target)},
        {"z_near", offsetof(AeFrameCameraV3, z_near)},
        {"up", offsetof(AeFrameCameraV3, up)},
        {"z_far", offsetof(AeFrameCameraV3, z_far)},
        {"width", offsetof(AeFrameCameraV3, width)},
        {"height", offsetof(AeFrameCameraV3, height)},
        {"aspect", offsetof(AeFrameCameraV3, aspect)},
        {"exposure", offsetof(AeFrameCameraV3, exposure)}
    });
    addStruct(v3_structs, "AeFrameInstance3DV3", sizeof(AeFrameInstance3DV3), alignof(AeFrameInstance3DV3), {
        {"instance_id", offsetof(AeFrameInstance3DV3, instance_id)},
        {"generation", offsetof(AeFrameInstance3DV3, generation)},
        {"mesh_id", offsetof(AeFrameInstance3DV3, mesh_id)},
        {"material_id", offsetof(AeFrameInstance3DV3, material_id)},
        {"transform", offsetof(AeFrameInstance3DV3, transform)},
        {"prev_transform", offsetof(AeFrameInstance3DV3, prev_transform)},
        {"skin_pose_offset", offsetof(AeFrameInstance3DV3, skin_pose_offset)},
        {"flags", offsetof(AeFrameInstance3DV3, flags)},
        {"_pad0", offsetof(AeFrameInstance3DV3, _pad0)},
        {"_pad1", offsetof(AeFrameInstance3DV3, _pad1)}
    });
    addStruct(v3_structs, "AeFrameLightV3", sizeof(AeFrameLightV3), alignof(AeFrameLightV3), {
        {"position", offsetof(AeFrameLightV3, position)},
        {"radius", offsetof(AeFrameLightV3, radius)},
        {"direction", offsetof(AeFrameLightV3, direction)},
        {"range", offsetof(AeFrameLightV3, range)},
        {"color", offsetof(AeFrameLightV3, color)},
        {"intensity", offsetof(AeFrameLightV3, intensity)},
        {"light_type", offsetof(AeFrameLightV3, light_type)},
        {"cos_inner", offsetof(AeFrameLightV3, cos_inner)},
        {"cos_outer", offsetof(AeFrameLightV3, cos_outer)},
        {"volumetric", offsetof(AeFrameLightV3, volumetric)}
    });
    addStruct(v3_structs, "AeFrame2DRectV3", sizeof(AeFrame2DRectV3), alignof(AeFrame2DRectV3), {
        {"elem_id", offsetof(AeFrame2DRectV3, elem_id)},
        {"focus_id", offsetof(AeFrame2DRectV3, focus_id)},
        {"clip_id", offsetof(AeFrame2DRectV3, clip_id)},
        {"flags", offsetof(AeFrame2DRectV3, flags)},
        {"x", offsetof(AeFrame2DRectV3, x)},
        {"y", offsetof(AeFrame2DRectV3, y)},
        {"w", offsetof(AeFrame2DRectV3, w)},
        {"h", offsetof(AeFrame2DRectV3, h)},
        {"fill_rgba8", offsetof(AeFrame2DRectV3, fill_rgba8)},
        {"border_rgba8", offsetof(AeFrame2DRectV3, border_rgba8)},
        {"border_px", offsetof(AeFrame2DRectV3, border_px)},
        {"corner_radius_px", offsetof(AeFrame2DRectV3, corner_radius_px)}
    });
    addStruct(v3_structs, "AeFrame2DImageV3", sizeof(AeFrame2DImageV3), alignof(AeFrame2DImageV3), {
        {"elem_id", offsetof(AeFrame2DImageV3, elem_id)},
        {"focus_id", offsetof(AeFrame2DImageV3, focus_id)},
        {"clip_id", offsetof(AeFrame2DImageV3, clip_id)},
        {"image_id", offsetof(AeFrame2DImageV3, image_id)},
        {"x", offsetof(AeFrame2DImageV3, x)},
        {"y", offsetof(AeFrame2DImageV3, y)},
        {"w", offsetof(AeFrame2DImageV3, w)},
        {"h", offsetof(AeFrame2DImageV3, h)},
        {"uv_min", offsetof(AeFrame2DImageV3, uv_min)},
        {"uv_max", offsetof(AeFrame2DImageV3, uv_max)},
        {"tint_rgba8", offsetof(AeFrame2DImageV3, tint_rgba8)},
        {"flags", offsetof(AeFrame2DImageV3, flags)},
        {"_pad0", offsetof(AeFrame2DImageV3, _pad0)},
        {"_pad1", offsetof(AeFrame2DImageV3, _pad1)}
    });
    addStruct(v3_structs, "AeFrame2DTextV3", sizeof(AeFrame2DTextV3), alignof(AeFrame2DTextV3), {
        {"elem_id", offsetof(AeFrame2DTextV3, elem_id)},
        {"focus_id", offsetof(AeFrame2DTextV3, focus_id)},
        {"clip_id", offsetof(AeFrame2DTextV3, clip_id)},
        {"font_id", offsetof(AeFrame2DTextV3, font_id)},
        {"x", offsetof(AeFrame2DTextV3, x)},
        {"y", offsetof(AeFrame2DTextV3, y)},
        {"max_w", offsetof(AeFrame2DTextV3, max_w)},
        {"max_h", offsetof(AeFrame2DTextV3, max_h)},
        {"font_px", offsetof(AeFrame2DTextV3, font_px)},
        {"color_rgba8", offsetof(AeFrame2DTextV3, color_rgba8)},
        {"bg_rgba8", offsetof(AeFrame2DTextV3, bg_rgba8)},
        {"align_flags", offsetof(AeFrame2DTextV3, align_flags)},
        {"text_byte_len", offsetof(AeFrame2DTextV3, text_byte_len)},
        {"layout_flags", offsetof(AeFrame2DTextV3, layout_flags)},
        {"_pad0", offsetof(AeFrame2DTextV3, _pad0)},
        {"_pad1", offsetof(AeFrame2DTextV3, _pad1)}
    });
    addStruct(v3_structs, "AeAudioEventV3", sizeof(AeAudioEventV3), alignof(AeAudioEventV3), {
        {"sample_time", offsetof(AeAudioEventV3, sample_time)},
        {"cause_event_id", offsetof(AeAudioEventV3, cause_event_id)},
        {"cue_id", offsetof(AeAudioEventV3, cue_id)},
        {"bus_id", offsetof(AeAudioEventV3, bus_id)},
        {"gain", offsetof(AeAudioEventV3, gain)},
        {"pan", offsetof(AeAudioEventV3, pan)},
        {"pitch", offsetof(AeAudioEventV3, pitch)},
        {"flags", offsetof(AeAudioEventV3, flags)},
        {"world_pos", offsetof(AeAudioEventV3, world_pos)},
        {"_pad0", offsetof(AeAudioEventV3, _pad0)},
        {"_pad1", offsetof(AeAudioEventV3, _pad1)},
        {"_pad2", offsetof(AeAudioEventV3, _pad2)}
    });
    addStruct(v3_structs, "AeFrameRecorderV3", sizeof(AeFrameRecorderV3), alignof(AeFrameRecorderV3), {
        {"recorder_version", offsetof(AeFrameRecorderV3, recorder_version)},
        {"struct_size", offsetof(AeFrameRecorderV3, struct_size)},
        {"layout_hash", offsetof(AeFrameRecorderV3, layout_hash)},
        {"set_camera", offsetof(AeFrameRecorderV3, set_camera)},
        {"push_instance_3d", offsetof(AeFrameRecorderV3, push_instance_3d)},
        {"push_light", offsetof(AeFrameRecorderV3, push_light)},
        {"push_2d_rect", offsetof(AeFrameRecorderV3, push_2d_rect)},
        {"push_2d_image", offsetof(AeFrameRecorderV3, push_2d_image)},
        {"push_2d_text_utf8", offsetof(AeFrameRecorderV3, push_2d_text_utf8)},
        {"push_audio_event", offsetof(AeFrameRecorderV3, push_audio_event)}
    });
    addStruct(v3_structs, "AeGameSpecV3", sizeof(AeGameSpecV3), alignof(AeGameSpecV3), {
        {"abi_version", offsetof(AeGameSpecV3, abi_version)},
        {"struct_size", offsetof(AeGameSpecV3, struct_size)},
        {"layout_hash", offsetof(AeGameSpecV3, layout_hash)},
        {"default_seed", offsetof(AeGameSpecV3, default_seed)},
        {"state_bytes", offsetof(AeGameSpecV3, state_bytes)},
        {"state_align", offsetof(AeGameSpecV3, state_align)},
        {"state_schema_version", offsetof(AeGameSpecV3, state_schema_version)},
        {"max_entities", offsetof(AeGameSpecV3, max_entities)},
        {"max_hud_slots", offsetof(AeGameSpecV3, max_hud_slots)},
        {"max_events_per_tick", offsetof(AeGameSpecV3, max_events_per_tick)},
        {"render_width", offsetof(AeGameSpecV3, render_width)},
        {"render_height", offsetof(AeGameSpecV3, render_height)},
        {"l3_required_cells", offsetof(AeGameSpecV3, l3_required_cells)},
        {"hash_algorithm", offsetof(AeGameSpecV3, hash_algorithm)},
        {"endianness", offsetof(AeGameSpecV3, endianness)},
        {"capability_flags", offsetof(AeGameSpecV3, capability_flags)},
        {"_pad0", offsetof(AeGameSpecV3, _pad0)},
        {"_pad1", offsetof(AeGameSpecV3, _pad1)},
        {"coords", offsetof(AeGameSpecV3, coords)},
        {"clock", offsetof(AeGameSpecV3, clock)},
        {"game_id", offsetof(AeGameSpecV3, game_id)},
        {"version", offsetof(AeGameSpecV3, version)},
        {"_reserved0", offsetof(AeGameSpecV3, _reserved0)}
    });
    addStruct(v3_structs, "AeInputTapeHeaderV3", sizeof(AeInputTapeHeaderV3), alignof(AeInputTapeHeaderV3), {
        {"magic", offsetof(AeInputTapeHeaderV3, magic)},
        {"version", offsetof(AeInputTapeHeaderV3, version)},
        {"tick_hz", offsetof(AeInputTapeHeaderV3, tick_hz)},
        {"seed", offsetof(AeInputTapeHeaderV3, seed)},
        {"layout_hash", offsetof(AeInputTapeHeaderV3, layout_hash)},
        {"config_xxh3_64", offsetof(AeInputTapeHeaderV3, config_xxh3_64)},
        {"data_pack_xxh3_64", offsetof(AeInputTapeHeaderV3, data_pack_xxh3_64)},
        {"tick_count", offsetof(AeInputTapeHeaderV3, tick_count)},
        {"event_count", offsetof(AeInputTapeHeaderV3, event_count)},
        {"payload_bytes", offsetof(AeInputTapeHeaderV3, payload_bytes)},
        {"speed_num", offsetof(AeInputTapeHeaderV3, speed_num)},
        {"speed_den", offsetof(AeInputTapeHeaderV3, speed_den)},
        {"_pad0", offsetof(AeInputTapeHeaderV3, _pad0)},
        {"game_id", offsetof(AeInputTapeHeaderV3, game_id)},
        {"events_sha256", offsetof(AeInputTapeHeaderV3, events_sha256)}
    });
    addStruct(v3_structs, "AeGameV3", sizeof(AeGameV3), alignof(AeGameV3), {
        {"abi_version", offsetof(AeGameV3, abi_version)},
        {"struct_size", offsetof(AeGameV3, struct_size)},
        {"layout_hash", offsetof(AeGameV3, layout_hash)},
        {"state_bytes", offsetof(AeGameV3, state_bytes)},
        {"state_align", offsetof(AeGameV3, state_align)},
        {"state_schema_version", offsetof(AeGameV3, state_schema_version)},
        {"max_entities", offsetof(AeGameV3, max_entities)},
        {"max_events_per_tick", offsetof(AeGameV3, max_events_per_tick)},
        {"l3_cell_count", offsetof(AeGameV3, l3_cell_count)},
        {"get_spec", offsetof(AeGameV3, get_spec)},
        {"create_v3", offsetof(AeGameV3, create_v3)},
        {"destroy", offsetof(AeGameV3, destroy)},
        {"step_v3", offsetof(AeGameV3, step_v3)},
        {"apply_paused_command", offsetof(AeGameV3, apply_paused_command)},
        {"build_frame", offsetof(AeGameV3, build_frame)},
        {"extract_entities", offsetof(AeGameV3, extract_entities)},
        {"save_state", offsetof(AeGameV3, save_state)},
        {"load_state", offsetof(AeGameV3, load_state)},
        {"migrate", offsetof(AeGameV3, migrate)},
        {"check_invariants", offsetof(AeGameV3, check_invariants)},
        {"get_outcome_name", offsetof(AeGameV3, get_outcome_name)},
        {"get_l3_cell_name", offsetof(AeGameV3, get_l3_cell_name)},
        {"get_l3_required_mask", offsetof(AeGameV3, get_l3_required_mask)},
        {"bot_policy", offsetof(AeGameV3, bot_policy)},
        {"generate_fuzz_event", offsetof(AeGameV3, generate_fuzz_event)},
        {"extract_step_events", offsetof(AeGameV3, extract_step_events)},
        {"synth_audio_block", offsetof(AeGameV3, synth_audio_block)},
        {"render_cpu_frame", offsetof(AeGameV3, render_cpu_frame)},
        {"probe_geometry", offsetof(AeGameV3, probe_geometry)},
        {"get_last_error", offsetof(AeGameV3, get_last_error)}
    });
    root["v3_structs"] = v3_structs;

    // -------------------------------------------------------------------------
    // Scene ABI structs (8 structs, 95 fields)
    // -------------------------------------------------------------------------
    Json scene_structs = Json::object();
    addStruct(scene_structs, "AeGroundSample", sizeof(AeGroundSample), alignof(AeGroundSample), {
        {"height", offsetof(AeGroundSample, height)},
        {"normal", offsetof(AeGroundSample, normal)},
        {"surface_kind", offsetof(AeGroundSample, surface_kind)},
        {"snow_or_mud_sink_m", offsetof(AeGroundSample, snow_or_mud_sink_m)},
        {"friction", offsetof(AeGroundSample, friction)},
        {"flags", offsetof(AeGroundSample, flags)}
    });
    addStruct(scene_structs, "AeSurfaceHit", sizeof(AeSurfaceHit), alignof(AeSurfaceHit), {
        {"hit_pos", offsetof(AeSurfaceHit, hit_pos)},
        {"distance", offsetof(AeSurfaceHit, distance)},
        {"normal", offsetof(AeSurfaceHit, normal)},
        {"support_id", offsetof(AeSurfaceHit, support_id)},
        {"surface_kind", offsetof(AeSurfaceHit, surface_kind)},
        {"sink_m", offsetof(AeSurfaceHit, sink_m)},
        {"friction", offsetof(AeSurfaceHit, friction)},
        {"layer_index", offsetof(AeSurfaceHit, layer_index)}
    });
    addStruct(scene_structs, "AeSupportContact", sizeof(AeSupportContact), alignof(AeSupportContact), {
        {"entity_id", offsetof(AeSupportContact, entity_id)},
        {"effector_id", offsetof(AeSupportContact, effector_id)},
        {"support_id", offsetof(AeSupportContact, support_id)},
        {"flags", offsetof(AeSupportContact, flags)},
        {"contact_pos", offsetof(AeSupportContact, contact_pos)},
        {"vertical_err_mm", offsetof(AeSupportContact, vertical_err_mm)},
        {"normal", offsetof(AeSupportContact, normal)},
        {"expected_interval_s", offsetof(AeSupportContact, expected_interval_s)}
    });
    addStruct(scene_structs, "AeMaterialDesc", sizeof(AeMaterialDesc), alignof(AeMaterialDesc), {
        {"material_id", offsetof(AeMaterialDesc, material_id)},
        {"flags", offsetof(AeMaterialDesc, flags)},
        {"roughness", offsetof(AeMaterialDesc, roughness)},
        {"metallic", offsetof(AeMaterialDesc, metallic)},
        {"base_color", offsetof(AeMaterialDesc, base_color)},
        {"emissive", offsetof(AeMaterialDesc, emissive)},
        {"ao_strength", offsetof(AeMaterialDesc, ao_strength)}
    });
    addStruct(scene_structs, "AeDualQuat32", sizeof(AeDualQuat32), alignof(AeDualQuat32), {
        {"real", offsetof(AeDualQuat32, real)},
        {"dual", offsetof(AeDualQuat32, dual)}
    });
    addStruct(scene_structs, "AeSceneCamera", sizeof(AeSceneCamera), alignof(AeSceneCamera), {
        {"position", offsetof(AeSceneCamera, position)},
        {"fov_y_deg", offsetof(AeSceneCamera, fov_y_deg)},
        {"target", offsetof(AeSceneCamera, target)},
        {"z_near", offsetof(AeSceneCamera, z_near)},
        {"up", offsetof(AeSceneCamera, up)},
        {"z_far", offsetof(AeSceneCamera, z_far)},
        {"width", offsetof(AeSceneCamera, width)},
        {"height", offsetof(AeSceneCamera, height)},
        {"aspect", offsetof(AeSceneCamera, aspect)},
        {"exposure", offsetof(AeSceneCamera, exposure)}
    });
    addStruct(scene_structs, "AeSceneLight", sizeof(AeSceneLight), alignof(AeSceneLight), {
        {"position", offsetof(AeSceneLight, position)},
        {"radius", offsetof(AeSceneLight, radius)},
        {"direction", offsetof(AeSceneLight, direction)},
        {"range", offsetof(AeSceneLight, range)},
        {"color", offsetof(AeSceneLight, color)},
        {"intensity", offsetof(AeSceneLight, intensity)},
        {"light_type", offsetof(AeSceneLight, light_type)},
        {"cos_inner", offsetof(AeSceneLight, cos_inner)},
        {"cos_outer", offsetof(AeSceneLight, cos_outer)},
        {"volumetric", offsetof(AeSceneLight, volumetric)}
    });
    addStruct(scene_structs, "AeSceneVertex", sizeof(AeSceneVertex), alignof(AeSceneVertex), {
        {"pos", offsetof(AeSceneVertex, pos)},
        {"u", offsetof(AeSceneVertex, u)},
        {"norm", offsetof(AeSceneVertex, norm)},
        {"v", offsetof(AeSceneVertex, v)},
        {"tangent", offsetof(AeSceneVertex, tangent)},
        {"material_id", offsetof(AeSceneVertex, material_id)},
        {"roughness", offsetof(AeSceneVertex, roughness)},
        {"metallic", offsetof(AeSceneVertex, metallic)},
        {"contact_ao", offsetof(AeSceneVertex, contact_ao)}
    });
    addStruct(scene_structs, "AeSceneActorHeader", sizeof(AeSceneActorHeader), alignof(AeSceneActorHeader), {
        {"actor_id", offsetof(AeSceneActorHeader, actor_id)},
        {"vertex_offset", offsetof(AeSceneActorHeader, vertex_offset)},
        {"vertex_count", offsetof(AeSceneActorHeader, vertex_count)},
        {"index_offset", offsetof(AeSceneActorHeader, index_offset)},
        {"index_count", offsetof(AeSceneActorHeader, index_count)},
        {"bone_offset", offsetof(AeSceneActorHeader, bone_offset)},
        {"bone_count", offsetof(AeSceneActorHeader, bone_count)},
        {"mesh_flags", offsetof(AeSceneActorHeader, mesh_flags)},
        {"root_pos", offsetof(AeSceneActorHeader, root_pos)},
        {"root_yaw_rad", offsetof(AeSceneActorHeader, root_yaw_rad)},
        {"bound_sphere", offsetof(AeSceneActorHeader, bound_sphere)}
    });
    addStruct(scene_structs, "AeFootContactTelemetry", sizeof(AeFootContactTelemetry), alignof(AeFootContactTelemetry), {
        {"frame_index", offsetof(AeFootContactTelemetry, frame_index)},
        {"actor_id", offsetof(AeFootContactTelemetry, actor_id)},
        {"stance_mask", offsetof(AeFootContactTelemetry, stance_mask)},
        {"surface_kind_l", offsetof(AeFootContactTelemetry, surface_kind_l)},
        {"surface_kind_r", offsetof(AeFootContactTelemetry, surface_kind_r)},
        {"triangle_count", offsetof(AeFootContactTelemetry, triangle_count)},
        {"active_bone_count", offsetof(AeFootContactTelemetry, active_bone_count)},
        {"topology_flags", offsetof(AeFootContactTelemetry, topology_flags)},
        {"foot_l_lowest_world", offsetof(AeFootContactTelemetry, foot_l_lowest_world)},
        {"foot_l_ground_y", offsetof(AeFootContactTelemetry, foot_l_ground_y)},
        {"foot_r_lowest_world", offsetof(AeFootContactTelemetry, foot_r_lowest_world)},
        {"foot_r_ground_y", offsetof(AeFootContactTelemetry, foot_r_ground_y)},
        {"foot_l_vertical_err_mm", offsetof(AeFootContactTelemetry, foot_l_vertical_err_mm)},
        {"foot_r_vertical_err_mm", offsetof(AeFootContactTelemetry, foot_r_vertical_err_mm)},
        {"foot_l_effective_err_mm", offsetof(AeFootContactTelemetry, foot_l_effective_err_mm)},
        {"foot_r_effective_err_mm", offsetof(AeFootContactTelemetry, foot_r_effective_err_mm)},
        {"foot_l_stance_slip_mm", offsetof(AeFootContactTelemetry, foot_l_stance_slip_mm)},
        {"foot_r_stance_slip_mm", offsetof(AeFootContactTelemetry, foot_r_stance_slip_mm)},
        {"foot_l_contact_attenuation", offsetof(AeFootContactTelemetry, foot_l_contact_attenuation)},
        {"foot_r_contact_attenuation", offsetof(AeFootContactTelemetry, foot_r_contact_attenuation)},
        {"foot_l_sink_m", offsetof(AeFootContactTelemetry, foot_l_sink_m)},
        {"foot_r_sink_m", offsetof(AeFootContactTelemetry, foot_r_sink_m)},
        {"foot_l_obs_lum_under", offsetof(AeFootContactTelemetry, foot_l_obs_lum_under)},
        {"foot_l_obs_lum_ring", offsetof(AeFootContactTelemetry, foot_l_obs_lum_ring)},
        {"foot_r_obs_lum_under", offsetof(AeFootContactTelemetry, foot_r_obs_lum_under)},
        {"foot_r_obs_lum_ring", offsetof(AeFootContactTelemetry, foot_r_obs_lum_ring)},
        {"_pad0", offsetof(AeFootContactTelemetry, _pad0)},
        {"_pad1", offsetof(AeFootContactTelemetry, _pad1)}
    });
    addStruct(scene_structs, "AeSceneFramePacketHeader", sizeof(AeSceneFramePacketHeader), alignof(AeSceneFramePacketHeader), {
        {"magic", offsetof(AeSceneFramePacketHeader, magic)},
        {"version", offsetof(AeSceneFramePacketHeader, version)},
        {"frame_index", offsetof(AeSceneFramePacketHeader, frame_index)},
        {"sim_tick", offsetof(AeSceneFramePacketHeader, sim_tick)},
        {"layout_hash", offsetof(AeSceneFramePacketHeader, layout_hash)},
        {"payload_xxh3_64", offsetof(AeSceneFramePacketHeader, payload_xxh3_64)},
        {"header_xxh3_64", offsetof(AeSceneFramePacketHeader, header_xxh3_64)},
        {"actor_count", offsetof(AeSceneFramePacketHeader, actor_count)},
        {"light_count", offsetof(AeSceneFramePacketHeader, light_count)},
        {"vertex_count", offsetof(AeSceneFramePacketHeader, vertex_count)},
        {"index_count", offsetof(AeSceneFramePacketHeader, index_count)},
        {"bone_dq_count", offsetof(AeSceneFramePacketHeader, bone_dq_count)},
        {"foot_telemetry_count", offsetof(AeSceneFramePacketHeader, foot_telemetry_count)},
        {"flags", offsetof(AeSceneFramePacketHeader, flags)},
        {"hash_algo", offsetof(AeSceneFramePacketHeader, hash_algo)},
        {"sim_time_sec", offsetof(AeSceneFramePacketHeader, sim_time_sec)},
        {"dt_sec", offsetof(AeSceneFramePacketHeader, dt_sec)},
        {"support_contact_count", offsetof(AeSceneFramePacketHeader, support_contact_count)},
        {"material_count", offsetof(AeSceneFramePacketHeader, material_count)}
    });
    root["scene_structs"] = scene_structs;
    root["struct_count"] = static_cast<int64_t>(total_structs);
    root["field_offset_count"] = static_cast<int64_t>(total_offsets);

    return root;
}

Json buildAllSchemas() {
    Json schemas = Json::object();

    // 1. game.spec.schema.json
    schemas["game.spec.schema.json"] = Json::parse(R"JSON({
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "Reify Deterministic Game Specification (ae.spec/1)",
  "type": "object",
  "additionalProperties": false,
  "required": ["version", "game_id", "genre", "tick_hz", "sample_hz", "modules", "plugin_source"],
  "properties": {
    "version": {"const": "ae.spec/1"},
    "game_id": {"type": "string", "minLength": 1, "maxLength": 23},
    "genre": {"type": "string", "minLength": 1, "maxLength": 64, "pattern": "^[a-z0-9_-]+$"},
    "tick_hz": {"const": 60},
    "sample_hz": {"const": 48000},
    "default_seed": {"type": "integer", "minimum": 0},
    "plugin_source": {"type": "string", "minLength": 1},
    "scene_source": {"type": "string", "minLength": 1},
    "modules": {
      "type": "array",
      "items": {
        "type": "string",
        "enum": [
          "core", "sim", "physics", "gfx", "geo", "anim", "scene", "audio", "world", "verify",
          "ui", "platform", "session", "audio_device", "rt_gfx", "vfx", "jit",
          "core_abi", "sim_kernel", "geo_rig", "motion_ik", "render_cpu_ref", "audio_dsp", "hud_layout", "verify_fuzz", "gate_v1"
        ]
      }
    },
    "required_l3_cells": {"type": "array", "items": {"type": "string"}}
  }
})JSON");

    // 2. policy.schema.json (supports capability-declared ae.policy/2 and backward-compat ae.policy/1)
    schemas["policy.schema.json"] = Json::parse(R"JSON({
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "ae-gate Verification Policy (ae.policy/2 & ae.policy/1)",
  "type": "object",
  "additionalProperties": false,
  "required": ["version"],
  "if": {
    "properties": {"version": {"const": "ae.policy/2"}},
    "required": ["version"]
  },
  "then": {
    "required": ["capabilities"]
  },
  "allOf": [
    {
      "if": {
        "properties": {"version": {"const": "ae.policy/1"}},
        "required": ["version"]
      },
      "then": {
        "required": ["G1", "G2", "G4", "G5", "G6"],
        "properties": {
          "G5": {
            "required": ["lufs_min", "lufs_max", "max_dbtp", "max_abs_dc", "min_wcag_contrast"]
          }
        }
      }
    },
    {
      "if": {
        "properties": {"capabilities": {"type": "array", "contains": {"const": "3d_scene"}}},
        "required": ["capabilities"]
      },
      "then": {
        "required": ["G2", "G4"]
      }
    },
    {
      "if": {
        "properties": {"capabilities": {"type": "array", "contains": {"const": "audio"}}},
        "required": ["capabilities"]
      },
      "then": {
        "required": ["G5"],
        "properties": {
          "G5": {
            "required": ["lufs_min", "lufs_max", "max_dbtp", "max_abs_dc"]
          }
        }
      }
    },
    {
      "if": {
        "properties": {"capabilities": {"type": "array", "contains": {"const": "text_ui"}}},
        "required": ["capabilities"]
      },
      "then": {
        "required": ["G5"],
        "properties": {
          "G5": {
            "required": ["min_wcag_contrast"]
          }
        }
      }
    },
    {
      "if": {
        "properties": {"capabilities": {"type": "array", "contains": {"const": "versus_balance"}}},
        "required": ["capabilities"]
      },
      "then": {
        "required": ["G6"]
      }
    }
  ],
  "properties": {
    "version": {"enum": ["ae.policy/2", "ae.policy/1"]},
    "capabilities": {
      "type": "array",
      "minItems": 1,
      "items": {
        "type": "string",
        "enum": ["3d_scene", "rigged_character", "3d_character", "text_ui", "audio", "versus_balance", "custom_invariants", "save_migrate"]
      }
    },
    "save_migrate": {"type": "boolean"},
    "G1": {
      "type": "object",
      "additionalProperties": false,
      "required": ["min_ticks", "require_all_l3_cells"],
      "properties": {
        "min_ticks": {"type": "integer", "minimum": 1, "maximum": 100000000},
        "require_all_l3_cells": {"type": "boolean"},
        "independent_fuzz_ticks": {"type": "integer", "minimum": 1, "maximum": 100000000},
        "required_l3_cells": {"type": "array", "items": {"type": "string"}},
        "required_l3_cells_by_game": {"type": "object", "additionalProperties": {"type": "array", "items": {"type": "string"}}}
      }
    },
    "G2": {
      "type": "object",
      "additionalProperties": false,
      "required": ["max_penetration_mm", "min_area_ratio", "max_area_ratio"],
      "properties": {
        "min_triangles": {"type": "integer", "minimum": 1},
        "require_watertight": {"type": "boolean"},
        "max_penetration_mm": {"type": "number", "minimum": 0, "maximum": 50},
        "min_area_ratio": {"type": "number", "minimum": 0.01, "maximum": 1.0},
        "max_area_ratio": {"type": "number", "minimum": 1.0, "maximum": 10.0}
      }
    },
    "G3": {
      "type": "object",
      "additionalProperties": false,
      "properties": {
        "max_cancel_um": {"type": "number", "minimum": 0, "maximum": 5000},
        "max_contact_sample_offset": {"type": "integer", "minimum": 0, "maximum": 480},
        "max_sample_offset": {"type": "integer", "minimum": 0, "maximum": 480}
      }
    },
    "G4": {
      "type": "object",
      "additionalProperties": false,
      "required": ["max_rgb_mae8"],
      "properties": {
        "max_rgb_mae8": {"type": "number", "minimum": 0, "maximum": 32},
        "pinned_ref_frame_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"}
      }
    },
    "G5": {
      "type": "object",
      "additionalProperties": false,
      "properties": {
        "lufs_min": {"type": "number"},
        "lufs_max": {"type": "number"},
        "max_dbtp": {"type": "number"},
        "max_signal_diff": {"type": "number", "minimum": 0},
        "max_abs_dc": {"type": "number", "minimum": 0},
        "min_wcag_contrast": {"type": "number", "minimum": 1}
      }
    },
    "G6": {
      "type": "object",
      "additionalProperties": false,
      "required": ["min_games", "win_rate_min", "win_rate_max", "median_ticks_min", "median_ticks_max"],
      "properties": {
        "min_games": {"type": "integer", "minimum": 1, "maximum": 1000000},
        "independent_verify_games": {"type": "integer", "minimum": 1, "maximum": 1000000},
        "max_ticks_per_game": {"type": "integer", "minimum": 1, "maximum": 100000000},
        "win_rate_min": {"type": "number", "minimum": 0, "maximum": 1},
        "win_rate_max": {"type": "number", "minimum": 0, "maximum": 1},
        "median_ticks_min": {"type": "integer", "minimum": 1, "maximum": 100000000},
        "median_ticks_max": {"type": "integer", "minimum": 1, "maximum": 100000000}
      }
    },
    "G_SAVE_MIGRATE": {
      "type": "object",
      "additionalProperties": false,
      "properties": {
        "verify_ticks": {"type": "integer", "minimum": 1, "maximum": 10000000}
      }
    },
    "sandbox": {
      "type": "object",
      "additionalProperties": false,
      "properties": {
        "timeout_ms": {"type": "integer", "minimum": 100, "maximum": 3600000},
        "memory_limit_mb": {"type": "integer", "minimum": 16, "maximum": 65536},
        "cpu_limit_seconds": {"type": "integer", "minimum": 1, "maximum": 3600}
      }
    }
  }
})JSON");

    // 3. bundle.schema.json (supports ae.bundle/3 & backward-compat ae.bundle/1)
    schemas["bundle.schema.json"] = Json::parse(R"JSON({
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "ae-gate Sealed Evidence Bundle with Same-Run Provenance Binding (ae.bundle/3 & ae.bundle/1)",
  "type": "object",
  "additionalProperties": false,
  "required": ["version", "game_id", "run_id", "abi_version", "abi_layout_hash", "plugin_sha256", "input_tape_sha256", "tick_count", "artifacts"],
  "properties": {
    "version": {"enum": ["ae.bundle/3", "ae.bundle/1"]},
    "game_id": {"type": "string", "minLength": 1, "maxLength": 23},
    "run_id": {"type": "string", "minLength": 1},
    "abi_version": {"enum": [1, 2, 3]},
    "abi_layout_hash": {"type": "string", "pattern": "^0x[0-9a-f]{16}$"},
    "plugin_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
    "input_tape_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
    "config_xxh3_64": {"type": "string", "pattern": "^0x[0-9a-f]{16}$"},
    "data_pack_xxh3_64": {"type": "string", "pattern": "^0x[0-9a-f]{16}$"},
    "tick_count": {"type": "integer", "minimum": 1},
    "sample_rate": {"type": "integer", "minimum": 0},
    "audio_frames": {"type": "integer", "minimum": 0},
    "artifacts": {
      "type": "object",
      "required": ["evidence_json", "input_tape", "plugin_so"],
      "additionalProperties": {
        "type": "object",
        "additionalProperties": false,
        "required": ["path", "sha256", "bytes"],
        "properties": {
          "path": {"type": "string", "minLength": 1},
          "sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
          "bytes": {"type": "integer", "minimum": 1}
        }
      }
    }
  }
})JSON");

    // 4. gate.verdict.schema.json
    schemas["gate.verdict.schema.json"] = Json::parse(R"JSON({
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "ae-gate Stdout Verdict",
  "type": "object",
  "required": ["protocol", "status", "exit", "promotion_authorized", "visual_quality", "gates", "report_sha256", "receipt_written"],
  "properties": {
    "protocol": {"const": "ae-gate/v1"},
    "status": {"enum": ["accept", "reject", "error"]},
    "exit": {"enum": [0, 1, 2]},
    "promotion_authorized": {"type": "boolean"},
    "visual_quality": {"const": "not_measured"},
    "gates": {
      "type": "object",
      "additionalProperties": {"enum": ["pass", "reject", "skipped_by_capability", "not_run"]}
    },
    "partial_gate_run": {"type": "boolean"},
    "checks_run": {
      "type": "object",
      "additionalProperties": {"type": "integer", "minimum": 0}
    },
    "error_code": {"type": "string"},
    "report_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
    "receipt_written": {"type": "boolean"},
    "config_xxh3_64": {"type": "string", "pattern": "^0x[0-9a-f]{16}$"},
    "data_pack_xxh3_64": {"type": "string", "pattern": "^0x[0-9a-f]{16}$"},
    "warnings": {"type": "array"},
    "counterexamples": {"type": "object"},
    "error": {"type": "object"}
  }
})JSON");

    // 5. abi.layout.json (JSON Schema Draft 2020-12 describing `reify abi` output)
    schemas["abi.layout.json"] = Json::parse(R"JSON({
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "Reify Binary ABI Layout Introspection Output (`reify abi`)",
  "type": "object",
  "additionalProperties": false,
  "required": [
    "engine", "version", "abi_version",
    "abi_v1_layout_hash", "abi_v2_layout_hash", "abi_v3_layout_hash", "scene_abi_version", "scene_abi_layout_hash", "layout_hash",
    "supported_entries", "pipe_observation_bytes", "v2_entity_obs_header_bytes", "v2_entity_obs_record_bytes",
    "implicit_padding_bytes", "struct_count", "field_offset_count",
    "structs", "v2_structs", "v3_structs", "scene_structs"
  ],
  "properties": {
    "engine": {"const": "Reify"},
    "version": {"type": "string", "minLength": 1},
    "abi_version": {"const": 3},
    "abi_v1_layout_hash": {"type": "string", "pattern": "^0x[0-9a-f]{16}$"},
    "abi_v2_layout_hash": {"type": "string", "pattern": "^0x[0-9a-f]{16}$"},
    "abi_v3_layout_hash": {"type": "string", "pattern": "^0x[0-9a-f]{16}$"},
    "scene_abi_version": {"const": 1},
    "scene_abi_layout_hash": {"type": "string", "pattern": "^0x[0-9a-f]{16}$"},
    "layout_hash": {"type": "string", "pattern": "^0x[0-9a-f]{16}$"},
    "supported_entries": {"type": "array", "items": {"type": "string"}},
    "pipe_observation_bytes": {"type": "integer", "minimum": 1},
    "v2_entity_obs_header_bytes": {"type": "integer", "minimum": 1},
    "v2_entity_obs_record_bytes": {"type": "integer", "minimum": 1},
    "implicit_padding_bytes": {"const": 0},
    "struct_count": {"type": "integer", "minimum": 51},
    "field_offset_count": {"type": "integer", "minimum": 600},
    "structs": {"type": "object", "additionalProperties": {"$ref": "#/$defs/StructLayout"}},
    "v2_structs": {"type": "object", "additionalProperties": {"$ref": "#/$defs/StructLayout"}},
    "v3_structs": {"type": "object", "additionalProperties": {"$ref": "#/$defs/StructLayout"}},
    "scene_structs": {"type": "object", "additionalProperties": {"$ref": "#/$defs/StructLayout"}}
  },
  "$defs": {
    "StructLayout": {
      "type": "object",
      "additionalProperties": false,
      "required": ["sizeof", "alignof", "offsets"],
      "properties": {
        "sizeof": {"type": "integer", "minimum": 1},
        "alignof": {"type": "integer", "minimum": 1},
        "offsets": {"type": "object", "additionalProperties": {"type": "integer", "minimum": 0}}
      }
    }
  }
})JSON");

    // 6. modules.schema.json (Reify selective-link module registry)
    schemas["modules.schema.json"] = Json::parse(R"JSON({
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "Reify v1.0 Zero-Bloat Selective Module Registry",
  "type": "object",
  "properties": {
    "engine": {"const": "Reify"},
    "version": {"const": ")JSON" REIFY_VERSION_STRING R"JSON("},
    "canonical_modules": {
      "type": "array",
      "const": ["core", "sim", "physics", "gfx", "geo", "anim", "scene", "audio", "world", "verify", "ui", "platform", "session"]
    },
    "optional_modules": {
      "type": "array",
      "const": ["audio_device", "rt_gfx", "vfx", "jit", "continuum", "consensus"]
    },
    "optional_rt_module": {"const": "rt_gfx"},
    "dependencies": {
      "type": "object",
      "const": {
        "core": [],
        "sim": ["core"],
        "physics": ["core"],
        "gfx": ["core"],
        "geo": ["core"],
        "anim": ["core", "geo"],
        "scene": ["core", "geo", "anim"],
        "audio": ["core"],
        "audio_device": ["core", "audio"],
        "world": ["core"],
        "verify": ["core"],
        "ui": ["core"],
        "platform": ["core"],
        "session": ["core"],
        "rt_gfx": [],
        "vfx": ["core"],
        "jit": ["core"],
        "continuum": ["core"],
        "consensus": ["core"]
      }
    }
  }
})JSON");

    schemas["diff.schema.json"] = Json::parse(R"JSON({
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "reify.diff/1 Causal Pre/Post-Build Diff Schema",
  "type": "object",
  "required": [
    "protocol", "identical", "visual_quality", "before_plugin", "after_plugin",
    "seed", "ticks_requested", "ticks_executed", "first_divergent_tick",
    "first_divergent_channels", "first_divergent_entity_id", "cause_event_id",
    "first_divergent_pcm_sample", "pixel_diff_bbox",
    "state_chain_before_sha256", "state_chain_after_sha256"
  ],
  "properties": {
    "protocol": {"const": "reify.diff/1"},
    "identical": {"type": "boolean"},
    "visual_quality": {"const": "not_measured"},
    "first_divergent_tick": {"type": ["integer", "null"]},
    "first_divergent_channels": {"type": "array", "items": {"type": "string"}},
    "first_divergent_entity_id": {"type": ["integer", "null"]},
    "cause_event_id": {"type": ["integer", "null"]},
    "first_divergent_pcm_sample": {"type": ["integer", "null"]},
    "pixel_diff_bbox": {
      "type": ["object", "null"],
      "properties": {
        "x": {"type": "integer"},
        "y": {"type": "integer"},
        "w": {"type": "integer"},
        "h": {"type": "integer"},
        "changed_pixels": {"type": "integer"},
        "max_abs_diff": {"type": "integer"}
      }
    }
  }
})JSON");

    schemas["scene_manifest.schema.json"] = Json::parse(R"JSON({
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "additionalProperties": false,
  "properties": {
    "atmosphere": {
      "additionalProperties": false,
      "properties": {
        "ambient_ground": {"items": {"type": "number"}, "maxItems": 3, "minItems": 3, "type": "array"},
        "ambient_sky": {"items": {"type": "number"}, "maxItems": 3, "minItems": 3, "type": "array"},
        "cloud_strength": {"type": "number"},
        "csm_bias": {"type": "number"},
        "csm_splits": {"items": {"type": "number"}, "maxItems": 3, "minItems": 3, "type": "array"},
        "exposure": {"type": "number"},
        "fog_color": {"items": {"type": "number"}, "maxItems": 3, "minItems": 3, "type": "array"},
        "fog_density": {"type": "number"},
        "gi_strength": {"type": "number"},
        "sharpen_strength": {"type": "number"},
        "sky_horizon": {"items": {"type": "number"}, "maxItems": 3, "minItems": 3, "type": "array"},
        "sky_zenith": {"items": {"type": "number"}, "maxItems": 3, "minItems": 3, "type": "array"},
        "sscs_length_m": {"type": "number"},
        "sscs_strength": {"type": "number"},
        "sscs_thickness": {"type": "number"},
        "sun_angular_rad": {"type": "number"},
        "sun_disc_strength": {"type": "number"},
        "vol_anisotropy": {"type": "number"},
        "vol_max_dist": {"type": "number"},
        "vol_scattering": {"type": "number"},
        "water_absorption": {"items": {"type": "number"}, "maxItems": 3, "minItems": 3, "type": "array"},
        "water_ior": {"type": "number"},
        "water_wave_scale": {"type": "number"},
        "water_wave_strength": {"type": "number"}
      },
      "type": "object"
    },
    "font": {
      "additionalProperties": false,
      "properties": {
        "atlas_height": {"maximum": 4096, "minimum": 64, "type": "integer"},
        "atlas_width": {"maximum": 4096, "minimum": 64, "type": "integer"},
        "em_size_px": {"exclusiveMinimum": 0, "type": "number"},
        "gutter_px": {"maximum": 16, "minimum": 0, "type": "integer"},
        "path": {"type": ["string", "null"]},
        "sdf_px_range": {"exclusiveMinimum": 0, "type": "number"}
      },
      "type": "object"
    },
    "materials": {
      "items": {
        "additionalProperties": false,
        "properties": {
          "albedo_texture": {"maximum": 16383, "minimum": 0, "type": ["integer", "null"]},
          "alpha_cutoff": {"type": "number"},
          "alpha_mask": {"type": "boolean"},
          "base_color_factor": {"items": {"type": "number"}, "maxItems": 4, "minItems": 4, "type": "array"},
          "clearcoat": {"type": "number"},
          "detail_scale": {"type": "number"},
          "detail_strength": {"type": "number"},
          "double_sided": {"type": "boolean"},
          "emissive_factor": {"items": {"type": "number"}, "maxItems": 3, "minItems": 3, "type": "array"},
          "emissive_texture": {"maximum": 16383, "minimum": 0, "type": ["integer", "null"]},
          "id": {"maximum": 511, "minimum": 0, "type": "integer"},
          "metallic": {"maximum": 1, "minimum": 0, "type": "number"},
          "micro_detail": {"type": "boolean"},
          "name": {"type": "string"},
          "normal_scale": {"type": "number"},
          "normal_texture": {"maximum": 16383, "minimum": 0, "type": ["integer", "null"]},
          "occlusion_strength": {"type": "number"},
          "orm_texture": {"maximum": 16383, "minimum": 0, "type": ["integer", "null"]},
          "roughness": {"maximum": 1, "minimum": 0, "type": "number"},
          "translucent": {"type": "boolean"},
          "water": {"type": "boolean"}
        },
        "required": ["id"],
        "type": "object"
      },
      "maxItems": 512,
      "type": "array"
    },
    "meshes": {
      "items": {
        "additionalProperties": false,
        "properties": {
          "clip_fps": {"exclusiveMinimum": 0, "type": "number"},
          "default_clip": {"type": ["string", "integer", "null"]},
          "default_material_id": {"maximum": 511, "minimum": 0, "type": ["integer", "null"]},
          "ground_min_y": {"type": "boolean"},
          "id": {"minimum": 0, "type": "integer"},
          "import_embedded_materials": {"type": "boolean"},
          "loop": {"type": "boolean"},
          "mesh_index": {"minimum": -1, "type": "integer"},
          "name": {"type": "string"},
          "path": {"minLength": 1, "type": "string"},
          "phase": {"maximum": 1, "minimum": 0, "type": ["number", "null"]},
          "preset": {"enum": ["unit_cube", "box", "plane"], "type": "string"},
          "size": {"items": {"exclusiveMinimum": 0, "type": "number"}, "maxItems": 3, "minItems": 3, "type": "array"},
          "skin_index": {"minimum": 0, "type": "integer"},
          "skinned": {"type": "boolean"},
          "source": {"enum": ["glb", "procedural"], "type": "string"},
          "unit_scale": {"exclusiveMinimum": 0, "type": "number"},
          "uv_scale": {"exclusiveMinimum": 0, "type": "number"}
        },
        "required": ["id", "source"],
        "type": "object"
      },
      "type": "array"
    },
    "schema": {"const": "reify.scene_manifest/1"},
    "textures": {
      "items": {
        "additionalProperties": false,
        "properties": {
          "id": {"maximum": 16383, "minimum": 0, "type": "integer"},
          "name": {"type": "string"},
          "path": {"minLength": 1, "type": "string"},
          "srgb": {"type": "boolean"}
        },
        "required": ["id", "path"],
        "type": "object"
      },
      "maxItems": 16384,
      "type": "array"
    },
    "ui_causal": {
      "items": {
        "additionalProperties": false,
        "properties": {
          "cause_event_id": {"minimum": 0, "type": "integer"},
          "cause_tick": {"minimum": 0, "type": "integer"},
          "elem_id": {"minimum": 0, "type": "integer"},
          "entity_id": {"minimum": 0, "type": "integer"},
          "ui_cmd_index": {"minimum": 0, "type": "integer"}
        },
        "required": ["entity_id"],
        "type": "object"
      },
      "type": "array"
    },
    "ui_textures": {
      "items": {
        "additionalProperties": false,
        "properties": {
          "name": {"type": "string"},
          "path": {"minLength": 1, "type": "string"},
          "slot": {"maximum": 15, "minimum": 0, "type": "integer"}
        },
        "required": ["slot", "path"],
        "type": "object"
      },
      "maxItems": 16,
      "type": "array"
    }
  },
  "required": ["schema", "meshes"],
  "title": "reify.scene_manifest/1 Declarative Real Asset Binding Schema",
  "type": "object"
})JSON");

    schemas["why_missing.schema.json"] = Json::parse(R"JSON({
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "additionalProperties": false,
  "properties": {
    "asset_binding": {"enum": ["MANIFEST_VERIFIED", "SYNTHETIC_UNIT_CUBE_NO_MANIFEST", "NO_3D_DRAWS"], "type": "string"},
    "domain": {"enum": ["visual", "audio", "input"], "type": "string"},
    "metrics": {
      "additionalProperties": true,
      "properties": {
        "alpha_cutoff": {"type": "number"},
        "alpha_discarded_frags": {"minimum": 0, "type": "integer"},
        "angle_from_cam_fwd_deg": {"type": "number"},
        "axis_scales": {"items": {"type": "number"}, "maxItems": 3, "minItems": 3, "type": "array"},
        "back_facing_frags": {"minimum": 0, "type": "integer"},
        "bone_count": {"minimum": 0, "type": "integer"},
        "border_rgba8": {"minimum": 0, "type": "integer"},
        "cam_pos_m": {"items": {"type": "number"}, "maxItems": 3, "minItems": 3, "type": "array"},
        "clip_rect_px": {"items": {"type": "number"}, "maxItems": 4, "minItems": 4, "type": "array"},
        "depth_failed_frags": {"minimum": 0, "type": "integer"},
        "depth_passed_frags": {"minimum": 0, "type": "integer"},
        "det_3x3": {"type": "number"},
        "effective_alpha": {"type": "number"},
        "entity_present_in_sim": {"type": "boolean"},
        "failed_frustum_planes": {"items": {"enum": ["LEFT", "RIGHT", "TOP", "BOTTOM", "NEAR", "FAR"], "type": "string"}, "type": "array"},
        "fill_rgba8": {"minimum": 0, "type": "integer"},
        "front_facing_frags": {"minimum": 0, "type": "integer"},
        "gpu_probe_executed": {"type": "boolean"},
        "has_nan_inf": {"type": "boolean"},
        "image_id": {"minimum": 0, "type": "integer"},
        "in_frustum": {"type": "boolean"},
        "is_ui_target": {"type": "boolean"},
        "material_id": {"type": ["integer", "null"]},
        "max_global_meshlets": {"minimum": 0, "type": "integer"},
        "max_instances": {"minimum": 0, "type": "integer"},
        "max_ui_cmds": {"minimum": 0, "type": "integer"},
        "max_ui_textures": {"minimum": 0, "type": "integer"},
        "mesh_id": {"type": ["integer", "null"]},
        "mesh_index_count": {"minimum": 0, "type": "integer"},
        "meshlet_budget_used": {"minimum": 0, "type": "integer"},
        "meshlet_count": {"minimum": 0, "type": "integer"},
        "occluded_ratio": {"type": "number"},
        "projected_bbox_px": {"items": {"minimum": 0, "type": "integer"}, "maxItems": 4, "minItems": 4, "type": "array"},
        "rasterized_frags": {"minimum": 0, "type": "integer"},
        "rect_px": {"items": {"type": "number"}, "maxItems": 4, "minItems": 4, "type": "array"},
        "registered_material_count": {"minimum": 0, "type": "integer"},
        "registered_mesh_count": {"minimum": 0, "type": "integer"},
        "signed_distance_m": {"type": "number"},
        "sim_pos_m": {"items": {"type": "number"}, "maxItems": 3, "minItems": 3, "type": "array"},
        "skin_pose_offset": {"type": ["integer", "null"]},
        "submitted_bones": {"minimum": 0, "type": "integer"},
        "submitted_draws": {"minimum": 0, "type": "integer"},
        "submitted_index": {"minimum": 0, "type": "integer"},
        "surviving_alpha_frags": {"minimum": 0, "type": "integer"},
        "t2_cull_flags": {"items": {"enum": ["FRUSTUM", "CONE", "HIZ_P1", "HIZ_FINAL", "EMITTED"], "type": "string"}, "type": "array"},
        "ui_slot_uploaded": {"type": "boolean"},
        "viewport_px": {"items": {"minimum": 0, "type": "integer"}, "maxItems": 2, "minItems": 2, "type": "array"},
        "world_pos_m": {"items": {"type": "number"}, "maxItems": 3, "minItems": 3, "type": "array"}
      },
      "type": "object"
    },
    "occluders": {
      "items": {
        "additionalProperties": false,
        "properties": {
          "draw_index": {"minimum": 0, "type": "integer"},
          "entity_id": {"minimum": 0, "type": "integer"},
          "mean_depth_gap_m": {"type": "number"},
          "mesh_id": {"type": ["integer", "null"]},
          "occluded_frags": {"minimum": 0, "type": "integer"},
          "occluder_entity_id": {"minimum": 0, "type": "integer"},
          "share": {"maximum": 1, "minimum": 0, "type": "number"}
        },
        "required": ["occluder_entity_id", "entity_id", "draw_index", "occluded_frags", "share", "mean_depth_gap_m"],
        "type": "object"
      },
      "maxItems": 4,
      "type": "array"
    },
    "query": {
      "additionalProperties": false,
      "properties": {
        "id": {"minimum": 0, "type": "integer"},
        "kind": {"enum": ["entity", "draw", "ui"], "type": "string"},
        "raw_spec": {"type": "string"}
      },
      "required": ["kind", "id", "raw_spec"],
      "type": "object"
    },
    "reason": {"type": "string"},
    "resolved": {
      "additionalProperties": false,
      "properties": {
        "draw_index": {"type": ["integer", "null"]},
        "entity_id": {"minimum": 0, "type": "integer"},
        "ui_index": {"type": ["integer", "null"]}
      },
      "required": ["entity_id", "draw_index", "ui_index"],
      "type": "object"
    },
    "schema": {"const": "reify.why_missing/1"},
    "stage": {"type": "string"},
    "summary": {"type": "string"},
    "tick": {"minimum": 0, "type": "integer"},
    "tier": {"enum": ["T1", "T2", "T3"], "type": "string"},
    "visible": {"type": "boolean"},
    "visible_pixels": {"minimum": 0, "type": "integer"}
  },
  "required": [
    "schema",
    "domain",
    "tier",
    "tick",
    "visible",
    "visible_pixels",
    "stage",
    "reason",
    "summary",
    "query",
    "resolved",
    "metrics",
    "occluders"
  ],
  "title": "reify.why_missing/1 Reverse Causal Missing/Non-Visibility Diagnostic Schema",
  "type": "object"
})JSON");

    schemas["fork_patch.schema.json"] = Json::parse(R"JSON({
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "reify.fork_patch/1 Parallel Mid-Tick Surgical Diff Schema",
  "type": "object",
  "required": [
    "protocol",
    "ok",
    "visual_quality",
    "mode",
    "identical",
    "fork_from_tick",
    "window_ticks",
    "render_tick",
    "diff",
    "pixel_diff_bbox",
    "mae_rgb8",
    "changed_object_id_pixels",
    "changed_depth_pixels",
    "timing_ms"
  ],
  "properties": {
    "protocol": {"const": "reify.fork_patch/1"},
    "ok": {"type": "boolean"},
    "visual_quality": {"const": "not_measured"},
    "mode": {"enum": ["so_pair", "cpp_patch", "shader_patch"], "type": "string"},
    "identical": {"type": "boolean"},
    "fork_from_tick": {"minimum": 0, "type": "integer"},
    "window_ticks": {"minimum": 0, "type": "integer"},
    "render_tick": {"minimum": 0, "type": "integer"},
    "snapshot_format": {"type": "string"},
    "before_plugin": {"type": "string"},
    "after_plugin": {"type": "string"},
    "staged_before": {"type": "string"},
    "staged_after": {"type": "string"},
    "render_source": {"type": "string"},
    "asset_binding": {"type": "string"},
    "diff": {"type": "object"},
    "pixel_diff_bbox": {
      "type": ["object", "null"],
      "properties": {
        "has_diff": {"type": "boolean"},
        "x": {"minimum": 0, "type": "integer"},
        "y": {"minimum": 0, "type": "integer"},
        "w": {"minimum": 0, "type": "integer"},
        "h": {"minimum": 0, "type": "integer"},
        "changed_pixels": {"minimum": 0, "type": "integer"},
        "total_pixels": {"minimum": 0, "type": "integer"},
        "max_abs_diff": {"minimum": 0, "type": "integer"},
        "width": {"minimum": 0, "type": "integer"},
        "height": {"minimum": 0, "type": "integer"}
      }
    },
    "mae_rgb8": {"minimum": 0, "type": "number"},
    "psnr_db": {"type": "number"},
    "changed_object_id_pixels": {"minimum": 0, "type": "integer"},
    "changed_depth_pixels": {"minimum": 0, "type": "integer"},
    "color_only_changed_pixels": {"minimum": 0, "type": "integer"},
    "sheet_path": {"type": ["string", "null"]},
    "sheet_sha256": {"type": ["string", "null"]},
    "sheet_width": {"minimum": 0, "type": "integer"},
    "sheet_height": {"minimum": 0, "type": "integer"},
    "shader_hot_swap": {
      "type": ["object", "null"],
      "properties": {
        "ok": {"type": "boolean"},
        "rolled_back": {"type": "boolean"},
        "slot": {"type": "string"},
        "cache_hit": {"type": "boolean"},
        "compile_ms": {"type": "number"},
        "pso_create_ms": {"type": "number"},
        "total_ms": {"type": "number"},
        "pending_retired_psos": {"minimum": 0, "type": "integer"},
        "source_sha256": {"type": "string"},
        "error_message": {"type": "string"}
      }
    },
    "timing_ms": {
      "type": "object",
      "required": ["build_ms", "fork_step_ms", "render_ms", "sheet_ms", "total_ms"],
      "properties": {
        "build_ms": {"minimum": 0, "type": "number"},
        "fork_step_ms": {"minimum": 0, "type": "number"},
        "render_ms": {"minimum": 0, "type": "number"},
        "sheet_ms": {"minimum": 0, "type": "number"},
        "total_ms": {"minimum": 0, "type": "number"}
      }
    }
  }
})JSON");

    // 11. scan.schema.json (reify.scan/1 — 2-Tier Temporal Physical Anomaly Radar, 0% value judgment)
    schemas["scan.schema.json"] = Json::parse(R"JSON({
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "additionalProperties": false,
  "properties": {
    "anomalies": {
      "items": {
        "additionalProperties": false,
        "properties": {
          "channel": {
            "enum": [
              "kinematics_snap",
              "camera_snap",
              "ui_layout_anomaly",
              "frame_time_spike",
              "audio_pcm_anomaly",
              "z_fighting",
              "skin_vertex_explosion",
              "render_nan_or_flicker"
            ],
            "type": "string"
          },
          "channel_lr": {
            "enum": [
              "L",
              "R",
              "LR"
            ],
            "type": "string"
          },
          "delta": {
            "type": "number"
          },
          "delta_angle_deg": {
            "type": "number"
          },
          "delta_deg": {
            "type": "number"
          },
          "delta_eye_m": {
            "type": "number"
          },
          "delta_fov": {
            "type": "number"
          },
          "delta_m": {
            "type": "number"
          },
          "depth_gap_mm": {
            "minimum": 0,
            "type": "number"
          },
          "duration_ms": {
            "minimum": 0,
            "type": "number"
          },
          "entity_b": {
            "minimum": 0,
            "type": "integer"
          },
          "entity_id": {
            "minimum": 0,
            "type": "integer"
          },
          "local_rms": {
            "minimum": 0,
            "type": "number"
          },
          "lr_corr": {
            "type": "number"
          },
          "luma_delta": {
            "minimum": 0,
            "type": "number"
          },
          "mesh_id": {
            "minimum": 0,
            "type": "integer"
          },
          "nan_inf_count": {
            "minimum": 0,
            "type": "integer"
          },
          "nan_verts": {
            "minimum": 0,
            "type": "integer"
          },
          "osc_pixels": {
            "minimum": 0,
            "type": "integer"
          },
          "overlap_px2": {
            "minimum": 0,
            "type": "number"
          },
          "p50_ms": {
            "minimum": 0,
            "type": "number"
          },
          "pass_name": {
            "type": "string"
          },
          "pixel_bbox": {
            "items": {
              "minimum": 0,
              "type": "integer"
            },
            "maxItems": 4,
            "minItems": 4,
            "type": "array"
          },
          "sample_index": {
            "minimum": 0,
            "type": "integer"
          },
          "severity_score": {
            "minimum": 0,
            "type": "number"
          },
          "stretch_ratio": {
            "minimum": 0,
            "type": "number"
          },
          "sub_kind": {
            "minLength": 1,
            "type": "string"
          },
          "tick": {
            "minimum": 0,
            "type": "integer"
          },
          "worst_vertex_idx": {
            "minimum": 0,
            "type": "integer"
          },
          "z_mad": {
            "type": "number"
          }
        },
        "required": [
          "channel",
          "sub_kind",
          "tick",
          "severity_score"
        ],
        "type": "object"
      },
      "type": "array"
    },
    "anomalies_returned": {
      "minimum": 0,
      "type": "integer"
    },
    "asset_binding": {
      "enum": [
        "MANIFEST_VERIFIED",
        "SYNTHETIC_UNIT_CUBE_NO_MANIFEST",
        "CPU_ONLY_NO_GPU"
      ],
      "type": "string"
    },
    "audio_samples_scanned": {
      "minimum": 0,
      "type": "integer"
    },
    "channel_counts": {
      "additionalProperties": {
        "minimum": 0,
        "type": "integer"
      },
      "type": "object"
    },
    "error_message": {
      "type": "string"
    },
    "game_id": {
      "type": "string"
    },
    "gpu_bursts_executed": {
      "minimum": 0,
      "type": "integer"
    },
    "gpu_device_name": {
      "type": "string"
    },
    "gpu_enabled": {
      "type": "boolean"
    },
    "mode": {
      "const": "physical_anomaly_radar"
    },
    "ok": {
      "type": "boolean"
    },
    "protocol": {
      "const": "reify.scan/1"
    },
    "sample_hz": {
      "minimum": 0,
      "type": "integer"
    },
    "sheet": {
      "additionalProperties": false,
      "properties": {
        "height": {
          "minimum": 0,
          "type": "integer"
        },
        "path": {
          "type": "string"
        },
        "sha256": {
          "pattern": "^[0-9a-f]{64}$",
          "type": "string"
        },
        "width": {
          "minimum": 0,
          "type": "integer"
        }
      },
      "required": [
        "path",
        "sha256",
        "width",
        "height"
      ],
      "type": "object"
    },
    "tick_hz": {
      "minimum": 0,
      "type": "integer"
    },
    "ticks_scanned": {
      "minimum": 0,
      "type": "integer"
    },
    "timing": {
      "additionalProperties": false,
      "properties": {
        "tier_a_elapsed_ms": {
          "minimum": 0,
          "type": "number"
        },
        "tier_a_ticks_per_sec": {
          "minimum": 0,
          "type": "number"
        },
        "tier_b_elapsed_ms": {
          "minimum": 0,
          "type": "number"
        },
        "total_elapsed_ms": {
          "minimum": 0,
          "type": "number"
        }
      },
      "required": [
        "tier_a_elapsed_ms",
        "tier_a_ticks_per_sec",
        "tier_b_elapsed_ms",
        "total_elapsed_ms"
      ],
      "type": "object"
    },
    "top_k": {
      "minimum": 1,
      "type": "integer"
    },
    "total_anomalies_raw": {
      "minimum": 0,
      "type": "integer"
    },
    "visual_quality": {
      "const": "not_measured"
    },
    "vulkan_validation_errors": {
      "minimum": 0,
      "type": "integer"
    },
    "vulkan_validation_warnings": {
      "minimum": 0,
      "type": "integer"
    }
  },
  "required": [
    "protocol",
    "mode",
    "visual_quality",
    "ok",
    "game_id",
    "ticks_scanned",
    "total_anomalies_raw",
    "anomalies_returned",
    "channel_counts",
    "anomalies",
    "timing"
  ],
  "title": "Reify Temporal Physical Anomaly Radar (reify.scan/1)",
  "type": "object"
})JSON");

    // 12. explore.schema.json (reify.explore/1 — CoW+Merkle State-Space BFS Reachability & Softlock Verifier)
    schemas["explore.schema.json"] = Json::parse(R"JSON({
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "additionalProperties": false,
  "properties": {
    "aggregate_frontier_hash": {
      "pattern": "^0x[0-9a-f]{16}$",
      "type": "string"
    },
    "cow_peak_active_snapshots": {
      "minimum": 0,
      "type": "integer"
    },
    "cow_total_allocated_bytes": {
      "minimum": 0,
      "type": "integer"
    },
    "dedup_mode": {
      "enum": [
        "cow_merkle",
        "entity_quantized",
        "summary_hash64"
      ],
      "type": "string"
    },
    "duplicates_pruned": {
      "minimum": 0,
      "type": "integer"
    },
    "elapsed_ms": {
      "minimum": 0,
      "type": "number"
    },
    "error_message": {
      "type": "string"
    },
    "exhausted_state_space": {
      "type": "boolean"
    },
    "findings": {
      "items": {
        "additionalProperties": false,
        "properties": {
          "action_path": {
            "items": {
              "minimum": 0,
              "type": "integer"
            },
            "type": "array"
          },
          "depth": {
            "minimum": 0,
            "type": "integer"
          },
          "detail": {
            "type": "string"
          },
          "exec_state": {
            "minimum": 0,
            "type": "integer"
          },
          "kind": {
            "enum": [
              "INVARIANT_VIOLATION",
              "SOFTLOCK_DEAD_END",
              "TARGET_REACHABILITY"
            ],
            "type": "string"
          },
          "merkle_root_64": {
            "pattern": "^0x[0-9a-f]{16}$",
            "type": "string"
          },
          "node_id": {
            "minimum": 0,
            "type": "integer"
          },
          "outcome_id": {
            "minimum": 0,
            "type": "integer"
          },
          "state_hash_64": {
            "pattern": "^0x[0-9a-f]{16}$",
            "type": "string"
          },
          "tape_path": {
            "type": "string"
          },
          "tape_sha256": {
            "pattern": "^[0-9a-f]{64}$",
            "type": "string"
          },
          "trap_component_size": {
            "minimum": 0,
            "type": "integer"
          }
        },
        "required": [
          "kind",
          "depth",
          "node_id",
          "state_hash_64",
          "merkle_root_64",
          "action_path",
          "tape_sha256"
        ],
        "type": "object"
      },
      "type": "array"
    },
    "found_invariant_violation": {
      "type": "boolean"
    },
    "found_softlock": {
      "type": "boolean"
    },
    "found_target": {
      "type": "boolean"
    },
    "game_id": {
      "type": "string"
    },
    "hit_state_limit": {
      "type": "boolean"
    },
    "levels": {
      "items": {
        "additionalProperties": false,
        "properties": {
          "depth": {
            "minimum": 0,
            "type": "integer"
          },
          "frontier_size": {
            "minimum": 0,
            "type": "integer"
          },
          "level_frontier_hash": {
            "pattern": "^0x[0-9a-f]{16}$",
            "type": "string"
          },
          "new_unique_states": {
            "minimum": 0,
            "type": "integer"
          },
          "pruned_duplicates": {
            "minimum": 0,
            "type": "integer"
          },
          "transitions_evaluated": {
            "minimum": 0,
            "type": "integer"
          }
        },
        "required": [
          "depth",
          "frontier_size",
          "transitions_evaluated",
          "new_unique_states",
          "pruned_duplicates",
          "level_frontier_hash"
        ],
        "type": "object"
      },
      "type": "array"
    },
    "max_depth_reached": {
      "minimum": 0,
      "type": "integer"
    },
    "mode": {
      "const": "state_space_bfs_dedup"
    },
    "num_threads": {
      "minimum": 1,
      "type": "integer"
    },
    "ok": {
      "type": "boolean"
    },
    "protocol": {
      "const": "reify.explore/1"
    },
    "states_per_sec": {
      "minimum": 0,
      "type": "number"
    },
    "total_transitions": {
      "minimum": 0,
      "type": "integer"
    },
    "unique_states_visited": {
      "minimum": 0,
      "type": "integer"
    },
    "visual_quality": {
      "const": "not_measured"
    }
  },
  "required": [
    "protocol",
    "mode",
    "visual_quality",
    "ok",
    "game_id",
    "dedup_mode",
    "num_threads",
    "unique_states_visited",
    "total_transitions",
    "duplicates_pruned",
    "aggregate_frontier_hash",
    "findings",
    "levels"
  ],
  "title": "Reify State-Space BFS Explorer (reify.explore/1)",
  "type": "object"
})JSON");

    // 13. sweep.schema.json (reify.sweep/1 — Single-Pass Parallel Candidate Variant Explorer)
    schemas["sweep.schema.json"] = Json::parse(R"JSON({
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "reify.sweep/1 Single-Pass Parallel Candidate Variant Explorer Schema",
  "type": "object",
  "required": [
    "schema",
    "protocol",
    "ok",
    "visual_quality",
    "tier",
    "path",
    "asset_binding",
    "atlas_width",
    "atlas_height",
    "cols",
    "rows",
    "tile_width",
    "tile_height",
    "candidate_count",
    "total_nan_inf",
    "sheet_png",
    "sheet_png_sha256",
    "atlas_pure_sha256",
    "atlas_labeled_sha256",
    "tiles"
  ],
  "properties": {
    "schema": {"const": "reify.sweep/1"},
    "protocol": {"const": "reify.sweep/1"},
    "ok": {"type": "boolean"},
    "visual_quality": {"const": "not_measured"},
    "tier": {"enum": ["T1", "T2", "T3"], "type": "string"},
    "path": {"enum": ["fast", "full"], "type": "string"},
    "asset_binding": {"type": "string"},
    "atlas_width": {"minimum": 8, "type": "integer"},
    "atlas_height": {"minimum": 8, "type": "integer"},
    "cols": {"minimum": 1, "type": "integer"},
    "rows": {"minimum": 1, "type": "integer"},
    "tile_width": {"minimum": 8, "type": "integer"},
    "tile_height": {"minimum": 8, "type": "integer"},
    "candidate_count": {"minimum": 1, "maximum": 64, "type": "integer"},
    "total_nan_inf": {"minimum": 0, "type": "integer"},
    "sheet_png": {"type": "string"},
    "sheet_png_sha256": {"type": "string", "minLength": 64, "maxLength": 64},
    "atlas_pure_sha256": {"type": "string", "minLength": 64, "maxLength": 64},
    "atlas_labeled_sha256": {"type": "string", "minLength": 64, "maxLength": 64},
    "tiles": {
      "type": "array",
      "minItems": 1,
      "items": {
        "type": "object",
        "required": [
          "index",
          "id",
          "col",
          "row",
          "tile_x",
          "tile_y",
          "tile_w",
          "tile_h",
          "params",
          "mean_luma",
          "p05_luma",
          "p50_luma",
          "p95_luma",
          "clipped_white_pct",
          "crushed_black_pct",
          "dynamic_range_stops",
          "shadow_coverage_pct",
          "silhouette_fill_pct",
          "nan_inf_count",
          "total_pixels",
          "fg_pixels",
          "tile_sha256",
          "labeled_tile_sha256"
        ],
        "properties": {
          "index": {"minimum": 0, "maximum": 63, "type": "integer"},
          "id": {"type": "string"},
          "col": {"minimum": 0, "type": "integer"},
          "row": {"minimum": 0, "type": "integer"},
          "tile_x": {"minimum": 0, "type": "integer"},
          "tile_y": {"minimum": 0, "type": "integer"},
          "tile_w": {"minimum": 1, "type": "integer"},
          "tile_h": {"minimum": 1, "type": "integer"},
          "params": {"type": "object"},
          "mean_luma": {"minimum": 0, "maximum": 1, "type": "number"},
          "p05_luma": {"minimum": 0, "maximum": 1, "type": "number"},
          "p50_luma": {"minimum": 0, "maximum": 1, "type": "number"},
          "p95_luma": {"minimum": 0, "maximum": 1, "type": "number"},
          "clipped_white_pct": {"minimum": 0, "maximum": 100, "type": "number"},
          "crushed_black_pct": {"minimum": 0, "maximum": 100, "type": "number"},
          "dynamic_range_stops": {"minimum": 0, "type": "number"},
          "shadow_coverage_pct": {"minimum": 0, "maximum": 100, "type": "number"},
          "silhouette_fill_pct": {"minimum": 0, "maximum": 100, "type": "number"},
          "nan_inf_count": {"minimum": 0, "type": "integer"},
          "total_pixels": {"minimum": 1, "type": "integer"},
          "fg_pixels": {"minimum": 0, "type": "integer"},
          "tile_sha256": {"type": "string", "minLength": 64, "maxLength": 64},
          "labeled_tile_sha256": {"type": "string", "minLength": 64, "maxLength": 64}
        }
      }
    }
  }
})JSON");

    return schemas;
}

bool isRegisteredGateName(const std::string& name) noexcept {
    return name == "G1" || name == "G2" || name == "G3" ||
           name == "G4" || name == "G5" || name == "G6" ||
           name == "G_SAVE_MIGRATE";
}

bool looksLikeGateName(const std::string& name) noexcept {
    if (name.size() < 2u || name[0] != 'G') return false;
    const unsigned char c1 = static_cast<unsigned char>(name[1]);
    if (!(std::isdigit(c1) || c1 == '_')) return false;
    for (size_t i = 2u; i < name.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(name[i]);
        if (!(std::isalnum(c) || c == '_')) return false;
    }
    return true;
}

Json SchemaValidationResult::toJson() const {
    Json out = Json::object();
    out["ok"] = ok;
    out["valid"] = ok;
    out["status"] = ok ? "pass" : "reject";
    out["schema"] = schema_name;
    out["violation_count"] = static_cast<int64_t>(issues.size());
    if (!error_code.empty()) {
        out["error_code"] = error_code;
    }
    Json arr = Json::array();
    for (const auto& is : issues) {
        Json item = Json::object();
        item["error_code"] = is.error_code;
        item["path"] = is.path.empty() ? "/" : is.path;
        item["rule"] = is.rule;
        item["message"] = is.message;
        item["observed"] = is.observed;
        item["expected"] = is.expected;
        arr.push(std::move(item));
    }
    out["issues"] = std::move(arr);
    return out;
}

namespace {

int compareJsonNumbers(const Json& a, const Json& b, bool& comparable) {
    comparable = true;
    if (a.isInt() && b.isInt()) {
        if (a.isUInt() && b.isUInt()) {
            const uint64_t av = a.asU64();
            const uint64_t bv = b.asU64();
            return (av < bv) ? -1 : ((av > bv) ? 1 : 0);
        }
        if (a.isUInt()) return 1;  // a > INT64_MAX >= b
        if (b.isUInt()) return -1; // a <= INT64_MAX < b
        const int64_t av = a.asInt();
        const int64_t bv = b.asInt();
        return (av < bv) ? -1 : ((av > bv) ? 1 : 0);
    }
    const double av = a.asDouble();
    const double bv = b.asDouble();
    if (!std::isfinite(av) || !std::isfinite(bv)) {
        comparable = false;
        return 0;
    }
    const long double la = a.isUInt() ? static_cast<long double>(a.asU64())
                         : (a.isInt() ? static_cast<long double>(a.asInt()) : static_cast<long double>(av));
    const long double lb = b.isUInt() ? static_cast<long double>(b.asU64())
                         : (b.isInt() ? static_cast<long double>(b.asInt()) : static_cast<long double>(bv));
    return (la < lb) ? -1 : ((la > lb) ? 1 : 0);
}

int64_t countUtf8CodePoints(const std::string& s) {
    int64_t count = 0;
    const size_t n = s.size();
    for (size_t i = 0; i < n; ) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80u) i += 1u;
        else if ((c & 0xE0u) == 0xC0u && i + 1u < n) i += 2u;
        else if ((c & 0xF0u) == 0xE0u && i + 2u < n) i += 3u;
        else if ((c & 0xF8u) == 0xF0u && i + 3u < n) i += 4u;
        else i += 1u;
        ++count;
    }
    return count;
}

bool jsonDeepEqual(const Json& a, const Json& b) {
    if (a.isNull() && b.isNull()) return true;
    if (a.isBool() && b.isBool()) return a.asBool() == b.asBool();
    if (a.isNumber() && b.isNumber()) {
        bool comp = false;
        const int cmp = compareJsonNumbers(a, b, comp);
        return comp && cmp == 0;
    }
    if (a.isString() && b.isString()) return a.asString() == b.asString();
    if (a.isArray() && b.isArray()) {
        const auto& aa = a.asArray();
        const auto& ba = b.asArray();
        if (aa.size() != ba.size()) return false;
        for (size_t i = 0; i < aa.size(); ++i) {
            if (!jsonDeepEqual(aa[i], ba[i])) return false;
        }
        return true;
    }
    if (a.isObject() && b.isObject()) {
        const auto& ao = a.asObject();
        const auto& bo = b.asObject();
        if (ao.size() != bo.size()) return false;
        for (const auto& [k, v] : ao) {
            auto it = bo.find(k);
            if (it == bo.end() || !jsonDeepEqual(v, it->second)) return false;
        }
        return true;
    }
    return false;
}

bool jsonMatchesSingleType(const Json& v, const std::string& t) {
    if (t == "null")    return v.isNull();
    if (t == "boolean") return v.isBool();
    if (t == "integer") return v.isInt();
    if (t == "number")  return v.isNumber() && std::isfinite(v.asDouble());
    if (t == "string")  return v.isString();
    if (t == "array")   return v.isArray();
    if (t == "object")  return v.isObject();
    return false;
}

std::string jsonTypeName(const Json& v) {
    if (v.isNull())   return "null";
    if (v.isBool())   return "boolean";
    if (v.isInt())    return "integer";
    if (v.isNumber()) return "number";
    if (v.isString()) return "string";
    if (v.isArray())  return "array";
    if (v.isObject()) return "object";
    return "unknown";
}

bool matchPatternFast(const std::string& s, const std::string& pat) {
    if (pat == "^[0-9a-f]{64}$") {
        if (s.size() != 64u) return false;
        for (char c : s) {
            if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
        }
        return true;
    }
    if (pat == "^0x[0-9a-f]{16}$") {
        if (s.size() != 18u || s[0] != '0' || s[1] != 'x') return false;
        for (size_t i = 2u; i < 18u; ++i) {
            const char c = s[i];
            if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
        }
        return true;
    }
    try {
        return std::regex_search(s, std::regex(pat));
    } catch (...) {
        return false;
    }
}

const Json* resolveLocalRef(const Json& root_schema, const std::string& ref) {
    static constexpr const char* kDefsPrefix = "#/$defs/";
    if (ref.rfind(kDefsPrefix, 0) != 0) return nullptr;
    const std::string key = ref.substr(std::strlen(kDefsPrefix));
    if (!root_schema.isObject() || !root_schema.has("$defs") || !root_schema.at("$defs").isObject()) {
        return nullptr;
    }
    const Json& defs = root_schema.at("$defs");
    if (!defs.has(key)) return nullptr;
    return &defs.at(key);
}

void validateNode(const Json& doc,
                  const Json& schema,
                  const Json& root_schema,
                  const std::string& schema_name,
                  const std::string& path,
                  std::vector<SchemaValidationIssue>& out_issues) {
    if (!schema.isObject()) return;

    if (schema.has("$ref") && schema.at("$ref").isString()) {
        const Json* target = resolveLocalRef(root_schema, schema.at("$ref").asString());
        if (!target) {
            out_issues.push_back(SchemaValidationIssue{
                "SCHEMA_VIOLATION", path, "$ref",
                "Unresolved schema $ref: " + schema.at("$ref").asString(),
                schema.at("$ref"), "valid local #/$defs ref"});
            return;
        }
        validateNode(doc, *target, root_schema, schema_name, path, out_issues);
        return;
    }

    // 1. type
    if (schema.has("type")) {
        const Json& tj = schema.at("type");
        bool type_ok = false;
        if (tj.isString()) {
            type_ok = jsonMatchesSingleType(doc, tj.asString());
        } else if (tj.isArray()) {
            for (const auto& item : tj.asArray()) {
                if (item.isString() && jsonMatchesSingleType(doc, item.asString())) {
                    type_ok = true;
                    break;
                }
            }
        }
        if (!type_ok) {
            out_issues.push_back(SchemaValidationIssue{
                "SCHEMA_VIOLATION", path, "type",
                "Type mismatch at '" + (path.empty() ? std::string("/") : path) + "': got " + jsonTypeName(doc),
                jsonTypeName(doc), tj});
            return; // Further type-specific checks would only produce cascading noise
        }
    }

    // 2. const
    if (schema.has("const")) {
        if (!jsonDeepEqual(doc, schema.at("const"))) {
            out_issues.push_back(SchemaValidationIssue{
                "SCHEMA_VIOLATION", path, "const",
                "Value at '" + (path.empty() ? std::string("/") : path) + "' does not match required const",
                doc, schema.at("const")});
        }
    }

    // 3. enum
    if (schema.has("enum") && schema.at("enum").isArray()) {
        bool matched = false;
        for (const auto& opt : schema.at("enum").asArray()) {
            if (jsonDeepEqual(doc, opt)) {
                matched = true;
                break;
            }
        }
        if (!matched) {
            out_issues.push_back(SchemaValidationIssue{
                "SCHEMA_VIOLATION", path, "enum",
                "Value at '" + (path.empty() ? std::string("/") : path) + "' is not in allowed enum",
                doc, schema.at("enum")});
        }
    }

    // 4. string keywords (Unicode code points per JSON Schema, plus ABI byte-length guard for game_id)
    if (doc.isString()) {
        const std::string& s = doc.asString();
        const int64_t cp_len = countUtf8CodePoints(s);
        const bool is_abi_game_id = (path == "/game_id");
        if (schema.has("minLength") && schema.at("minLength").isInt()) {
            const int64_t min_len = schema.at("minLength").asInt();
            if (cp_len < min_len) {
                out_issues.push_back(SchemaValidationIssue{
                    "SCHEMA_VIOLATION", path, "minLength",
                    "String at '" + path + "' length " + std::to_string(cp_len) + " < minLength " + std::to_string(min_len),
                    cp_len, min_len});
            }
        }
        if (schema.has("maxLength") && schema.at("maxLength").isInt()) {
            const int64_t max_len = schema.at("maxLength").asInt();
            const int64_t eff_len = is_abi_game_id ? static_cast<int64_t>(s.size()) : cp_len;
            if (eff_len > max_len) {
                out_issues.push_back(SchemaValidationIssue{
                    "SCHEMA_VIOLATION", path, "maxLength",
                    "String at '" + path + "' length " + std::to_string(eff_len) + " > maxLength " + std::to_string(max_len),
                    eff_len, max_len});
            }
        }
        if (schema.has("pattern") && schema.at("pattern").isString()) {
            const std::string& pat = schema.at("pattern").asString();
            if (!matchPatternFast(s, pat)) {
                out_issues.push_back(SchemaValidationIssue{
                    "SCHEMA_VIOLATION", path, "pattern",
                    "String at '" + path + "' does not match pattern " + pat,
                    s, pat});
            }
        }
    }

    // 5. numeric keywords (exact int64/uint64 comparison when both doc and bound are integers)
    if (doc.isNumber()) {
        if (schema.has("minimum") && schema.at("minimum").isNumber()) {
            bool comp = false;
            const int cmp = compareJsonNumbers(doc, schema.at("minimum"), comp);
            if (!comp || cmp < 0) {
                out_issues.push_back(SchemaValidationIssue{
                    "SCHEMA_VIOLATION", path, "minimum",
                    "Number at '" + path + "' is below minimum",
                    doc, schema.at("minimum")});
            }
        }
        if (schema.has("exclusiveMinimum") && schema.at("exclusiveMinimum").isNumber()) {
            bool comp = false;
            const int cmp = compareJsonNumbers(doc, schema.at("exclusiveMinimum"), comp);
            if (!comp || cmp <= 0) {
                out_issues.push_back(SchemaValidationIssue{
                    "SCHEMA_VIOLATION", path, "exclusiveMinimum",
                    "Number at '" + path + "' must be strictly greater than exclusiveMinimum",
                    doc, schema.at("exclusiveMinimum")});
            }
        }
        if (schema.has("maximum") && schema.at("maximum").isNumber()) {
            bool comp = false;
            const int cmp = compareJsonNumbers(doc, schema.at("maximum"), comp);
            if (!comp || cmp > 0) {
                out_issues.push_back(SchemaValidationIssue{
                    "SCHEMA_VIOLATION", path, "maximum",
                    "Number at '" + path + "' exceeds maximum",
                    doc, schema.at("maximum")});
            }
        }
        if (schema.has("exclusiveMaximum") && schema.at("exclusiveMaximum").isNumber()) {
            bool comp = false;
            const int cmp = compareJsonNumbers(doc, schema.at("exclusiveMaximum"), comp);
            if (!comp || cmp >= 0) {
                out_issues.push_back(SchemaValidationIssue{
                    "SCHEMA_VIOLATION", path, "exclusiveMaximum",
                    "Number at '" + path + "' must be strictly less than exclusiveMaximum",
                    doc, schema.at("exclusiveMaximum")});
            }
        }
    }

    // 6. array keywords
    if (doc.isArray()) {
        const auto& arr = doc.asArray();
        if (schema.has("minItems") && schema.at("minItems").isInt()) {
            const int64_t lo = schema.at("minItems").asInt();
            if (static_cast<int64_t>(arr.size()) < lo) {
                out_issues.push_back(SchemaValidationIssue{
                    "SCHEMA_VIOLATION", path, "minItems",
                    "Array at '" + path + "' has " + std::to_string(arr.size()) + " items < minItems " + std::to_string(lo),
                    static_cast<int64_t>(arr.size()), lo});
            }
        }
        if (schema.has("maxItems") && schema.at("maxItems").isInt()) {
            const int64_t hi = schema.at("maxItems").asInt();
            if (static_cast<int64_t>(arr.size()) > hi) {
                out_issues.push_back(SchemaValidationIssue{
                    "SCHEMA_VIOLATION", path, "maxItems",
                    "Array at '" + path + "' has " + std::to_string(arr.size()) + " items > maxItems " + std::to_string(hi),
                    static_cast<int64_t>(arr.size()), hi});
            }
        }
        if (schema.has("items") && schema.at("items").isObject()) {
            const Json& item_schema = schema.at("items");
            for (size_t i = 0; i < arr.size(); ++i) {
                validateNode(arr[i], item_schema, root_schema, schema_name,
                             path + "/" + std::to_string(i), out_issues);
            }
        }
        if (schema.has("contains") && schema.at("contains").isObject()) {
            const Json& contains_schema = schema.at("contains");
            bool any_match = false;
            for (size_t i = 0; i < arr.size(); ++i) {
                std::vector<SchemaValidationIssue> item_issues;
                validateNode(arr[i], contains_schema, root_schema, schema_name,
                             path + "/" + std::to_string(i), item_issues);
                if (item_issues.empty()) {
                    any_match = true;
                    break;
                }
            }
            if (!any_match) {
                out_issues.push_back(SchemaValidationIssue{
                    "SCHEMA_VIOLATION", path, "contains",
                    "Array at '" + path + "' does not contain a matching item",
                    doc, contains_schema});
            }
        }
    }

    // 7. object keywords
    if (doc.isObject()) {
        const auto& obj = doc.asObject();
        if (schema.has("required") && schema.at("required").isArray()) {
            for (const auto& req_k : schema.at("required").asArray()) {
                if (!req_k.isString()) continue;
                const std::string& rk = req_k.asString();
                if (obj.count(rk) == 0u) {
                    out_issues.push_back(SchemaValidationIssue{
                        "SCHEMA_VIOLATION", path + "/" + rk, "required",
                        "Missing required property '" + rk + "' at '" + (path.empty() ? std::string("/") : path) + "'",
                        Json(nullptr), rk});
                }
            }
        }

        const bool has_props = schema.has("properties") && schema.at("properties").isObject();
        const bool has_addl  = schema.has("additionalProperties");
        for (const auto& [k, v] : obj) {
            const std::string child_path = path + "/" + k;
            if (has_props && schema.at("properties").has(k)) {
                validateNode(v, schema.at("properties").at(k), root_schema, schema_name, child_path, out_issues);
            } else if (has_addl) {
                const Json& ap = schema.at("additionalProperties");
                if (ap.isBool() && !ap.asBool()) {
                    const bool is_unknown_gate =
                        (schema_name == "policy.schema.json" && path.empty() &&
                         looksLikeGateName(k) && !isRegisteredGateName(k));
                    out_issues.push_back(SchemaValidationIssue{
                        is_unknown_gate ? "UNKNOWN_GATE" : "SCHEMA_VIOLATION",
                        child_path,
                        is_unknown_gate ? "unknown_gate" : "additionalProperties",
                        is_unknown_gate
                            ? ("Unregistered gate name '" + k + "' in policy")
                            : ("Additional property '" + k + "' is not allowed at '" + (path.empty() ? std::string("/") : path) + "'"),
                        k,
                        is_unknown_gate ? Json("registered gate ID (G1..G6, G_SAVE_MIGRATE)") : Json("additionalProperties=false")});
                } else if (ap.isObject()) {
                    validateNode(v, ap, root_schema, schema_name, child_path, out_issues);
                }
            }
        }
    }

    // 8. conditional if / then / else
    if (schema.has("if") && schema.at("if").isObject()) {
        std::vector<SchemaValidationIssue> cond_issues;
        validateNode(doc, schema.at("if"), root_schema, schema_name, path, cond_issues);
        if (cond_issues.empty()) {
            if (schema.has("then") && schema.at("then").isObject()) {
                validateNode(doc, schema.at("then"), root_schema, schema_name, path, out_issues);
            }
        } else {
            if (schema.has("else") && schema.at("else").isObject()) {
                validateNode(doc, schema.at("else"), root_schema, schema_name, path, out_issues);
            }
        }
    }

    // 9. combinators (allOf / anyOf)
    if (schema.has("allOf") && schema.at("allOf").isArray()) {
        for (const auto& sub : schema.at("allOf").asArray()) {
            if (sub.isObject()) {
                validateNode(doc, sub, root_schema, schema_name, path, out_issues);
            }
        }
    }
    if (schema.has("anyOf") && schema.at("anyOf").isArray()) {
        bool matched = false;
        for (const auto& sub : schema.at("anyOf").asArray()) {
            if (!sub.isObject()) continue;
            std::vector<SchemaValidationIssue> sub_issues;
            validateNode(doc, sub, root_schema, schema_name, path, sub_issues);
            if (sub_issues.empty()) {
                matched = true;
                break;
            }
        }
        if (!matched) {
            out_issues.push_back(SchemaValidationIssue{
                "SCHEMA_VIOLATION", path, "anyOf",
                "Value at '" + (path.empty() ? std::string("/") : path) + "' does not match any allowed schema in anyOf",
                doc, schema.at("anyOf")});
        }
    }
}

std::string resolveCanonicalSchemaKey(const std::string& raw_name) {
    if (raw_name == "game.spec" || raw_name == "game_spec" || raw_name == "game.spec.schema.json") {
        return "game.spec.schema.json";
    }
    if (raw_name == "policy" || raw_name == "policy.schema.json") {
        return "policy.schema.json";
    }
    if (raw_name == "bundle" || raw_name == "bundle.schema.json") {
        return "bundle.schema.json";
    }
    if (raw_name == "gate.verdict" || raw_name == "verdict" || raw_name == "gate.verdict.schema.json") {
        return "gate.verdict.schema.json";
    }
    if (raw_name == "abi.layout" || raw_name == "abi" || raw_name == "abi.layout.json") {
        return "abi.layout.json";
    }
    if (raw_name == "modules" || raw_name == "modules.schema.json") {
        return "modules.schema.json";
    }
    if (raw_name == "diff" || raw_name == "diff.schema.json") {
        return "diff.schema.json";
    }
    if (raw_name == "scene_manifest" || raw_name == "scene_manifest.schema.json") {
        return "scene_manifest.schema.json";
    }
    if (raw_name == "fork_patch" || raw_name == "fork-patch" || raw_name == "fork_patch.schema.json") {
        return "fork_patch.schema.json";
    }
    if (raw_name == "why_missing" || raw_name == "why-missing" ||
        raw_name == "why_invisible" || raw_name == "why-invisible" ||
        raw_name == "why_missing.schema.json") {
        return "why_missing.schema.json";
    }
    if (raw_name == "scan" || raw_name == "scan.schema.json") {
        return "scan.schema.json";
    }
    if (raw_name == "explore" || raw_name == "explore.schema.json") {
        return "explore.schema.json";
    }
    if (raw_name == "sweep" || raw_name == "reify.sweep" || raw_name == "sweep.schema.json") {
        return "sweep.schema.json";
    }
    return raw_name;
}

std::string hashSourceInput(const std::string& raw_path, const std::string& spec_dir, bool& hashed_file_out) {
    hashed_file_out = false;
    if (raw_path.empty()) return "";
    fs::path p(raw_path);
    if (p.is_relative() && !spec_dir.empty()) {
        p = fs::path(spec_dir) / p;
    }
    if (fs::is_regular_file(p)) {
        hashed_file_out = true;
        return Sha256::fileHex(p.string());
    }
    return Sha256::hex("missing:" + raw_path);
}

} // namespace

SchemaValidationResult validateJsonAgainstSchema(const Json& doc,
                                                 const Json& schema,
                                                 const std::string& schema_name) {
    SchemaValidationResult res;
    res.schema_name = schema_name;
    validateNode(doc, schema, schema, schema_name, "", res.issues);
    res.ok = res.issues.empty();
    if (!res.ok) {
        // Promote UNKNOWN_GATE as primary error_code if any unknown gate was encountered
        res.error_code = res.issues.front().error_code;
        for (const auto& is : res.issues) {
            if (is.error_code == "UNKNOWN_GATE") {
                res.error_code = "UNKNOWN_GATE";
                break;
            }
        }
    }
    return res;
}

SchemaValidationResult validateDocumentBySchemaName(const Json& doc,
                                                    const std::string& schema_name) {
    const std::string key = resolveCanonicalSchemaKey(schema_name);
    static const Json kAllSchemas = buildAllSchemas();
    if (!kAllSchemas.has(key)) {
        SchemaValidationResult res;
        res.ok = false;
        res.schema_name = schema_name;
        res.error_code = "SCHEMA_UNKNOWN";
        res.issues.push_back(SchemaValidationIssue{
            "SCHEMA_UNKNOWN", "/", "schema",
            "Unknown schema name: " + schema_name,
            schema_name, "one of buildAllSchemas() keys"});
        return res;
    }
    return validateJsonAgainstSchema(doc, kAllSchemas.at(key), key);
}

Json computeBuildPlan(const Json& spec, const Json* prev_hashes, const std::string& spec_dir) {
    const SchemaValidationResult vr = validateDocumentBySchemaName(spec, "game.spec.schema.json");
    if (!vr.ok) {
        throw std::runtime_error(
            vr.error_code + ": game.spec.json failed game.spec.schema.json validation: " +
            vr.issues.front().message);
    }
    const std::string game_id = spec.at("game_id").asString();
    const std::string plugin_src = spec.at("plugin_source").asString();
    const std::string scene_src = spec.has("scene_source") ? spec.at("scene_source").asString() : "";

    // Canonical Reify 13-module + optional dependency DAG (matching cmake/ae_factory.cmake)
    static const std::map<std::string, std::vector<std::string>> kCanonicalDeps = {
        {"core",         {}},
        {"sim",          {"core"}},
        {"physics",      {"core"}},
        {"gfx",          {"core"}},
        {"geo",          {"core"}},
        {"anim",         {"core", "geo"}},
        {"scene",        {"core", "geo", "anim"}},
        {"audio",        {"core"}},
        {"audio_device", {"core", "audio"}},
        {"world",        {"core"}},
        {"verify",       {"core"}},
        {"ui",           {"core"}},
        {"platform",     {"core"}},
        {"session",      {"core"}},
        {"rt_gfx",       {}},
        {"vfx",          {"core"}},
        {"jit",          {"core"}}
    };

    // Legacy ae.spec/1 module DAG (backward compatible)
    static const std::map<std::string, std::vector<std::string>> kLegacyDeps = {
        {"core_abi",       {}},
        {"sim_kernel",     {"core_abi"}},
        {"geo_rig",        {"core_abi"}},
        {"motion_ik",      {"core_abi", "geo_rig"}},
        {"render_cpu_ref", {"core_abi", "sim_kernel", "geo_rig"}},
        {"audio_dsp",      {"core_abi", "sim_kernel"}},
        {"hud_layout",     {"core_abi", "sim_kernel"}},
        {"verify_fuzz",    {"core_abi", "sim_kernel"}},
        {"gate_v1",        {"core_abi", "sim_kernel", "geo_rig", "motion_ik", "render_cpu_ref", "audio_dsp", "hud_layout", "verify_fuzz"}}
    };

    bool saw_canonical = false;
    bool saw_legacy = false;
    std::vector<std::string> requested;
    for (const auto& m : spec.at("modules").asArray()) {
        std::string name = m.asString();
        if (kCanonicalDeps.count(name) > 0) {
            saw_canonical = true;
        } else if (kLegacyDeps.count(name) > 0) {
            saw_legacy = true;
        } else {
            throw std::runtime_error("Unknown engine module in spec: " + name);
        }
        requested.push_back(name);
    }
    if (saw_canonical && saw_legacy) {
        throw std::runtime_error("Cannot mix canonical Reify module names and legacy ae.spec/1 names in spec");
    }

    const bool use_canonical = !saw_legacy;
    std::map<std::string, std::vector<std::string>> deps_map = use_canonical ? kCanonicalDeps : kLegacyDeps;

    // Transitive closure of requested modules
    std::set<std::string> needed;
    std::vector<std::string> stack = requested;
    stack.push_back(use_canonical ? "core" : "core_abi");
    while (!stack.empty()) {
        std::string cur = stack.back();
        stack.pop_back();
        if (!needed.insert(cur).second) continue;
        for (const auto& d : deps_map.at(cur)) stack.push_back(d);
    }

    // In canonical mode, model the game plugin target (`game_plugin`) depending on all requested runtime modules,
    // and optional `scene_runner` depending on `scene` (so plugin/scene source edits propagate deterministically).
    if (use_canonical) {
        std::vector<std::string> plugin_deps;
        for (const auto& m : needed) {
            if (m != "verify") plugin_deps.push_back(m);
        }
        deps_map["game_plugin"] = plugin_deps;
        needed.insert("game_plugin");
        if (needed.count("scene") > 0 && !scene_src.empty()) {
            deps_map["scene_runner"] = {"scene"};
            needed.insert("scene_runner");
        }
        if (needed.count("verify") > 0) {
            deps_map["verify"].push_back("game_plugin");
            if (needed.count("scene_runner") > 0) {
                deps_map["verify"].push_back("scene_runner");
            }
        }
    }

    // Topological order (Kahn's algorithm, deterministic lexicographic tie-breaking)
    std::map<std::string, int> indeg;
    std::map<std::string, std::vector<std::string>> rev;
    for (const auto& m : needed) indeg[m] = 0;
    for (const auto& m : needed) {
        for (const auto& d : deps_map.at(m)) {
            if (needed.count(d)) {
                rev[d].push_back(m);
                ++indeg[m];
            }
        }
    }
    std::set<std::string> ready;
    for (const auto& [m, deg] : indeg) if (deg == 0) ready.insert(m);

    std::vector<std::string> topo;
    while (!ready.empty()) {
        std::string u = *ready.begin();
        ready.erase(ready.begin());
        topo.push_back(u);
        for (const auto& v : rev[u]) {
            if (--indeg[v] == 0) ready.insert(v);
        }
    }

    // Real SHA-256 content hashes of source files (P1-03)
    bool plugin_hashed_from_disk = false;
    const std::string plugin_src_sha = hashSourceInput(plugin_src, spec_dir, plugin_hashed_from_disk);
    bool scene_hashed_from_disk = false;
    const std::string scene_src_sha = scene_src.empty()
        ? ""
        : hashSourceInput(scene_src, spec_dir, scene_hashed_from_disk);

    // Compute deterministic Merkle-style content hash per node & propagate invalidation
    std::map<std::string, std::string> node_hashes;
    std::set<std::string> invalidated;
    const std::string abi_v1_hash = hexU64(ae_abi_compute_layout_hash());
    const std::string abi_v2_hash = hexU64(ae_abi_v2_compute_layout_hash());
    const std::string scene_abi_hash = hexU64(ae_scene_compute_layout_hash());

    Json dag_nodes = Json::array();
    Json invalidated_arr = Json::array();
    Json node_hashes_obj = Json::object();

    for (const auto& m : topo) {
        std::string key = m + "|" + abi_v1_hash + "|" + abi_v2_hash + "|" + game_id;
        if (m == "scene" || m == "scene_runner") key += "|" + scene_abi_hash;
        if (m == "game_plugin" || m == "sim_kernel") {
            key += "|" + plugin_src + ":" + plugin_src_sha;
        }
        if (m == "scene_runner" && !scene_src.empty()) {
            key += "|" + scene_src + ":" + scene_src_sha;
        }
        for (const auto& d : deps_map.at(m)) {
            if (node_hashes.count(d)) key += "|" + d + ":" + node_hashes[d];
        }
        std::string h = Sha256::hex(key);
        node_hashes[m] = h;
        node_hashes_obj[m] = h;

        bool dirty = false;
        if (!prev_hashes || !prev_hashes->has(m) || prev_hashes->at(m).asString() != h) {
            dirty = true;
        }
        for (const auto& d : deps_map.at(m)) {
            if (invalidated.count(d)) dirty = true;
        }
        if (dirty) {
            invalidated.insert(m);
            invalidated_arr.push(m);
        }

        Json node = Json::object();
        node["id"] = m;
        node["hash"] = h;
        node["invalidated"] = dirty;
        Json deps = Json::array();
        for (const auto& d : deps_map.at(m)) if (needed.count(d)) deps.push(d);
        node["deps"] = deps;
        dag_nodes.push(node);
    }

    Json out = Json::object();
    out["protocol"] = "ae-plan/v1";
    out["game_id"] = game_id;
    out["abi_layout_hash"] = abi_v1_hash;
    out["abi_v2_layout_hash"] = abi_v2_hash;
    out["scene_abi_layout_hash"] = scene_abi_hash;
    out["plugin_source"] = plugin_src;
    out["plugin_source_sha256"] = plugin_src_sha;
    out["plugin_source_on_disk"] = plugin_hashed_from_disk;
    if (!scene_src.empty()) {
        out["scene_source"] = scene_src;
        out["scene_source_sha256"] = scene_src_sha;
        out["scene_source_on_disk"] = scene_hashed_from_disk;
    }
    out["required_modules"] = Json::array();
    for (const auto& m : topo) out["required_modules"].push(m);
    out["dag"] = dag_nodes;
    out["invalidated_nodes"] = invalidated_arr;
    out["node_hashes"] = node_hashes_obj;
    return out;
}

} // namespace ae
