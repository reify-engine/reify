// src/verify/audit_stats.cpp — Statistical FP/FN Audit Evaluator & Confusion Matrix (reify.audit_stats/1).

#include "ae/audit_stats.hpp"
#include "ae/core/hash.hpp"
#include "ae/core/save_format.hpp"
#include "ae/sha256.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>

namespace ae {

namespace {

void convertHudV2ForAudit(const AeHudSlotV2* h2, uint32_t hc, uint32_t tick,
                          uint32_t rw, uint32_t rh, AeHudSlot* out) {
    std::memset(out, 0, sizeof(AeHudSlot) * AE_ABI_HUD_SLOTS);
    const float w = rw ? static_cast<float>(rw) : 320.0f;
    const float h = rh ? static_cast<float>(rh) : 180.0f;
    const uint32_t n = std::min<uint32_t>(hc, AE_ABI_HUD_SLOTS);
    for (uint32_t i = 0; i < n; ++i) {
        out[i].tick         = tick;
        out[i].slot_id      = h2[i].slot_id;
        out[i].flags        = h2[i].flags;
        out[i].rect_xywh[0] = static_cast<float>(h2[i].x_px) / w;
        out[i].rect_xywh[1] = static_cast<float>(h2[i].y_px) / h;
        out[i].rect_xywh[2] = static_cast<float>(h2[i].w_px) / w;
        out[i].rect_xywh[3] = static_cast<float>(h2[i].h_px) / h;
        out[i].fg_rgba8     = h2[i].fg_rgba8;
        out[i].bg_rgba8     = h2[i].bg_rgba8;
        out[i].hp           = h2[i].hp;
        out[i].max_hp       = h2[i].max_hp;
        out[i].stamina      = h2[i].stamina;
        out[i].max_stamina  = h2[i].max_stamina;
    }
}

std::vector<uint8_t> buildWavPcm24Bytes(uint32_t sample_hz, const std::vector<float>& stereo_f32) {
    const uint32_t ch = 2u;
    const uint32_t bps = 24u;
    const uint32_t frames = static_cast<uint32_t>(stereo_f32.size() / 2u);
    const uint32_t data_bytes = frames * ch * (bps / 8u);
    std::vector<uint8_t> out;
    out.reserve(44u + data_bytes);
    auto u16 = [&](uint16_t v) {
        out.push_back(static_cast<uint8_t>(v & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    };
    auto u32 = [&](uint32_t v) {
        for (int b = 0; b < 4; ++b) out.push_back(static_cast<uint8_t>((v >> (b * 8)) & 0xFFu));
    };
    auto str4 = [&](const char* s) { out.insert(out.end(), s, s + 4); };
    str4("RIFF"); u32(36u + data_bytes); str4("WAVE");
    str4("fmt "); u32(16u); u16(1u); u16(static_cast<uint16_t>(ch));
    u32(sample_hz); u32(sample_hz * ch * (bps / 8u));
    u16(static_cast<uint16_t>(ch * (bps / 8u))); u16(static_cast<uint16_t>(bps));
    str4("data"); u32(data_bytes);
    for (float s : stereo_f32) {
        float c = std::clamp(s, -1.0f, 1.0f);
        int32_t q = static_cast<int32_t>(std::llround(static_cast<double>(c) * 8388607.0));
        q = std::clamp(q, -8388608, 8388607);
        out.push_back(static_cast<uint8_t>(q & 0xFF));
        out.push_back(static_cast<uint8_t>((q >> 8) & 0xFF));
        out.push_back(static_cast<uint8_t>((q >> 16) & 0xFF));
    }
    return out;
}

std::vector<uint8_t> buildPrewriteF32Bytes(uint32_t sample_hz, const std::vector<float>& stereo_f32) {
    const uint64_t frames = stereo_f32.size() / 2u;
    std::vector<uint8_t> out;
    out.reserve(24u + stereo_f32.size() * sizeof(float));
    const char magic[8] = {'A','E','P','C','M','3','2','F'};
    out.insert(out.end(), magic, magic + 8);
    auto u32 = [&](uint32_t v) {
        for (int b = 0; b < 4; ++b) out.push_back(static_cast<uint8_t>((v >> (b * 8)) & 0xFFu));
    };
    auto u64 = [&](uint64_t v) {
        for (int b = 0; b < 8; ++b) out.push_back(static_cast<uint8_t>((v >> (b * 8)) & 0xFFu));
    };
    u32(sample_hz);
    u32(2u);
    u64(frames);
    const auto* raw = reinterpret_cast<const uint8_t*>(stereo_f32.data());
    out.insert(out.end(), raw, raw + stereo_f32.size() * sizeof(float));
    return out;
}

} // namespace

AuditSampleVerdict evaluateAuditSample(const GamePlugin& baseline_plugin,
                                       const GamePlugin& candidate_plugin,
                                       const AuditSampleConfig& sample) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();

    AuditSampleVerdict v{};
    v.sample_id = sample.sample_id;
    v.category  = sample.category;

    const AeGameV3* api = candidate_plugin.v3Api();
    const AeGameSpecV3& spec = candidate_plugin.v3Spec();
    const AeHostSpeedV3 spd = ae_host_speed_v3_make(sample.speed_num, sample.speed_den);

    // Build one validated event timeline shared across determinism, baseline diff, and simulation passes (A228).
    std::vector<std::vector<AeInputEventV3>> by_tick(sample.ticks);
    bool timeline_out_of_window = false;
    for (const auto& ev : sample.events) {
        if (ev.tick >= sample.ticks) {
            timeline_out_of_window = true;
            continue;
        }
        by_tick[static_cast<size_t>(ev.tick)].push_back(ev);
    }
    if (timeline_out_of_window) {
        v.triggered_rules.push_back("G1.event_tick_out_of_window");
    }

    // 1. Determinism check: candidate vs candidate under identical seed/config/events
    {
        DiffOptions dopts;
        dopts.seed              = sample.seed;
        dopts.has_explicit_seed = true;
        dopts.ticks             = sample.ticks;
        dopts.has_explicit_ticks = true;
        dopts.speed_num         = sample.speed_num;
        dopts.speed_den         = sample.speed_den;
        dopts.config_bytes      = sample.candidate_config;
        dopts.data_pack_bytes   = sample.data_pack;
        dopts.inline_events     = sample.events;
        dopts.compare_cpu_frames = false;
        dopts.compare_audio_pcm  = ((sample.capability_flags & AE_CAP_BIT_AUDIO) != 0u);
        dopts.compare_draw_cmds  = false;

        DiffResult det = runCausalDiff(candidate_plugin, candidate_plugin, dopts);
        if (!det.identical) {
            v.triggered_rules.push_back("G1.nondeterminism");
        }
    }

    // 2. Pre/Post baseline causal regression diff (when requested)
    if (sample.check_baseline_diff) {
        DiffOptions dopts;
        dopts.seed                   = sample.seed;
        dopts.has_explicit_seed      = true;
        dopts.ticks                  = sample.ticks;
        dopts.has_explicit_ticks     = true;
        dopts.speed_num              = sample.speed_num;
        dopts.speed_den              = sample.speed_den;
        dopts.config_bytes           = sample.baseline_config;
        dopts.data_pack_bytes        = sample.data_pack;
        dopts.after_config_bytes     = sample.candidate_config;
        dopts.after_data_pack_bytes  = sample.data_pack;
        dopts.use_after_overrides    = true;
        dopts.inline_events          = sample.events;
        dopts.compare_cpu_frames     = ((sample.capability_flags & AE_CAP_BIT_3D_SCENE) != 0u);
        dopts.compare_audio_pcm      = ((sample.capability_flags & AE_CAP_BIT_AUDIO) != 0u);
        dopts.compare_draw_cmds      = true;

        DiffResult diff = runCausalDiff(baseline_plugin, candidate_plugin, dopts);
        if (!diff.identical) {
            std::string tag = "DIFF.regression";
            if (!diff.first_divergent_channels.empty()) {
                tag = "DIFF." + diff.first_divergent_channels.front();
            }
            v.triggered_rules.push_back(tag);
        }
    }

    // 3. Single-pass simulation inspection: invariants, exec_state, snapshot roundtrip,
    //    command rejection contract, audio QA & causality, HUD QA, CPU frame QA.
    AlignedStateBuffer state(candidate_plugin.stateBytes(), candidate_plugin.stateAlign());
    uint64_t cfg_xxh3 = 0u, dp_xxh3 = 0u;
    if (candidate_plugin.createV3(
            sample.seed,
            sample.candidate_config.empty() ? nullptr : sample.candidate_config.data(),
            static_cast<uint32_t>(sample.candidate_config.size()),
            sample.data_pack.empty() ? nullptr : sample.data_pack.data(),
            static_cast<uint32_t>(sample.data_pack.size()),
            state.data(), &cfg_xxh3, &dp_xxh3) != AE_V3_OK) {
        v.triggered_rules.push_back("G1.create_failed");
        v.passed = false;
        v.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return v;
    }

    const bool do_audio = (sample.capability_flags & AE_CAP_BIT_AUDIO) != 0u;
    const bool do_hud   = (sample.capability_flags & AE_CAP_BIT_TEXT_UI) != 0u;
    const bool do_3d    = (sample.capability_flags & AE_CAP_BIT_3D_SCENE) != 0u;

    const uint32_t tick_hz   = candidate_plugin.tickHz();
    const uint32_t sample_hz = candidate_plugin.sampleHz();
    const uint32_t spt       = std::max<uint32_t>(1u, sample_hz / std::max<uint32_t>(1u, tick_hz));
    std::vector<float> master_pcm;
    if (do_audio) master_pcm.reserve(size_t(sample.ticks) * spt * 2u);

    AeHudSlotV2 hud_v2[AE_ABI_HUD_SLOTS]{};
    AeHudSlot hud_insp[AE_ABI_HUD_SLOTS]{};
    AeContactEventV2 contacts[AE_ABI_MAX_CONTACTS]{};
    AeAudioEventV3 audio_evs[AE_ABI_MAX_AUDIO_EVENTS]{};
    AeStepSummaryV3 prev{}, curr{};

    bool inv_failed = false, exec_err = false, snap_failed = false, cmd_contract_failed = false;
    bool extract_failed = false, audio_synth_failed = false;
    bool audio_cause_failed = false, contact_no_sound = false;
    bool hud_overlap = false, hud_oob = false, hud_contrast = false;
    uint32_t reject_contract_checked = 0u;

    const uint32_t snap_tick = (sample.ticks >= 4u) ? (sample.ticks / 2u) : 1u;
    std::vector<uint8_t> snap_buf(candidate_plugin.stateBytes() + 4096u, 0u);

    for (uint32_t t = 0; t < sample.ticks; ++t) {
        const std::vector<AeInputEventV3>& tick_evs = by_tick[t];

        // Snapshot save before step at snap_tick
        uint32_t snap_len = 0u;
        bool do_snap = (t == snap_tick);
        if (do_snap) {
            if (candidate_plugin.saveStateV3(state.data(), snap_buf.data(),
                                             static_cast<uint32_t>(snap_buf.size()), &snap_len) != AE_V3_OK ||
                snap_len == 0u) {
                snap_failed = true;
                do_snap = false;
            }
        }

        std::vector<AeCommandResultV3> crs(std::max<size_t>(1u, tick_evs.size()));
        uint32_t rcc = static_cast<uint32_t>(tick_evs.size());
        const int rc = candidate_plugin.stepV3(state.data(),
                                               tick_evs.empty() ? nullptr : tick_evs.data(),
                                               static_cast<uint32_t>(tick_evs.size()),
                                               nullptr, 0u, &spd, &curr,
                                               tick_evs.empty() ? nullptr : crs.data(), &rcc);
        if (rc != AE_V3_OK) {
            exec_err = true;
            break;
        }

        // Snapshot restore & 1-tick parity check
        if (do_snap) {
            AlignedStateBuffer clone(candidate_plugin.stateBytes(), candidate_plugin.stateAlign());
            if (candidate_plugin.createV3(
                    sample.seed,
                    sample.candidate_config.empty() ? nullptr : sample.candidate_config.data(),
                    static_cast<uint32_t>(sample.candidate_config.size()),
                    sample.data_pack.empty() ? nullptr : sample.data_pack.data(),
                    static_cast<uint32_t>(sample.data_pack.size()),
                    clone.data()) != AE_V3_OK) {
                snap_failed = true;
            } else {
                if (candidate_plugin.loadOrMigrateV3Atomic(clone.data(), candidate_plugin.stateSchemaVersion(),
                                                           snap_buf.data(), snap_len) != AE_V3_OK) {
                    snap_failed = true;
                } else {
                    AeStepSummaryV3 csum{};
                    std::vector<AeCommandResultV3> ccrs(std::max<size_t>(1u, tick_evs.size()));
                    uint32_t crcc = static_cast<uint32_t>(tick_evs.size());
                    if (candidate_plugin.stepV3(clone.data(),
                                                tick_evs.empty() ? nullptr : tick_evs.data(),
                                                static_cast<uint32_t>(tick_evs.size()),
                                                nullptr, 0u, &spd, &csum,
                                                tick_evs.empty() ? nullptr : ccrs.data(), &crcc) != AE_V3_OK ||
                        csum.state_hash_64 != curr.state_hash_64) {
                        snap_failed = true;
                    }
                }
                candidate_plugin.destroyV3(clone.data());
            }
        }

        if (curr.exec_state == AE_EXEC_ERROR) exec_err = true;
        if (api->check_invariants) {
            char vbuf[128]{};
            if (api->check_invariants(state.data(), (t == 0u ? nullptr : &prev), &curr, vbuf, sizeof(vbuf)) != 0) {
                inv_failed = true;
            }
        }

        // Command rejection contract check (A229): every expected rejection (action == 99u) must have a
        // matching returned result with AE_CMD_REJECTED, non-zero reject_code, and non-empty diagnostics.
        if (sample.check_cmd_reject_contract) {
            for (size_t i = 0; i < tick_evs.size(); ++i) {
                if (tick_evs[i].action == 99u) {
                    ++reject_contract_checked;
                    bool found = false;
                    for (uint32_t ri = 0; ri < rcc && ri < crs.size(); ++ri) {
                        if (crs[ri].command_id == tick_evs[i].command_id) {
                            found = true;
                            if (crs[ri].status != AE_CMD_REJECTED ||
                                crs[ri].reject_code == 0u ||
                                crs[ri].diag_field[0] == '\0' ||
                                crs[ri].diag_msg[0] == '\0') {
                                cmd_contract_failed = true;
                            }
                            break;
                        }
                    }
                    if (!found) cmd_contract_failed = true;
                }
            }
        }

        // Extract step events (HUD / contacts / audio) with status and capacity checks (A230).
        uint32_t hc = AE_ABI_HUD_SLOTS, cc = AE_ABI_MAX_CONTACTS, ac = AE_ABI_MAX_AUDIO_EVENTS;
        std::memset(hud_v2, 0, sizeof(hud_v2));
        if (api->extract_step_events) {
            const int erc = api->extract_step_events(state.data(), hud_v2, &hc, contacts, &cc, audio_evs, &ac);
            if (erc != AE_V3_OK || hc > AE_ABI_HUD_SLOTS || cc > AE_ABI_MAX_CONTACTS || ac > AE_ABI_MAX_AUDIO_EVENTS) {
                extract_failed = true;
                hc = cc = ac = 0u;
            }
        } else {
            hc = cc = ac = 0u;
            if (do_hud || do_audio) extract_failed = true;
        }

        if (do_hud && hc > 0u) {
            convertHudV2ForAudit(hud_v2, hc, t, spec.render_width, spec.render_height, hud_insp);
            HudInspectResult hr = inspectHudSlots(hud_insp, hc);
            if (hr.overlap_pairs > 0u) hud_overlap = true;
            if (hr.out_of_safe_area > 0u) hud_oob = true;
            if (hr.active_slots > 0u && hr.min_wcag_contrast < 4.5) hud_contrast = true;
        }

        if (do_audio) {
            for (uint32_t ai = 0; ai < ac; ++ai) {
                if (audio_evs[ai].cause_event_id == 0u) audio_cause_failed = true;
            }
            for (uint32_t ci = 0; ci < cc; ++ci) {
                if (contacts[ci].damage <= 0) continue;
                bool matched = false;
                for (uint32_t ai = 0; ai < ac; ++ai) {
                    if (audio_evs[ai].cue_id == AE_CUE_CONTACT && audio_evs[ai].cause_event_id != 0u) {
                        matched = true;
                        break;
                    }
                }
                if (!matched) contact_no_sound = true;
            }

            std::vector<float> blk(size_t(spt) * 2u, 0.0f);
            if (api->synth_audio_block) {
                if (api->synth_audio_block(state.data(), static_cast<uint64_t>(t) * spt, spt, sample_hz, blk.data()) != AE_V3_OK) {
                    audio_synth_failed = true;
                }
            } else {
                audio_synth_failed = true;
            }
            master_pcm.insert(master_pcm.end(), blk.begin(), blk.end());
        }

        prev = curr;
    }

    if (sample.check_cmd_reject_contract && reject_contract_checked == 0u) {
        cmd_contract_failed = true;
    }

    if (inv_failed)          v.triggered_rules.push_back("G1.invariant_violation");
    if (exec_err)            v.triggered_rules.push_back("G1.exec_error");
    if (snap_failed)         v.triggered_rules.push_back("G1.snapshot_mismatch");
    if (cmd_contract_failed) v.triggered_rules.push_back("G1.missing_cmd_reject_code");
    if (extract_failed)      v.triggered_rules.push_back("G1.extract_step_events_failed");
    if (audio_synth_failed)  v.triggered_rules.push_back("G3.audio_synth_failed");
    if (audio_cause_failed)  v.triggered_rules.push_back("G3.audio_missing_cause_event_id");
    if (contact_no_sound)    v.triggered_rules.push_back("G3.contact_without_sound");
    if (hud_overlap)         v.triggered_rules.push_back("G5.hud_overlap");
    if (hud_oob)             v.triggered_rules.push_back("G5.hud_out_of_safe_area");
    if (hud_contrast)        v.triggered_rules.push_back("G5.hud_low_wcag_contrast");

    // 4. Audio PCM QA (pre-write clipping & silence)
    if (do_audio && !master_pcm.empty()) {
        std::vector<uint8_t> wav_bytes = buildWavPcm24Bytes(sample_hz, master_pcm);
        std::vector<uint8_t> pw_bytes  = buildPrewriteF32Bytes(sample_hz, master_pcm);
        AudioInspectResult ar = inspectAudioFromBytes(&wav_bytes, "audit.wav", &pw_bytes, "audit.f32");
        if (ar.pre_write_clips > 0u) {
            v.triggered_rules.push_back("G3.audio_prewrite_clip");
        }
        if (ar.first_nonzero_frame < 0) {
            v.triggered_rules.push_back("G3.audio_silence");
        }
    }

    // 5. 3D Mesh & Frame QA (record missing frame observation instead of silently skipping: A230)
    if (do_3d) {
        if (!sample.mesh_aemesh_bytes.empty()) {
            MeshInspectResult mr = inspectMeshFromBytes(sample.mesh_aemesh_bytes.data(),
                                                        sample.mesh_aemesh_bytes.size(), "audit.aemesh");
            if (mr.triangle_count < 5000u) v.triggered_rules.push_back("G2.low_poly_mesh");
            if (mr.non_manifold_edges > 0u || mr.degenerate_triangles > 0u || mr.inverted_triangles > 0u) {
                v.triggered_rules.push_back("G2.mesh_topology");
            }
        }
        if (sample.has_override_frame) {
            FrameInspectResult fr = inspectFrame(sample.override_frame);
            if (fr.nan_pixels > 0u || fr.inf_pixels > 0u) v.triggered_rules.push_back("G4.nan_inf_pixel");
            if (fr.is_black || fr.is_white || fr.is_flat_or_gradient) v.triggered_rules.push_back("G4.degenerate_frame");
        } else if (api->render_cpu_frame) {
            FrameImage img;
            img.width  = spec.render_width ? spec.render_width : 64u;
            img.height = spec.render_height ? spec.render_height : 64u;
            AeRenderTelemetry rt{};
            if (candidate_plugin.renderCpuFrameV3(state.data(), img.width, img.height,
                                                  img.rgb, nullptr, nullptr, &rt) != AE_RENDER_SOURCE_UNOBSERVED) {
                img.nan_pixels = rt.nan_pixels;
                img.inf_pixels = rt.inf_pixels;
                FrameInspectResult fr = inspectFrame(img);
                if (fr.nan_pixels > 0u || fr.inf_pixels > 0u) v.triggered_rules.push_back("G4.nan_inf_pixel");
                if (fr.is_black || fr.is_white || fr.is_flat_or_gradient) v.triggered_rules.push_back("G4.degenerate_frame");
            } else {
                v.triggered_rules.push_back("G4.frame_unobserved");
            }
        } else {
            v.triggered_rules.push_back("G4.frame_unobserved");
        }
    }

    // 6. Save/Migrate LSS2 atomic verification (A231)
    if (sample.check_save_migrate) {
        if (sample.save_file_bytes.empty()) {
            v.triggered_rules.push_back("G_SAVE_MIGRATE.missing_save_bytes");
        } else if (sample.save_post_migrate_ticks == 0u) {
            v.triggered_rules.push_back("G_SAVE_MIGRATE.empty_comparison_window");
        } else {
            ae::core::SaveParseResult dec = ae::core::parseSaveContainer(
                sample.save_file_bytes.data(), sample.save_file_bytes.size(), "audit.lss2");
            const uint64_t expected_gid = ae::core::computeSaveGameIdHash(spec.game_id);
            if (!dec.ok() ||
                dec.data.game_id_hash != expected_gid ||
                dec.data.config_xxh3_64 != cfg_xxh3 ||
                dec.data.data_pack_xxh3_64 != dp_xxh3 ||
                dec.data.seed != sample.seed ||
                dec.data.tick != sample.save_expected_tick) {
                v.triggered_rules.push_back("G_SAVE_MIGRATE.corrupt_container");
            } else if (dec.data.host_checkpoint_binding_hash != 0ULL) {
                v.triggered_rules.push_back("G_SAVE_MIGRATE.checkpoint_required");
            } else if (dec.data.exec_state == AE_EXEC_FINISHED) {
                v.triggered_rules.push_back("G_SAVE_MIGRATE.save_already_finished");
            } else {
                AlignedStateBuffer mig_state(candidate_plugin.stateBytes(), candidate_plugin.stateAlign());
                if (candidate_plugin.createV3(
                        sample.seed,
                        sample.candidate_config.empty() ? nullptr : sample.candidate_config.data(),
                        static_cast<uint32_t>(sample.candidate_config.size()),
                        sample.data_pack.empty() ? nullptr : sample.data_pack.data(),
                        static_cast<uint32_t>(sample.data_pack.size()),
                        mig_state.data()) != AE_V3_OK) {
                    v.triggered_rules.push_back("G_SAVE_MIGRATE.create_failed");
                } else {
                    std::vector<uint8_t> before_bytes(mig_state.data(), mig_state.data() + mig_state.size());
                    const int mrc = candidate_plugin.loadOrMigrateV3Atomic(
                        mig_state.data(), dec.data.schema_version,
                        dec.data.payload.data(), static_cast<uint32_t>(dec.data.payload.size()));
                    if (mrc != AE_V3_OK) {
                        v.triggered_rules.push_back("G_SAVE_MIGRATE.migrate_rejected");
                        if (std::memcmp(before_bytes.data(), mig_state.data(), before_bytes.size()) != 0) {
                            v.triggered_rules.push_back("G_SAVE_MIGRATE.live_state_corrupted");
                        }
                    } else {
                        // Compare post-migrate ticks against native baseline run (require creation + step success).
                        AlignedStateBuffer ref_state(baseline_plugin.stateBytes(), baseline_plugin.stateAlign());
                        if (baseline_plugin.createV3(
                                sample.seed,
                                sample.baseline_config.empty() ? nullptr : sample.baseline_config.data(),
                                static_cast<uint32_t>(sample.baseline_config.size()),
                                sample.data_pack.empty() ? nullptr : sample.data_pack.data(),
                                static_cast<uint32_t>(sample.data_pack.size()),
                                ref_state.data()) != AE_V3_OK) {
                            v.triggered_rules.push_back("G_SAVE_MIGRATE.baseline_create_failed");
                        } else {
                            AeStepSummaryV3 rsum{}, msum{};
                            AeCommandResultV3 rcr{}, mcr{};
                            for (uint32_t rt = 0; rt < sample.save_expected_tick + sample.save_post_migrate_ticks; ++rt) {
                                AeInputEventV3 ev{};
                                ev.tick = rt;
                                ev.command_id = rt + 1u;
                                ev.action = 1u;
                                ev.v[0] = static_cast<int64_t>((rt % 5u) + 1u);
                                uint32_t rrcc = 1u;
                                if (baseline_plugin.stepV3(ref_state.data(), &ev, 1u, nullptr, 0u, &spd, &rsum, &rcr, &rrcc) != AE_V3_OK) {
                                    v.triggered_rules.push_back("G_SAVE_MIGRATE.baseline_step_failed");
                                    break;
                                }
                                if (rt >= sample.save_expected_tick) {
                                    uint32_t mrcc = 1u;
                                    if (candidate_plugin.stepV3(mig_state.data(), &ev, 1u, nullptr, 0u, &spd, &msum, &mcr, &mrcc) != AE_V3_OK) {
                                        v.triggered_rules.push_back("G_SAVE_MIGRATE.post_migrate_step_failed");
                                        break;
                                    }
                                    if (msum.state_hash_64 != rsum.state_hash_64 || msum.tick != rsum.tick) {
                                        v.triggered_rules.push_back("G_SAVE_MIGRATE.post_migrate_drift");
                                        break;
                                    }
                                }
                            }
                            baseline_plugin.destroyV3(ref_state.data());
                        }
                    }
                    candidate_plugin.destroyV3(mig_state.data());
                }
            }
        }
    }

    candidate_plugin.destroyV3(state.data());

    v.passed = v.triggered_rules.empty();
    v.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return v;
}

void AuditConfusionReport::record(const AuditSampleVerdict& verdict, bool ground_truth_is_defect) {
    ++total_samples;
    total_ms += verdict.elapsed_ms;
    const bool predicted_defect = !verdict.passed;

    CategoryConfusion* cat = nullptr;
    for (auto& c : categories) {
        if (c.category == verdict.category) {
            cat = &c;
            break;
        }
    }
    if (!cat) {
        categories.push_back(CategoryConfusion{verdict.category, ground_truth_is_defect, 0, 0, 0, 0, 0, {}});
        cat = &categories.back();
    }
    ++cat->total;

    if (ground_truth_is_defect) {
        ++defect_total;
        if (predicted_defect) {
            ++tp;
            ++cat->tp;
        } else {
            ++fn;
            ++cat->fn;
            false_negative_ids.push_back(verdict.sample_id);
        }
    } else {
        ++normal_total;
        if (predicted_defect) {
            ++fp;
            ++cat->fp;
            false_positive_ids.push_back(verdict.sample_id);
        } else {
            ++tn;
            ++cat->tn;
        }
    }

    for (const auto& r : verdict.triggered_rules) {
        ++cat->rule_hits[r];
    }
}

void AuditConfusionReport::finalize() {
    fp_rate   = (normal_total > 0u) ? (static_cast<double>(fp) / static_cast<double>(normal_total)) : 0.0;
    fn_rate   = (defect_total > 0u) ? (static_cast<double>(fn) / static_cast<double>(defect_total)) : 0.0;
    precision = (tp + fp > 0u) ? (static_cast<double>(tp) / static_cast<double>(tp + fp)) : 1.0;
    recall    = (tp + fn > 0u) ? (static_cast<double>(tp) / static_cast<double>(tp + fn)) : 1.0;
    f1        = (precision + recall > 0.0) ? (2.0 * precision * recall / (precision + recall)) : 0.0;
    accuracy  = (total_samples > 0u) ? (static_cast<double>(tp + tn) / static_cast<double>(total_samples)) : 0.0;

    // Deterministic digest over the confusion matrix for cross-compiler 0-bit parity verification
    Sha256 h;
    for (const auto& c : categories) {
        std::string line = c.category + "|" + std::to_string(c.total) + "|" +
                           std::to_string(c.tp) + "|" + std::to_string(c.tn) + "|" +
                           std::to_string(c.fp) + "|" + std::to_string(c.fn);
        for (const auto& [rk, rv] : c.rule_hits) {
            line += "|" + rk + "=" + std::to_string(rv);
        }
        line += "\n";
        h.update(line.data(), line.size());
    }
    auto d = h.finalBytes();
    verdicts_sha256 = Sha256::toHex(d.data());
}

Json AuditConfusionReport::toJson() const {
    Json j = Json::object();
    j["protocol"]        = "reify.audit_stats/1";
    j["total_samples"]   = static_cast<int64_t>(total_samples);
    j["normal_total"]    = static_cast<int64_t>(normal_total);
    j["defect_total"]    = static_cast<int64_t>(defect_total);
    j["tp"]              = static_cast<int64_t>(tp);
    j["tn"]              = static_cast<int64_t>(tn);
    j["fp"]              = static_cast<int64_t>(fp);
    j["fn"]              = static_cast<int64_t>(fn);
    j["fp_rate"]         = fp_rate;
    j["fn_rate"]         = fn_rate;
    j["precision"]       = precision;
    j["recall"]          = recall;
    j["f1"]              = f1;
    j["accuracy"]        = accuracy;
    j["total_ms"]        = total_ms;
    j["verdicts_sha256"] = verdicts_sha256;

    Json cats = Json::array();
    for (const auto& c : categories) {
        Json cj = Json::object();
        cj["category"]           = c.category;
        cj["is_defect_category"] = c.is_defect_category;
        cj["total"]              = static_cast<int64_t>(c.total);
        cj["tp"]                 = static_cast<int64_t>(c.tp);
        cj["tn"]                 = static_cast<int64_t>(c.tn);
        cj["fp"]                 = static_cast<int64_t>(c.fp);
        cj["fn"]                 = static_cast<int64_t>(c.fn);
        Json rh = Json::object();
        for (const auto& [rk, rv] : c.rule_hits) rh[rk] = static_cast<int64_t>(rv);
        cj["rule_hits"] = rh;
        cats.push(cj);
    }
    j["per_category_confusion_matrix"] = cats;

    Json fp_arr = Json::array();
    for (const auto& id : false_positive_ids) fp_arr.push(id);
    j["false_positive_ids"] = fp_arr;

    Json fn_arr = Json::array();
    for (const auto& id : false_negative_ids) fn_arr.push(id);
    j["false_negative_ids"] = fn_arr;
    return j;
}

} // namespace ae
