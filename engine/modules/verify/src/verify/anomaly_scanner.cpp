// src/verify/anomaly_scanner.cpp — Wave 3 C14 Tier-A CPU Physical Anomaly Radar (`reify.scan/1`).

#include "ae/verify/anomaly_scanner.hpp"

#include "ae/core/det_math.hpp"
#include "ae/core/hash.hpp"
#include "ae/sha256.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <unordered_map>

namespace ae::verify {

namespace {

constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;

// Pure IEEE-754 exact-rounded deterministic double sqrt seeded by ae::core::det_sqrt (zero libm calls).
inline double detSqrtF64(double x) noexcept {
    uint64_t bits = 0u;
    std::memcpy(&bits, &x, sizeof(bits));
    const uint64_t abs_bits = bits & 0x7FFFFFFFFFFFFFFFULL;
    if (abs_bits > 0x7FF0000000000000ULL) {
        const uint64_t qnan = 0x7FF8000000000000ULL;
        double out = 0.0;
        std::memcpy(&out, &qnan, sizeof(out));
        return out;
    }
    if ((bits & 0x8000000000000000ULL) != 0u || abs_bits == 0u) return 0.0;
    if (abs_bits == 0x7FF0000000000000ULL) return x;
    int64_t exp = static_cast<int64_t>((bits >> 52u) & 0x7FFULL) - 1023;
    if (exp == -1023) {
        x *= 18014398509481984.0;
        std::memcpy(&bits, &x, sizeof(bits));
        exp = static_cast<int64_t>((bits >> 52u) & 0x7FFULL) - 1023 - 54;
    }
    uint64_t mant = (bits & 0x000FFFFFFFFFFFFFULL) | 0x0010000000000000ULL;
    if ((exp & 1LL) != 0LL) {
        mant <<= 1u;
        exp -= 1LL;
    }
    const int64_t half_exp = exp >> 1u;
    const double m_norm = static_cast<double>(mant) * (1.0 / 4503599627370496.0);
    double y = static_cast<double>(ae::core::det_sqrt(static_cast<float>(m_norm)));
    y = 0.5 * (y + (m_norm / y));
    y = 0.5 * (y + (m_norm / y));
    const double scaled = y * 9007199254740992.0;
    uint64_t s = (scaled < 9007199254740992.0)
        ? 9007199254740992ULL
        : ((scaled >= 18014398509481984.0) ? 18014398509481983ULL : static_cast<uint64_t>(scaled));
    const unsigned __int128 n128 = static_cast<unsigned __int128>(mant) << 54u;
    while (static_cast<unsigned __int128>(s) * static_cast<unsigned __int128>(s) > n128) --s;
    while (static_cast<unsigned __int128>(s + 1ULL) * static_cast<unsigned __int128>(s + 1ULL) <= n128) ++s;
    const uint64_t q = (s >> 1u) + (s & 1ULL);
    const uint64_t out_bits = (static_cast<uint64_t>(half_exp + 1023) << 52u) | (q & 0x000FFFFFFFFFFFFFULL);
    double out = 0.0;
    std::memcpy(&out, &out_bits, sizeof(out));
    return out;
}

double round4(double v) noexcept {
    if (!std::isfinite(v)) return 0.0;
    return std::floor(v * 10000.0 + (v >= 0.0 ? 0.5 : -0.5)) / 10000.0;
}

struct SlidingMad64 {
    float    ring[64]{};
    uint32_t count = 0u;
    uint32_t head  = 0u;
    uint32_t cap   = 64u;

    void push(float v) noexcept {
        ring[head] = v;
        head = (head + 1u) % cap;
        if (count < cap) ++count;
    }

    void medianAndMad(double& out_med, double& out_mad) const noexcept {
        if (count == 0u) {
            out_med = 0.0;
            out_mad = 0.0;
            return;
        }
        float tmp[64];
        for (uint32_t i = 0u; i < count; ++i) tmp[i] = ring[i];
        const uint32_t mid = count / 2u;
        std::nth_element(tmp, tmp + mid, tmp + count);
        const float med = tmp[mid];
        for (uint32_t i = 0u; i < count; ++i) tmp[i] = std::fabs(ring[i] - med);
        std::nth_element(tmp, tmp + mid, tmp + count);
        out_med = static_cast<double>(med);
        out_mad = static_cast<double>(tmp[mid]);
    }
};

struct UiBox2D {
    uint32_t elem_id = 0u;
    float    x       = 0.0f;
    float    y       = 0.0f;
    float    w       = 0.0f;
    float    h       = 0.0f;
    uint32_t flags   = 0u;
};

struct ScanFrameRec {
    AeFrameCameraV3      camera{};
    bool                 has_camera = false;
    std::vector<UiBox2D> ui_boxes;
    uint32_t             vp_w = 640u;
    uint32_t             vp_h = 360u;

    void reset(uint32_t w, uint32_t h) {
        has_camera = false;
        std::memset(&camera, 0, sizeof(camera));
        camera.width  = w;
        camera.height = h;
        vp_w = w;
        vp_h = h;
        ui_boxes.clear();
    }

    static int cb_cam(void* ctx, const AeFrameCameraV3* cam) {
        if (!ctx || !cam) return AE_V3_ERR_INVALID_ARG;
        auto* r = static_cast<ScanFrameRec*>(ctx);
        r->camera     = *cam;
        r->has_camera = true;
        if (cam->width > 0u)  r->vp_w = cam->width;
        if (cam->height > 0u) r->vp_h = cam->height;
        return AE_V3_OK;
    }
    static int cb_inst(void*, const AeFrameInstance3DV3*) { return AE_V3_OK; }
    static int cb_light(void*, const AeFrameLightV3*) { return AE_V3_OK; }
    static int cb_rect(void* ctx, const AeFrame2DRectV3* rect) {
        if (!ctx || !rect) return AE_V3_ERR_INVALID_ARG;
        const uint32_t fa = (rect->fill_rgba8 >> 24) & 0xFFu;
        const uint32_t ba = (rect->border_rgba8 >> 24) & 0xFFu;
        if (fa == 0u && ba == 0u) return AE_V3_OK;
        static_cast<ScanFrameRec*>(ctx)->ui_boxes.push_back(
            UiBox2D{rect->elem_id, rect->x, rect->y, rect->w, rect->h, rect->flags});
        return AE_V3_OK;
    }
    static int cb_img(void* ctx, const AeFrame2DImageV3* img) {
        if (!ctx || !img) return AE_V3_ERR_INVALID_ARG;
        if (((img->tint_rgba8 >> 24) & 0xFFu) == 0u) return AE_V3_OK;
        static_cast<ScanFrameRec*>(ctx)->ui_boxes.push_back(
            UiBox2D{img->elem_id, img->x, img->y, img->w, img->h, img->flags});
        return AE_V3_OK;
    }
    static int cb_text(void* ctx, const AeFrame2DTextV3* t, const char*) {
        if (!ctx || !t) return AE_V3_ERR_INVALID_ARG;
        if (((t->color_rgba8 >> 24) & 0xFFu) == 0u) return AE_V3_OK;
        const float w = (t->max_w > 0.0f) ? t->max_w : (t->font_px * 4.0f);
        const float h = (t->max_h > 0.0f) ? t->max_h : (t->font_px * 1.2f);
        static_cast<ScanFrameRec*>(ctx)->ui_boxes.push_back(
            UiBox2D{t->elem_id, t->x, t->y, w, h, t->layout_flags});
        return AE_V3_OK;
    }
    static int cb_audio(void*, const AeAudioEventV3*) { return AE_V3_OK; }

    AeFrameRecorderV3 makeTable() const noexcept {
        AeFrameRecorderV3 t{};
        t.recorder_version = AE_FRAME_RECORDER_V3_VER;
        t.struct_size      = sizeof(AeFrameRecorderV3);
        t.layout_hash      = ae_abi_v3_compute_layout_hash();
        t.set_camera       = &ScanFrameRec::cb_cam;
        t.push_instance_3d = &ScanFrameRec::cb_inst;
        t.push_light       = &ScanFrameRec::cb_light;
        t.push_2d_rect     = &ScanFrameRec::cb_rect;
        t.push_2d_image    = &ScanFrameRec::cb_img;
        t.push_2d_text_utf8 = &ScanFrameRec::cb_text;
        t.push_audio_event = &ScanFrameRec::cb_audio;
        return t;
    }
};

struct EntityKinTrack {
    bool         active = false;
    uint32_t     seen_samples = 0u;
    uint64_t     last_tick = 0u;
    uint64_t     cooldown_until_tick = 0u;
    double       p2[3]{};
    double       p1[3]{};
    float        q1[4]{0.0f, 0.0f, 0.0f, 1.0f};
    SlidingMad64 accel_mad;
    SlidingMad64 rot_mad;
};

struct UiPosTrack {
    uint32_t     seen = 0u;
    uint64_t     last_tick = 0u;
    uint64_t     cooldown_until = 0u;
    float        x2 = 0.0f, y2 = 0.0f;
    float        x1 = 0.0f, y1 = 0.0f;
    SlidingMad64 jit_mad;
};

double boxOverlap(const UiBox2D& a, const UiBox2D& b, std::array<uint32_t, 4>& out_bbox) noexcept {
    const float x0 = std::max(a.x, b.x);
    const float y0 = std::max(a.y, b.y);
    const float x1 = std::min(a.x + a.w, b.x + b.w);
    const float y1 = std::min(a.y + a.h, b.y + b.h);
    if (x1 <= x0 || y1 <= y0) return 0.0;
    out_bbox = {
        static_cast<uint32_t>(std::max(0.0f, x0)),
        static_cast<uint32_t>(std::max(0.0f, y0)),
        static_cast<uint32_t>(std::max(1.0f, x1 - x0)),
        static_cast<uint32_t>(std::max(1.0f, y1 - y0))
    };
    return static_cast<double>(x1 - x0) * static_cast<double>(y1 - y0);
}

bool camHasNonFinite(const AeFrameCameraV3& c) noexcept {
    for (int i = 0; i < 3; ++i) {
        if (!std::isfinite(c.position[i]) || !std::isfinite(c.target[i]) || !std::isfinite(c.up[i])) return true;
    }
    return !std::isfinite(c.fov_y_deg) || !std::isfinite(c.z_near) || !std::isfinite(c.z_far) ||
           !std::isfinite(c.aspect) || !std::isfinite(c.exposure) ||
           c.z_near <= 0.0f || c.z_far <= c.z_near || c.fov_y_deg <= 0.0f || c.fov_y_deg >= 180.0f;
}

void computeCamForward(const AeFrameCameraV3& c, double out[3]) noexcept {
    out[0] = static_cast<double>(c.target[0]) - static_cast<double>(c.position[0]);
    out[1] = static_cast<double>(c.target[1]) - static_cast<double>(c.position[1]);
    out[2] = static_cast<double>(c.target[2]) - static_cast<double>(c.position[2]);
    const double len = detSqrtF64(out[0] * out[0] + out[1] * out[1] + out[2] * out[2]);
    if (len > 1e-9) {
        out[0] /= len; out[1] /= len; out[2] /= len;
    } else {
        out[0] = 0.0; out[1] = 0.0; out[2] = -1.0;
    }
}

void addEvent(ScanSummary& summary, const ScanAnomalyEvent& ev) {
    ++summary.total_anomalies_raw;
    summary.channel_raw_counts[ev.channel] += 1u;
    summary.anomalies.push_back(ev);
    if (summary.suspect_ticks.empty() || summary.suspect_ticks.back() != ev.tick) {
        summary.suspect_ticks.push_back(ev.tick);
    }
}

} // namespace

ScanSummary runTemporalScanCpu(const GamePlugin& plugin,
                               const InputTapeV3Data* optional_tape,
                               const ScanCpuOptions& opts,
                               std::vector<ScanVisualClip>* out_audio_clips) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();

    ScanSummary summary{};
    if (opts.top_k == 0u) {
        summary.error_message = "runTemporalScanCpu: top_k must be >= 1";
        return summary;
    }
    if (opts.thresholds.mad_window_ticks < 8u || opts.thresholds.mad_window_ticks > 64u) {
        summary.error_message = "runTemporalScanCpu: mad_window_ticks must be in [8, 64], got " +
                                std::to_string(opts.thresholds.mad_window_ticks);
        return summary;
    }
    summary.top_k = opts.top_k;
    if (!plugin.loaded() || !plugin.v3Api()) {
        summary.error_message = "runTemporalScanCpu: plugin not loaded";
        return summary;
    }

    const AeGameV3* api = plugin.v3Api();
    AeGameSpecV3 spec{};
    api->get_spec(&spec);
    summary.game_id = spec.game_id;

    ae::core::RationalClockInfo clk{};
    const auto clk_err = ae::core::validateRationalClock(spec.clock, &clk);
    if (!clk_err.ok) {
        summary.error_message = "runTemporalScanCpu: " + clk_err.formatted();
        return summary;
    }
    summary.tick_hz   = clk.tick_hz;
    summary.sample_hz = clk.sample_hz;

    // Build canonical tape view (either caller tape or clean empty tape of `opts.ticks` ticks)
    InputTapeV3Data synth_tape{};
    const InputTapeV3Data* tape_ptr = optional_tape;
    if (!tape_ptr) {
        const uint64_t cfg_h = opts.config_bytes.empty()
            ? 0ULL : ae::core::xxh3_64(opts.config_bytes.data(), opts.config_bytes.size(), 0ULL);
        const uint64_t dp_h = opts.data_pack_bytes.empty()
            ? 0ULL : ae::core::xxh3_64(opts.data_pack_bytes.data(), opts.data_pack_bytes.size(), 0ULL);
        std::memcpy(synth_tape.header.magic, AE_INPUT_TAPE_V3_MAGIC, 8);
        synth_tape.header.version           = AE_INPUT_TAPE_V3_VERSION;
        synth_tape.header.tick_hz           = clk.tick_hz;
        synth_tape.header.seed              = opts.has_seed ? opts.seed : spec.default_seed;
        synth_tape.header.layout_hash       = ae_abi_v3_compute_layout_hash();
        synth_tape.header.config_xxh3_64    = cfg_h;
        synth_tape.header.data_pack_xxh3_64 = dp_h;
        synth_tape.header.tick_count        = opts.ticks;
        synth_tape.header.event_count       = 0u;
        synth_tape.header.payload_bytes     = 0u;
        synth_tape.header.speed_num         = 1u;
        synth_tape.header.speed_den         = 1u;
        std::memcpy(synth_tape.header.game_id, spec.game_id, sizeof(synth_tape.header.game_id));
        tape_ptr = &synth_tape;
    }

    ae::core::CanonicalTapeViewV3 tv{};
    tv.header        = tape_ptr->header;
    tv.events        = tape_ptr->events.empty() ? nullptr : tape_ptr->events.data();
    tv.event_count   = tape_ptr->events.size();
    tv.payload_bytes = tape_ptr->payload_bytes.empty() ? nullptr : tape_ptr->payload_bytes.data();
    tv.payload_size  = tape_ptr->payload_bytes.size();
    tv.is_legacy_v1  = tape_ptr->is_legacy_v1;

    ae::core::CanonicalStepperOptionsV3 sopts{};
    sopts.has_seed_override   = opts.has_seed;
    sopts.seed_override       = opts.seed;
    sopts.has_tick_limit      = opts.has_tick_limit;
    sopts.tick_limit          = opts.ticks;
    sopts.extract_step_events = false;
    sopts.synth_audio         = false;
    sopts.validate_header     = (optional_tape != nullptr);

    ae::core::CanonicalTapeStepperV3 stepper;
    const auto init_err = stepper.init(
        api, spec, tv,
        opts.config_bytes.empty() ? nullptr : opts.config_bytes.data(),
        opts.config_bytes.size(),
        opts.data_pack_bytes.empty() ? nullptr : opts.data_pack_bytes.data(),
        opts.data_pack_bytes.size(),
        sopts);
    if (!init_err.ok) {
        summary.error_message = "runTemporalScanCpu: " + init_err.formatted();
        return summary;
    }

    const ScanThresholds& th = opts.thresholds;
    const uint32_t mad_cap = th.mad_window_ticks;

    // Pre-allocated state trackers (0 per-tick heap allocations)
    std::vector<AeEntityObsRecord> ent_buf(std::max<uint32_t>(spec.max_entities, 16u));
    std::vector<EntityKinTrack>    direct_kin(256u);
    std::unordered_map<uint32_t, EntityKinTrack> sparse_kin;

    // Camera tracker
    bool         has_prev_cam = false;
    AeFrameCameraV3 prev_cam{};
    double       prev_fwd[3]{0.0, 0.0, -1.0};
    uint64_t     cam_cooldown_until = 0u;
    SlidingMad64 cam_eye_mad{}, cam_ang_mad{}, cam_fov_mad{};
    cam_eye_mad.cap = cam_ang_mad.cap = cam_fov_mad.cap = mad_cap;

    // UI tracker
    ScanFrameRec frame_rec{};
    const AeFrameRecorderV3 rec_tbl = frame_rec.makeTable();
    std::unordered_map<uint64_t, double> prev_ui_overlaps;
    std::unordered_map<uint64_t, double> curr_ui_overlaps;
    std::unordered_map<uint32_t, UiPosTrack> ui_pos_tracks;
    std::unordered_map<uint32_t, bool> prev_ui_oob;

    // Frame timing tracker (per-pass MAD history + preserve all distinct passes per tick)
    std::unordered_map<std::string, SlidingMad64> pass_timing_mad;
    std::unordered_map<uint64_t, std::vector<std::pair<std::string, double>>> ext_timings;
    for (const auto& kv : opts.external_pass_timings) {
        ext_timings[kv.first].push_back(kv.second);
    }

    // Audio PCM cross-tick state (48 kHz stereo f32)
    const uint32_t spt = static_cast<uint32_t>(clk.samples_per_tick);
    std::vector<float> pcm_buf(static_cast<size_t>(spt) * 2u, 0.0f);
    float    prev2[2] = {0.0f, 0.0f};
    float    prev1[2] = {0.0f, 0.0f};
    float    d2_ring[2][64]{};
    uint32_t d2_head[2] = {0u, 0u};
    uint32_t d2_cnt[2]  = {0u, 0u};
    float    lr_ring[512][2]{};
    uint32_t lr_head    = 0u;
    uint32_t lr_cnt     = 0u;
    uint64_t click_cd[2] = {0u, 0u};
    uint64_t lr_inv_cd   = 0u;
    uint64_t nan_clip_cd = 0u;
    uint32_t zero_run[2] = {0u, 0u};
    float    pre_sq_ring[2][32]{};
    uint32_t pre_head[2] = {0u, 0u};
    double   pre_rms_at_drop[2] = {0.0, 0.0};
    bool     silence_armed[2]   = {false, false};
    uint64_t total_audio_frames = 0u;

    ae::core::CanonicalStepOutputV3 step_out{};
    const uint32_t planned = stepper.plannedTicks();

    for (uint32_t i = 0u; i < planned; ++i) {
        const auto step_t0 = opts.scan_timing ? Clock::now() : Clock::time_point{};
        const auto serr = stepper.stepNextTick(step_out);
        const auto step_t1 = opts.scan_timing ? Clock::now() : Clock::time_point{};
        if (!serr.ok) {
            summary.error_message = "runTemporalScanCpu: " + serr.formatted();
            return summary;
        }
        if (!step_out.advanced) break;

        const uint64_t tick = step_out.summary.tick;
        ++summary.ticks_scanned;

        // -----------------------------------------------------------------
        // Channel 1: kinematics_snap (extract_entities 3-tick 2nd diff MAD)
        // -----------------------------------------------------------------
        if (api->extract_entities) {
            AeEntityObsHeader hdr{};
            int erc = api->extract_entities(
                stepper.state(), &hdr, ent_buf.data(), static_cast<uint32_t>(ent_buf.size()));
            if ((erc == AE_V3_ERR_BUFFER_TOO_SMALL || erc == AE_V3_ERR_TRUNCATION) &&
                hdr.entity_count > ent_buf.size() && hdr.entity_count <= 16u * 1024u * 1024u) {
                ent_buf.resize(hdr.entity_count);
                erc = api->extract_entities(
                    stepper.state(), &hdr, ent_buf.data(), static_cast<uint32_t>(ent_buf.size()));
            }
            if (erc != AE_V3_OK || hdr.entity_count > ent_buf.size()) {
                summary.error_message = "runTemporalScanCpu: extract_entities failed at tick " +
                                        std::to_string(tick) + " (rc=" + std::to_string(erc) +
                                        ", entity_count=" + std::to_string(hdr.entity_count) + ")";
                return summary;
            }
            {
                const uint32_t ecnt = hdr.entity_count;
                for (uint32_t e = 0u; e < ecnt; ++e) {
                    const AeEntityObsRecord& r = ent_buf[e];
                    EntityKinTrack& tr = (r.entity_id < direct_kin.size())
                        ? direct_kin[r.entity_id] : sparse_kin[r.entity_id];
                    if (!tr.active) {
                        tr.active = true;
                        tr.accel_mad.cap = mad_cap;
                        tr.rot_mad.cap   = mad_cap;
                    }
                    const double px = static_cast<double>(r.pos_um[0]) * 1e-6;
                    const double py = static_cast<double>(r.pos_um[1]) * 1e-6;
                    const double pz = static_cast<double>(r.pos_um[2]) * 1e-6;
                    const bool q_bad = !std::isfinite(r.rot_xyzw[0]) || !std::isfinite(r.rot_xyzw[1]) ||
                                       !std::isfinite(r.rot_xyzw[2]) || !std::isfinite(r.rot_xyzw[3]);

                    if (q_bad) {
                        ScanAnomalyEvent ev{};
                        ev.channel        = "kinematics_snap";
                        ev.sub_kind       = "non_finite_quat";
                        ev.tick           = tick;
                        ev.entity_id      = r.entity_id;
                        ev.z_mad          = 999.0;
                        ev.severity_score = 999.0;
                        addEvent(summary, ev);
                    } else if (tr.seen_samples >= 1u && tr.last_tick + 1u == tick) {
                        // Quaternion delta angle
                        const double dot = std::fabs(
                            static_cast<double>(tr.q1[0]) * r.rot_xyzw[0] +
                            static_cast<double>(tr.q1[1]) * r.rot_xyzw[1] +
                            static_cast<double>(tr.q1[2]) * r.rot_xyzw[2] +
                            static_cast<double>(tr.q1[3]) * r.rot_xyzw[3]);
                        const float dotf = static_cast<float>(std::clamp(dot, 0.0, 1.0));
                        const double d_deg = 2.0 * static_cast<double>(ae::core::det_atan2(
                            ae::core::det_sqrt(std::max(0.0f, 1.0f - dotf * dotf)), dotf)) * kRadToDeg;
                        bool snapped = false;

                        if (tr.seen_samples >= 2u) {
                            const double ax = px - 2.0 * tr.p1[0] + tr.p2[0];
                            const double ay = py - 2.0 * tr.p1[1] + tr.p2[1];
                            const double az = pz - 2.0 * tr.p1[2] + tr.p2[2];
                            const double a_mag = detSqrtF64(ax * ax + ay * ay + az * az);

                            if (a_mag > th.kin_min_pos_accel_m && tr.accel_mad.count >= 4u) {
                                double med = 0.0, mad = 0.0;
                                tr.accel_mad.medianAndMad(med, mad);
                                const double denom = std::max(1.4826 * mad, th.kin_eps_pos_accel_m);
                                const double z = (a_mag - med) / denom;
                                if (z > th.z_mad_threshold && tick >= tr.cooldown_until_tick) {
                                    ScanAnomalyEvent ev{};
                                    ev.channel        = "kinematics_snap";
                                    ev.sub_kind       = "pos_accel_snap";
                                    ev.tick           = tick;
                                    ev.entity_id      = r.entity_id;
                                    ev.delta_m        = a_mag;
                                    ev.delta_deg      = d_deg;
                                    ev.z_mad          = z;
                                    ev.severity_score = z;
                                    addEvent(summary, ev);
                                    tr.cooldown_until_tick = tick + 3u;
                                    snapped = true;
                                }
                            }
                            if (!snapped) tr.accel_mad.push(static_cast<float>(a_mag));
                        }

                        if (!snapped && d_deg > th.kin_min_rot_deg && tr.rot_mad.count >= 4u) {
                            double med = 0.0, mad = 0.0;
                            tr.rot_mad.medianAndMad(med, mad);
                            const double denom = std::max(1.4826 * mad, th.kin_eps_rot_deg);
                            const double z = (d_deg - med) / denom;
                            if (z > th.z_mad_threshold && tick >= tr.cooldown_until_tick) {
                                ScanAnomalyEvent ev{};
                                ev.channel        = "kinematics_snap";
                                ev.sub_kind       = "quat_rot_snap";
                                ev.tick           = tick;
                                ev.entity_id      = r.entity_id;
                                ev.delta_deg      = d_deg;
                                ev.z_mad          = z;
                                ev.severity_score = z;
                                addEvent(summary, ev);
                                tr.cooldown_until_tick = tick + 3u;
                                snapped = true;
                            }
                        }
                        if (!snapped) tr.rot_mad.push(static_cast<float>(d_deg));
                    }

                    tr.p2[0] = tr.p1[0]; tr.p2[1] = tr.p1[1]; tr.p2[2] = tr.p1[2];
                    tr.p1[0] = px;       tr.p1[1] = py;       tr.p1[2] = pz;
                    std::memcpy(tr.q1, r.rot_xyzw, sizeof(tr.q1));
                    tr.last_tick = tick;
                    ++tr.seen_samples;
                }
            }
        }

        // -----------------------------------------------------------------
        // Channels 2 & 3: camera_snap & ui_layout_anomaly (build_frame)
        // -----------------------------------------------------------------
        if (api->build_frame) {
            frame_rec.reset(opts.viewport_w, opts.viewport_h);
            const int bfrc = api->build_frame(stepper.state(), stepper.prevState(), 1.0, &rec_tbl, &frame_rec);
            if (bfrc != AE_V3_OK) {
                summary.error_message = "runTemporalScanCpu: build_frame failed at tick " +
                                        std::to_string(tick) + " (rc=" + std::to_string(bfrc) + ")";
                return summary;
            }

            if (frame_rec.has_camera) {
                const AeFrameCameraV3& c = frame_rec.camera;
                if (camHasNonFinite(c)) {
                    ScanAnomalyEvent ev{};
                    ev.channel        = "camera_snap";
                    ev.sub_kind       = "non_finite_or_invalid_frustum";
                    ev.tick           = tick;
                    ev.z_mad          = 999.0;
                    ev.severity_score = 999.0;
                    addEvent(summary, ev);
                    cam_cooldown_until = tick + 2u;
                } else {
                    double fwd[3]{};
                    computeCamForward(c, fwd);
                    if (has_prev_cam) {
                        const double dx = static_cast<double>(c.position[0]) - prev_cam.position[0];
                        const double dy = static_cast<double>(c.position[1]) - prev_cam.position[1];
                        const double dz = static_cast<double>(c.position[2]) - prev_cam.position[2];
                        const double d_eye = detSqrtF64(dx * dx + dy * dy + dz * dz);
                        const double dot = std::clamp(
                            prev_fwd[0] * fwd[0] + prev_fwd[1] * fwd[1] + prev_fwd[2] * fwd[2], -1.0, 1.0);
                        const float dotf = static_cast<float>(dot);
                        const double d_ang = static_cast<double>(ae::core::det_atan2(
                            ae::core::det_sqrt(std::max(0.0f, 1.0f - dotf * dotf)), dotf)) * kRadToDeg;
                        const double d_fov = std::fabs(static_cast<double>(c.fov_y_deg) - prev_cam.fov_y_deg);

                        bool cam_snapped = false;
                        if (d_eye > th.cam_min_eye_jump_m && cam_eye_mad.count >= 4u) {
                            double med = 0.0, mad = 0.0;
                            cam_eye_mad.medianAndMad(med, mad);
                            const double z = (d_eye - med) / std::max(1.4826 * mad, th.cam_eps_eye_jump_m);
                            if (z > th.z_mad_threshold && tick >= cam_cooldown_until) {
                                ScanAnomalyEvent ev{};
                                ev.channel        = "camera_snap";
                                ev.sub_kind       = "eye_jump";
                                ev.tick           = tick;
                                ev.delta_m        = d_eye;
                                ev.delta_deg      = d_ang;
                                ev.delta_fov      = d_fov;
                                ev.z_mad          = z;
                                ev.severity_score = z;
                                addEvent(summary, ev);
                                cam_cooldown_until = tick + 3u;
                                cam_snapped = true;
                            }
                        }
                        if (!cam_snapped && d_ang > th.cam_min_angle_deg && cam_ang_mad.count >= 4u) {
                            double med = 0.0, mad = 0.0;
                            cam_ang_mad.medianAndMad(med, mad);
                            const double z = (d_ang - med) / std::max(1.4826 * mad, th.cam_eps_angle_deg);
                            if (z > th.z_mad_threshold && tick >= cam_cooldown_until) {
                                ScanAnomalyEvent ev{};
                                ev.channel        = "camera_snap";
                                ev.sub_kind       = "gaze_angle_jump";
                                ev.tick           = tick;
                                ev.delta_m        = d_eye;
                                ev.delta_deg      = d_ang;
                                ev.delta_fov      = d_fov;
                                ev.z_mad          = z;
                                ev.severity_score = z;
                                addEvent(summary, ev);
                                cam_cooldown_until = tick + 3u;
                                cam_snapped = true;
                            }
                        }
                        if (!cam_snapped && d_fov > th.cam_min_fov_deg && cam_fov_mad.count >= 4u) {
                            double med = 0.0, mad = 0.0;
                            cam_fov_mad.medianAndMad(med, mad);
                            const double z = (d_fov - med) / std::max(1.4826 * mad, th.cam_eps_fov_deg);
                            if (z > th.z_mad_threshold && tick >= cam_cooldown_until) {
                                ScanAnomalyEvent ev{};
                                ev.channel        = "camera_snap";
                                ev.sub_kind       = "fov_jump";
                                ev.tick           = tick;
                                ev.delta_m        = d_eye;
                                ev.delta_deg      = d_ang;
                                ev.delta_fov      = d_fov;
                                ev.z_mad          = z;
                                ev.severity_score = z;
                                addEvent(summary, ev);
                                cam_cooldown_until = tick + 3u;
                                cam_snapped = true;
                            }
                        }
                        if (!cam_snapped) {
                            cam_eye_mad.push(static_cast<float>(d_eye));
                            cam_ang_mad.push(static_cast<float>(d_ang));
                            cam_fov_mad.push(static_cast<float>(d_fov));
                        }
                    }
                    prev_cam     = c;
                    prev_fwd[0]  = fwd[0]; prev_fwd[1] = fwd[1]; prev_fwd[2] = fwd[2];
                    has_prev_cam = true;
                }
            }

            // Channel 3: ui_layout_anomaly (overlap onset, viewport clip, 1-frame jitter)
            curr_ui_overlaps.clear();
            const size_t n_ui = frame_rec.ui_boxes.size();
            for (size_t a = 0u; a < n_ui; ++a) {
                const UiBox2D& ba = frame_rec.ui_boxes[a];
                if (ba.w <= 0.0f || ba.h <= 0.0f) continue;

                // Viewport clip check
                const bool oob = (ba.x < 0.0f || ba.y < 0.0f ||
                                  ba.x + ba.w > static_cast<float>(frame_rec.vp_w) + 0.5f ||
                                  ba.y + ba.h > static_cast<float>(frame_rec.vp_h) + 0.5f);
                if (oob && !prev_ui_oob[ba.elem_id]) {
                    ScanAnomalyEvent ev{};
                    ev.channel        = "ui_layout_anomaly";
                    ev.sub_kind       = "ui_viewport_clip";
                    ev.tick           = tick;
                    ev.entity_id      = ba.elem_id;
                    ev.has_bbox       = true;
                    ev.pixel_bbox     = {
                        static_cast<uint32_t>(std::max(0.0f, ba.x)),
                        static_cast<uint32_t>(std::max(0.0f, ba.y)),
                        static_cast<uint32_t>(std::max(1.0f, ba.w)),
                        static_cast<uint32_t>(std::max(1.0f, ba.h))
                    };
                    ev.severity_score = 50.0;
                    addEvent(summary, ev);
                }
                prev_ui_oob[ba.elem_id] = oob;

                // 1-frame UI coordinate jitter check
                UiPosTrack& ut = ui_pos_tracks[ba.elem_id];
                if (ut.seen == 0u) ut.jit_mad.cap = mad_cap;
                if (ut.seen >= 2u && ut.last_tick + 1u == tick) {
                    const double jx = static_cast<double>(ba.x) - 2.0 * ut.x1 + ut.x2;
                    const double jy = static_cast<double>(ba.y) - 2.0 * ut.y1 + ut.y2;
                    const double jmag = detSqrtF64(jx * jx + jy * jy);
                    bool jflag = false;
                    if (jmag > th.ui_min_jitter_px && ut.jit_mad.count >= 4u) {
                        double med = 0.0, mad = 0.0;
                        ut.jit_mad.medianAndMad(med, mad);
                        const double z = (jmag - med) / std::max(1.4826 * mad, th.ui_eps_jitter_px);
                        if (z > th.z_mad_threshold && tick >= ut.cooldown_until) {
                            ScanAnomalyEvent ev{};
                            ev.channel        = "ui_layout_anomaly";
                            ev.sub_kind       = "ui_jitter_1frame";
                            ev.tick           = tick;
                            ev.entity_id      = ba.elem_id;
                            ev.z_mad          = z;
                            ev.delta_m        = jmag;
                            ev.has_bbox       = true;
                            ev.pixel_bbox     = {
                                static_cast<uint32_t>(std::max(0.0f, ba.x)),
                                static_cast<uint32_t>(std::max(0.0f, ba.y)),
                                static_cast<uint32_t>(std::max(1.0f, ba.w)),
                                static_cast<uint32_t>(std::max(1.0f, ba.h))
                            };
                            ev.severity_score = z;
                            addEvent(summary, ev);
                            ut.cooldown_until = tick + 3u;
                            jflag = true;
                        }
                    }
                    if (!jflag) ut.jit_mad.push(static_cast<float>(jmag));
                }
                ut.x2 = ut.x1; ut.y2 = ut.y1;
                ut.x1 = ba.x;  ut.y1 = ba.y;
                ut.last_tick = tick;
                ++ut.seen;

                // Pairwise overlap onset check
                for (size_t b = a + 1u; b < n_ui; ++b) {
                    const UiBox2D& bb = frame_rec.ui_boxes[b];
                    if (bb.w <= 0.0f || bb.h <= 0.0f) continue;
                    std::array<uint32_t, 4> obbox{};
                    const double area = boxOverlap(ba, bb, obbox);
                    if (area >= th.ui_min_overlap_px2) {
                        const uint32_t lo = std::min(ba.elem_id, bb.elem_id);
                        const uint32_t hi = std::max(ba.elem_id, bb.elem_id);
                        const uint64_t pk = (static_cast<uint64_t>(lo) << 32) | hi;
                        curr_ui_overlaps[pk] = area;
                        const auto pit = prev_ui_overlaps.find(pk);
                        const double prev_area = (pit != prev_ui_overlaps.end()) ? pit->second : 0.0;
                        if (area > prev_area + th.ui_min_overlap_px2) {
                            ScanAnomalyEvent ev{};
                            ev.channel        = "ui_layout_anomaly";
                            ev.sub_kind       = "ui_overlap";
                            ev.tick           = tick;
                            ev.entity_id      = lo;
                            ev.entity_b       = hi;
                            ev.overlap_px2    = area;
                            ev.has_bbox       = true;
                            ev.pixel_bbox     = obbox;
                            ev.severity_score = area;
                            addEvent(summary, ev);
                        }
                    }
                }
            }
            prev_ui_overlaps.swap(curr_ui_overlaps);
        }

        // -----------------------------------------------------------------
        // Channel 4: frame_time_spike (external pass timings or --measure-timing)
        // Independent OR rule: duration_ms > frame_budget_ms || (warmup && z_mad > frame_z_mad_threshold)
        // -----------------------------------------------------------------
        if (opts.scan_timing || !ext_timings.empty()) {
            std::vector<std::pair<std::string, double>> samples;
            if (auto it = ext_timings.find(tick); it != ext_timings.end()) {
                samples = it->second;
            } else if (opts.scan_timing) {
                const double dur_ms = std::chrono::duration<double, std::milli>(step_t1 - step_t0).count();
                samples.emplace_back("step_v3", dur_ms);
            }
            for (const auto& [pname, dur_ms] : samples) {
                SlidingMad64& pmad = pass_timing_mad[pname];
                if (pmad.cap == 0u) pmad.cap = mad_cap;
                double med = 0.0, mad = 0.0;
                if (pmad.count > 0u) pmad.medianAndMad(med, mad);
                const double denom = std::max(1.4826 * mad, 0.5);
                const double z = (pmad.count > 0u) ? ((dur_ms - med) / denom) : 0.0;
                const bool budget_exceeded = (dur_ms > th.frame_budget_ms);
                const bool mad_spike       = (pmad.count >= 4u && dur_ms > med + th.frame_z_mad_threshold * denom);
                if (budget_exceeded || mad_spike) {
                    ScanAnomalyEvent ev{};
                    ev.channel        = "frame_time_spike";
                    ev.sub_kind       = budget_exceeded ? "pass_budget_spike" : "pass_mad_spike";
                    ev.tick           = tick;
                    ev.pass_name      = pname;
                    ev.duration_ms    = dur_ms;
                    ev.p50_ms         = med;
                    ev.z_mad          = z;
                    ev.severity_score = std::max(z, dur_ms / std::max(th.frame_budget_ms, 1e-3));
                    addEvent(summary, ev);
                } else {
                    pmad.push(static_cast<float>(dur_ms));
                }
            }
        }

        // -----------------------------------------------------------------
        // Channel 5: audio_pcm_anomaly (48 kHz 1-sample click, L/R inv, NaN/clip, silence cut)
        // -----------------------------------------------------------------
        if (opts.scan_audio && api->synth_audio_block && spt > 0u) {
            const uint64_t start_sample = (tick - 1u) * static_cast<uint64_t>(spt);
            const int arc = api->synth_audio_block(stepper.state(), start_sample, spt, clk.sample_hz, pcm_buf.data());
            if (arc != AE_V3_OK) {
                summary.error_message = "runTemporalScanCpu: synth_audio_block failed at tick " +
                                        std::to_string(tick) + " (rc=" + std::to_string(arc) + ")";
                return summary;
            }
            {
                for (uint32_t s = 0u; s < spt; ++s) {
                    const uint64_t gidx = start_sample + s;
                    const float l = pcm_buf[static_cast<size_t>(s) * 2u + 0u];
                    const float r = pcm_buf[static_cast<size_t>(s) * 2u + 1u];
                    const float chv[2] = {l, r};

                    for (int ch = 0; ch < 2; ++ch) {
                        const float x = chv[ch];
                        if (!std::isfinite(x)) {
                            if (gidx >= nan_clip_cd) {
                                ScanAnomalyEvent ev{};
                                ev.channel        = "audio_pcm_anomaly";
                                ev.sub_kind       = "pcm_nan_inf";
                                ev.tick           = tick;
                                ev.sample_index   = gidx;
                                ev.channel_lr     = (ch == 0) ? "L" : "R";
                                ev.nan_count      = 1u;
                                ev.severity_score = 999.0;
                                addEvent(summary, ev);
                                nan_clip_cd = gidx + 64u;
                            }
                            continue;
                        }
                        if (std::fabs(x) >= static_cast<float>(th.audio_clip_abs) && gidx >= nan_clip_cd) {
                            ScanAnomalyEvent ev{};
                            ev.channel        = "audio_pcm_anomaly";
                            ev.sub_kind       = "pcm_hard_clip";
                            ev.tick           = tick;
                            ev.sample_index   = gidx;
                            ev.channel_lr     = (ch == 0) ? "L" : "R";
                            ev.audio_delta    = std::fabs(x);
                            ev.severity_score = 100.0 + std::fabs(x);
                            addEvent(summary, ev);
                            nan_clip_cd = gidx + 64u;
                        }

                        // 2-stage ultra-fast 1-sample step click detector (handles block & tick boundaries)
                        if (total_audio_frames >= 2u) {
                            const float d1 = std::fabs(x - prev1[ch]);
                            const float d2 = std::fabs(x - 2.0f * prev1[ch] + prev2[ch]);
                            bool clicked = false;
                            if (d1 > static_cast<float>(th.audio_click_min_d1) &&
                                d2 > static_cast<float>(th.audio_click_min_d2) &&
                                d2_cnt[ch] >= 16u && gidx >= click_cd[ch]) {
                                float tmp[64];
                                const uint32_t cnt = d2_cnt[ch];
                                for (uint32_t k = 0u; k < cnt; ++k) tmp[k] = d2_ring[ch][k];
                                const uint32_t mid = cnt / 2u;
                                std::nth_element(tmp, tmp + mid, tmp + cnt);
                                const float med = tmp[mid];
                                for (uint32_t k = 0u; k < cnt; ++k) tmp[k] = std::fabs(d2_ring[ch][k] - med);
                                std::nth_element(tmp, tmp + mid, tmp + cnt);
                                const double denom = std::max(1.4826 * static_cast<double>(tmp[mid]), 0.002);
                                const double z = (static_cast<double>(d2) - med) / denom;
                                if (z > th.audio_click_z_mad) {
                                    ScanAnomalyEvent ev{};
                                    ev.channel        = "audio_pcm_anomaly";
                                    ev.sub_kind       = "pcm_step_click";
                                    ev.tick           = tick;
                                    ev.sample_index   = gidx;
                                    ev.channel_lr     = (ch == 0) ? "L" : "R";
                                    ev.audio_delta    = d1;
                                    ev.z_mad          = z;
                                    ev.severity_score = z;
                                    addEvent(summary, ev);
                                    if (out_audio_clips && opts.capture_audio_clips && out_audio_clips->size() < 4u) {
                                        ScanVisualClip clip{};
                                        clip.event = ev;
                                        clip.is_audio_waveform = true;
                                        clip.pcm_window_lr = pcm_buf;
                                        out_audio_clips->push_back(std::move(clip));
                                    }
                                    click_cd[ch] = gidx + 16u;
                                    clicked = true;
                                }
                            }
                            if (!clicked) {
                                d2_ring[ch][d2_head[ch]] = d2;
                                d2_head[ch] = (d2_head[ch] + 1u) & 63u;
                                if (d2_cnt[ch] < 64u) ++d2_cnt[ch];
                            }
                        }

                        // Abrupt silence cut detection
                        if (x == 0.0f) {
                            if (zero_run[ch] == 0u && total_audio_frames >= 32u) {
                                double sq = 0.0;
                                for (int k = 0; k < 32; ++k) sq += pre_sq_ring[ch][k];
                                const double pre_rms = detSqrtF64(sq / 32.0);
                                if (pre_rms > th.audio_silence_pre_rms && std::fabs(prev1[ch]) > 0.02f) {
                                    pre_rms_at_drop[ch] = pre_rms;
                                    silence_armed[ch]   = true;
                                }
                            }
                            ++zero_run[ch];
                            if (silence_armed[ch] && zero_run[ch] == th.audio_silence_zero_run) {
                                ScanAnomalyEvent ev{};
                                ev.channel        = "audio_pcm_anomaly";
                                ev.sub_kind       = "pcm_abrupt_silence";
                                ev.tick           = tick;
                                ev.sample_index   = (gidx >= th.audio_silence_zero_run) ? (gidx - th.audio_silence_zero_run + 1u) : 0u;
                                ev.channel_lr     = (ch == 0) ? "L" : "R";
                                ev.local_rms      = pre_rms_at_drop[ch];
                                ev.severity_score = 40.0 + pre_rms_at_drop[ch] * 100.0;
                                addEvent(summary, ev);
                                silence_armed[ch] = false;
                            }
                        } else {
                            zero_run[ch]      = 0u;
                            silence_armed[ch] = false;
                            pre_sq_ring[ch][pre_head[ch]] = x * x;
                            pre_head[ch] = (pre_head[ch] + 1u) & 31u;
                        }

                        prev2[ch] = prev1[ch];
                        prev1[ch] = x;
                    }

                    // 512-sample sliding L/R phase inversion check (evaluated every 64 samples, 0 drift)
                    lr_ring[lr_head][0] = std::isfinite(l) ? l : 0.0f;
                    lr_ring[lr_head][1] = std::isfinite(r) ? r : 0.0f;
                    lr_head = (lr_head + 1u) & 511u;
                    if (lr_cnt < 512u) ++lr_cnt;

                    if (lr_cnt == 512u && (gidx & 63u) == 63u && gidx >= lr_inv_cd) {
                        double sll = 0.0, srr = 0.0, slr = 0.0;
                        for (uint32_t k = 0u; k < 512u; ++k) {
                            const double vl = lr_ring[k][0];
                            const double vr = lr_ring[k][1];
                            sll += vl * vl;
                            srr += vr * vr;
                            slr += vl * vr;
                        }
                        const double rms_l = detSqrtF64(sll / 512.0);
                        const double rms_r = detSqrtF64(srr / 512.0);
                        if (rms_l > th.audio_lr_min_rms && rms_r > th.audio_lr_min_rms) {
                            const double corr = slr / detSqrtF64(sll * srr);
                            if (corr < th.audio_lr_inv_corr) {
                                ScanAnomalyEvent ev{};
                                ev.channel        = "audio_pcm_anomaly";
                                ev.sub_kind       = "pcm_lr_phase_inversion";
                                ev.tick           = tick;
                                ev.sample_index   = gidx;
                                ev.channel_lr     = "LR";
                                ev.lr_corr        = corr;
                                ev.local_rms      = 0.5 * (rms_l + rms_r);
                                ev.severity_score = 50.0 + (-corr) * 50.0;
                                addEvent(summary, ev);
                                if (out_audio_clips && opts.capture_audio_clips && out_audio_clips->size() < 4u) {
                                    ScanVisualClip clip{};
                                    clip.event = ev;
                                    clip.is_audio_waveform = true;
                                    clip.pcm_window_lr = pcm_buf;
                                    out_audio_clips->push_back(std::move(clip));
                                }
                                lr_inv_cd = gidx + 512u;
                            }
                        }
                    }

                    ++total_audio_frames;
                }
            }
        }
    }

    summary.audio_samples_scanned = total_audio_frames;
    compressTopKPerChannel(summary, summary.top_k);

    const auto t1 = Clock::now();
    summary.tier_a_elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    summary.tier_a_ticks_per_sec = (summary.tier_a_elapsed_ms > 0.0)
        ? (static_cast<double>(summary.ticks_scanned) * 1000.0 / summary.tier_a_elapsed_ms)
        : 0.0;
    summary.total_elapsed_ms = summary.tier_a_elapsed_ms;
    summary.ok = true;
    return summary;
}

void compressTopKPerChannel(ScanSummary& summary, uint32_t top_k) {
    const uint32_t k = std::max<uint32_t>(1u, top_k);
    std::map<std::string, std::vector<ScanAnomalyEvent>> by_ch;
    for (auto& ev : summary.anomalies) {
        by_ch[ev.channel].push_back(std::move(ev));
    }
    summary.anomalies.clear();
    for (auto& [ch, vec] : by_ch) {
        std::sort(vec.begin(), vec.end(), [](const ScanAnomalyEvent& a, const ScanAnomalyEvent& b) {
            if (a.severity_score != b.severity_score) return a.severity_score > b.severity_score;
            if (a.tick != b.tick) return a.tick < b.tick;
            if (a.entity_id != b.entity_id) return a.entity_id < b.entity_id;
            return a.sample_index < b.sample_index;
        });
        if (vec.size() > k) vec.resize(k);
        for (auto& ev : vec) summary.anomalies.push_back(std::move(ev));
    }
    std::sort(summary.anomalies.begin(), summary.anomalies.end(),
              [](const ScanAnomalyEvent& a, const ScanAnomalyEvent& b) {
                  if (a.tick != b.tick) return a.tick < b.tick;
                  if (a.channel != b.channel) return a.channel < b.channel;
                  if (a.entity_id != b.entity_id) return a.entity_id < b.entity_id;
                  return a.sample_index < b.sample_index;
              });
}

Json scanSummaryToJson(const ScanSummary& s) {
    Json root = Json::object();
    root["protocol"]              = "reify.scan/1";
    root["mode"]                  = "physical_anomaly_radar";
    root["visual_quality"]        = "not_measured";
    root["ok"]                    = s.ok;
    if (!s.error_message.empty()) root["error_message"] = s.error_message;
    root["game_id"]               = s.game_id;
    root["tick_hz"]               = static_cast<int64_t>(s.tick_hz);
    root["sample_hz"]             = static_cast<int64_t>(s.sample_hz);
    root["ticks_scanned"]         = static_cast<int64_t>(s.ticks_scanned);
    root["audio_samples_scanned"] = static_cast<int64_t>(s.audio_samples_scanned);
    root["top_k"]                 = static_cast<int64_t>(s.top_k);
    root["gpu_enabled"]           = s.gpu_enabled;
    root["gpu_bursts_executed"]   = static_cast<int64_t>(s.gpu_bursts_executed);
    root["gpu_device_name"]       = s.gpu_device_name;
    root["asset_binding"]         = s.asset_binding.empty()
        ? (s.gpu_enabled ? std::string("SYNTHETIC_UNIT_CUBE_NO_MANIFEST") : std::string("CPU_ONLY_NO_GPU"))
        : s.asset_binding;
    root["total_anomalies_raw"]   = static_cast<int64_t>(s.total_anomalies_raw);
    root["anomalies_returned"]    = static_cast<int64_t>(s.anomalies.size());

    Json timing = Json::object();
    timing["tier_a_elapsed_ms"]    = round4(s.tier_a_elapsed_ms);
    timing["tier_a_ticks_per_sec"] = round4(s.tier_a_ticks_per_sec);
    timing["tier_b_elapsed_ms"]    = round4(s.tier_b_elapsed_ms);
    timing["total_elapsed_ms"]     = round4(s.total_elapsed_ms);
    root["timing"] = std::move(timing);

    Json counts = Json::object();
    static const char* kAllChannels[] = {
        "kinematics_snap", "camera_snap", "ui_layout_anomaly", "frame_time_spike",
        "audio_pcm_anomaly", "z_fighting", "skin_vertex_explosion", "render_nan_or_flicker"
    };
    for (const char* ch : kAllChannels) {
        auto it = s.channel_raw_counts.find(ch);
        counts[ch] = static_cast<int64_t>(it != s.channel_raw_counts.end() ? it->second : 0u);
    }
    root["channel_counts"] = std::move(counts);

    Json arr = Json::array();
    for (const auto& ev : s.anomalies) {
        Json j = Json::object();
        j["channel"]        = ev.channel;
        j["sub_kind"]       = ev.sub_kind;
        j["tick"]           = static_cast<int64_t>(ev.tick);
        j["severity_score"] = round4(ev.severity_score);
        if (ev.entity_id != 0u || ev.channel == "kinematics_snap" || ev.channel == "z_fighting" ||
            ev.channel == "skin_vertex_explosion" || ev.channel == "ui_layout_anomaly") {
            j["entity_id"] = static_cast<int64_t>(ev.entity_id);
        }
        if (ev.entity_b != 0u || ev.channel == "z_fighting" || ev.sub_kind == "ui_overlap") {
            j["entity_b"] = static_cast<int64_t>(ev.entity_b);
        }
        if (ev.mesh_id != 0xFFFFFFFFu) j["mesh_id"] = static_cast<int64_t>(ev.mesh_id);
        if (ev.channel == "skin_vertex_explosion") {
            j["worst_vertex_idx"] = static_cast<int64_t>(ev.worst_vertex_idx);
            j["stretch_ratio"]    = round4(ev.stretch_ratio);
            j["delta_m"]          = round4(ev.delta_m);
            j["nan_verts"]        = static_cast<int64_t>(ev.nan_count);
        }
        if (ev.channel == "kinematics_snap") {
            j["delta_m"]   = round4(ev.delta_m);
            j["delta_deg"] = round4(ev.delta_deg);
            j["z_mad"]     = round4(ev.z_mad);
        }
        if (ev.channel == "camera_snap") {
            j["delta_eye_m"]     = round4(ev.delta_m);
            j["delta_angle_deg"] = round4(ev.delta_deg);
            j["delta_fov"]       = round4(ev.delta_fov);
            j["z_mad"]           = round4(ev.z_mad);
        }
        if (ev.channel == "ui_layout_anomaly") {
            j["overlap_px2"] = round4(ev.overlap_px2);
            if (ev.z_mad > 0.0) j["z_mad"] = round4(ev.z_mad);
        }
        if (ev.channel == "frame_time_spike") {
            j["pass_name"]   = ev.pass_name;
            j["duration_ms"] = round4(ev.duration_ms);
            j["p50_ms"]      = round4(ev.p50_ms);
            j["z_mad"]       = round4(ev.z_mad);
        }
        if (ev.channel == "audio_pcm_anomaly") {
            j["sample_index"] = static_cast<int64_t>(ev.sample_index);
            j["channel_lr"]   = ev.channel_lr;
            j["delta"]        = round4(ev.audio_delta);
            j["local_rms"]    = round4(ev.local_rms);
            j["lr_corr"]      = round4(ev.lr_corr);
            j["z_mad"]        = round4(ev.z_mad);
        }
        if (ev.channel == "z_fighting") {
            j["osc_pixels"]   = static_cast<int64_t>(ev.osc_pixels);
            j["depth_gap_mm"] = round4(ev.depth_gap_mm);
        }
        if (ev.channel == "render_nan_or_flicker") {
            j["nan_inf_count"] = static_cast<int64_t>(ev.nan_count);
            j["luma_delta"]    = round4(ev.luma_delta);
        }
        if (ev.has_bbox) {
            Json bb = Json::array();
            for (int k = 0; k < 4; ++k) bb.push(static_cast<int64_t>(ev.pixel_bbox[k]));
            j["pixel_bbox"] = std::move(bb);
        }
        arr.push(std::move(j));
    }
    root["anomalies"] = std::move(arr);

    if (!s.sheet_path.empty()) {
        Json sh = Json::object();
        sh["path"]   = s.sheet_path;
        sh["sha256"] = s.sheet_sha256;
        sh["width"]  = static_cast<int64_t>(s.sheet_width);
        sh["height"] = static_cast<int64_t>(s.sheet_height);
        root["sheet"] = std::move(sh);
    }
    root["vulkan_validation_errors"]   = static_cast<int64_t>(s.vulkan_val_errors);
    root["vulkan_validation_warnings"] = static_cast<int64_t>(s.vulkan_val_warnings);
    return root;
}

} // namespace ae::verify
