// examples/macos_metal_minimal/main.cpp
// Self-contained macOS interactive SDK example wiring:
//   ae::platform::Window -> createMetalLayer() -> ae::gfx::T1MetalRenderer
//   + ae::ui::FontAtlas (MSDF overlay) + ae::audio::RealtimeMixer & Speaker
//
// Controls (interactive mode):
//   W/A/S/D : Move 3D cube & live spatial audio emitter
//   Wheel   : Zoom camera distance and adjust live voice gain (mouse vs trackpad detected)
//   L       : Toggle live voice low-pass filter brightness (20000 Hz <-> 450 Hz)
//   R       : Toggle live voice reverb send (0.30 <-> 1.00)
//   M       : Toggle audio mute
//   P       : Toggle custom full-screen post-process pass (runs before 2D UI)
//   Escape  : Quit
//
// CLI flags:
//   ./macos_metal_minimal [--headless-frames <N>] [--mute]

#include "ae/abi_v3.h"
#include "ae/audio/device.hpp"
#include "ae/audio/mixer.hpp"
#include "ae/gfx/t1_metal.hpp"
#include "ae/platform/window.hpp"
#include "ae/ui/draw_cmd.hpp"
#include "ae/ui/font_atlas.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

bool parsePositiveIntStrict(const char* raw, int minVal, int maxVal, int& out) {
    if (!raw || raw[0] == '\0') return false;
    errno = 0;
    char* end = nullptr;
    const long long val = std::strtoll(raw, &end, 10);
    if (errno != 0 || end == raw || *end != '\0') return false;
    if (val < static_cast<long long>(minVal) || val > static_cast<long long>(maxVal)) return false;
    out = static_cast<int>(val);
    return true;
}

void printUsage(FILE* stream, const char* prog) {
    std::fprintf(stream, "Usage: %s [--headless-frames <1..1000000>] [--mute] [--help]\n", prog ? prog : "macos_metal_minimal");
}

void appendBox(std::vector<ae::gfx::ReifyVertex>& verts, std::vector<uint32_t>& idx,
               float cx, float cy, float cz, float hx, float hy, float hz, uint32_t matId) {
    struct Face { float n[3]; float c[4][3]; };
    const Face faces[6] = {
        {{ 0, 0, 1}, {{-hx,-hy, hz},{ hx,-hy, hz},{ hx, hy, hz},{-hx, hy, hz}}},
        {{ 0, 0,-1}, {{ hx,-hy,-hz},{-hx,-hy,-hz},{-hx, hy,-hz},{ hx, hy,-hz}}},
        {{ 1, 0, 0}, {{ hx,-hy, hz},{ hx,-hy,-hz},{ hx, hy,-hz},{ hx, hy, hz}}},
        {{-1, 0, 0}, {{-hx,-hy,-hz},{-hx,-hy, hz},{-hx, hy, hz},{-hx, hy,-hz}}},
        {{ 0, 1, 0}, {{-hx, hy, hz},{ hx, hy, hz},{ hx, hy,-hz},{-hx, hy,-hz}}},
        {{ 0,-1, 0}, {{-hx,-hy,-hz},{ hx,-hy,-hz},{ hx,-hy, hz},{-hx,-hy, hz}}},
    };
    for (const auto& f : faces) {
        const uint32_t base = static_cast<uint32_t>(verts.size());
        for (int k = 0; k < 4; ++k) {
            ae::gfx::ReifyVertex v{};
            v.pos[0] = cx + f.c[k][0]; v.pos[1] = cy + f.c[k][1]; v.pos[2] = cz + f.c[k][2];
            v.norm[0] = f.n[0];        v.norm[1] = f.n[1];        v.norm[2] = f.n[2];
            v.u = (k == 1 || k == 2) ? 1.0f : 0.0f;
            v.v = (k >= 2) ? 1.0f : 0.0f;
            v.material_index = matId;
            verts.push_back(v);
        }
        idx.insert(idx.end(), {base, base + 1u, base + 2u, base, base + 2u, base + 3u});
    }
}

void writeTranslateMat4(float m[16], float tx, float ty, float tz) {
    std::memset(m, 0, sizeof(float) * 16);
    m[0] = m[5] = m[10] = m[15] = 1.0f;
    m[12] = tx; m[13] = ty; m[14] = tz;
}

std::vector<float> makeLoopingTone(int sampleRate, float freqHz, float seconds) {
    const size_t n = static_cast<size_t>(static_cast<float>(sampleRate) * seconds);
    std::vector<float> pcm(n, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        const float ph = ae::audio::kTwoPiF * freqHz * static_cast<float>(i) / static_cast<float>(sampleRate);
        pcm[i] = 0.28f * ae::audio::detSinF(ph) + 0.10f * ae::audio::detSinF(ph * 2.0f);
    }
    return pcm;
}

} // namespace

int main(int argc, char** argv) {
    int headlessFrames = 0;
    bool hasHeadlessFrames = false;
    bool startMuted = false;
    for (int i = 1; i < argc; ++i) {
        const char* arg = argv[i];
        if (std::strcmp(arg, "--help") == 0 || std::strcmp(arg, "-h") == 0) {
            printUsage(stdout, argv[0]);
            return 0;
        } else if (std::strcmp(arg, "--headless-frames") == 0) {
            if (hasHeadlessFrames) {
                std::fprintf(stderr, "[macos_metal_minimal] Duplicate --headless-frames flag\n");
                printUsage(stderr, argv[0]);
                return 2;
            }
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[macos_metal_minimal] Missing value for --headless-frames\n");
                printUsage(stderr, argv[0]);
                return 2;
            }
            if (!parsePositiveIntStrict(argv[++i], 1, 1000000, headlessFrames)) {
                std::fprintf(stderr, "[macos_metal_minimal] Invalid --headless-frames value '%s' (expected integer in [1, 1000000])\n", argv[i]);
                printUsage(stderr, argv[0]);
                return 2;
            }
            hasHeadlessFrames = true;
        } else if (std::strcmp(arg, "--mute") == 0) {
            startMuted = true;
        } else {
            std::fprintf(stderr, "[macos_metal_minimal] Unknown argument: %s\n", arg);
            printUsage(stderr, argv[0]);
            return 2;
        }
    }
    const bool headless = hasHeadlessFrames;

    // 1. OS Window & CAMetalLayer extraction (headless uses SDL dummy driver)
    ae::platform::WindowRequest wreq{};
    wreq.title         = "Reify macOS Metal Minimal Example";
    wreq.width         = 1280;
    wreq.height        = 720;
    wreq.headless      = headless;
    wreq.vulkanSurface = false;
    ae::platform::Window window(wreq);

    int ptW = 1280, ptH = 720, pxW = 1280, pxH = 720;
    window.size(ptW, ptH, pxW, pxH);

    // 2. Native Apple Silicon Metal T1 Renderer
    ae::gfx::T1MetalConfig cfg{};
    cfg.width  = static_cast<uint32_t>(std::max(1, pxW));
    cfg.height = static_cast<uint32_t>(std::max(1, pxH));
    cfg.enable_memoryless_gbuffer = true;

    ae::gfx::T1MetalRenderer renderer;
    std::string err;
    if (!renderer.init(cfg, err)) {
        std::fprintf(stderr, "[macos_metal_minimal] Metal init failed: %s\n", err.c_str());
        return 1;
    }
    if (!headless) {
        void* layer = window.createMetalLayer();
        if (!layer || !renderer.attach_metal_layer(layer, /*display_sync_enabled=*/true, err)) {
            std::fprintf(stderr, "[macos_metal_minimal] attach_metal_layer failed: %s\n", err.c_str());
            return 1;
        }
    }

    // 3. Optional runtime FontAtlas (built-in ASCII fallback if no external .ttf is configured)
    std::vector<uint32_t> ascii;
    for (uint32_t cp = 0x20u; cp <= 0x7Eu; ++cp) ascii.push_back(cp);
    ae::ui::FontAtlas fontAtlas;
    ae::ui::FontAtlasConfig fcfg{};
    fcfg.atlas_width = 512u; fcfg.atlas_height = 512u;
    fcfg.em_size_px = 28.0f; fcfg.format = ae::ui::AtlasFormat::MSDF_RGB8;
    const std::string fontPath = ae::ui::FontAtlas::default_sdk_font_path();
    if (!fontAtlas.build_from_ttf_file(fontPath, ascii, fcfg) || fontAtlas.pixels().empty() ||
        fontAtlas.width() == 0u || fontAtlas.height() == 0u) {
        std::fprintf(stderr, "[macos_metal_minimal] FontAtlas build failed for '%s'\n", fontPath.c_str());
        return 1;
    }
    const uint32_t prevResErrs = renderer.resource_error_count();
    renderer.upload_ui_font_atlas_rgb8(0u, fontAtlas.pixels().data(),
                                       fontAtlas.width(), fontAtlas.height(), "sdk_msdf");
    if (renderer.resource_error_count() > prevResErrs) {
        std::fprintf(stderr, "[macos_metal_minimal] UI font atlas upload failed: %s\n", renderer.last_error().c_str());
        return 1;
    }

    // 4. Register simple floor + emitter cube meshes
    ae::gfx::T1PbrMaterial matFloor{};
    matFloor.base_color_factor[0] = 0.36f; matFloor.base_color_factor[1] = 0.38f; matFloor.base_color_factor[2] = 0.42f;
    matFloor.pbr_factors[1] = 0.78f;
    const uint32_t floorMat = renderer.register_material(matFloor, &err);
    if (floorMat == ae::gfx::T1_INVALID_INDEX) {
        std::fprintf(stderr, "[macos_metal_minimal] register_material(floor) failed: %s\n", err.c_str());
        return 1;
    }

    ae::gfx::T1PbrMaterial matCube{};
    matCube.base_color_factor[0] = 0.88f; matCube.base_color_factor[1] = 0.44f; matCube.base_color_factor[2] = 0.18f;
    matCube.pbr_factors[0] = 0.25f; matCube.pbr_factors[1] = 0.35f;
    const uint32_t cubeMat = renderer.register_material(matCube, &err);
    if (cubeMat == ae::gfx::T1_INVALID_INDEX) {
        std::fprintf(stderr, "[macos_metal_minimal] register_material(cube) failed: %s\n", err.c_str());
        return 1;
    }

    std::vector<ae::gfx::ReifyVertex> fv, cv;
    std::vector<uint32_t> fi, ci;
    appendBox(fv, fi, 0.0f, -0.1f, 0.0f, 8.0f, 0.1f, 8.0f, floorMat);
    appendBox(cv, ci, 0.0f,  0.5f, 0.0f, 0.5f, 0.5f, 0.5f, cubeMat);
    const uint32_t floorMesh = renderer.register_static_mesh(
        fv.data(), static_cast<uint32_t>(fv.size()), fi.data(), static_cast<uint32_t>(fi.size()), &err);
    if (floorMesh == ae::gfx::T1_INVALID_INDEX) {
        std::fprintf(stderr, "[macos_metal_minimal] register_static_mesh(floor) failed: %s\n", err.c_str());
        return 1;
    }
    const uint32_t cubeMesh = renderer.register_static_mesh(
        cv.data(), static_cast<uint32_t>(cv.size()), ci.data(), static_cast<uint32_t>(ci.size()), &err);
    if (cubeMesh == ae::gfx::T1_INVALID_INDEX) {
        std::fprintf(stderr, "[macos_metal_minimal] register_static_mesh(cube) failed: %s\n", err.c_str());
        return 1;
    }

    // 4B. Optional custom full-screen post-process pass (PostTonemapBeforeUi: 2D MSDF UI stays unaffected)
    ae::gfx::T1CustomFullscreenPassDesc postDesc{};
    postDesc.stage = ae::gfx::T1CustomFullscreenStage::PostTonemapBeforeUi;
    postDesc.label = "minimal_vignette_post";
    postDesc.msl_source = R"MSL(
float4 eval_custom_fullscreen(
    float2 uv,
    texture2d<float, access::sample> source_color,
    texture2d<float, access::sample> depth_tex,
    sampler linear_samp,
    constant T1FrameUbo& frame_ubo,
    constant T1CustomUserParams& params)
{
    (void)frame_ubo;
    float4 src = source_color.sample(linear_samp, uv);
    float  d   = depth_tex.sample(linear_samp, uv).r;
    float2 p   = uv * 2.0f - 1.0f;
    float  vig = clamp(1.0f - dot(p, p) * params.user_params[0].x, 0.72f, 1.0f);
    float3 col = (d > 0.0f) ? (src.rgb * vig) : src.rgb;
    return float4(col, src.a);
}
)MSL";
    bool postEnabled = false;
    std::string postErr;
    if (renderer.set_custom_fullscreen_pass(postDesc, &postErr)) {
        ae::gfx::T1CustomUserParamsGpu postParams{};
        postParams.user_params[0][0] = 0.14f; // subtle vignette strength
        renderer.set_custom_fullscreen_params(&postParams, sizeof(postParams));
        postEnabled = true;
    } else {
        std::fprintf(stderr, "[macos_metal_minimal] Custom post pass compile failed: %s\n", postErr.c_str());
        return 1;
    }

    // 5. Real-time 3D Audio: RealtimeMixer + AudioRingBuffer + Speaker (systemSound or headless FakeSound)
    ae::audio::RealtimeMixer mixer(20261229ULL);
    mixer.setMusicEnabled(false);
    ae::audio::AudioRingBuffer audioRing(16384u);
    std::unique_ptr<ae::audio::SoundDevice> soundDev;
    if (headless) {
        soundDev = std::make_unique<ae::audio::FakeSound>(0.0, false);
    } else {
        soundDev = ae::audio::systemSound();
        if (!soundDev) {
            std::fprintf(stderr, "[macos_metal_minimal] systemSound() unavailable; falling back to silent FakeSound\n");
            soundDev = std::make_unique<ae::audio::FakeSound>(0.0, false);
        }
    }
    ae::audio::Speaker speaker(audioRing, std::move(soundDev));

    constexpr float kDefaultNominalGain = 0.65f;
    ae::audio::VoiceStartParams vparams{};
    vparams.worldPos    = {0.0f, 0.5f, -2.0f};
    vparams.gain        = startMuted ? 0.0f : kDefaultNominalGain;
    vparams.reverbSend  = 0.30f;
    vparams.lpfCutoffHz = 20000.0f;
    vparams.panLaw      = ae::audio::PanLaw::NaturalSpatial;
    vparams.distanceLaw = ae::audio::DistanceLaw::InverseSquarePhysical;
    vparams.loop        = true;
    const auto loopPcm = makeLoopingTone(ae::audio::kSampleRate, 220.0f, 1.0f);
    const ae::audio::VoiceHandle emitterVoice = mixer.start_buffer_voice(loopPcm, vparams);
    if (!emitterVoice.valid()) {
        std::fprintf(stderr, "[macos_metal_minimal] Failed to start looping audio voice\n");
        return 1;
    }

    // 6. Main Frame Loop (handles Quit, Resize, WASD movement, trackpad/mouse Wheel, live LPF/Reverb)
    ae::audio::Vec3 emitterPos = vparams.worldPos;
    float camDistance  = 6.0f;
    float nominalGain  = kDefaultNominalGain; // Preserved across mute/unmute toggles
    float voiceLpfHz   = vparams.lpfCutoffHz;
    float voiceReverb  = vparams.reverbSend;
    bool  muted        = startMuted;
    bool  lastTrackpad = false;
    bool  running      = true;
    int   frameIndex   = 0;

    // Sample-clock watermark keeps ~85 ms of 48 kHz audio queued regardless of display refresh rate (30/60/120 Hz).
    constexpr uint32_t kAudioWatermarkFrames = 4096u;
    const uint32_t kMaxBlocksPerPump = audioRing.capacityFrames() / static_cast<uint32_t>(ae::audio::kBlockFrames);

    float blkL[ae::audio::kBlockFrames]{}, blkR[ae::audio::kBlockFrames]{};
    float interleaved[ae::audio::kBlockFrames * 2]{};
    ae::gfx::T1MetalFrameRecorder recorder;

    while (running) {
        if (headless && frameIndex == 2) {
            window.injectMouseWheel(0.0f, 1.5f, 640.0f, 360.0f, false, /*trackpad=*/false);
        } else if (headless && frameIndex == 4) {
            window.injectMouseWheel(0.0f, 0.4f, 640.0f, 360.0f, false, /*trackpad=*/true);
            if (!mixer.set_voice_lpf(emitterVoice, 450.0f)) {
                std::fprintf(stderr, "[macos_metal_minimal] set_voice_lpf(450 Hz) failed\n");
                return 1;
            }
            voiceLpfHz = 450.0f;
            if (!mixer.set_voice_reverb_send(emitterVoice, 1.0f)) {
                std::fprintf(stderr, "[macos_metal_minimal] set_voice_reverb_send(1.0) failed\n");
                return 1;
            }
            voiceReverb = 1.0f;
        }
        ae::platform::Happen h{};
        while (window.next(h)) {
            if (h.kind == ae::platform::Happen::Close) {
                running = false;
                break;
            } else if (h.kind == ae::platform::Happen::Resized && h.pixelWidth > 0 && h.pixelHeight > 0) {
                if (!renderer.resize(static_cast<uint32_t>(h.pixelWidth), static_cast<uint32_t>(h.pixelHeight), err)) {
                    std::fprintf(stderr, "[macos_metal_minimal] renderer.resize(%d, %d) failed: %s\n",
                                 h.pixelWidth, h.pixelHeight, err.c_str());
                    return 1;
                }
            } else if (h.kind == ae::platform::Happen::Button && h.down) {
                if (h.name == "Escape") { running = false; break; }
                if (h.name == "W") emitterPos.z -= 0.4f;
                if (h.name == "S") emitterPos.z += 0.4f;
                if (h.name == "A") emitterPos.x -= 0.4f;
                if (h.name == "D") emitterPos.x += 0.4f;
                if (h.name == "L") {
                    const float nextLpf = (voiceLpfHz > 1000.0f) ? 450.0f : 20000.0f;
                    if (mixer.set_voice_lpf(emitterVoice, nextLpf)) {
                        voiceLpfHz = nextLpf;
                    } else {
                        std::fprintf(stderr, "[macos_metal_minimal] set_voice_lpf(%.1f) failed\n", nextLpf);
                    }
                }
                if (h.name == "R") {
                    const float nextReverb = (voiceReverb < 0.6f) ? 1.0f : 0.30f;
                    if (mixer.set_voice_reverb_send(emitterVoice, nextReverb)) {
                        voiceReverb = nextReverb;
                    } else {
                        std::fprintf(stderr, "[macos_metal_minimal] set_voice_reverb_send(%.2f) failed\n", nextReverb);
                    }
                }
                if (h.name == "M") {
                    muted = !muted;
                }
                if (h.name == "P") {
                    if (postEnabled) {
                        renderer.clear_custom_fullscreen_pass();
                        postEnabled = false;
                    } else if (renderer.set_custom_fullscreen_pass(postDesc, &postErr)) {
                        postEnabled = true;
                    } else {
                        std::fprintf(stderr, "[macos_metal_minimal] Re-enabling custom post pass failed: %s\n", postErr.c_str());
                    }
                }
            } else if (h.kind == ae::platform::Happen::Wheel) {
                lastTrackpad = h.wheelTrackpad;
                const float zoomScale = (h.wheelDevice == ae::platform::WheelDevice::Trackpad) ? 0.25f : 0.60f;
                const float gainScale = (h.wheelDevice == ae::platform::WheelDevice::Trackpad) ? 0.04f : 0.08f;
                camDistance = std::clamp(camDistance - h.wheelY * zoomScale, 2.5f, 18.0f);
                nominalGain = std::clamp(nominalGain + h.wheelY * gainScale, 0.05f, 1.0f);
            }
        }
        if (!running) break;

        const ae::audio::Vec3 camPos{0.0f, 2.4f, camDistance};
        mixer.setListener({camPos, {0.0f, 0.0f, -1.0f}, {1.0f, 0.0f, 0.0f}});
        if (!mixer.set_voice_position(emitterVoice, emitterPos)) {
            std::fprintf(stderr, "[macos_metal_minimal] set_voice_position failed\n");
            return 1;
        }
        if (!mixer.set_voice_gain(emitterVoice, muted ? 0.0f : nominalGain)) {
            std::fprintf(stderr, "[macos_metal_minimal] set_voice_gain failed\n");
            return 1;
        }
        for (uint32_t b = 0; b < kMaxBlocksPerPump &&
                             audioRing.availableRead() < kAudioWatermarkFrames &&
                             audioRing.availableWrite() >= static_cast<uint32_t>(ae::audio::kBlockFrames); ++b) {
            mixer.renderBlock(blkL, blkR);
            for (int s = 0; s < ae::audio::kBlockFrames; ++s) {
                interleaved[s * 2] = blkL[s]; interleaved[s * 2 + 1] = blkR[s];
            }
            const uint32_t written = audioRing.pushFrames(interleaved, static_cast<uint32_t>(ae::audio::kBlockFrames));
            if (written != static_cast<uint32_t>(ae::audio::kBlockFrames)) {
                std::fprintf(stderr, "[macos_metal_minimal] AudioRingBuffer short write (%u/%d)\n",
                             written, ae::audio::kBlockFrames);
                break;
            }
        }

        const uint32_t rw = renderer.width(), rh = renderer.height();
        recorder.reset(rw, rh);
        recorder.set_text_expander([&](const AeFrame2DTextV3& desc, const char* utf8,
                                       std::vector<ae::gfx::T1UiDrawCmdGpu>& out) {
            ae::ui::AeUiDrawList dl;
            dl.clear(rw, rh, 1.0f);
            dl.push_2d_text_utf8(fontAtlas, desc.elem_id, 1, desc.x, desc.y, desc.font_px,
                                 {0.0f, 0.0f, static_cast<float>(rw), static_cast<float>(rh)},
                                 desc.color_rgba8, std::string_view(utf8, desc.text_byte_len));
            for (const auto& c : dl.commands) {
                ae::gfx::T1UiDrawCmdGpu gc{};
                gc.kind = c.kind; gc.flags = ae::gfx::T1_UI_FLAG_MSDF_RGB8; gc.texture_id = 0u;
                gc.color_rgba8 = c.color_rgba8; gc.sdf_px_range = c.sdf_px_range;
                gc.rect[0] = c.rect.x; gc.rect[1] = c.rect.y; gc.rect[2] = c.rect.w; gc.rect[3] = c.rect.h;
                gc.clip_rect[0] = c.clip_rect.x; gc.clip_rect[1] = c.clip_rect.y;
                gc.clip_rect[2] = c.clip_rect.w; gc.clip_rect[3] = c.clip_rect.h;
                gc.uv_rect[0] = c.uv_rect.x; gc.uv_rect[1] = c.uv_rect.y;
                gc.uv_rect[2] = c.uv_rect.w; gc.uv_rect[3] = c.uv_rect.h;
                gc.extra[0] = static_cast<float>(fontAtlas.width());
                gc.extra[1] = static_cast<float>(fontAtlas.height());
                out.push_back(gc);
            }
        });

        const AeFrameRecorderV3 v3 = recorder.make_v3_table();
        AeFrameCameraV3 cam{};
        cam.position[0] = camPos.x; cam.position[1] = camPos.y; cam.position[2] = camPos.z;
        cam.target[1] = 0.5f; cam.up[1] = 1.0f;
        cam.fov_y_deg = 48.0f; cam.z_near = 0.1f; cam.z_far = 100.0f;
        cam.width = rw; cam.height = rh; cam.aspect = static_cast<float>(rw) / static_cast<float>(rh);
        cam.exposure = 1.1f;
        v3.set_camera(&recorder, &cam);

        // Shadow-casting local Point light (zero implicit directional sun needed)
        AeFrameLightV3 pointLight{};
        pointLight.position[0] = -2.2f; pointLight.position[1] = 3.4f; pointLight.position[2] = 1.6f;
        pointLight.radius      = 0.25f;
        pointLight.range       = 18.0f;
        pointLight.color[0]    = 1.0f; pointLight.color[1] = 0.94f; pointLight.color[2] = 0.86f;
        pointLight.intensity   = 45.0f;
        pointLight.light_type  = 1u; // Point light: casts 6-face shadow atlas by default
        v3.push_light(&recorder, &pointLight);

        // Shadow-casting cool rim Spot light
        AeFrameLightV3 spotLight{};
        spotLight.position[0]  = 2.6f;  spotLight.position[1]  = 3.8f;  spotLight.position[2]  = -1.8f;
        spotLight.direction[0] = -0.52f; spotLight.direction[1] = -0.78f; spotLight.direction[2] = 0.35f;
        spotLight.radius       = 0.20f;
        spotLight.range        = 16.0f;
        spotLight.color[0]     = 0.72f; spotLight.color[1] = 0.86f; spotLight.color[2] = 1.0f;
        spotLight.intensity    = 36.0f;
        spotLight.light_type   = 2u; // Spot light: casts 1-tile shadow atlas by default
        spotLight.cos_inner    = 0.88f;
        spotLight.cos_outer    = 0.76f;
        v3.push_light(&recorder, &spotLight);

        AeFrameInstance3DV3 floorInst{};
        floorInst.instance_id = 1u; floorInst.mesh_id = floorMesh;
        floorInst.material_id = ae::gfx::T1_INVALID_INDEX;
        floorInst.skin_pose_offset = ae::gfx::T1_INVALID_INDEX;
        floorInst.flags = ae::gfx::T1_INST_FLAG_RECEIVE_SHADOW;
        writeTranslateMat4(floorInst.transform, 0.0f, 0.0f, 0.0f);
        writeTranslateMat4(floorInst.prev_transform, 0.0f, 0.0f, 0.0f);
        v3.push_instance_3d(&recorder, &floorInst);

        AeFrameInstance3DV3 cubeInst{};
        cubeInst.instance_id = 2u; cubeInst.mesh_id = cubeMesh;
        cubeInst.material_id = ae::gfx::T1_INVALID_INDEX;
        cubeInst.skin_pose_offset = ae::gfx::T1_INVALID_INDEX;
        cubeInst.flags = ae::gfx::T1_INST_FLAG_CAST_SHADOW | ae::gfx::T1_INST_FLAG_RECEIVE_SHADOW;
        writeTranslateMat4(cubeInst.transform, emitterPos.x, 0.0f, emitterPos.z);
        writeTranslateMat4(cubeInst.prev_transform, emitterPos.x, 0.0f, emitterPos.z);
        v3.push_instance_3d(&recorder, &cubeInst);

        const std::string hud = std::string("Reify v0.3.2 Metal Minimal | WASD: Move | Wheel(") +
                                (lastTrackpad ? "Trackpad" : "Mouse") +
                                ") | L: LPF | R: Reverb | M: Mute | P: Post";
        AeFrame2DTextV3 td{};
        td.elem_id = 10u; td.x = 24.0f; td.y = 42.0f; td.font_px = 22.0f;
        td.color_rgba8 = ae::ui::rgba8_pack(240, 246, 255, 255);
        td.text_byte_len = static_cast<uint32_t>(hud.size());
        v3.push_2d_text_utf8(&recorder, &td, hud.c_str());

        ae::gfx::T1FrameStats stats{};
        const bool ok = headless
            ? renderer.render_frame(recorder, false, stats, nullptr)
            : renderer.present_frame(recorder, stats);
        if (!ok) {
            std::fprintf(stderr, "[macos_metal_minimal] Frame render failed at frame %d\n", frameIndex);
            return 1;
        }
        ++frameIndex;
        if (headless && frameIndex >= headlessFrames) running = false;
    }

    const ae::audio::SpeakerStats spkStats = speaker.stats();
    if (!headless && !spkStats.playing && !spkStats.why.empty()) {
        std::fprintf(stderr, "[macos_metal_minimal] Audio device warning (%s): %s\n",
                     spkStats.device.empty() ? "unknown" : spkStats.device.c_str(),
                     spkStats.why.c_str());
    }
    if (!mixer.stop_voice(emitterVoice, 0.01f)) {
        std::fprintf(stderr, "[macos_metal_minimal] stop_voice warning: voice handle was already inactive\n");
    }
    renderer.wait_idle();
    std::printf("[macos_metal_minimal] OK frames=%d cam_dist=%.2f voice_gain=%.2f nominal_gain=%.2f lpf_hz=%.0f reverb=%.2f wheel=%s audio_device=%s\n",
                frameIndex, camDistance, muted ? 0.0f : nominalGain, nominalGain, voiceLpfHz, voiceReverb,
                lastTrackpad ? "trackpad" : "mouse",
                spkStats.device.empty() ? "none" : spkStats.device.c_str());
    return 0;
}
