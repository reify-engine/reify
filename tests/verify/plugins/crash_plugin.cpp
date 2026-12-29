// tests/plugins/crash_plugin.cpp — Adversarial plugin that passes ABI checks, then triggers SIGSEGV in step().
// Used for T10_PLUGIN_CRASH to prove ae-gate and ae CLI survive child crashes safely via fork+exec+setrlimit.

#include "ae/abi.h"

#include <cstdint>
#include <cstring>

namespace {

struct CrashState {
    uint64_t seed;
    uint32_t tick;
    uint32_t pad;
};

void crashGetSpec(AeGameSpec* out) {
    std::memset(out, 0, sizeof(*out));
    out->abi_version = AE_ABI_VERSION_1;
    out->tick_hz = 60;
    out->sample_hz = 48000;
    out->block_frames = 128;
    out->layout_hash = ae_abi_compute_layout_hash();
    out->default_seed = 20261227ULL;
    out->max_entities = 2;
    out->max_hud_slots = 2;
    out->state_bytes = sizeof(CrashState);
    std::strncpy(out->game_id, "action_duel", sizeof(out->game_id) - 1);
    std::strncpy(out->genre, "action_duel", sizeof(out->genre) - 1);
    std::strncpy(out->version, "1.0.0", sizeof(out->version) - 1);
    out->render_width = 160;
    out->render_height = 90;
    out->l3_required_cells = 4;
}

int crashCreate(uint64_t seed, void* buf, uint32_t n) {
    if (!buf || n < sizeof(CrashState)) return -1;
    auto* s = static_cast<CrashState*>(buf);
    s->seed = seed;
    s->tick = 0;
    return 0;
}

void crashDestroy(void* buf) { (void)buf; }

int crashStep(void* buf, const AeInputFrame*, AeStateFrame*,
              AeContact*, uint32_t*, AeAudioEvent*, uint32_t*, AeHudSlot*, uint32_t*) {
    auto* s = static_cast<CrashState*>(buf);
    ++s->tick;
    // Deliberate unrecoverable SIGSEGV inside candidate plugin!
    volatile int* bad = reinterpret_cast<volatile int*>(0x0);
    *bad = 0xDEAD;
    return 0;
}

int crashSnapSave(const void* b, void* d, uint32_t* n) {
    if (!b || !d || !n || *n < sizeof(CrashState)) return -1;
    std::memcpy(d, b, sizeof(CrashState));
    *n = sizeof(CrashState);
    return 0;
}
int crashSnapLoad(void* b, const void* s, uint32_t n) {
    if (!b || !s || n != sizeof(CrashState)) return -1;
    std::memcpy(b, s, sizeof(CrashState));
    return 0;
}
int crashCheckInv(const void*, const AeStateFrame*, const AeStateFrame*, const AeContact*, uint32_t, char*, uint32_t) { return 0; }
const char* crashL3Name(uint32_t) { return nullptr; }
uint64_t crashL3Mask(void) { return 0; }
void crashFuzzIn(const void*, uint64_t, uint32_t, AeInputFrame* o) { std::memset(o, 0, sizeof(*o)); }
void crashBot(const void*, uint32_t, AeInputFrame* o) { std::memset(o, 0, sizeof(*o)); }
int crashRender(const void*, uint32_t, uint32_t, uint8_t*, float*, uint16_t*, AeRenderTelemetry*) { return 0; }
int crashAudio(const void*, const AeAudioEvent*, uint32_t, uint32_t, float*, uint32_t) { return 0; }
int crashProbe(const void*, uint32_t, AeGeometryProbe* o) { std::memset(o, 0, sizeof(*o)); return 0; }

static AeGameV1 g_api{};

} // namespace

extern "C" const AeGameV1* ae_game_v1_entry(void) {
    g_api.abi_version = AE_ABI_VERSION_1;
    g_api.struct_size = sizeof(AeGameV1);
    g_api.layout_hash = ae_abi_compute_layout_hash();
    g_api.state_bytes = sizeof(CrashState);
    g_api.l3_cell_count = 0;
    g_api.get_spec = crashGetSpec;
    g_api.create = crashCreate;
    g_api.destroy = crashDestroy;
    g_api.step = crashStep;
    g_api.snapshot_save = crashSnapSave;
    g_api.snapshot_load = crashSnapLoad;
    g_api.check_invariants = crashCheckInv;
    g_api.get_l3_cell_name = crashL3Name;
    g_api.get_l3_required_mask = crashL3Mask;
    g_api.generate_fuzz_input = crashFuzzIn;
    g_api.bot_policy = crashBot;
    g_api.render_cpu_frame = crashRender;
    g_api.synth_audio_block = crashAudio;
    g_api.probe_geometry = crashProbe;
    return &g_api;
}
