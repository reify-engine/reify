// tests/plugins/hang_plugin.cpp — Adversarial plugin that passes ABI checks, then enters an infinite loop in step().
// Used for T11_PLUGIN_TIMEOUT to prove ae-gate kills hanging children cleanly via watchdog + RLIMIT_CPU.

#include "ae/abi.h"

#include <cstdint>
#include <cstring>

namespace {

struct HangState {
    uint64_t seed;
    uint32_t tick;
    uint32_t pad;
};

void hangGetSpec(AeGameSpec* out) {
    std::memset(out, 0, sizeof(*out));
    out->abi_version = AE_ABI_VERSION_1;
    out->tick_hz = 60;
    out->sample_hz = 48000;
    out->block_frames = 128;
    out->layout_hash = ae_abi_compute_layout_hash();
    out->default_seed = 20261227ULL;
    out->max_entities = 2;
    out->max_hud_slots = 2;
    out->state_bytes = sizeof(HangState);
    std::strncpy(out->game_id, "action_duel", sizeof(out->game_id) - 1);
    std::strncpy(out->genre, "action_duel", sizeof(out->genre) - 1);
    std::strncpy(out->version, "1.0.0", sizeof(out->version) - 1);
    out->render_width = 160;
    out->render_height = 90;
    out->l3_required_cells = 4;
}

int hangCreate(uint64_t seed, void* buf, uint32_t n) {
    if (!buf || n < sizeof(HangState)) return -1;
    auto* s = static_cast<HangState*>(buf);
    s->seed = seed;
    s->tick = 0;
    return 0;
}

void hangDestroy(void* buf) { (void)buf; }

int hangStep(void* buf, const AeInputFrame*, AeStateFrame*,
             AeContact*, uint32_t*, AeAudioEvent*, uint32_t*, AeHudSlot*, uint32_t*) {
    (void)buf;
    volatile uint64_t spin = 0;
    for (;;) {
        spin = spin + 1u;
    }
    return 0;
}

int hangSnapSave(const void* b, void* d, uint32_t* n) {
    if (!b || !d || !n || *n < sizeof(HangState)) return -1;
    std::memcpy(d, b, sizeof(HangState));
    *n = sizeof(HangState);
    return 0;
}
int hangSnapLoad(void* b, const void* s, uint32_t n) {
    if (!b || !s || n != sizeof(HangState)) return -1;
    std::memcpy(b, s, sizeof(HangState));
    return 0;
}
int hangCheckInv(const void*, const AeStateFrame*, const AeStateFrame*, const AeContact*, uint32_t, char*, uint32_t) { return 0; }
const char* hangL3Name(uint32_t) { return nullptr; }
uint64_t hangL3Mask(void) { return 0; }
void hangFuzzIn(const void*, uint64_t, uint32_t, AeInputFrame* o) { std::memset(o, 0, sizeof(*o)); }
void hangBot(const void*, uint32_t, AeInputFrame* o) { std::memset(o, 0, sizeof(*o)); }
int hangRender(const void*, uint32_t, uint32_t, uint8_t*, float*, uint16_t*, AeRenderTelemetry*) { return 0; }
int hangAudio(const void*, const AeAudioEvent*, uint32_t, uint32_t, float*, uint32_t) { return 0; }
int hangProbe(const void*, uint32_t, AeGeometryProbe* o) { std::memset(o, 0, sizeof(*o)); return 0; }

static AeGameV1 g_api{};

} // namespace

extern "C" const AeGameV1* ae_game_v1_entry(void) {
    g_api.abi_version = AE_ABI_VERSION_1;
    g_api.struct_size = sizeof(AeGameV1);
    g_api.layout_hash = ae_abi_compute_layout_hash();
    g_api.state_bytes = sizeof(HangState);
    g_api.l3_cell_count = 0;
    g_api.get_spec = hangGetSpec;
    g_api.create = hangCreate;
    g_api.destroy = hangDestroy;
    g_api.step = hangStep;
    g_api.snapshot_save = hangSnapSave;
    g_api.snapshot_load = hangSnapLoad;
    g_api.check_invariants = hangCheckInv;
    g_api.get_l3_cell_name = hangL3Name;
    g_api.get_l3_required_mask = hangL3Mask;
    g_api.generate_fuzz_input = hangFuzzIn;
    g_api.bot_policy = hangBot;
    g_api.render_cpu_frame = hangRender;
    g_api.synth_audio_block = hangAudio;
    g_api.probe_geometry = hangProbe;
    return &g_api;
}
