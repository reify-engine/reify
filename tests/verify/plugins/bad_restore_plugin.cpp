// tests/plugins/bad_restore_plugin.cpp — Valid ABI plugin whose snapshot_load() always fails (-1).
// Used by rollback_preserves_old_instance unit test to verify atomic hot-reload rollback (P0-12).

#include "ae/abi.h"

#include <cstdint>
#include <cstring>

namespace {

struct BadRestoreState {
    uint64_t seed;
    uint32_t data[32];
};

void brGetSpec(AeGameSpec* out) {
    std::memset(out, 0, sizeof(*out));
    out->abi_version = AE_ABI_VERSION_1;
    out->tick_hz = 60;
    out->sample_hz = 48000;
    out->block_frames = 128;
    out->layout_hash = ae_abi_compute_layout_hash();
    out->default_seed = 20261227ULL;
    out->max_entities = 2;
    out->max_hud_slots = 2;
    out->state_bytes = sizeof(BadRestoreState);
    std::strncpy(out->game_id, "bad_restore", sizeof(out->game_id) - 1);
    std::strncpy(out->genre, "action_duel", sizeof(out->genre) - 1);
    std::strncpy(out->version, "0.1.0", sizeof(out->version) - 1);
    out->render_width = 160;
    out->render_height = 90;
}

int brCreate(uint64_t seed, void* buf, uint32_t n) {
    if (!buf || n < sizeof(BadRestoreState)) return -1;
    std::memset(buf, 0, n);
    static_cast<BadRestoreState*>(buf)->seed = seed;
    return 0;
}

void brDestroy(void* buf) { (void)buf; }
int brStep(void*, const AeInputFrame*, AeStateFrame* o, AeContact*, uint32_t* nc, AeAudioEvent*, uint32_t* na, AeHudSlot*, uint32_t* nh) {
    if (o) std::memset(o, 0, sizeof(*o));
    if (nc) *nc = 0;
    if (na) *na = 0;
    if (nh) *nh = 0;
    return 0;
}
int brSnapSave(const void* b, void* d, uint32_t* n) {
    if (!b || !d || !n || *n < sizeof(BadRestoreState)) return -1;
    std::memcpy(d, b, sizeof(BadRestoreState));
    *n = sizeof(BadRestoreState);
    return 0;
}
int brSnapLoad(void*, const void*, uint32_t) {
    // Deliberately fail snapshot restore to test atomic rollback!
    return -1;
}
int brCheckInv(const void*, const AeStateFrame*, const AeStateFrame*, const AeContact*, uint32_t, char*, uint32_t) { return 0; }
const char* brL3Name(uint32_t) { return nullptr; }
uint64_t brL3Mask(void) { return 0; }
void brFuzzIn(const void*, uint64_t, uint32_t, AeInputFrame* o) { std::memset(o, 0, sizeof(*o)); }
void brBot(const void*, uint32_t, AeInputFrame* o) { std::memset(o, 0, sizeof(*o)); }
int brRender(const void*, uint32_t, uint32_t, uint8_t*, float*, uint16_t*, AeRenderTelemetry*) { return 0; }
int brAudio(const void*, const AeAudioEvent*, uint32_t, uint32_t, float*, uint32_t) { return 0; }
int brProbe(const void*, uint32_t, AeGeometryProbe* o) { std::memset(o, 0, sizeof(*o)); return 0; }

static AeGameV1 g_api{};

} // namespace

extern "C" const AeGameV1* ae_game_v1_entry(void) {
    g_api.abi_version = AE_ABI_VERSION_1;
    g_api.struct_size = sizeof(AeGameV1);
    g_api.layout_hash = ae_abi_compute_layout_hash();
    g_api.state_bytes = sizeof(BadRestoreState);
    g_api.l3_cell_count = 0;
    g_api.get_spec = brGetSpec;
    g_api.create = brCreate;
    g_api.destroy = brDestroy;
    g_api.step = brStep;
    g_api.snapshot_save = brSnapSave;
    g_api.snapshot_load = brSnapLoad;
    g_api.check_invariants = brCheckInv;
    g_api.get_l3_cell_name = brL3Name;
    g_api.get_l3_required_mask = brL3Mask;
    g_api.generate_fuzz_input = brFuzzIn;
    g_api.bot_policy = brBot;
    g_api.render_cpu_frame = brRender;
    g_api.synth_audio_block = brAudio;
    g_api.probe_geometry = brProbe;
    return &g_api;
}
