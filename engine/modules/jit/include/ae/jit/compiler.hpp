#pragma once
// ae/jit/compiler.hpp — High-level Reify-IR v1 compiler, batch W^X compiled bundle,
// and multithreaded Code-Space Multiverse execution engine.

#include "ae/jit/emit_arm64.hpp"
#include "ae/jit/emit_x86_64.hpp"
#include "ae/jit/interpreter.hpp"
#include "ae/jit/jit_slab.hpp"
#include "ae/jit/reify_ir.hpp"

#include <string>
#include <vector>

namespace ae::jit {

enum class ExecBackend : u32 {
    Auto         = 0, // Native Wavefront if available, else PortableWavefront
    Interpreter  = 1, // Scalar reference interpreter
    PortableSimd = 2, // Portable C++23 AoSoA Wavefront (8-wide)
    NativeScalar = 3, // Native x86_64 or ARM64 scalar JIT (falls back to Interpreter if unsupported)
    NativeWave   = 4, // Native x86_64 8-wide AVX2 or ARM64 4-wide NEON Wavefront JIT
};

[[nodiscard]] const char* execBackendName(ExecBackend b) noexcept;
[[nodiscard]] bool        hasNativeScalarJit() noexcept;
[[nodiscard]] bool        hasNativeWavefrontJit() noexcept;
[[nodiscard]] u32         nativeWavefrontWidth() noexcept;

struct CompiledKernel {
    AeIrProgram    program;
    VerifyProof    proof{};
    NativeKernelFn scalar_fn    = nullptr;
    NativeKernelFn wavefront_fn = nullptr;
    usize          scalar_code_bytes    = 0u;
    usize          wavefront_code_bytes = 0u;
    u32            wavefront_width      = kWavefrontWidthX86;

    [[nodiscard]] bool ok() const noexcept { return proof.ok(); }

    // Runs 1 universe for `ticks` ticks using requested backend (0-bit identical across all backends).
    void runScalar(void* state, f32* slack, u32 ticks = 1u, ExecBackend backend = ExecBackend::Auto) const noexcept;

    // Runs `wavefront_width` universes in AoSoA layout for `ticks` ticks.
    void runWavefront(void* state_aosoa, f32* slack_aosoa, u32 ticks = 1u, ExecBackend backend = ExecBackend::Auto) const noexcept;
};

struct CompileBatchStats {
    u32    variant_count          = 0u;
    usize  total_scalar_bytes     = 0u;
    usize  total_wavefront_bytes  = 0u;
    double verify_and_emit_us     = 0.0;
    double mprotect_wx_us         = 0.0;
};

// Holds an entire batch of verified & compiled code variants backed by ONE W^X JitCodeSlab.
class CompiledBatch {
public:
    CompiledBatch() = default;
    ~CompiledBatch() = default;

    CompiledBatch(const CompiledBatch&) = delete;
    CompiledBatch& operator=(const CompiledBatch&) = delete;
    CompiledBatch(CompiledBatch&&) noexcept = default;
    CompiledBatch& operator=(CompiledBatch&&) noexcept = default;

    // Verifies all programs, emits scalar + wavefront native kernels into a single W^X slab,
    // and performs ONE mprotect(PROT_READ|PROT_EXEC) (or MAP_JIT protect + icache flush).
    // Returns false and populates out_failed_index / out_failed_proof if any program fails verification.
    [[nodiscard]] bool compile(std::vector<AeIrProgram> programs,
                               const VerifyOptions& opts = {},
                               u32* out_failed_index = nullptr,
                               VerifyProof* out_failed_proof = nullptr);

    [[nodiscard]] usize size() const noexcept { return kernels_.size(); }
    [[nodiscard]] bool  empty() const noexcept { return kernels_.empty(); }
    [[nodiscard]] const CompiledKernel& operator[](usize i) const noexcept { return kernels_[i]; }
    [[nodiscard]] const CompileBatchStats& stats() const noexcept { return stats_; }
    [[nodiscard]] const JitCodeSlab& slab() const noexcept { return slab_; }

private:
    JitCodeSlab                 slab_;
    std::vector<CompiledKernel> kernels_;
    CompileBatchStats           stats_{};
};

// Deterministic multithreaded Code-Space Multiverse runner:
// Executes N compiled variants x M universes x T ticks across `threads` workers.
// Guarantees 0-bit identical state_hashes and slack_mins for 1T == NT and across all backends.
struct MultiverseRunConfig {
    u32         universes_per_variant = 8u;
    u32         ticks                 = 16u;
    u32         threads               = 1u;
    ExecBackend backend               = ExecBackend::Auto;
    f32         initial_slack_value   = 1e30f;
};

struct MultiverseVariantResult {
    u64              state_hash = 0u; // xxh3_64 over all M final scalar universe states in order
    u64              slack_hash = 0u; // xxh3_64 over all M final slack arrays in order
    std::vector<f32> min_slack;       // per-slot minimum across all M universes
};

struct MultiverseRunResult {
    u64                                  aggregate_state_hash = 0u;
    u64                                  aggregate_slack_hash = 0u;
    double                               exec_us              = 0.0;
    ExecBackend                          resolved_backend     = ExecBackend::Interpreter;
    std::vector<MultiverseVariantResult> variants;
};

// initial_states[v][u] holds byte vector of size >= batch[v].program.state_bytes.
// If out_final_states is non-null, writes final scalar state bytes back for every (v, u).
[[nodiscard]] MultiverseRunResult runMultiverse(
    const CompiledBatch& batch,
    const std::vector<std::vector<std::vector<u8>>>& initial_states,
    const MultiverseRunConfig& cfg,
    std::vector<std::vector<std::vector<u8>>>* out_final_states = nullptr);

// Built-in deterministic synthetic dynamics kernel generator & channel seeder
// (strictly for explicit --synthetic-bench CLI presets & unit benchmarks; never injected into custom IR).
[[nodiscard]] AeIrProgram makeSyntheticDynamicsVariant(u32 variant_id, u32 entities = 16u);
void initSyntheticChannelState(f32* state, u32 entities, u32 universe_id) noexcept;

} // namespace ae::jit
