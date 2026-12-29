#pragma once
// Header-only zero-bloat bridge connecting ae::physics (C08) directly to ae::motion (C20).
// Keeping this header opt-in guarantees ae_anim NEVER pulls Jolt/Recast into games that don't use ae_physics.

#include "ae/anim/motion.hpp"
#include "ae/physics/physics_world.hpp"

#include <algorithm>
#include <array>

namespace ae::motion {

// Zero-allocation multi-layer vertical support adapter directly backed by ae::physics::PhysicsWorld
class PhysicsWorldContactQuery final : public IContactQuery {
public:
    explicit PhysicsWorldContactQuery(const ae::physics::PhysicsWorld* world = nullptr,
                                      bool staticOnly = true) noexcept
        : world_(world), staticOnly_(staticOnly) {}

    void bind(const ae::physics::PhysicsWorld* world, bool staticOnly = true) noexcept {
        world_ = world;
        staticOnly_ = staticOnly;
    }

    uint32_t queryVerticalSupports(float x, float z, float yTop, float yBottom,
                                   SurfaceContact* outHits, uint32_t maxHits) const noexcept override {
        lastOverflowed_ = false;
        if (!world_ || !outHits || maxHits == 0u) return 0u;
        constexpr uint32_t kStackCap = 128u;
        ae::physics::SurfaceHit rawHits[kStackCap];
        const uint32_t req = (maxHits < kStackCap) ? maxHits : kStackCap;
        bool overflowed = false;
        const ae::core::usize n = world_->query_vertical_support_hits(
            x, z, yTop, yBottom, rawHits, req, staticOnly_, &overflowed);
        lastOverflowed_ = overflowed || (maxHits > kStackCap && n == kStackCap);
        const uint32_t count = static_cast<uint32_t>(std::min<ae::core::usize>(n, req));
        for (uint32_t i = 0u; i < count; ++i) {
            const auto& h = rawHits[i];
            SurfaceContact& c = outHits[i];
            c.point      = {h.point.x, h.point.y, h.point.z};
            c.normal     = {h.normal.x, h.normal.y, h.normal.z};
            c.distance   = h.distance;
            c.bodyId     = h.body.index;
            ae::core::u16 matId = 0u;
            (void)world_->try_get_body_material(h.body, matId);
            c.materialId = matId;
            c.hit        = true;
        }
        return count;
    }

    // Streaming filtered selection over the full zero-allocation physics hit buffer (up to 128 hits)
    // without pre-truncating at 16 raw hits (A022, A023, A024).
    SurfaceContact selectSupportNearFiltered(float x, float z, float refY,
                                             float maxStepUp, float maxDrop,
                                             float minNormalY,
                                             bool* outOverflowed = nullptr) const noexcept override {
        if (outOverflowed != nullptr) *outOverflowed = false;
        lastOverflowed_ = false;
        SurfaceContact best{};
        if (!world_) return best;
        constexpr uint32_t kStackCap = 128u;
        ae::physics::SurfaceHit rawHits[kStackCap];
        const float yTop    = refY + maxStepUp;
        const float yBottom = refY - maxDrop;
        bool overflowed = false;
        const ae::core::usize n = world_->query_vertical_support_hits(
            x, z, yTop, yBottom, rawHits, kStackCap, staticOnly_, &overflowed);
        lastOverflowed_ = overflowed;
        if (outOverflowed != nullptr) *outOverflowed = overflowed;

        float bestDelta = 1e30f;
        for (ae::core::usize i = 0u; i < n; ++i) {
            const auto& h = rawHits[i];
            if (h.normal.y < minNormalY) continue;
            if (h.point.y > yTop + 1e-3f || h.point.y < yBottom - 1e-3f) continue;
            const float delta = ae::anim::detAbs(h.point.y - refY);
            const bool closer = !best.hit ||
                                (delta < bestDelta - 1e-4f) ||
                                (ae::anim::detAbs(delta - bestDelta) <= 1e-4f &&
                                 (h.point.y > best.point.y + 1e-4f ||
                                  (ae::anim::detAbs(h.point.y - best.point.y) <= 1e-4f && h.body.index < best.bodyId)));
            if (closer) {
                bestDelta       = delta;
                best.point      = {h.point.x, h.point.y, h.point.z};
                best.normal     = {h.normal.x, h.normal.y, h.normal.z};
                best.distance   = h.distance;
                best.bodyId     = h.body.index;
                ae::core::u16 matId = 0u;
                (void)world_->try_get_body_material(h.body, matId);
                best.materialId = matId;
                best.hit        = true;
            }
        }
        return best;
    }

    [[nodiscard]] bool lastQueryOverflowed() const noexcept { return lastOverflowed_; }

private:
    const ae::physics::PhysicsWorld* world_ = nullptr;
    bool staticOnly_ = true;
    mutable bool lastOverflowed_ = false;
};

// Direct adapter from C08 PhysicsContactEvent to C20 ImpulseReactionKernel ContactImpulse
[[nodiscard]] inline ContactImpulse makeContactImpulse(
    const ae::physics::PhysicsContactEvent& ev,
    int16_t hitBoneIdx,
    float signScale = 1.0f,
    float hitstopSec = 0.065f) noexcept {
    ContactImpulse out{};
    out.contactPointWorld = {ev.world_pos[0], ev.world_pos[1], ev.world_pos[2]};
    const float mag = ev.normal_impulse * signScale;
    out.impulseWorld = {
        ev.world_normal[0] * mag,
        ev.world_normal[1] * mag,
        ev.world_normal[2] * mag
    };
    out.hitBoneIdx = hitBoneIdx;
    out.hitstopSec = hitstopSec;
    return out;
}

} // namespace ae::motion
