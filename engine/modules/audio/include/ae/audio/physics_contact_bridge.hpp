#pragma once
// ae/audio/physics_contact_bridge.hpp — Header-only zero-dependency bridge connecting
// C08 ae::physics::PhysicsContactEvent directly into C21 ae::acoustics::AcousticEngine
// without coupling ae_audio to ae_physics at CMake library level.

#include "ae/audio/acoustics.hpp"
#include "ae/physics/physics_world.hpp"

#include <cstdint>
#include <cstring>
#include <span>

namespace ae::acoustics {

enum class ContactConvertStatus : uint8_t {
    Ok                  = 0u,
    SkippedSeparate     = 1u,
    UnknownKind         = 2u,
    InvalidMassOrRadius = 3u,
    NonFiniteFields     = 4u,
};

namespace detail {
inline bool isFiniteF32(float x) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &x, sizeof(bits));
    return (bits & 0x7F800000u) != 0x7F800000u;
}
} // namespace detail

// Converts a C08 PhysicsContactEvent (80B POD) into an AcousticContactEvent.
// Rejects unknown contact kinds, non-positive mass/radius, and non-finite fields without fabricating defaults (A038).
[[nodiscard]] inline bool convertPhysicsContact(const ae::physics::PhysicsContactEvent& src,
                                                uint64_t tick,
                                                uint64_t eventId,
                                                AcousticContactEvent& out,
                                                float charLengthA_m = 0.0f,
                                                float charLengthB_m = 0.0f,
                                                ContactConvertStatus* outStatus = nullptr) noexcept {
    auto fail = [&](ContactConvertStatus st) noexcept {
        if (outStatus) *outStatus = st;
        return false;
    };

    AcousticContactKind mappedKind = AcousticContactKind::Impact;
    switch (static_cast<ae::physics::ContactKind>(src.kind)) {
        case ae::physics::ContactKind::Impact:
            mappedKind = AcousticContactKind::Impact;
            break;
        case ae::physics::ContactKind::PersistSlide:
            mappedKind = AcousticContactKind::ScrapePersist;
            break;
        case ae::physics::ContactKind::PersistRoll:
            mappedKind = AcousticContactKind::RollPersist;
            break;
        case ae::physics::ContactKind::Separate:
            return fail(ContactConvertStatus::SkippedSeparate);
        default:
            return fail(ContactConvertStatus::UnknownKind);
    }

    if (!detail::isFiniteF32(src.world_pos[0]) || !detail::isFiniteF32(src.world_pos[1]) || !detail::isFiniteF32(src.world_pos[2]) ||
        !detail::isFiniteF32(src.world_normal[0]) || !detail::isFiniteF32(src.world_normal[1]) || !detail::isFiniteF32(src.world_normal[2]) ||
        !detail::isFiniteF32(src.normal_rel_speed) || !detail::isFiniteF32(src.tangent_rel_speed) ||
        !detail::isFiniteF32(src.normal_impulse) ||
        !detail::isFiniteF32(src.effective_mass) || !detail::isFiniteF32(src.effective_radius) ||
        !detail::isFiniteF32(charLengthA_m) || !detail::isFiniteF32(charLengthB_m)) {
        return fail(ContactConvertStatus::NonFiniteFields);
    }

    if (src.effective_mass <= 0.0f || src.effective_radius <= 0.0f) {
        return fail(ContactConvertStatus::InvalidMassOrRadius);
    }

    out = AcousticContactEvent{};
    out.event_id        = eventId;
    out.tick            = tick;
    out.body_a          = src.body_a;
    out.body_b          = src.body_b;
    out.mat_a           = src.material_a;
    out.mat_b           = src.material_b;
    out.kind            = mappedKind;
    out.world_pos[0]    = src.world_pos[0];
    out.world_pos[1]    = src.world_pos[1];
    out.world_pos[2]    = src.world_pos[2];
    out.world_normal[0] = src.world_normal[0];
    out.world_normal[1] = src.world_normal[1];
    out.world_normal[2] = src.world_normal[2];
    out.rel_vel_normal  = (src.normal_rel_speed < 0.0f) ? -src.normal_rel_speed : src.normal_rel_speed;
    out.rel_vel_tangent = (src.tangent_rel_speed < 0.0f) ? -src.tangent_rel_speed : src.tangent_rel_speed;
    out.eff_mass_kg     = src.effective_mass;
    out.eff_radius_m    = src.effective_radius;
    out.char_length_a_m = charLengthA_m;
    out.char_length_b_m = charLengthB_m;
    out.normal_impulse  = (src.normal_impulse < 0.0f) ? -src.normal_impulse : src.normal_impulse;

    if (outStatus) *outStatus = ContactConvertStatus::Ok;
    return true;
}

// Submits a deterministic span of C08 PhysicsContactEvent directly into AcousticEngine (zero heap alloc).
inline uint32_t submitPhysicsContacts(AcousticEngine& engine,
                                      std::span<const ae::physics::PhysicsContactEvent> contacts,
                                      uint64_t tick,
                                      uint64_t& nextEventId,
                                      uint32_t* outRejected = nullptr) noexcept {
    uint32_t submitted = 0u;
    uint32_t rejected  = 0u;
    for (const auto& c : contacts) {
        AcousticContactEvent aev{};
        ContactConvertStatus st = ContactConvertStatus::Ok;
        if (convertPhysicsContact(c, tick, nextEventId, aev, 0.0f, 0.0f, &st)) {
            if (engine.trySubmitContact(aev)) {
                ++nextEventId;
                ++submitted;
            } else {
                ++rejected;
            }
        } else if (st != ContactConvertStatus::SkippedSeparate) {
            ++rejected;
        }
    }
    if (outRejected) *outRejected = rejected;
    return submitted;
}

} // namespace ae::acoustics
