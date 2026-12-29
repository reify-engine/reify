#pragma once
// AE-RIG-26+6 (26 W1E s6.2 core bones + 6 helper bones: pauldron_L/R, forearm_twist_L/R, skirt_F/B)
// + Non-Humanoid Quadruped 26-Bone Rig + 3D Geodesic Volumetric Harmonic Skinning + Direct grip_R Socket.

#include "ae/geo/dual_contour.hpp"
#include "ae/geo/sdf_graph.hpp"
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace ae::geo {

// Exact W1E s6.2 26-bone core IDs (0..25) + 6 helper bones (26..31) = 32 bones!
enum HumanoidBoneId : int {
    HB_ROOT = 0,
    HB_HIPS = 1,
    HB_SPINE = 2,
    HB_SPINE1 = 3,
    HB_CHEST = 4,
    HB_NECK = 5,
    HB_HEAD = 6,
    HB_CLAVICLE_L = 7,
    HB_UPPER_ARM_L = 8,
    HB_FOREARM_L = 9,
    HB_HAND_L = 10,
    HB_CLAVICLE_R = 11,
    HB_UPPER_ARM_R = 12,
    HB_FOREARM_R = 13,
    HB_HAND_R = 14,
    HB_ATTACH_R = 15,
    HB_THIGH_L = 16,
    HB_SHIN_L = 17,
    HB_FOOT_L = 18,
    HB_TOE_L = 19,
    HB_THIGH_R = 20,
    HB_SHIN_R = 21,
    HB_FOOT_R = 22,
    HB_TOE_R = 23,
    HB_CAPE_ROOT = 24,
    HB_ATTACH_L = 25,
    // 6 Helper Bones resolving W1A shoulder/twist/skirt folding without carving 1mm of silhouette:
    HB_PAULDRON_L = 26,
    HB_PAULDRON_R = 27,
    HB_FOREARM_TWIST_L = 28,
    HB_FOREARM_TWIST_R = 29,
    HB_SKIRT_F = 30,
    HB_SKIRT_B = 31,
    HB_COUNT = 32
};

// Non-humanoid 26-bone Quadruped skeleton
enum QuadrupedBoneId : int {
    QB_ROOT = 0,
    QB_PELVIS = 1,
    QB_SPINE = 2,
    QB_CHEST = 3,
    QB_NECK = 4,
    QB_HEAD = 5,
    QB_JAW = 6,
    QB_TAIL0 = 7,
    QB_TAIL1 = 8,
    QB_TAIL2 = 9,
    // Front Left (+X, +Z)
    QB_FL_UPPER = 10,
    QB_FL_LOWER = 11,
    QB_FL_PAW = 12,
    QB_FL_TOE = 13,
    // Front Right (-X, +Z)
    QB_FR_UPPER = 14,
    QB_FR_LOWER = 15,
    QB_FR_PAW = 16,
    QB_FR_TOE = 17,
    // Back Left (+X, -Z)
    QB_BL_UPPER = 18,
    QB_BL_LOWER = 19,
    QB_BL_PAW = 20,
    QB_BL_TOE = 21,
    // Back Right (-X, -Z)
    QB_BR_UPPER = 22,
    QB_BR_LOWER = 23,
    QB_BR_PAW = 24,
    QB_BR_TOE = 25,
    QB_COUNT = 26
};

struct RigBone {
    std::string name;
    int parent = -1;
    Vec3 bindWorldPos{};
    Vec3 localOffset{};
    bool isHelper = false;
};

struct RigSocket {
    std::string name;
    int parentBone = 0;
    Transform localTransform;
};

struct SkinWeights {
    // 4 influences per welded vertex, normalized to exact sum == 255 (and UNORM16 sum == 65535 for W1E)
    std::vector<std::array<uint8_t, 4>> joints;
    std::vector<std::array<uint8_t, 4>> weights;
};

// Precision cylindrical contact zone in socket-local space
struct SocketGripZone {
    float yMin = 0.0f;
    float yMax = 0.0f;
    float maxRadius = 0.0f;
    bool  valid = false;
};

struct RiggedCharacter {
    std::string name;
    RigKind kind = RigKind::BipedStandard;
    float heightM = 1.80f;
    RawMesh bodyMesh;
    SkinWeights skin;
    std::vector<RigBone> bones;
    std::vector<RigSocket> sockets;

    // Optional socketed attachment mesh in socket-local space
    RawMesh socketLocalMesh;
    int attachSocketIdx = 0;
    float gripExcludeRadius = 0.0f; // Legacy field kept for 20-bone external char_qa export compatibility
    SocketGripZone gripZone{};      // Exact grip cylinder for hand_R <-> socket contact classification
};

// Build AE-RIG-26+6 humanoid skeleton fitted to recipe proportions + geodesic volumetric harmonic weights
RiggedCharacter rigHumanoidGeodesic(
    const SdfRecipe& recipe,
    const RawMesh& bodyMesh,
    const RawMesh* attachmentMesh = nullptr,
    int harmonicIters = 96);

// Build 26-bone quadruped skeleton fitted to recipe proportions + geodesic volumetric harmonic weights
RiggedCharacter rigQuadrupedGeodesic(
    const SdfRecipe& recipe,
    const RawMesh& bodyMesh,
    int harmonicIters = 80);

// Project AE-RIG-26+6 weights onto the exact 20-bone legacy char_qa schema [1,2,4,5,6,7,8,9,10,11,12,13,14,16,17,18,20,21,22,24]
// for direct unmodified external char_qa binary verification!
RiggedCharacter projectToCharQa20(const RiggedCharacter& fullRig, bool excludeGripZone = true);

} // namespace ae::geo
