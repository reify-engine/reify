// engine/modules/gfx/src/t1_metal_c11_cull.inc
// C11 GPU-Driven Compute Culling, Bucket Compaction, Deterministic Sort & Batched Visible-Only DQS Skinning MSL
static const char* const kMetalT1C11CullShaderSource = R"MSL(
struct AeMat3x4Gpu {
    float4 r0;
    float4 r1;
    float4 r2;
};

struct AeGpuInstanceMetaGpu {
    uint mesh_id;
    uint material_override;
    uint object_id;
    uint flags;
    uint skin_pose_offset;
    uint draw_index;
    uint tint_rg_f16;
    uint tint_ba_f16;
};

struct AeGpuMeshDescGpu {
    float4 bound_sphere;
    uint   vertex_offset;
    uint   vertex_count;
    uint   index_offset;
    uint   index_count;
    uint   meshlet_offset;
    uint   meshlet_count;
    uint   is_skinned;
    uint   skin_slot;
    uint   bind_offset;
    uint   prev_vertex_offset;
    uint   bone_count;
    uint   pad0;
};

struct AeGpuSkinJobGpu {
    uint bind_offset;
    uint out_vertex_offset;
    uint prev_vertex_offset;
    uint vertex_count;
    uint bone_offset;
    uint bone_count;
    uint global_vert_base;
    uint pad0;
};

struct AeGpuCullUboGpu {
    float4 frustum[6];
    float4 csm_frustum[3][6];
    uint   instance_count;
    uint   mesh_count;
    uint   skin_mesh_count;
    uint   max_global_meshlets;
    uint   enable_csm;
    uint   enable_char_shadows;
    uint   total_bones_capacity;
    uint   pad0;
};

struct AeGpuCullStatsGpu {
    atomic_uint visible_main;
    atomic_uint visible_shadow;
    atomic_uint total_skinned;
    atomic_uint visible_skinned;
    uint        main_buckets;
    uint        shadow_buckets;
    uint        skin_job_count;
    uint        skin_total_verts;
};

struct MtlIndirectDrawSlot {
    uint indexCount;
    uint instanceCount;
    uint indexStart;
    int  baseVertex;
    uint baseInstance;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct MtlDispatchArgs {
    uint tg_x;
    uint tg_y;
    uint tg_z;
    uint pad0;
};

struct SceneDeltaPC {
    uint mode;
    uint count;
    uint has_metas;
    uint total_instances;
    uint has_prev_xforms;
    uint write_prev_xforms;
    uint pad1;
    uint pad2;
};

static inline float4x4 ae_mat3x4_to_mat4(AeMat3x4Gpu m) {
    return float4x4(
        float4(m.r0.x, m.r1.x, m.r2.x, 0.0f),
        float4(m.r0.y, m.r1.y, m.r2.y, 0.0f),
        float4(m.r0.z, m.r1.z, m.r2.z, 0.0f),
        float4(m.r0.w, m.r1.w, m.r2.w, 1.0f));
}

static inline float4 ae_unpack_tint(uint rg, uint ba) {
    half2 h0 = as_type<half2>(rg);
    half2 h1 = as_type<half2>(ba);
    return float4(float(h0.x), float(h0.y), float(h1.x), float(h1.y));
}

static inline bool ae_sphere_in_frustum(constant float4* planes, float3 center, float radius) {
    for (int i = 0; i < 6; ++i) {
        if (dot(planes[i].xyz, center) + planes[i].w < -radius) return false;
    }
    return true;
}

static inline bool ae_sphere_in_frustum_dev(device const float4* planes, float3 center, float radius) {
    for (int i = 0; i < 6; ++i) {
        if (dot(planes[i].xyz, center) + planes[i].w < -radius) return false;
    }
    return true;
}

kernel void t1_scene_delta_main(
    device AeMat3x4Gpu*                sceneXforms     [[buffer(0)]],
    device AeGpuInstanceMetaGpu*       sceneMetas      [[buffer(1)]],
    device const uint*                 deltaIndices    [[buffer(2)]],
    device const AeMat3x4Gpu*          deltaXforms     [[buffer(3)]],
    device const AeGpuInstanceMetaGpu* deltaMetas      [[buffer(4)]],
    constant SceneDeltaPC&             pc              [[buffer(5)]],
    device AeMat3x4Gpu*                scenePrevXforms [[buffer(6)]],
    device const AeMat3x4Gpu*          deltaPrevXforms [[buffer(7)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= pc.count) return;
    if (pc.mode == 1u) {
        uint slot = deltaIndices[i];
        if (slot < pc.total_instances) {
            sceneXforms[slot] = deltaXforms[i];
            if (pc.has_metas != 0u) sceneMetas[slot] = deltaMetas[i];
        }
    } else {
        sceneXforms[i] = deltaXforms[i];
        if (pc.write_prev_xforms != 0u) {
            scenePrevXforms[i] = (pc.has_prev_xforms != 0u) ? deltaPrevXforms[i] : deltaXforms[i];
        }
        if (pc.has_metas != 0u) sceneMetas[i] = deltaMetas[i];
    }
}

kernel void t1_cull_clear_main(
    constant AeGpuCullUboGpu&     cull           [[buffer(0)]],
    device const AeGpuMeshDescGpu* meshTable     [[buffer(1)]],
    device atomic_uint*           meshBuckets    [[buffer(2)]],
    device MtlIndirectDrawSlot*   indirectMain   [[buffer(3)]],
    device MtlIndirectDrawSlot*   indirectShadow [[buffer(4)]],
    device uint*                  skinSlotPose   [[buffer(5)]],
    device AeGpuCullStatsGpu*     stats          [[buffer(6)]],
    device MtlDispatchArgs*       skinDispatch   [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid == 0u) {
        atomic_store_explicit(&stats->visible_main, 0u, memory_order_relaxed);
        atomic_store_explicit(&stats->visible_shadow, 0u, memory_order_relaxed);
        atomic_store_explicit(&stats->total_skinned, 0u, memory_order_relaxed);
        atomic_store_explicit(&stats->visible_skinned, 0u, memory_order_relaxed);
        stats->main_buckets = 0u;
        stats->shadow_buckets = 0u;
        stats->skin_job_count = 0u;
        stats->skin_total_verts = 0u;
        skinDispatch->tg_x = 0u;
        skinDispatch->tg_y = 1u;
        skinDispatch->tg_z = 1u;
        skinDispatch->pad0 = 0u;
    }
    if (gid < cull.mesh_count) {
        uint b = gid * 4u;
        atomic_store_explicit(&meshBuckets[b + 0u], 0u, memory_order_relaxed);
        atomic_store_explicit(&meshBuckets[b + 1u], 0u, memory_order_relaxed);
        atomic_store_explicit(&meshBuckets[b + 2u], 0u, memory_order_relaxed);
        atomic_store_explicit(&meshBuckets[b + 3u], 0u, memory_order_relaxed);
        AeGpuMeshDescGpu md = meshTable[gid];
        MtlIndirectDrawSlot d{};
        d.indexCount = md.index_count;
        d.instanceCount = 0u;
        d.indexStart = md.index_offset;
        d.baseVertex = int(md.vertex_offset);
        d.baseInstance = 0u;
        indirectMain[gid] = d;
        indirectShadow[gid] = d;
    }
    if (gid < cull.skin_mesh_count) {
        skinSlotPose[gid] = T1_INVALID_INDEX;
    }
}

kernel void t1_gpu_cull_main(
    constant AeGpuCullUboGpu&           cull        [[buffer(0)]],
    device const AeMat3x4Gpu*           sceneXforms [[buffer(1)]],
    device const AeGpuInstanceMetaGpu*  sceneMetas  [[buffer(2)]],
    device const AeGpuMeshDescGpu*      meshTable   [[buffer(3)]],
    device uint*                        visMasks    [[buffer(4)]],
    device atomic_uint*                 meshBuckets [[buffer(5)]],
    device uint*                        skinSlotPose[[buffer(6)]],
    device AeGpuCullStatsGpu*           stats       [[buffer(7)]],
    uint slot [[thread_position_in_grid]]
) {
    if (slot >= cull.instance_count) return;
    AeGpuInstanceMetaGpu meta = sceneMetas[slot];
    if (meta.mesh_id >= cull.mesh_count || (meta.flags & (1u << 7)) != 0u) {
        visMasks[slot] = 0u;
        return;
    }
    AeGpuMeshDescGpu md = meshTable[meta.mesh_id];
    AeMat3x4Gpu xm = sceneXforms[slot];
    float4x4 model = ae_mat3x4_to_mat4(xm);
    float3 ws_center = (model * float4(md.bound_sphere.xyz, 1.0f)).xyz;
    float sx = length(float3(xm.r0.x, xm.r1.x, xm.r2.x));
    float sy = length(float3(xm.r0.y, xm.r1.y, xm.r2.y));
    float sz = length(float3(xm.r0.z, xm.r1.z, xm.r2.z));
    float max_scale = max(max(sx, sy), max(sz, 1e-4f));
    float ws_radius = max((md.bound_sphere.w + ((md.is_skinned != 0u) ? 0.35f : 0.0f)) * max_scale, 0.05f);

    bool has_valid_bones = (meta.skin_pose_offset != T1_INVALID_INDEX &&
                            meta.skin_pose_offset + md.bone_count <= cull.total_bones_capacity);
    bool has_morph_only  = (meta.skin_pose_offset == T1_INVALID_INDEX && md.pad0 != 0u);
    bool is_skinned_valid = (md.is_skinned != 0u && md.skin_slot < cull.skin_mesh_count &&
                             (has_valid_bones || has_morph_only));
    if (md.is_skinned != 0u && (meta.flags & (1u << 8)) == 0u) {
        float t_mag = abs(xm.r0.w) + abs(xm.r1.w) + abs(xm.r2.w);
        if (t_mag < 1e-4f) ws_radius = 1.0e4f;
    }

    bool is_translucent = ((meta.flags & (1u << 9)) != 0u);
    bool vis_main = !is_translucent && ae_sphere_in_frustum(cull.frustum, ws_center, ws_radius);
    bool can_shadow = (cull.enable_csm != 0u) && ((meta.flags & T1_INST_FLAG_CAST_SHADOW) != 0u);
    if (can_shadow && (meta.flags & T1_INST_FLAG_IS_ACTOR) != 0u && cull.enable_char_shadows == 0u) {
        can_shadow = false;
    }
    bool vis_shadow = false;
    if (can_shadow) {
        vis_shadow = ae_sphere_in_frustum(cull.csm_frustum[0], ws_center, ws_radius) ||
                     ae_sphere_in_frustum(cull.csm_frustum[1], ws_center, ws_radius) ||
                     ae_sphere_in_frustum(cull.csm_frustum[2], ws_center, ws_radius);
    }

    uint mask = 0u;
    if (vis_main) {
        mask |= 1u;
        atomic_fetch_add_explicit(&meshBuckets[meta.mesh_id * 4u + 0u], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&stats->visible_main, 1u, memory_order_relaxed);
    }
    if (vis_shadow) {
        mask |= 2u;
        atomic_fetch_add_explicit(&meshBuckets[meta.mesh_id * 4u + 1u], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&stats->visible_shadow, 1u, memory_order_relaxed);
    }
    if (is_skinned_valid) {
        atomic_fetch_add_explicit(&stats->total_skinned, 1u, memory_order_relaxed);
        if (vis_main || vis_shadow || is_translucent) {
            mask |= 4u;
            skinSlotPose[md.skin_slot] = has_valid_bones ? meta.skin_pose_offset : T1_MORPH_ONLY_POSE;
        }
    }
    visMasks[slot] = mask;
}

kernel void t1_local_shadow_clear_main(
    constant AeGpuCullUboGpu&      cull               [[buffer(0)]],
    device const AeGpuMeshDescGpu* meshTable          [[buffer(1)]],
    device atomic_uint*            localMeshBuckets   [[buffer(2)]],
    device MtlIndirectDrawSlot*    localIndirect      [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < cull.mesh_count) {
        atomic_store_explicit(&localMeshBuckets[gid * 2u + 0u], 0u, memory_order_relaxed);
        atomic_store_explicit(&localMeshBuckets[gid * 2u + 1u], 0u, memory_order_relaxed);
        AeGpuMeshDescGpu md = meshTable[gid];
        MtlIndirectDrawSlot d{};
        d.indexCount    = md.index_count;
        d.instanceCount = 0u;
        d.indexStart    = md.index_offset;
        d.baseVertex    = int(md.vertex_offset);
        d.baseInstance  = 0u;
        localIndirect[gid] = d;
    }
}

kernel void t1_local_shadow_cull_main(
    constant AeGpuCullUboGpu&           cull             [[buffer(0)]],
    device const AeMat3x4Gpu*           sceneXforms      [[buffer(1)]],
    device const AeGpuInstanceMetaGpu*  sceneMetas       [[buffer(2)]],
    device const AeGpuMeshDescGpu*      meshTable        [[buffer(3)]],
    device const T1LocalShadowTableGpu* lsTbl            [[buffer(4)]],
    device uint2*                       localVisMasks    [[buffer(5)]],
    device atomic_uint*                 localMeshBuckets [[buffer(6)]],
    device uint*                        skinSlotPose     [[buffer(7)]],
    uint slot [[thread_position_in_grid]]
) {
    if (slot >= cull.instance_count) return;
    uint active_lights = min(lsTbl->header.y, T1_LOCAL_SHADOW_MAX_LIGHTS);
    if (active_lights == 0u || lsTbl->header.x == 0u) {
        localVisMasks[slot] = uint2(0u);
        return;
    }
    AeGpuInstanceMetaGpu meta = sceneMetas[slot];
    if (meta.mesh_id >= cull.mesh_count ||
        (meta.flags & (1u << 7)) != 0u ||
        (meta.flags & T1_INST_FLAG_CAST_SHADOW) == 0u) {
        localVisMasks[slot] = uint2(0u);
        return;
    }
    if ((meta.flags & T1_INST_FLAG_IS_ACTOR) != 0u && cull.enable_char_shadows == 0u) {
        localVisMasks[slot] = uint2(0u);
        return;
    }

    AeGpuMeshDescGpu md = meshTable[meta.mesh_id];
    AeMat3x4Gpu xm = sceneXforms[slot];
    float4x4 model = ae_mat3x4_to_mat4(xm);
    float3 ws_center = (model * float4(md.bound_sphere.xyz, 1.0f)).xyz;
    float sx = length(float3(xm.r0.x, xm.r1.x, xm.r2.x));
    float sy = length(float3(xm.r0.y, xm.r1.y, xm.r2.y));
    float sz = length(float3(xm.r0.z, xm.r1.z, xm.r2.z));
    float max_scale = max(max(sx, sy), max(sz, 1e-4f));
    float ws_radius = max((md.bound_sphere.w + ((md.is_skinned != 0u) ? 0.35f : 0.0f)) * max_scale, 0.05f);

    bool is_skinned_valid = (md.is_skinned != 0u && md.skin_slot < cull.skin_mesh_count &&
                             meta.skin_pose_offset != T1_INVALID_INDEX &&
                             meta.skin_pose_offset + md.bone_count <= cull.total_bones_capacity);
    if (md.is_skinned != 0u && (meta.flags & (1u << 8)) == 0u) {
        float t_mag = abs(xm.r0.w) + abs(xm.r1.w) + abs(xm.r2.w);
        if (t_mag < 1e-4f) ws_radius = 1.0e4f;
    }

    uint2 mask = uint2(0u);
    uint hit_count = 0u;
    for (uint li = 0u; li < active_lights; ++li) {
        float4 pr = lsTbl->lights[li].pos_range;
        float3 d  = ws_center - pr.xyz;
        float rr  = pr.w + ws_radius;
        if (dot(d, d) > rr * rr) continue;

        uint first_v = lsTbl->lights[li].first_view;
        uint v_cnt   = lsTbl->lights[li].view_count;
        for (uint k = 0u; k < v_cnt; ++k) {
            uint v = first_v + k;
            if (v >= T1_LOCAL_SHADOW_MAX_VIEWS) break;
            if (ae_sphere_in_frustum_dev(lsTbl->views[v].frustum, ws_center, ws_radius)) {
                if (v < 32u) mask.x |= (1u << v);
                else         mask.y |= (1u << (v - 32u));
                ++hit_count;
            }
        }
    }

    localVisMasks[slot] = mask;
    if (hit_count > 0u) {
        atomic_fetch_add_explicit(&localMeshBuckets[meta.mesh_id * 2u + 0u], hit_count, memory_order_relaxed);
        if (is_skinned_valid) {
            skinSlotPose[md.skin_slot] = meta.skin_pose_offset;
        }
    }
}
)MSL";
