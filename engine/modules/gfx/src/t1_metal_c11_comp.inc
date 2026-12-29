// engine/modules/gfx/src/t1_metal_c11_comp.inc
// C11 Prefix Sum, Scatter, Deterministic Bucket Sort, Visible-Only DQS Skinning, Clustered Lights & 2-Level UI Binning
static const char* const kMetalT1C11CompShaderSource = R"MSL(
constant uint T1_CLUSTER_X          = 16u;
constant uint T1_CLUSTER_Y          = 9u;
constant uint T1_CLUSTER_Z          = 24u;
constant uint T1_CLUSTER_COUNT      = 3456u;
constant uint T1_CLUSTER_MAX_LIGHTS = 128u;
constant uint T1_UI_TILE_SIZE       = 16u;
constant uint T1_UI_TILE_MAX_CMDS   = 128u;

struct ClusterGridGpu {
    float4 cluster_z_params;
    uint4  cluster_dims;
    uint   cluster_counts[3456];
    uint   cluster_indices[3456 * 128];
};

struct ClusterPC {
    float z_near;
    float z_far;
    uint  light_count;
    uint  enabled;
};

struct UiBinPC {
    uint tiles_x;
    uint tiles_y;
    uint ui_cmd_count;
    uint pad0;
};

kernel void t1_gpu_cull_prefix_main(
    constant AeGpuCullUboGpu&      cull           [[buffer(0)]],
    device const AeGpuMeshDescGpu* meshTable      [[buffer(1)]],
    device uint*                   meshBuckets    [[buffer(2)]],
    device uint*                   bucketCursors  [[buffer(3)]],
    device MtlIndirectDrawSlot*    indirectMain   [[buffer(4)]],
    device MtlIndirectDrawSlot*    indirectShadow [[buffer(5)]],
    device const uint*             skinSlotToMesh [[buffer(6)]],
    device const uint*             skinSlotPose   [[buffer(7)]],
    device AeGpuSkinJobGpu*        skinJobs       [[buffer(8)]],
    device AeGpuCullStatsGpu*      stats          [[buffer(9)]],
    device MtlDispatchArgs*        skinDispatch   [[buffer(10)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid != 0u) return;
    uint main_off = 0u, shadow_off = 0u;
    uint main_b = 0u, shadow_b = 0u;
    for (uint m = 0u; m < cull.mesh_count; ++m) {
        uint b = m * 4u;
        uint mc = meshBuckets[b + 0u];
        uint sc = meshBuckets[b + 1u];
        meshBuckets[b + 2u] = main_off;
        meshBuckets[b + 3u] = shadow_off;
        bucketCursors[m * 2u + 0u] = 0u;
        bucketCursors[m * 2u + 1u] = 0u;
        AeGpuMeshDescGpu md = meshTable[m];
        indirectMain[m].indexCount    = md.index_count;
        indirectMain[m].instanceCount = mc;
        indirectMain[m].indexStart    = md.index_offset;
        indirectMain[m].baseVertex    = int(md.vertex_offset);
        indirectMain[m].baseInstance  = main_off;
        indirectShadow[m].indexCount    = md.index_count;
        indirectShadow[m].instanceCount = sc;
        indirectShadow[m].indexStart    = md.index_offset;
        indirectShadow[m].baseVertex    = int(md.vertex_offset);
        indirectShadow[m].baseInstance  = shadow_off;
        main_off += mc;
        shadow_off += sc;
        if (mc > 0u) ++main_b;
        if (sc > 0u) ++shadow_b;
    }
    stats->main_buckets = main_b;
    stats->shadow_buckets = shadow_b;

    uint sj_cnt = 0u, total_v = 0u;
    for (uint s = 0u; s < cull.skin_mesh_count; ++s) {
        uint pose = skinSlotPose[s];
        if (pose == T1_INVALID_INDEX) continue;
        uint mid = skinSlotToMesh[s];
        if (mid >= cull.mesh_count) continue;
        AeGpuMeshDescGpu md = meshTable[mid];
        AeGpuSkinJobGpu job{};
        job.bind_offset       = md.bind_offset;
        job.out_vertex_offset = md.vertex_offset;
        job.prev_vertex_offset = md.prev_vertex_offset;
        job.vertex_count      = md.vertex_count;
        job.bone_offset       = pose;
        job.bone_count        = md.bone_count;
        job.global_vert_base  = total_v;
        job.pad0              = s; // skin_slot index for morph target meta lookup
        skinJobs[sj_cnt++]    = job;
        total_v += md.vertex_count;
    }
    atomic_store_explicit(&stats->visible_skinned, sj_cnt, memory_order_relaxed);
    stats->skin_job_count   = sj_cnt;
    stats->skin_total_verts = total_v;
    skinDispatch->tg_x = (total_v + 63u) / 64u;
    skinDispatch->tg_y = 1u;
    skinDispatch->tg_z = 1u;
}

kernel void t1_gpu_cull_scatter_main(
    constant AeGpuCullUboGpu&          cull         [[buffer(0)]],
    device const AeGpuInstanceMetaGpu* sceneMetas   [[buffer(1)]],
    device const uint*                 visMasks     [[buffer(2)]],
    device const uint*                 meshBuckets  [[buffer(3)]],
    device atomic_uint*                bucketCursors[[buffer(4)]],
    device uint*                       visMainIdx   [[buffer(5)]],
    device uint*                       visShadowIdx [[buffer(6)]],
    uint slot [[thread_position_in_grid]]
) {
    if (slot >= cull.instance_count) return;
    uint mask = visMasks[slot];
    if (mask == 0u) return;
    uint mid = sceneMetas[slot].mesh_id;
    if ((mask & 1u) != 0u) {
        uint off = meshBuckets[mid * 4u + 2u];
        uint loc = atomic_fetch_add_explicit(&bucketCursors[mid * 2u + 0u], 1u, memory_order_relaxed);
        visMainIdx[off + loc] = slot;
    }
    if ((mask & 2u) != 0u) {
        uint off = meshBuckets[mid * 4u + 3u];
        uint loc = atomic_fetch_add_explicit(&bucketCursors[mid * 2u + 1u], 1u, memory_order_relaxed);
        visShadowIdx[off + loc] = slot;
    }
}

kernel void t1_local_shadow_prefix_main(
    constant AeGpuCullUboGpu&      cull             [[buffer(0)]],
    device const AeGpuMeshDescGpu* meshTable        [[buffer(1)]],
    device uint*                   localMeshBuckets [[buffer(2)]],
    device uint*                   localCursors     [[buffer(3)]],
    device MtlIndirectDrawSlot*    localIndirect    [[buffer(4)]],
    constant uint&                 maxPairs         [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid != 0u) return;
    uint off = 0u;
    for (uint m = 0u; m < cull.mesh_count; ++m) {
        uint cnt = localMeshBuckets[m * 2u + 0u];
        uint avail = (off < maxPairs) ? (maxPairs - off) : 0u;
        uint take  = min(cnt, avail);
        localMeshBuckets[m * 2u + 0u] = take;
        localMeshBuckets[m * 2u + 1u] = off;
        localCursors[m]               = 0u;
        AeGpuMeshDescGpu md = meshTable[m];
        localIndirect[m].indexCount    = md.index_count;
        localIndirect[m].instanceCount = take;
        localIndirect[m].indexStart    = md.index_offset;
        localIndirect[m].baseVertex    = int(md.vertex_offset);
        localIndirect[m].baseInstance  = off;
        off += take;
    }
}

kernel void t1_local_shadow_scatter_main(
    constant AeGpuCullUboGpu&          cull             [[buffer(0)]],
    device const AeGpuInstanceMetaGpu* sceneMetas       [[buffer(1)]],
    device const uint2*                localVisMasks    [[buffer(2)]],
    device const uint*                 localMeshBuckets [[buffer(3)]],
    device atomic_uint*                localCursors     [[buffer(4)]],
    device uint*                       localShadowPairs [[buffer(5)]],
    constant uint&                     maxPairs         [[buffer(6)]],
    uint slot [[thread_position_in_grid]]
) {
    if (slot >= cull.instance_count) return;
    uint2 mask = localVisMasks[slot];
    if ((mask.x | mask.y) == 0u) return;
    uint mid  = sceneMetas[slot].mesh_id;
    uint base = localMeshBuckets[mid * 2u + 1u];

    uint lo = mask.x;
    while (lo != 0u) {
        uint v = ctz(lo);
        lo &= (lo - 1u);
        uint dst = base + atomic_fetch_add_explicit(&localCursors[mid], 1u, memory_order_relaxed);
        if (dst < maxPairs) {
            localShadowPairs[dst] = (v << 24u) | (slot & 0x00FFFFFFu);
        }
    }
    uint hi = mask.y;
    while (hi != 0u) {
        uint v = 32u + ctz(hi);
        hi &= (hi - 1u);
        uint dst = base + atomic_fetch_add_explicit(&localCursors[mid], 1u, memory_order_relaxed);
        if (dst < maxPairs) {
            localShadowPairs[dst] = (v << 24u) | (slot & 0x00FFFFFFu);
        }
    }
}

kernel void t1_local_shadow_sort_main(
    device const uint* localMeshBuckets [[buffer(0)]],
    device uint*       localShadowPairs [[buffer(1)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint cnt = localMeshBuckets[bid * 2u + 0u];
    if (cnt <= 1u) return;
    uint off = localMeshBuckets[bid * 2u + 1u];
    uint n = 1u;
    while (n < cnt) n <<= 1u;

    if (n <= 4096u) {
        threadgroup uint s_keys[4096];
        for (uint i = tid; i < n; i += 256u) {
            s_keys[i] = (i < cnt) ? localShadowPairs[off + i] : 0xFFFFFFFFu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 2u; k <= n; k <<= 1u) {
            for (uint j = k >> 1u; j > 0u; j >>= 1u) {
                for (uint i = tid; i < n; i += 256u) {
                    uint ixj = i ^ j;
                    if (ixj > i) {
                        bool asc = ((i & k) == 0u);
                        uint a = s_keys[i], b = s_keys[ixj];
                        if ((asc && a > b) || (!asc && a < b)) {
                            s_keys[i] = b; s_keys[ixj] = a;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        for (uint i = tid; i < cnt; i += 256u) localShadowPairs[off + i] = s_keys[i];
    } else {
        for (uint k = 2u; k <= n; k <<= 1u) {
            for (uint j = k >> 1u; j > 0u; j >>= 1u) {
                for (uint i = tid; i < n; i += 256u) {
                    uint ixj = i ^ j;
                    if (ixj > i && ixj < cnt) {
                        bool asc = ((i & k) == 0u);
                        uint a = localShadowPairs[off + i], b = localShadowPairs[off + ixj];
                        if ((asc && a > b) || (!asc && a < b)) {
                            localShadowPairs[off + i] = b; localShadowPairs[off + ixj] = a;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_device);
            }
        }
    }
}

kernel void t1_gpu_bucket_sort_main(
    device const uint* meshBuckets [[buffer(0)]],
    device uint*       visIndices  [[buffer(1)]],
    constant uint&     isShadow    [[buffer(2)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint cnt = meshBuckets[bid * 4u + (isShadow != 0u ? 1u : 0u)];
    if (cnt <= 1u) return;
    uint off = meshBuckets[bid * 4u + (isShadow != 0u ? 3u : 2u)];
    uint n = 1u;
    while (n < cnt) n <<= 1u;

    if (n <= 4096u) {
        threadgroup uint s_keys[4096];
        for (uint i = tid; i < n; i += 256u) {
            s_keys[i] = (i < cnt) ? visIndices[off + i] : 0xFFFFFFFFu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 2u; k <= n; k <<= 1u) {
            for (uint j = k >> 1u; j > 0u; j >>= 1u) {
                for (uint i = tid; i < n; i += 256u) {
                    uint ixj = i ^ j;
                    if (ixj > i) {
                        bool asc = ((i & k) == 0u);
                        uint a = s_keys[i], b = s_keys[ixj];
                        if ((asc && a > b) || (!asc && a < b)) {
                            s_keys[i] = b; s_keys[ixj] = a;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        for (uint i = tid; i < cnt; i += 256u) visIndices[off + i] = s_keys[i];
    } else {
        for (uint k = 2u; k <= n; k <<= 1u) {
            for (uint j = k >> 1u; j > 0u; j >>= 1u) {
                for (uint i = tid; i < n; i += 256u) {
                    uint ixj = i ^ j;
                    if (ixj > i && ixj < cnt) {
                        bool asc = ((i & k) == 0u);
                        uint a = visIndices[off + i], b = visIndices[off + ixj];
                        if ((asc && a > b) || (!asc && a < b)) {
                            visIndices[off + i] = b; visIndices[off + ixj] = a;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_device);
            }
        }
    }
}

kernel void t1_skin_dqs_batched_main(
    device const T1SkinBindVertex8*  bindVerts     [[buffer(0)]],
    device const T1DualQuat*         boneDQ        [[buffer(1)]],
    device ReifyVertexGpu*           outVerts      [[buffer(2)]],
    device const AeGpuSkinJobGpu*    skinJobs      [[buffer(3)]],
    device const AeGpuCullStatsGpu*  stats         [[buffer(4)]],
    device const T1MorphDeltaGpu*    morphDeltas   [[buffer(5)]],
    device const T1SkinMorphMetaGpu* skinMorphMeta [[buffer(6)]],
    device const float*              morphWeights  [[buffer(7)]],
    device const T1DualQuat*         prevBoneDQ    [[buffer(8)]],
    device float4*                   outPrevPos    [[buffer(9)]],
    constant uint&                   enablePrevPos [[buffer(10)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total_verts = stats->skin_total_verts;
    uint job_cnt     = stats->skin_job_count;
    if (gid >= total_verts || job_cnt == 0u) return;
    uint lo = 0u, hi = job_cnt - 1u;
    while (lo < hi) {
        uint mid = (lo + hi + 1u) >> 1u;
        if (skinJobs[mid].global_vert_base <= gid) lo = mid; else hi = mid - 1u;
    }
    AeGpuSkinJobGpu job = skinJobs[lo];
    uint vid = gid - job.global_vert_base;
    if (vid >= job.vertex_count) return;
    T1SkinBindVertex8 v = bindVerts[job.bind_offset + vid];

    // 1. Pre-skinning morph target evaluation (up to T1_MAX_MORPH_TARGETS = 64 active targets)
    float3 baseP     = v.pos_u.xyz;
    float3 prevBaseP = v.pos_u.xyz;
    float3 baseN     = v.norm_v.xyz;
    float3 baseT     = v.tangent.xyz;
    T1SkinMorphMetaGpu mm = skinMorphMeta[job.pad0];
    if (mm.morph_target_count > 0u && mm.weight_offset != T1_INVALID_INDEX) {
        float3 dP = float3(0.0f);
        float3 dP_prev = float3(0.0f);
        float3 dN = float3(0.0f);
        float3 dT = float3(0.0f);
        uint mcnt = min(mm.morph_target_count, T1_MAX_MORPH_TARGETS);
        bool has_prev_mw = (mm.prev_weight_offset != T1_INVALID_INDEX);
        for (uint m = 0u; m < mcnt; ++m) {
            float mw  = morphWeights[mm.weight_offset + m];
            float pmw = has_prev_mw ? morphWeights[mm.prev_weight_offset + m] : mw;
            if (abs(mw) <= 1e-7f && abs(pmw) <= 1e-7f) continue;
            T1MorphDeltaGpu md = morphDeltas[mm.morph_delta_offset + m * job.vertex_count + vid];
            dP      += md.delta_pos.xyz * mw;
            dP_prev += md.delta_pos.xyz * pmw;
            dN      += md.delta_normal.xyz * mw;
            dT      += md.delta_tangent.xyz * mw;
        }
        baseP     += dP;
        prevBaseP += dP_prev;
        float3 nSum = baseN + dN;
        float nLen = length(nSum);
        baseN = (nLen > 1e-6f) ? (nSum / nLen) : baseN;
        float3 tSum = baseT + dT;
        float tLen = length(tSum);
        baseT = (tLen > 1e-6f) ? (tSum / tLen) : baseT;
    }

    float3 outP = baseP, prevOutP = prevBaseP, outN = baseN, outT = baseT;

    // 2. Deterministic 8-bone Dual Quaternion Skinning with highest-weight anchor hemisphere alignment
    bool do_dqs = (job.bone_offset != T1_MORPH_ONLY_POSE && job.bone_offset != T1_INVALID_INDEX && job.bone_count > 0u);
    if (do_dqs) {
        float wsum   = 0.0f;
        float max_w  = -1.0f;
        uint  ref_bi = 0u;
        bool  hasRef = false;
        for (int k = 0; k < 8; ++k) {
            float w  = (k < 4) ? v.weights[k] : v.weights_hi[k - 4];
            uint  bi = (k < 4) ? v.joints[k]  : v.joints_hi[k - 4];
            if (w > 0.0f && bi < job.bone_count) {
                wsum += w;
                if (w > max_w) {
                    max_w  = w;
                    ref_bi = bi;
                    hasRef = true;
                }
            }
        }
        if (hasRef && wsum > 1e-8f) {
            float inv_wsum = (abs(wsum - 1.0f) > 1e-6f) ? (1.0f / wsum) : 1.0f;
            float4 refQ    = boneDQ[job.bone_offset + ref_bi].real;
            float4 pRefQ   = (enablePrevPos != 0u) ? prevBoneDQ[job.bone_offset + ref_bi].real : refQ;
            float4 bl_real = float4(0.0f), bl_dual = float4(0.0f);
            float4 pb_real = float4(0.0f), pb_dual = float4(0.0f);
            for (int k = 0; k < 8; ++k) {
                float w  = (k < 4) ? v.weights[k] : v.weights_hi[k - 4];
                uint  bi = (k < 4) ? v.joints[k]  : v.joints_hi[k - 4];
                if (w <= 0.0f || bi >= job.bone_count) continue;
                T1DualQuat dq = boneDQ[job.bone_offset + bi];
                float sgn = (dot(refQ, dq.real) < 0.0f) ? -1.0f : 1.0f;
                float wn  = w * inv_wsum * sgn;
                bl_real += dq.real * wn;
                bl_dual += dq.dual * wn;

                if (enablePrevPos != 0u) {
                    T1DualQuat pdq = prevBoneDQ[job.bone_offset + bi];
                    float psgn = (dot(pRefQ, pdq.real) < 0.0f) ? -1.0f : 1.0f;
                    float pwn  = w * inv_wsum * psgn;
                    pb_real += pdq.real * pwn;
                    pb_dual += pdq.dual * pwn;
                }
            }
            float lenR = length(bl_real);
            if (lenR > 1e-12f) {
                float invL = 1.0f / lenR;
                bl_real *= invL; bl_dual *= invL;
                bl_dual -= bl_real * dot(bl_real, bl_dual);
                outP = dq_transform_point(bl_real, bl_dual, baseP);
                outN = normalize(qrot(bl_real, baseN));
                outT = normalize(qrot(bl_real, baseT));
            }
            if (enablePrevPos != 0u) {
                float pLenR = length(pb_real);
                if (pLenR > 1e-12f) {
                    float invPL = 1.0f / pLenR;
                    pb_real *= invPL; pb_dual *= invPL;
                    pb_dual -= pb_real * dot(pb_real, pb_dual);
                    prevOutP = dq_transform_point(pb_real, pb_dual, prevBaseP);
                }
            }
        }
    }
    ReifyVertexGpu rv;
    rv.pos_u = float4(outP, v.pos_u.w); rv.norm_v = float4(outN, v.norm_v.w);
    rv.tangent = float4(outT, v.tangent.w); rv.material_index = v.material_index;
    rv.rough_scale = v.rough_scale; rv.metal_scale = v.metal_scale; rv.ao = v.ao;
    outVerts[job.out_vertex_offset + vid] = rv;
    if (enablePrevPos != 0u) {
        outPrevPos[job.out_vertex_offset + vid] = float4(prevOutP, 1.0f);
    }
}

static inline float3 mtl_ndc_z_to_view(constant T1FrameUbo& ubo, float ndc_x, float ndc_y, float view_z) {
    float p00 = ubo.proj[0][0];
    float p11 = ubo.proj[1][1];
    if (ubo.proj[3][3] > 0.5f) {
        float vx = (ndc_x - ubo.proj[3][0]) / (abs(p00) > 1e-6f ? p00 : 1.0f);
        float vy = (ndc_y - ubo.proj[3][1]) / (abs(p11) > 1e-6f ? p11 : 1.0f);
        return float3(vx, vy, -view_z);
    }
    float vx = (ndc_x * view_z) / (abs(p00) > 1e-6f ? p00 : 1.0f);
    float vy = (ndc_y * view_z) / (abs(p11) > 1e-6f ? p11 : 1.0f);
    return float3(vx, vy, -view_z);
}

kernel void t1_light_prexform_main(
    constant T1FrameUbo&     ubo           [[buffer(0)]],
    device const T1LightGpu* lights        [[buffer(1)]],
    device float4*           lightView     [[buffer(2)]],
    constant uint2&          cntAndPrimDir [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint lightCnt = cntAndPrimDir.x;
    uint primDir  = cntAndPrimDir.y;
    if (gid >= lightCnt) return;
    T1LightGpu lg = lights[gid];
    if (lg.light_type == 0u) {
        // Primary directional light is shaded via ubo.sun_dir + CSM; secondary directional lights enter every cluster
        lightView[gid] = (gid == primDir) ? float4(0.0f, 0.0f, 0.0f, -1.0f)
                                          : float4(0.0f, 0.0f, 0.0f, 1.0e9f);
    } else {
        float3 lv = (ubo.view * float4(lg.pos_radius.xyz, 1.0f)).xyz;
        uint shape = (lg.flags & T1_LIGHT_FLAG_AREA_SHAPE_MASK) >> T1_LIGHT_FLAG_AREA_SHAPE_SHIFT;
        float ext = 0.0f;
        if (shape == 2u) {
            ext = 0.5f * max(lg.area_tangent_len.w, 0.0f) + max(lg.pos_radius.w, 0.0f);
        } else if (shape == 3u) {
            float hw = 0.5f * max(lg.area_tangent_len.w, 0.0f);
            float hh = 0.5f * max(lg.area_dims.x, 0.0f);
            ext = sqrt(hw * hw + hh * hh);
        }
        lightView[gid] = float4(lv, max(lg.dir_range.w, 0.1f) + ext);
    }
}

kernel void t1_light_cluster_main(
    constant T1FrameUbo&  ubo       [[buffer(0)]],
    device const float4*  lightView [[buffer(1)]],
    device ClusterGridGpu* grid     [[buffer(2)]],
    constant ClusterPC&   pc        [[buffer(3)]],
    uint3 wgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    uint cx = wgid.x, cy = wgid.y, cz = wgid.z;
    if (cx >= T1_CLUSTER_X || cy >= T1_CLUSTER_Y || cz >= T1_CLUSTER_Z) return;
    uint cid = (cz * T1_CLUSTER_Y + cy) * T1_CLUSTER_X + cx;
    float zn = max(pc.z_near, 0.05f), zf = max(pc.z_far, zn + 1.0f);
    float log_ratio = log(zf / zn);
    float log_scale = float(T1_CLUSTER_Z) / log_ratio;
    float log_bias  = -float(T1_CLUSTER_Z) * log(zn) / log_ratio;
    if (cid == 0u && tid == 0u) {
        grid->cluster_z_params = float4(zn, zf, log_scale, log_bias);
        grid->cluster_dims     = uint4(T1_CLUSTER_X, T1_CLUSTER_Y, T1_CLUSTER_Z, pc.enabled);
    }
    if (pc.enabled == 0u || pc.light_count == 0u) {
        if (tid == 0u) grid->cluster_counts[cid] = 0u;
        return;
    }
    float3 aabb_min = float3(0.0f), aabb_max = float3(0.0f);
    if (tid == 0u) {
        float2 uv0 = float2(cx, cy) / float2(float(T1_CLUSTER_X), float(T1_CLUSTER_Y));
        float2 uv1 = float2(cx + 1u, cy + 1u) / float2(float(T1_CLUSTER_X), float(T1_CLUSTER_Y));
        float nx0 = uv0.x * 2.0f - 1.0f, nx1 = uv1.x * 2.0f - 1.0f;
        float ny0 = 1.0f - uv1.y * 2.0f, ny1 = 1.0f - uv0.y * 2.0f;
        float z0 = zn * pow(zf / zn, float(cz) / float(T1_CLUSTER_Z));
        float z1 = zn * pow(zf / zn, float(cz + 1u) / float(T1_CLUSTER_Z));
        float3 c000 = mtl_ndc_z_to_view(ubo, nx0, ny0, z0), c100 = mtl_ndc_z_to_view(ubo, nx1, ny0, z0);
        float3 c010 = mtl_ndc_z_to_view(ubo, nx0, ny1, z0), c110 = mtl_ndc_z_to_view(ubo, nx1, ny1, z0);
        float3 c001 = mtl_ndc_z_to_view(ubo, nx0, ny0, z1), c101 = mtl_ndc_z_to_view(ubo, nx1, ny0, z1);
        float3 c011 = mtl_ndc_z_to_view(ubo, nx0, ny1, z1), c111 = mtl_ndc_z_to_view(ubo, nx1, ny1, z1);
        aabb_min = min(min(min(c000, c100), min(c010, c110)), min(min(c001, c101), min(c011, c111))) - float3(1e-3f);
        aabb_max = max(max(max(c000, c100), max(c010, c110)), max(max(c001, c101), max(c011, c111))) + float3(1e-3f);
    }
    aabb_min = simd_broadcast_first(aabb_min);
    aabb_max = simd_broadcast_first(aabb_max);

    uint safe_lc = min(pc.light_count, T1_MAX_LIGHTS);
    uint list_base = cid * T1_CLUSTER_MAX_LIGHTS;
    uint running = 0u;
    uint ov = 0u;
    for (uint base = 0u; base < safe_lc; base += 32u) {
        uint li = base + tid;
        uint hit = 0u;
        if (li < safe_lc) {
            float4 lv = lightView[li];
            float r = lv.w;
            if (r > 1.0e8f) {
                hit = 1u;
            } else if (r > 0.0f && lv.z + r >= aabb_min.z && lv.z - r <= aabb_max.z) {
                float3 diff = lv.xyz - clamp(lv.xyz, aabb_min, aabb_max);
                if (dot(diff, diff) <= r * r) hit = 1u;
            }
        }
        uint rank = running + simd_prefix_exclusive_sum(hit);
        uint total = simd_sum(hit);
        if (hit != 0u && rank < T1_CLUSTER_MAX_LIGHTS) {
            grid->cluster_indices[list_base + rank] = li;
        }
        running += total;
        if (running > T1_CLUSTER_MAX_LIGHTS) {
            ov = 0x80000000u;
            running = T1_CLUSTER_MAX_LIGHTS;
        }
    }
    if (tid == 0u) grid->cluster_counts[cid] = running | ov;
}

kernel void t1_ui_bin_main(
    device const T1UiDrawCmdGpu* cmds       [[buffer(0)]],
    device uint*                 uiTileData [[buffer(1)]],
    constant UiBinPC&            pc         [[buffer(2)]],
    uint2 wgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    uint macro_x = wgid.x * 4u, macro_y = wgid.y * 4u;
    if (wgid.x == 0u && wgid.y == 0u && tid == 0u) {
        uiTileData[0] = pc.tiles_x; uiTileData[1] = pc.tiles_y;
        uiTileData[2] = T1_UI_TILE_MAX_CMDS; uiTileData[3] = pc.ui_cmd_count;
    }
    uint num_tiles = pc.tiles_x * pc.tiles_y;
    uint fine_tx = macro_x + (tid & 3u), fine_ty = macro_y + ((tid >> 2u) & 3u);
    bool fine_ok = (tid < 16u) && (fine_tx < pc.tiles_x) && (fine_ty < pc.tiles_y);
    uint tile_id = fine_ty * pc.tiles_x + fine_tx;
    uint list_base = 4u + num_tiles * 2u + tile_id * T1_UI_TILE_MAX_CMDS;
    uint my_cnt = 0u, my_ov_beg = 0xFFFFu, my_ov_end = 0u;
    if (pc.ui_cmd_count == 0u) {
        if (fine_ok) { uiTileData[4u + tile_id * 2u] = 0u; uiTileData[4u + tile_id * 2u + 1u] = 0u; }
        return;
    }
    float2 macro_min = float2(float(macro_x * T1_UI_TILE_SIZE), float(macro_y * T1_UI_TILE_SIZE));
    float2 macro_max = macro_min + float2(float(4u * T1_UI_TILE_SIZE));
    float inv_tile = 1.0f / float(T1_UI_TILE_SIZE);
    threadgroup uint s_mask[64];
    threadgroup atomic_uint s_any_hit;
    for (uint base = 0u; base < pc.ui_cmd_count; base += 64u) {
        if (tid == 0u) atomic_store_explicit(&s_any_hit, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint idx = base + tid, mask = 0u;
        if (idx < pc.ui_cmd_count) {
            float4 r = cmds[idx].rect, c = cmds[idx].clip_rect;
            float2 bmin = max(r.xy, c.xy), bmax = min(r.xy + r.zw, c.xy + c.zw);
            if (bmin.x < bmax.x && bmin.y < bmax.y &&
                bmin.x < macro_max.x && bmax.x > macro_min.x &&
                bmin.y < macro_max.y && bmax.y > macro_min.y) {
                int x0 = clamp(int(floor((bmin.x - macro_min.x) * inv_tile)), 0, 3);
                int x1 = clamp(int(floor((bmax.x - 1e-4f - macro_min.x) * inv_tile)), 0, 3);
                int y0 = clamp(int(floor((bmin.y - macro_min.y) * inv_tile)), 0, 3);
                int y1 = clamp(int(floor((bmax.y - 1e-4f - macro_min.y) * inv_tile)), 0, 3);
                if (x0 <= x1 && y0 <= y1) {
                    uint row_bits = ((1u << uint(x1 - x0 + 1)) - 1u) << uint(x0);
                    for (int y = y0; y <= y1; ++y) mask |= (row_bits << uint(y * 4));
                }
            }
        }
        s_mask[tid] = mask;
        if (mask != 0u) atomic_fetch_or_explicit(&s_any_hit, mask, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint hit_bits = atomic_load_explicit(&s_any_hit, memory_order_relaxed);
        if (fine_ok && ((hit_bits & (1u << tid)) != 0u)) {
            uint my_bit = 1u << tid;
            uint wave_n = min(64u, pc.ui_cmd_count - base);
            for (uint i = 0u; i < wave_n; ++i) {
                if ((s_mask[i] & my_bit) != 0u) {
                    uint ci = base + i;
                    if (my_cnt < T1_UI_TILE_MAX_CMDS) { uiTileData[list_base + my_cnt++] = ci; }
                    else { if (my_ov_beg == 0xFFFFu) my_ov_beg = ci; my_ov_end = ci + 1u; }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (fine_ok) {
        uiTileData[4u + tile_id * 2u] = my_cnt;
        uiTileData[4u + tile_id * 2u + 1u] = (my_ov_beg < my_ov_end)
            ? ((my_ov_beg & 0xFFFFu) | ((my_ov_end & 0xFFFFu) << 16u)) : 0u;
    }
}
)MSL";
