// engine/modules/gfx/src/t1_metal_c11_tbdr.inc
// C11 Single-Pass TBDR Memoryless G-Buffer Raster, Clustered Tile Shade, Linear-HDR SSCS Compute, 2-Level UI & WSI Present
static const char* const kMetalT1C11TbdrShaderSource = R"MSL(
struct T1TaaUbo {
    float4x4 curr_unjit_vp;
    float4x4 curr_unjit_inv_vp;
    float4x4 prev_unjit_vp;
    float4   params; // x=alpha, y=history_valid(0/1), z=width, w=height
};

vertex CsmOut t1_c11_csm_vert(
    device const ReifyVertexGpu* verts        [[buffer(0)]],
    constant T1FrameUbo&         ubo          [[buffer(1)]],
    device const AeMat3x4Gpu*    sceneXforms  [[buffer(2)]],
    device const uint*           visShadowIdx [[buffer(3)]],
    constant uint&               cascade      [[buffer(4)]],
    uint vid [[vertex_id]],
    uint iid [[instance_id]]
) {
    ReifyVertexGpu v = verts[vid];
    uint slot = visShadowIdx[iid];
    float4x4 model = ae_mat3x4_to_mat4(sceneXforms[slot]);
    CsmOut out;
    out.position = ubo.csm_vp[cascade] * (model * float4(v.pos_u.xyz, 1.0f));
    return out;
}

struct CsmAlphaOut {
    float4 position  [[position]];
    float2 uv;
    uint   mat_idx   [[flat]];
    float4 inst_tint [[flat]];
};

vertex CsmAlphaOut t1_c11_csm_alphamask_vert(
    device const ReifyVertexGpu*       verts        [[buffer(0)]],
    constant T1FrameUbo&               ubo          [[buffer(1)]],
    device const AeMat3x4Gpu*          sceneXforms  [[buffer(2)]],
    device const uint*                 visShadowIdx [[buffer(3)]],
    constant uint&                     cascade      [[buffer(4)]],
    device const AeGpuInstanceMetaGpu* sceneMetas   [[buffer(5)]],
    uint vid [[vertex_id]],
    uint iid [[instance_id]]
) {
    ReifyVertexGpu v = verts[vid];
    uint slot = visShadowIdx[iid];
    float4x4 model = ae_mat3x4_to_mat4(sceneXforms[slot]);
    AeGpuInstanceMetaGpu meta = sceneMetas[slot];
    CsmAlphaOut out;
    out.position  = ubo.csm_vp[cascade] * (model * float4(v.pos_u.xyz, 1.0f));
    out.uv        = float2(v.pos_u.w, v.norm_v.w);
    out.mat_idx   = (meta.material_override != T1_INVALID_INDEX) ? meta.material_override : v.material_index;
    out.inst_tint = ae_unpack_tint(meta.tint_rg_f16, meta.tint_ba_f16);
    return out;
}

fragment void t1_c11_csm_alphamask_frag(
    CsmAlphaOut                     in           [[stage_in]],
    device const T1PbrMaterial*     materials    [[buffer(2)]],
    device const T1BindlessTexSlot* uBindlessTex [[buffer(4)]]
) {
    T1PbrMaterial mat = materials[in.mat_idx];
    if ((mat.flags & T1_MAT_FLAG_ALPHA_MASK) != 0u || mat.blend_mode == 1u) {
        constexpr sampler mat_samp(mag_filter::linear, min_filter::linear, address::repeat);
        float a = mat.base_color_factor.a * in.inst_tint.a;
        if (mat.tex_indices.x != T1_INVALID_INDEX && mat.tex_indices.x < T1_MAX_TEXTURES) {
            a *= uBindlessTex[mat.tex_indices.x].tex.sample(mat_samp, in.uv).a;
        }
        if (a < mat.emissive_alpha.a) discard_fragment();
    }
}

struct LocalShadowOut {
    float4 position  [[position]];
    float  clip_dist [[clip_distance]] [4];
};

vertex LocalShadowOut t1_c11_local_shadow_vert(
    device const ReifyVertexGpu*        verts            [[buffer(0)]],
    device const AeMat3x4Gpu*           sceneXforms      [[buffer(1)]],
    device const T1LocalShadowTableGpu* lsTbl            [[buffer(2)]],
    device const uint*                  localShadowPairs [[buffer(3)]],
    uint vid [[vertex_id]],
    uint iid [[instance_id]]
) {
    ReifyVertexGpu v = verts[vid];
    uint pair     = localShadowPairs[iid];
    uint view_idx = min(pair >> 24u, T1_LOCAL_SHADOW_MAX_VIEWS - 1u);
    uint slot     = pair & 0x00FFFFFFu;

    float4x4 model = ae_mat3x4_to_mat4(sceneXforms[slot]);
    float4 wp = model * float4(v.pos_u.xyz, 1.0f);

    T1LocalShadowViewGpu sv = lsTbl->views[view_idx];
    float4 clip = sv.view_proj * wp;

    LocalShadowOut out;
    out.clip_dist[0] = clip.w + clip.x;
    out.clip_dist[1] = clip.w - clip.x;
    out.clip_dist[2] = clip.w + clip.y;
    out.clip_dist[3] = clip.w - clip.y;
    out.position = float4(
        clip.x * sv.ndc_scale_bias.x + clip.w * sv.ndc_scale_bias.z,
        clip.y * sv.ndc_scale_bias.y + clip.w * sv.ndc_scale_bias.w,
        clip.z,
        clip.w);
    return out;
}

struct LocalShadowAlphaOut {
    float4 position  [[position]];
    float  clip_dist [[clip_distance]] [4];
    float2 uv;
    uint   mat_idx   [[flat]];
    float4 inst_tint [[flat]];
};

vertex LocalShadowAlphaOut t1_c11_local_shadow_alphamask_vert(
    device const ReifyVertexGpu*        verts            [[buffer(0)]],
    device const AeMat3x4Gpu*           sceneXforms      [[buffer(1)]],
    device const T1LocalShadowTableGpu* lsTbl            [[buffer(2)]],
    device const uint*                  localShadowPairs [[buffer(3)]],
    device const AeGpuInstanceMetaGpu*  sceneMetas       [[buffer(4)]],
    uint vid [[vertex_id]],
    uint iid [[instance_id]]
) {
    ReifyVertexGpu v = verts[vid];
    uint pair     = localShadowPairs[iid];
    uint view_idx = min(pair >> 24u, T1_LOCAL_SHADOW_MAX_VIEWS - 1u);
    uint slot     = pair & 0x00FFFFFFu;

    float4x4 model = ae_mat3x4_to_mat4(sceneXforms[slot]);
    AeGpuInstanceMetaGpu meta = sceneMetas[slot];
    float4 wp = model * float4(v.pos_u.xyz, 1.0f);

    T1LocalShadowViewGpu sv = lsTbl->views[view_idx];
    float4 clip = sv.view_proj * wp;

    LocalShadowAlphaOut out;
    out.clip_dist[0] = clip.w + clip.x;
    out.clip_dist[1] = clip.w - clip.x;
    out.clip_dist[2] = clip.w + clip.y;
    out.clip_dist[3] = clip.w - clip.y;
    out.position = float4(
        clip.x * sv.ndc_scale_bias.x + clip.w * sv.ndc_scale_bias.z,
        clip.y * sv.ndc_scale_bias.y + clip.w * sv.ndc_scale_bias.w,
        clip.z,
        clip.w);
    out.uv        = float2(v.pos_u.w, v.norm_v.w);
    out.mat_idx   = (meta.material_override != T1_INVALID_INDEX) ? meta.material_override : v.material_index;
    out.inst_tint = ae_unpack_tint(meta.tint_rg_f16, meta.tint_ba_f16);
    return out;
}

struct LocalShadowAlphaFragIn {
    float2 uv;
    uint   mat_idx   [[flat]];
    float4 inst_tint [[flat]];
};

fragment void t1_c11_local_shadow_alphamask_frag(
    LocalShadowAlphaFragIn          in           [[stage_in]],
    device const T1PbrMaterial*     materials    [[buffer(2)]],
    device const T1BindlessTexSlot* uBindlessTex [[buffer(4)]]
) {
    T1PbrMaterial mat = materials[in.mat_idx];
    if ((mat.flags & T1_MAT_FLAG_ALPHA_MASK) != 0u || mat.blend_mode == 1u) {
        constexpr sampler mat_samp(mag_filter::linear, min_filter::linear, address::repeat);
        float a = mat.base_color_factor.a * in.inst_tint.a;
        if (mat.tex_indices.x != T1_INVALID_INDEX && mat.tex_indices.x < T1_MAX_TEXTURES) {
            a *= uBindlessTex[mat.tex_indices.x].tex.sample(mat_samp, in.uv).a;
        }
        if (a < mat.emissive_alpha.a) discard_fragment();
    }
}

struct T1C11RasterOut {
    float4 position        [[position]];
    float3 world_pos;
    float3 world_nrm;
    float4 world_tan;
    float2 uv;
    float3 scale_ao;
    float3 local_pos;
    float3 local_nrm;
    float4 curr_unjit_clip;
    float4 prev_unjit_clip;
    uint   mat_idx         [[flat]];
    uint   object_id       [[flat]];
    uint   draw_idx        [[flat]];
    uint   inst_flags      [[flat]];
    float4 inst_tint       [[flat]];
};

vertex T1C11RasterOut t1_c11_raster_vert(
    device const ReifyVertexGpu*       verts           [[buffer(0)]],
    constant T1FrameUbo&               ubo             [[buffer(1)]],
    device const AeMat3x4Gpu*          sceneXforms     [[buffer(2)]],
    device const AeGpuInstanceMetaGpu* sceneMetas      [[buffer(3)]],
    device const uint*                 visMainIdx      [[buffer(4)]],
    device const AeMat3x4Gpu*          scenePrevXforms [[buffer(5)]],
    device const float4*               unifiedPrevPos  [[buffer(6)]],
    device const AeGpuMeshDescGpu*     meshTable       [[buffer(7)]],
    constant T1TaaUbo&                 taa             [[buffer(8)]],
    uint vid [[vertex_id]],
    uint iid [[instance_id]]
) {
    ReifyVertexGpu v = verts[vid];
    uint slot = visMainIdx[iid];
    float4x4 model = ae_mat3x4_to_mat4(sceneXforms[slot]);
    AeGpuInstanceMetaGpu meta = sceneMetas[slot];

    float4 wp = model * float4(v.pos_u.xyz, 1.0f);
    float4 curr_unjit = float4(0.0f);
    float4 prev_unjit = float4(0.0f);
    if (taa.params.y > 0.5f) {
        float4x4 prev_model = ae_mat3x4_to_mat4(scenePrevXforms[slot]);
        float3 prev_local = (meshTable[meta.mesh_id].is_skinned != 0u) ? unifiedPrevPos[vid].xyz : v.pos_u.xyz;
        float4 prev_wp = prev_model * float4(prev_local, 1.0f);
        curr_unjit = taa.curr_unjit_vp * wp;
        prev_unjit = taa.prev_unjit_vp * prev_wp;
    }

    float3x3 m3   = float3x3(model[0].xyz, model[1].xyz, model[2].xyz);
    float3x3 nmat = t1_normal_mat3(m3);
    float3 wn = nmat * v.norm_v.xyz;
    float nl = length(wn);
    wn = (nl > 1e-6f) ? (wn / nl) : float3(0.0f, 1.0f, 0.0f);
    float3 wt = m3 * v.tangent.xyz;
    float tl = length(wt);
    wt = (tl > 1e-6f) ? (wt / tl) : float3(1.0f, 0.0f, 0.0f);

    T1C11RasterOut out;
    out.position        = ubo.view_proj * wp;
    out.world_pos       = wp.xyz;
    out.world_nrm       = wn;
    out.world_tan       = float4(wt, v.tangent.w);
    out.uv              = float2(v.pos_u.w, v.norm_v.w);
    out.scale_ao        = float3(v.rough_scale, v.metal_scale, v.ao);
    out.local_pos       = v.pos_u.xyz;
    out.local_nrm       = v.norm_v.xyz;
    out.curr_unjit_clip = curr_unjit;
    out.prev_unjit_clip = prev_unjit;
    out.mat_idx         = (meta.material_override != T1_INVALID_INDEX) ? meta.material_override : v.material_index;
    out.object_id       = meta.object_id;
    out.draw_idx        = slot;
    out.inst_flags      = meta.flags;
    out.inst_tint       = ae_unpack_tint(meta.tint_rg_f16, meta.tint_ba_f16);
    return out;
}

struct T1C11GbufOut {
    float4 albedo_metal [[color(0)]];
    float4 normal_rough [[color(1)]];
    float4 emissive_ao  [[color(2)]];
    uint   object_id    [[color(3)]];
    float  depth_copy   [[color(4)]];
    uint   octn_flags   [[color(6)]];
    float2 motion_uv    [[color(7)]];
};

constant bool kC11AlphaMask        [[function_constant(0)]];
constant bool kC11FilterCustomSlot [[function_constant(1)]];
constant bool kC11HasDoubleSided   [[function_constant(3)]];
constant bool kC11HasSurfProgram   [[function_constant(4)]];
constant bool kC11HasMicroDetail   [[function_constant(6)]];
constant bool kC11InspectMode      [[function_constant(7)]];

fragment T1C11GbufOut t1_c11_raster_frag(
    T1C11RasterOut                    in                   [[stage_in]],
    bool                              front_facing         [[front_facing]],
    device const T1PbrMaterial*       materials            [[buffer(2)]],
    constant uint&                    activeCustomSlotMask [[buffer(3), function_constant(kC11FilterCustomSlot)]],
    device const T1BindlessTexSlot*   uBindlessTex         [[buffer(4)]],
    device const AeSurfProgram256Gpu* surfPrograms         [[buffer(5), function_constant(kC11HasSurfProgram)]]
) {
    constexpr sampler mat_samp(mag_filter::linear, min_filter::linear, address::repeat);
    T1PbrMaterial mat = materials[in.mat_idx];
    if (kC11FilterCustomSlot) {
        uint cslot = mat.custom_shader_slot;
        if (cslot >= 1u && cslot <= 16u && ((activeCustomSlotMask & (1u << cslot)) != 0u)) {
            discard_fragment();
        }
    }
    const bool is_double_sided = kC11HasDoubleSided && ((mat.flags & T1_MAT_FLAG_DOUBLE_SIDED) != 0u);
    if (kC11HasDoubleSided && !front_facing && !is_double_sided) {
        discard_fragment();
    }

    float4 baseSample = float4(1.0f);
    if (mat.tex_indices.x != T1_INVALID_INDEX && mat.tex_indices.x < T1_MAX_TEXTURES) {
        float4 s = uBindlessTex[mat.tex_indices.x].tex.sample(mat_samp, in.uv);
        baseSample = float4(t1_srgb_to_linear(s.rgb), s.a);
    }
    float4 rgba = baseSample * mat.base_color_factor * in.inst_tint;
    const bool is_alpha_mask = (mat.blend_mode == 1u) || ((mat.flags & T1_MAT_FLAG_ALPHA_MASK) != 0u);
    if (kC11AlphaMask && is_alpha_mask && rgba.a < mat.emissive_alpha.a) discard_fragment();

    float3 N = normalize(in.world_nrm);
    float3 localN = normalize(in.local_nrm);
    if (!front_facing && is_double_sided) {
        N = -N;
        localN = -localN;
    }
    const bool has_normal_tex = (mat.tex_indices.y != T1_INVALID_INDEX && mat.tex_indices.y < T1_MAX_TEXTURES);
    if (has_normal_tex) {
        float3 T_raw = in.world_tan.xyz - N * dot(in.world_tan.xyz, N);
        float tl = length(T_raw);
        float3 T = (tl > 1e-5f) ? (T_raw / tl) : normalize(cross(abs(N.y) < 0.9f ? float3(0, 1, 0) : float3(1, 0, 0), N));
        float3 B = cross(N, T) * (in.world_tan.w < 0.0f ? -1.0f : 1.0f);
        float3 nTS = uBindlessTex[mat.tex_indices.y].tex.sample(mat_samp, in.uv).rgb * 2.0f - 1.0f;
        nTS.xy *= mat.pbr_factors.z; nTS.z = max(nTS.z, 0.1f);
        N = normalize(T * nTS.x + B * nTS.y + N * nTS.z);
    }

    bool useGeoAttrs = (mat.flags & (T1_MAT_FLAG_SURF_PROGRAM | T1_MAT_FLAG_GEO_VERTEX_ATTRS)) != 0u;
    float roughScale = useGeoAttrs ? 1.0f : in.scale_ao.x;
    float metalScale = useGeoAttrs ? 1.0f : in.scale_ao.y;
    float ao         = clamp(in.scale_ao.z, 0.05f, 1.0f);
    float rough      = clamp(mat.pbr_factors.y * roughScale, 0.04f, 0.98f);
    float metal      = clamp(mat.pbr_factors.x * metalScale, 0.0f, 1.0f);
    float clearcoat  = clamp(mat.clearcoat, 0.0f, 1.0f);
    float sss        = 0.0f;
    float sheen      = 0.0f;

    if (mat.tex_indices.z != T1_INVALID_INDEX && mat.tex_indices.z < T1_MAX_TEXTURES) {
        float3 orm = uBindlessTex[mat.tex_indices.z].tex.sample(mat_samp, in.uv).rgb;
        ao    = clamp(mix(1.0f, orm.r, mat.pbr_factors.w) * in.scale_ao.z, 0.05f, 1.0f);
        rough = clamp(orm.g * mat.pbr_factors.y * roughScale, 0.04f, 0.98f);
        metal = clamp(orm.b * mat.pbr_factors.x * metalScale, 0.0f, 1.0f);
    }
    float3 albedo = rgba.rgb;
    float3 emissive = mat.emissive_alpha.rgb;
    if (mat.tex_indices.w != T1_INVALID_INDEX && mat.tex_indices.w < T1_MAX_TEXTURES) {
        emissive *= t1_srgb_to_linear(uBindlessTex[mat.tex_indices.w].tex.sample(mat_samp, in.uv).rgb);
    }

    float bumpHeight   = 0.0f;
    float bumpStrength = 0.0f;
    if (kC11HasSurfProgram && (mat.flags & T1_MAT_FLAG_SURF_PROGRAM) != 0u) {
        float geoCurv  = in.scale_ao.x;
        float geoThick = clamp(in.scale_ao.y, 0.0f, 1.0f);
        float geoAo    = clamp(in.scale_ao.z, 0.05f, 1.0f);
        AeSurfOutGpu sv = ae_eval_surf_program_idx(
            surfPrograms, in.mat_idx,
            in.local_pos, localN, in.world_pos, N,
            geoCurv, geoAo, geoThick);
        albedo       = sv.albedo * in.inst_tint.rgb;
        rough        = clamp(sv.roughness, 0.04f, 0.98f);
        metal        = clamp(sv.metallic, 0.0f, 1.0f);
        clearcoat    = clamp(max(clearcoat, sv.clearcoat), 0.0f, 1.0f);
        sss          = clamp(sv.sss_strength, 0.0f, 1.0f);
        sheen        = clamp(sv.sheen, 0.0f, 1.0f);
        emissive    += sv.emissive;
        bumpHeight   = sv.height * sv.height_scale;
        bumpStrength = sv.normal_strength;
    } else if (kC11HasMicroDetail && (mat.flags & T1_MAT_FLAG_MICRO_DETAIL) != 0u && mat.detail_strength > 0.001f) {
        float sc = max(mat.detail_scale, 0.1f);
        float d  = ae_micro_detail_height(in.local_pos, sc) * mat.detail_strength;
        albedo       = max(albedo * (1.0f + d * 0.45f), float3(0.005f));
        rough        = clamp(rough + d * 0.18f, 0.04f, 0.98f);
        bumpHeight   = d * 0.025f;
        bumpStrength = 1.0f;
    }

    // Uniform-control-flow Mikkelsen surface-gradient bump mapping
    if (kC11HasSurfProgram || kC11HasMicroDetail) {
        float3 dPosX = dfdx(in.world_pos);
        float3 dPosY = dfdy(in.world_pos);
        float  dHx   = dfdx(bumpHeight);
        float  dHy   = dfdy(bumpHeight);
        if (bumpStrength > 1e-4f) {
            float3 r1 = cross(dPosY, N);
            float3 r2 = cross(N, dPosX);
            float det = dot(dPosX, r1);
            if (abs(det) > 1e-10f) {
                float3 surfGrad = (r1 * dHx + r2 * dHy) / det;
                surfGrad -= N * dot(surfGrad, N);
                float gLen = length(surfGrad);
                if (gLen > 3.5f) surfGrad *= (3.5f / gLen);
                N = normalize(N - bumpStrength * surfGrad);
            }
        }
    }

    float2 motion_uv = float2(0.0f);
    if (in.curr_unjit_clip.w > 1e-5f && in.prev_unjit_clip.w > 1e-5f) {
        float2 cndc = in.curr_unjit_clip.xy / in.curr_unjit_clip.w;
        float2 pndc = in.prev_unjit_clip.xy / in.prev_unjit_clip.w;
        float2 cuv  = float2(cndc.x * 0.5f + 0.5f, 0.5f - cndc.y * 0.5f);
        float2 puv  = float2(pndc.x * 0.5f + 0.5f, 0.5f - pndc.y * 0.5f);
        motion_uv   = puv - cuv;
    }

    const bool cast_sh    = ((in.inst_flags & T1_INST_FLAG_CAST_SHADOW) != 0u);
    const bool recv_sh    = t1_inst_receives_shadow(in.inst_flags);
    const bool is_terrain = ((in.inst_flags & T1_INST_FLAG_IS_TERRAIN) != 0u);

    const uint fl8 = (cast_sh ? 1u : 0u) | (recv_sh ? 2u : 0u) | (is_terrain ? 4u : 0u);
    T1C11GbufOut out;
    out.albedo_metal = float4(albedo, metal);
    out.normal_rough = float4(N, rough);
    out.emissive_ao  = float4(emissive, t1_pack_emissive_ao_aux_ex(ao, clearcoat, sss, sheen, cast_sh, recv_sh, is_terrain, false));
    out.object_id    = kC11InspectMode ? ((in.draw_idx + 1u) & 0x7FFFFFFFu) : in.object_id;
    out.depth_copy   = in.position.z;
    out.octn_flags   = t1_pack_octn_flags(N, fl8);
    out.motion_uv    = motion_uv;
    return out;
}

struct T1C11ShadeOut {
    float  shadow_mask [[color(4)]];
    float4 color_out   [[color(5)]];
};

constant bool kC11OutputLinearHdr [[function_constant(2)]];
constant bool kC11HasAuxBrdf      [[function_constant(5)]];

fragment T1C11ShadeOut t1_c11_shade_frag(
    FullscreenOut                       in                [[stage_in]],
    float4                              am                [[color(0)]],
    float4                              nr                [[color(1)]],
    float4                              ea                [[color(2)]],
    uint                                raw_id            [[color(3)]],
    float                               depth             [[color(4)]],
    constant T1FrameUbo&                ubo               [[buffer(0)]],
    device const T1LightGpu*            lights            [[buffer(1)]],
    device T1DiagStatsGpu*              diag              [[buffer(2)]],
    device const ClusterGridGpu*        cgrid             [[buffer(3)]],
    device const T1LocalShadowTableGpu* lsTbl             [[buffer(4)]],
    texture2d_array<float>              uCsmDepth         [[texture(0)]],
    depth2d<float>                      uLocalShadowAtlas [[texture(1)]]
) {
    int2 px = int2(in.position.xy), dims = int2(ubo.dims_counts.xy);
    float2 uv = (float2(px) + 0.5f) / float2(dims);

    // Record any cluster light-list overflow into diag->overflow_count once per frame
    if (px.x == 0 && px.y == 0 && cgrid->cluster_dims.w != 0u) {
        uint ovf = 0u;
        for (uint c = 0u; c < T1_CLUSTER_COUNT; ++c) {
            if ((cgrid->cluster_counts[c] & 0x80000000u) != 0u) ++ovf;
        }
        if (ovf > 0u) atomic_fetch_add_explicit(&diag->overflow_count, ovf, memory_order_relaxed);
    }

    const bool is_ortho   = (ubo.proj[3][3] > 0.5f);
    const uint shade_mode = uint(max(ubo.ambient_ground.w, 0.0f) + 0.5f);
    uint eff_mode = shade_mode;
    if (shade_mode == 3u) {
        eff_mode = (px.x < (dims.x / 2)) ? 2u : 1u;
    }

    T1C11ShadeOut out;
    if (raw_id == 0u || depth <= 1e-7f) {
        if (eff_mode == 2u) {
            out.color_out = float4(0.0f, 0.0f, 0.0f, 1.0f);
        } else if (eff_mode == 1u) {
            float3 bg = kC11OutputLinearHdr ? t1_srgb_to_linear(float3(0.11f, 0.12f, 0.135f)) : float3(0.11f, 0.12f, 0.135f);
            out.color_out = float4(bg, 1.0f);
        } else {
            float3 dir;
            if (is_ortho) {
                float3 near_wp = reconstruct_world_pos(uv, 1.0f, ubo);
                float3 far_wp  = reconstruct_world_pos(uv, 0.0f, ubo);
                dir = normalize(far_wp - near_wp);
            } else {
                float3 far_wp = reconstruct_world_pos(uv, 0.0001f, ubo);
                dir = normalize(far_wp - ubo.cam_pos.xyz);
            }
            float3 sky = t1_eval_sky(dir, ubo);
            if (kC11OutputLinearHdr) {
                out.color_out = float4(sky, 1.0f);
            } else {
                float exposure = max(ubo.post_params.x, 0.01f);
                out.color_out  = float4(t1_linear_to_srgb(t1_aces_tonemap(sky * exposure)), 1.0f);
            }
        }
        out.shadow_mask = 1.0f;
        return out;
    }

    if (eff_mode == 2u) {
        out.color_out   = float4(1.0f, 1.0f, 1.0f, 1.0f);
        out.shadow_mask = 1.0f;
        return out;
    }

    float3 albedo = am.rgb; float metal = clamp(am.a, 0.0f, 1.0f);
    float3 N = normalize(nr.xyz); float rough = clamp(nr.a, 0.04f, 0.98f);
    float3 emiss = ea.rgb;
    float ao, clearcoat, sss, sheen;
    bool  cast_sh, recv_sh, is_terrain, is_preshaded;
    t1_unpack_emissive_ao_aux_ex(ea.a, ao, clearcoat, sss, sheen, cast_sh, recv_sh, is_terrain, is_preshaded);
    if (!kC11HasAuxBrdf) {
        clearcoat = 0.0f;
        sss       = 0.0f;
        sheen     = 0.0f;
    }

    float3 wp = reconstruct_world_pos(uv, depth, ubo);
    float3 V;
    float  view_dist;
    if (is_ortho) {
        float3 near_wp = reconstruct_world_pos(uv, 1.0f, ubo);
        float3 far_wp  = reconstruct_world_pos(uv, 0.0f, ubo);
        V         = normalize(near_wp - far_wp);
        view_dist = max(dot(ubo.cam_pos.xyz - wp, V), 0.1f);
    } else {
        float3 to_cam = ubo.cam_pos.xyz - wp;
        view_dist = length(to_cam);
        V = to_cam / max(view_dist, 1e-5f);
    }

    float3 Lsun = normalize(ubo.sun_dir.xyz);
    bool has_sun = (ubo.sun_dir.w > 1e-6f);
    float pcss_rot = 6.2831853f * fract(52.9829189f * fract(dot(float2(px), float2(0.06711056f, 0.00583715f))));
    float sun_thick = 0.0f;
    float csm_vis = (has_sun && recv_sh && (dot(N, Lsun) > 0.0f || sss > 0.01f))
        ? eval_csm_pcss(wp, N, Lsun, view_dist, pcss_rot, ubo, uCsmDepth, sun_thick, is_terrain)
        : ((has_sun && recv_sh) ? 0.0f : 1.0f);

    if (eff_mode == 1u) {
        float3 clay_albedo = float3(0.5f);
        float  clay_rough  = 0.65f;
        float3 key_dir     = normalize(float3(0.55f, 0.72f, 0.42f));
        float3 fill_dir    = normalize(float3(-0.60f, 0.25f, -0.50f));
        float3 clay_hdr    = t1_shade_brdf(N, V, key_dir, clay_albedo, clay_rough, 0.0f, 0.0f) * 2.4f * mix(0.35f, 1.0f, csm_vis);
        clay_hdr          += t1_shade_brdf(N, V, fill_dir, clay_albedo, clay_rough, 0.0f, 0.0f) * 0.55f;
        float hemi_c       = N.y * 0.5f + 0.5f;
        clay_hdr          += clay_albedo * mix(0.14f, 0.34f, hemi_c) * ao;
        if (any(isnan(clay_hdr)) || any(isinf(clay_hdr))) {
            atomic_fetch_add_explicit(&diag->nan_inf_count, 1u, memory_order_relaxed);
            clay_hdr = float3(0.0f);
        }
        out.color_out   = kC11OutputLinearHdr ? float4(clay_hdr, 1.0f)
                                              : float4(t1_linear_to_srgb(t1_aces_tonemap(clay_hdr)), 1.0f);
        out.shadow_mask = csm_vis;
        return out;
    }

    float3 hdr = float3(0.0f);
    float3 direct_sun_hdr = float3(0.0f);
    if (is_preshaded) {
        hdr = emiss;
    } else {
        if (has_sun) {
            direct_sun_hdr = (t1_shade_brdf_sss(N, V, Lsun, albedo, rough, metal, clearcoat, sss) +
                              t1_eval_sheen(N, V, Lsun, albedo, sheen)) *
                             ubo.sun_color.rgb * (ubo.sun_dir.w * csm_vis);
        }
        hdr = direct_sun_hdr;
        float hemi = N.y * 0.5f + 0.5f;
        float3 amb = mix(ubo.ambient_ground.rgb, ubo.ambient_sky.rgb, hemi) * ubo.sun_color.w * ao;
        hdr += albedo * amb * (1.0f - metal);
        if (metal > 0.05f || clearcoat > 0.01f) {
            float3 R = reflect(-V, N);
            float3 envSky = t1_eval_sky(R, ubo);
            float NoV = max(dot(N, V), 1e-4f);
            if (metal > 0.05f) {
                float3 F0 = mix(float3(0.04f), albedo, metal);
                float3 F_env = t1_F_Schlick(NoV, F0) * (1.0f - rough * 0.72f);
                hdr += envSky * F_env * (metal * ao * 0.55f);
            }
            if (clearcoat > 0.01f) {
                float3 Fc = t1_F_Schlick(NoV, float3(0.04f));
                hdr += envSky * Fc * (clearcoat * ao * 0.85f);
            }
        }

        if (cgrid->cluster_dims.w != 0u && ubo.dims_counts.z > 0u) {
            float view_z = -(ubo.view * float4(wp, 1.0f)).z;
            uint cx = min(uint(uv.x * float(T1_CLUSTER_X)), T1_CLUSTER_X - 1u);
            uint cy = min(uint(uv.y * float(T1_CLUSTER_Y)), T1_CLUSTER_Y - 1u);
            float zn = max(cgrid->cluster_z_params.x, 0.05f);
            int cz = clamp(int(floor(log(max(view_z, zn)) * cgrid->cluster_z_params.z + cgrid->cluster_z_params.w)), 0, int(T1_CLUSTER_Z) - 1);
            uint cid = (uint(cz) * T1_CLUSTER_Y + cy) * T1_CLUSTER_X + cx;
            uint lcnt = min(cgrid->cluster_counts[cid] & 0x7FFFFFFFu, T1_CLUSTER_MAX_LIGHTS);
            if (lcnt > 0u) {
                uint base = cid * T1_CLUSTER_MAX_LIGHTS;
                for (uint k = 0u; k < lcnt; ++k) {
                    uint light_idx = cgrid->cluster_indices[base + k];
                    T1LightGpu lg = lights[light_idx];
                    if (lg.light_type == 0u) {
                        float dl = length(lg.dir_range.xyz);
                        float3 Ldir = (dl > 1e-5f) ? (-lg.dir_range.xyz / dl) : float3(0.0f, 1.0f, 0.0f);
                        float3 brdf = kC11HasAuxBrdf
                            ? (t1_shade_brdf_sss(N, V, Ldir, albedo, rough, metal, clearcoat, sss) +
                               t1_eval_sheen(N, V, Ldir, albedo, sheen))
                            : t1_shade_brdf(N, V, Ldir, albedo, rough, metal, 0.0f);
                        hdr += brdf * lg.color_intensity.rgb * lg.color_intensity.w;
                        continue;
                    }
                    T1AreaEval ae = t1_eval_area_light(lg, wp, N, V, rough);
                    if (ae.att <= 1e-6f) continue;
                    if (kC11HasAuxBrdf) {
                        if (ae.ndotl_diff <= 1e-5f && max(dot(N, ae.L_spec), 0.0f) <= 1e-5f && sss <= 0.01f) continue;
                    } else {
                        if (ae.ndotl_diff <= 1e-5f && max(dot(N, ae.L_spec), 0.0f) <= 1e-5f) continue;
                    }
                    float thick_m = 0.0f;
                    float lvis = recv_sh
                        ? eval_local_shadow_pcss(light_idx, wp, N, ae.L, ae.dist_m,
                                                 lg.pos_radius.xyz, ae.source_radius, pcss_rot,
                                                 lsTbl, uLocalShadowAtlas, thick_m)
                        : 1.0f;
                    if (lvis <= 1e-4f && (!kC11HasAuxBrdf || sss <= 0.01f)) continue;
                    float3 abrdf = kC11HasAuxBrdf
                        ? (t1_shade_area_brdf_sss(N, V, ae, albedo, rough, metal, clearcoat, sss) +
                           t1_eval_sheen(N, V, ae.L, albedo, sheen))
                        : t1_shade_area_brdf(N, V, ae, albedo, rough, metal, 0.0f);
                    hdr += abrdf * lg.color_intensity.rgb * (lg.color_intensity.w * ae.att * lvis);
                }
            }
        }
        hdr += emiss;
    }
    float fog = 1.0f - exp(-view_dist * max(ubo.fog_color_density.a, 0.0f));
    hdr = mix(hdr, ubo.fog_color_density.rgb, clamp(fog, 0.0f, 1.0f));
    if (any(isnan(hdr)) || any(isinf(hdr))) {
        atomic_fetch_add_explicit(&diag->nan_inf_count, 1u, memory_order_relaxed);
        hdr = float3(0.0f);
    }
    if (kC11OutputLinearHdr) {
        // When linear-HDR SSCS compute follows, pack direct sun luma fraction in .a (restored to 1.0 by SSCS)
        float alpha_out = 1.0f;
        if (ubo.flags_pad.y != 0u && ubo.post_params.w > 0.001f && has_sun) {
            float3 luma_w = float3(0.2126f, 0.7152f, 0.0722f);
            float sun_l = max(dot(direct_sun_hdr, luma_w), 0.0f);
            float tot_l = max(dot(hdr, luma_w), 1e-6f);
            alpha_out = clamp(sun_l / tot_l, 0.0f, 1.0f);
        }
        out.color_out = float4(hdr, alpha_out);
    } else {
        float exposure = max(ubo.post_params.x, 0.01f);
        out.color_out  = float4(t1_linear_to_srgb(t1_aces_tonemap(hdr * exposure)), 1.0f);
    }
    out.shadow_mask = csm_vis;
    return out;
}

// =========================================================================
// Pass 2B: Forward Translucent Built-In PBR Pass (AlphaBlend & WeightedOit)
// =========================================================================
vertex T1C11RasterOut t1_c11_trans_vert(
    device const ReifyVertexGpu*       verts       [[buffer(0)]],
    constant T1FrameUbo&               ubo         [[buffer(1)]],
    device const AeMat3x4Gpu*          sceneXforms [[buffer(2)]],
    device const AeGpuInstanceMetaGpu* sceneMetas  [[buffer(3)]],
    constant uint&                     slotIndex   [[buffer(4)]],
    uint vid [[vertex_id]]
) {
    ReifyVertexGpu v = verts[vid];
    float4x4 model = ae_mat3x4_to_mat4(sceneXforms[slotIndex]);
    AeGpuInstanceMetaGpu meta = sceneMetas[slotIndex];

    float4 wp = model * float4(v.pos_u.xyz, 1.0f);
    float3x3 m3   = float3x3(model[0].xyz, model[1].xyz, model[2].xyz);
    float3x3 nmat = t1_normal_mat3(m3);
    float3 wn = nmat * v.norm_v.xyz;
    float nl = length(wn);
    wn = (nl > 1e-6f) ? (wn / nl) : float3(0.0f, 1.0f, 0.0f);
    float3 wt = m3 * v.tangent.xyz;
    float tl = length(wt);
    wt = (tl > 1e-6f) ? (wt / tl) : float3(1.0f, 0.0f, 0.0f);

    T1C11RasterOut out;
    out.position        = ubo.view_proj * wp;
    out.world_pos       = wp.xyz;
    out.world_nrm       = wn;
    out.world_tan       = float4(wt, v.tangent.w);
    out.uv              = float2(v.pos_u.w, v.norm_v.w);
    out.scale_ao        = float3(v.rough_scale, v.metal_scale, v.ao);
    out.local_pos       = v.pos_u.xyz;
    out.local_nrm       = v.norm_v.xyz;
    out.curr_unjit_clip = float4(0.0f);
    out.prev_unjit_clip = float4(0.0f);
    out.mat_idx         = (meta.material_override != T1_INVALID_INDEX) ? meta.material_override : v.material_index;
    out.object_id       = meta.object_id;
    out.draw_idx        = slotIndex;
    out.inst_flags      = meta.flags;
    out.inst_tint       = ae_unpack_tint(meta.tint_rg_f16, meta.tint_ba_f16);
    return out;
}

static inline float4 eval_builtin_translucent_hdr(
    T1C11RasterOut                      in,
    bool                                front_facing,
    constant T1FrameUbo&                ubo,
    device const T1LightGpu*            lights,
    device const T1PbrMaterial*         materials,
    device const T1BindlessTexSlot*     uBindlessTex,
    device const ClusterGridGpu*        cgrid,
    device const T1LocalShadowTableGpu* lsTbl,
    device const AeSurfProgram256Gpu*   surfPrograms,
    texture2d_array<float>              uCsmDepth,
    depth2d<float>                      uLocalShadowAtlas
) {
    constexpr sampler mat_samp(mag_filter::linear, min_filter::linear, address::repeat);
    T1PbrMaterial mat = materials[in.mat_idx];
    const bool is_double_sided = ((mat.flags & T1_MAT_FLAG_DOUBLE_SIDED) != 0u);
    if (!front_facing && !is_double_sided) {
        return float4(0.0f);
    }

    float4 baseSample = float4(1.0f);
    if (mat.tex_indices.x != T1_INVALID_INDEX && mat.tex_indices.x < T1_MAX_TEXTURES) {
        float4 s = uBindlessTex[mat.tex_indices.x].tex.sample(mat_samp, in.uv);
        baseSample = float4(t1_srgb_to_linear(s.rgb), s.a);
    }
    float4 rgba = baseSample * mat.base_color_factor * in.inst_tint;
    float alpha = clamp(rgba.a, 0.0f, 1.0f);
    float3 albedo = rgba.rgb;
    float3 N = normalize(in.world_nrm);
    float3 localN = normalize(in.local_nrm);
    if (!front_facing && is_double_sided) {
        N = -N;
        localN = -localN;
    }

    if (mat.tex_indices.y != T1_INVALID_INDEX && mat.tex_indices.y < T1_MAX_TEXTURES) {
        float3 T_raw = in.world_tan.xyz - N * dot(in.world_tan.xyz, N);
        float tl = length(T_raw);
        float3 T = (tl > 1e-5f) ? (T_raw / tl) : normalize(cross(abs(N.y) < 0.9f ? float3(0, 1, 0) : float3(1, 0, 0), N));
        float3 B = cross(N, T) * (in.world_tan.w < 0.0f ? -1.0f : 1.0f);
        float3 nTS = uBindlessTex[mat.tex_indices.y].tex.sample(mat_samp, in.uv).rgb * 2.0f - 1.0f;
        nTS.xy *= mat.pbr_factors.z; nTS.z = max(nTS.z, 0.1f);
        N = normalize(T * nTS.x + B * nTS.y + N * nTS.z);
    }

    bool useGeoAttrs = (mat.flags & (T1_MAT_FLAG_SURF_PROGRAM | T1_MAT_FLAG_GEO_VERTEX_ATTRS)) != 0u;
    float roughScale = useGeoAttrs ? 1.0f : in.scale_ao.x;
    float metalScale = useGeoAttrs ? 1.0f : in.scale_ao.y;
    float ao         = clamp(in.scale_ao.z, 0.05f, 1.0f);
    float rough      = clamp(mat.pbr_factors.y * roughScale, 0.04f, 0.98f);
    float metal      = clamp(mat.pbr_factors.x * metalScale, 0.0f, 1.0f);
    float clearcoat  = clamp(mat.clearcoat, 0.0f, 1.0f);
    float sss        = 0.0f;
    float sheen      = 0.0f;

    if (mat.tex_indices.z != T1_INVALID_INDEX && mat.tex_indices.z < T1_MAX_TEXTURES) {
        float3 orm = uBindlessTex[mat.tex_indices.z].tex.sample(mat_samp, in.uv).rgb;
        ao    = clamp(mix(1.0f, orm.r, mat.pbr_factors.w) * in.scale_ao.z, 0.05f, 1.0f);
        rough = clamp(orm.g * mat.pbr_factors.y * roughScale, 0.04f, 0.98f);
        metal = clamp(orm.b * mat.pbr_factors.x * metalScale, 0.0f, 1.0f);
    }

    float3 emiss = mat.emissive_alpha.rgb;
    if (mat.tex_indices.w != T1_INVALID_INDEX && mat.tex_indices.w < T1_MAX_TEXTURES) {
        emiss *= t1_srgb_to_linear(uBindlessTex[mat.tex_indices.w].tex.sample(mat_samp, in.uv).rgb);
    }

    if ((mat.flags & T1_MAT_FLAG_SURF_PROGRAM) != 0u) {
        AeSurfOutGpu sv = ae_eval_surf_program_idx(
            surfPrograms, in.mat_idx,
            in.local_pos, localN, in.world_pos, N,
            in.scale_ao.x, clamp(in.scale_ao.z, 0.05f, 1.0f), clamp(in.scale_ao.y, 0.0f, 1.0f));
        albedo    = sv.albedo * in.inst_tint.rgb;
        rough     = clamp(sv.roughness, 0.04f, 0.98f);
        metal     = clamp(sv.metallic, 0.0f, 1.0f);
        clearcoat = clamp(max(clearcoat, sv.clearcoat), 0.0f, 1.0f);
        sss       = clamp(sv.sss_strength, 0.0f, 1.0f);
        sheen     = clamp(sv.sheen, 0.0f, 1.0f);
        emiss    += sv.emissive;
    }

    int2 px = int2(in.position.xy);
    int2 dims = int2(max(ubo.dims_counts.xy, uint2(1u)));
    float2 uv = (float2(px) + 0.5f) / float2(dims);
    float3 to_cam = ubo.cam_pos.xyz - in.world_pos;
    float view_dist = length(to_cam);
    float3 V = to_cam / max(view_dist, 1e-5f);
    const bool recv_sh    = t1_inst_receives_shadow(in.inst_flags);
    const bool is_terrain = ((in.inst_flags & T1_INST_FLAG_IS_TERRAIN) != 0u);
    float3 Lsun = normalize(ubo.sun_dir.xyz);
    bool has_sun = (ubo.sun_dir.w > 1e-6f);
    float pcss_rot = 6.2831853f * fract(52.9829189f * fract(dot(float2(px), float2(0.06711056f, 0.00583715f))));
    float sun_thick = 0.0f;
    float csm_vis = (has_sun && recv_sh && (dot(N, Lsun) > 0.0f || sss > 0.01f))
        ? eval_csm_pcss(in.world_pos, N, Lsun, view_dist, pcss_rot, ubo, uCsmDepth, sun_thick, is_terrain)
        : ((has_sun && recv_sh) ? 0.0f : 1.0f);

    float3 hdr = has_sun ? ((t1_shade_brdf_sss(N, V, Lsun, albedo, rough, metal, clearcoat, sss) +
                             t1_eval_sheen(N, V, Lsun, albedo, sheen)) *
                            ubo.sun_color.rgb * (ubo.sun_dir.w * csm_vis)) : float3(0.0f);
    float hemi = N.y * 0.5f + 0.5f;
    float3 amb = mix(ubo.ambient_ground.rgb, ubo.ambient_sky.rgb, hemi) * ubo.sun_color.w * ao;
    hdr += albedo * amb * (1.0f - metal);

    if (cgrid->cluster_dims.w != 0u && ubo.dims_counts.z > 0u) {
        float view_z = -(ubo.view * float4(in.world_pos, 1.0f)).z;
        uint cx = min(uint(uv.x * float(T1_CLUSTER_X)), T1_CLUSTER_X - 1u);
        uint cy = min(uint(uv.y * float(T1_CLUSTER_Y)), T1_CLUSTER_Y - 1u);
        float zn = max(cgrid->cluster_z_params.x, 0.05f);
        int cz = clamp(int(floor(log(max(view_z, zn)) * cgrid->cluster_z_params.z + cgrid->cluster_z_params.w)), 0, int(T1_CLUSTER_Z) - 1);
        uint cid = (uint(cz) * T1_CLUSTER_Y + cy) * T1_CLUSTER_X + cx;
        uint lcnt = min(cgrid->cluster_counts[cid] & 0x7FFFFFFFu, T1_CLUSTER_MAX_LIGHTS);
        uint base = cid * T1_CLUSTER_MAX_LIGHTS;
        for (uint k = 0u; k < lcnt; ++k) {
            uint li = cgrid->cluster_indices[base + k];
            T1LightGpu lg = lights[li];
            if (lg.light_type == 0u) {
                float dl = length(lg.dir_range.xyz);
                float3 Ldir = (dl > 1e-5f) ? (-lg.dir_range.xyz / dl) : float3(0.0f, 1.0f, 0.0f);
                hdr += (t1_shade_brdf_sss(N, V, Ldir, albedo, rough, metal, clearcoat, sss) +
                        t1_eval_sheen(N, V, Ldir, albedo, sheen)) *
                       lg.color_intensity.rgb * lg.color_intensity.w;
                continue;
            }
            T1AreaEval ae = t1_eval_area_light(lg, in.world_pos, N, V, rough);
            if (ae.att <= 1e-6f) continue;
            if (ae.ndotl_diff <= 1e-5f && max(dot(N, ae.L_spec), 0.0f) <= 1e-5f && sss <= 0.01f) continue;
            float thick_m = 0.0f;
            float lvis = recv_sh
                ? eval_local_shadow_pcss(li, in.world_pos, N, ae.L, ae.dist_m,
                                         lg.pos_radius.xyz, ae.source_radius, pcss_rot,
                                         lsTbl, uLocalShadowAtlas, thick_m)
                : 1.0f;
            if (lvis <= 1e-4f && sss <= 0.01f) continue;
            hdr += (t1_shade_area_brdf_sss(N, V, ae, albedo, rough, metal, clearcoat, sss) +
                    t1_eval_sheen(N, V, ae.L, albedo, sheen)) *
                   lg.color_intensity.rgb * (lg.color_intensity.w * ae.att * lvis);
        }
    }
    hdr += emiss;
    float fog = 1.0f - exp(-view_dist * max(ubo.fog_color_density.a, 0.0f));
    hdr = mix(hdr, ubo.fog_color_density.rgb, clamp(fog, 0.0f, 1.0f));
    return float4(max(hdr, float3(0.0f)), alpha);
}

fragment float4 t1_c11_trans_alpha_frag(
    T1C11RasterOut                      in                [[stage_in]],
    bool                                front_facing      [[front_facing]],
    constant T1FrameUbo&                ubo               [[buffer(0)]],
    device const T1LightGpu*            lights            [[buffer(1)]],
    device const T1PbrMaterial*         materials         [[buffer(2)]],
    device const T1BindlessTexSlot*     uBindlessTex      [[buffer(4)]],
    device const ClusterGridGpu*        cgrid             [[buffer(5)]],
    device const T1LocalShadowTableGpu* lsTbl             [[buffer(6)]],
    device const AeSurfProgram256Gpu*   surfPrograms      [[buffer(7)]],
    texture2d_array<float>              uCsmDepth         [[texture(0)]],
    depth2d<float>                      uLocalShadowAtlas [[texture(1)]]
) {
    float4 c = eval_builtin_translucent_hdr(in, front_facing, ubo, lights, materials,
                                            uBindlessTex, cgrid, lsTbl, surfPrograms, uCsmDepth, uLocalShadowAtlas);
    if (c.a <= 1e-4f) discard_fragment();
    return c;
}

struct T1WboitOut {
    float4 accum  [[color(0)]];
    float4 reveal [[color(1)]];
};

static inline float t1_wboit_weight(float alpha, float view_z) {
    float d = clamp(view_z / 50.0f, 0.0f, 0.99f);
    float w = alpha * max(1e-2f, 3e3f * pow(1.0f - d, 3.0f));
    return clamp(w, 1e-2f, 3e3f);
}

fragment T1WboitOut t1_c11_trans_wboit_frag(
    T1C11RasterOut                      in                [[stage_in]],
    bool                                front_facing      [[front_facing]],
    constant T1FrameUbo&                ubo               [[buffer(0)]],
    device const T1LightGpu*            lights            [[buffer(1)]],
    device const T1PbrMaterial*         materials         [[buffer(2)]],
    device const T1BindlessTexSlot*     uBindlessTex      [[buffer(4)]],
    device const ClusterGridGpu*        cgrid             [[buffer(5)]],
    device const T1LocalShadowTableGpu* lsTbl             [[buffer(6)]],
    device const AeSurfProgram256Gpu*   surfPrograms      [[buffer(7)]],
    texture2d_array<float>              uCsmDepth         [[texture(0)]],
    depth2d<float>                      uLocalShadowAtlas [[texture(1)]]
) {
    float4 c = eval_builtin_translucent_hdr(in, front_facing, ubo, lights, materials,
                                            uBindlessTex, cgrid, lsTbl, surfPrograms, uCsmDepth, uLocalShadowAtlas);
    if (c.a <= 1e-4f) discard_fragment();
    float view_z = max(-(ubo.view * float4(in.world_pos, 1.0f)).z, 0.05f);
    float w = t1_wboit_weight(c.a, view_z);
    T1WboitOut out;
    out.accum  = float4(c.rgb * c.a * w, c.a * w);
    out.reveal = float4(c.a, 0.0f, 0.0f, 0.0f);
    return out;
}

fragment float4 t1_c11_wboit_resolve_frag(
    FullscreenOut    in      [[stage_in]],
    texture2d<float> uAccum  [[texture(0)]],
    texture2d<float> uReveal [[texture(1)]]
) {
    uint2 px = uint2(in.position.xy);
    float reveal = uReveal.read(px).r;
    if (reveal >= 0.9999f) discard_fragment();
    float4 accum = uAccum.read(px);
    float3 avg = accum.rgb / max(accum.a, 1e-5f);
    return float4(max(avg, float3(0.0f)), clamp(reveal, 0.0f, 1.0f));
}

// =========================================================================
// Pass 3: HDR -> LDR ACES Tonemap, FXAA 3.11, TAA Resolve & Linear-HDR SSCS
// =========================================================================
fragment float4 t1_c11_hdr_tonemap_frag(
    FullscreenOut        in      [[stage_in]],
    constant T1FrameUbo& ubo     [[buffer(0)]],
    texture2d<float>     uHdr    [[texture(0)]]
) {
    uint2 px = uint2(in.position.xy);
    float3 hdr = max(uHdr.read(px).rgb, float3(0.0f));
    uint shade_mode = uint(max(ubo.ambient_ground.w, 0.0f) + 0.5f);
    if (shade_mode == 2u || (shade_mode == 3u && px.x < (ubo.dims_counts.x / 2u))) {
        return float4(clamp(hdr, float3(0.0f), float3(1.0f)), 1.0f);
    }
    float exposure = max(ubo.post_params.x, 0.01f);
    return float4(t1_linear_to_srgb(t1_aces_tonemap(hdr * exposure)), 1.0f);
}

static inline float t1_fxaa_luma(float3 rgb) {
    return dot(rgb, float3(0.299f, 0.587f, 0.114f));
}

fragment float4 t1_c11_fxaa_frag(
    FullscreenOut        in     [[stage_in]],
    constant T1FrameUbo& ubo    [[buffer(0)]],
    texture2d<float>     uColor [[texture(0)]]
) {
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 dims = float2(max(ubo.dims_counts.xy, uint2(1u)));
    float2 rcp  = 1.0f / dims;
    float2 uv   = in.position.xy * rcp;

    float3 rgbM  = uColor.sample(s, uv).rgb;
    float3 rgbN  = uColor.sample(s, uv + float2( 0.0f, -rcp.y)).rgb;
    float3 rgbS  = uColor.sample(s, uv + float2( 0.0f,  rcp.y)).rgb;
    float3 rgbW  = uColor.sample(s, uv + float2(-rcp.x,  0.0f)).rgb;
    float3 rgbE  = uColor.sample(s, uv + float2( rcp.x,  0.0f)).rgb;

    float lumaM = t1_fxaa_luma(rgbM);
    float lumaN = t1_fxaa_luma(rgbN);
    float lumaS = t1_fxaa_luma(rgbS);
    float lumaW = t1_fxaa_luma(rgbW);
    float lumaE = t1_fxaa_luma(rgbE);

    float lumaMin = min(lumaM, min(min(lumaN, lumaS), min(lumaW, lumaE)));
    float lumaMax = max(lumaM, max(max(lumaN, lumaS), max(lumaW, lumaE)));
    float lumaRange = lumaMax - lumaMin;
    if (lumaRange < max(0.0312f, lumaMax * 0.125f)) {
        return float4(rgbM, 1.0f);
    }

    float lumaNW = t1_fxaa_luma(uColor.sample(s, uv + float2(-rcp.x, -rcp.y)).rgb);
    float lumaNE = t1_fxaa_luma(uColor.sample(s, uv + float2( rcp.x, -rcp.y)).rgb);
    float lumaSW = t1_fxaa_luma(uColor.sample(s, uv + float2(-rcp.x,  rcp.y)).rgb);
    float lumaSE = t1_fxaa_luma(uColor.sample(s, uv + float2( rcp.x,  rcp.y)).rgb);

    float lumaNS   = lumaN + lumaS;
    float lumaWE   = lumaW + lumaE;
    float lumaNWSW = lumaNW + lumaSW;
    float lumaNENE = lumaNE + lumaSE;
    float lumaNWNE = lumaNW + lumaNE;
    float lumaSWSE = lumaSW + lumaSE;

    float edgeHorz = abs(-2.0f * lumaW + lumaNWSW) + abs(-2.0f * lumaM + lumaNS) * 2.0f + abs(-2.0f * lumaE + lumaNENE);
    float edgeVert = abs(-2.0f * lumaN + lumaNWNE) + abs(-2.0f * lumaM + lumaWE) * 2.0f + abs(-2.0f * lumaS + lumaSWSE);
    bool isHorz = (edgeHorz >= edgeVert);

    float luma1 = isHorz ? lumaN : lumaW;
    float luma2 = isHorz ? lumaS : lumaE;
    float grad1 = abs(luma1 - lumaM);
    float grad2 = abs(luma2 - lumaM);
    bool is1Steep = (grad1 >= grad2);
    float gradScaled = 0.25f * max(grad1, grad2);

    float stepLen = isHorz ? rcp.y : rcp.x;
    float lumaLocalAvg = 0.5f * ((is1Steep ? luma1 : luma2) + lumaM);
    if (is1Steep) stepLen = -stepLen;

    float2 curUv = uv;
    if (isHorz) curUv.y += stepLen * 0.5f;
    else        curUv.x += stepLen * 0.5f;

    float2 off = isHorz ? float2(rcp.x, 0.0f) : float2(0.0f, rcp.y);
    float2 uv1 = curUv - off;
    float2 uv2 = curUv + off;
    float lumaEnd1 = t1_fxaa_luma(uColor.sample(s, uv1).rgb) - lumaLocalAvg;
    float lumaEnd2 = t1_fxaa_luma(uColor.sample(s, uv2).rgb) - lumaLocalAvg;
    bool reached1 = abs(lumaEnd1) >= gradScaled;
    bool reached2 = abs(lumaEnd2) >= gradScaled;

    const float kStepScale[5] = { 1.0f, 1.5f, 2.0f, 2.0f, 4.0f };
    for (int i = 0; i < 5 && !(reached1 && reached2); ++i) {
        if (!reached1) {
            uv1 -= off * kStepScale[i];
            lumaEnd1 = t1_fxaa_luma(uColor.sample(s, uv1).rgb) - lumaLocalAvg;
            reached1 = abs(lumaEnd1) >= gradScaled;
        }
        if (!reached2) {
            uv2 += off * kStepScale[i];
            lumaEnd2 = t1_fxaa_luma(uColor.sample(s, uv2).rgb) - lumaLocalAvg;
            reached2 = abs(lumaEnd2) >= gradScaled;
        }
    }

    float dist1 = isHorz ? (uv.x - uv1.x) : (uv.y - uv1.y);
    float dist2 = isHorz ? (uv2.x - uv.x) : (uv2.y - uv.y);
    bool dir1 = (dist1 < dist2);
    float distMin = min(dist1, dist2);
    float edgeThick = max(dist1 + dist2, 1e-5f);
    float pixOff = -distMin / edgeThick + 0.5f;

    bool lumaMLtZero = (lumaM - lumaLocalAvg) < 0.0f;
    bool goodSpan = ((dir1 ? lumaEnd1 : lumaEnd2) < 0.0f) != lumaMLtZero;
    float finalOff = goodSpan ? pixOff : 0.0f;

    float lumaAvg = (2.0f * (lumaNS + lumaWE) + lumaNWSW + lumaNENE) * (1.0f / 12.0f);
    float subOff1 = clamp(abs(lumaAvg - lumaM) / max(lumaRange, 1e-5f), 0.0f, 1.0f);
    float subOff2 = (-2.0f * subOff1 + 3.0f) * subOff1 * subOff1;
    float subFinal = subOff2 * subOff2 * 0.75f;
    finalOff = max(finalOff, subFinal);

    float2 finalUv = uv;
    if (isHorz) finalUv.y += finalOff * stepLen;
    else        finalUv.x += finalOff * stepLen;
    return float4(uColor.sample(s, finalUv).rgb, 1.0f);
}

static inline float3 t1_rgb_to_ycocg(float3 c) {
    float Co = c.r - c.b;
    float t  = c.b + Co * 0.5f;
    float Cg = c.g - t;
    float Y  = t + Cg * 0.5f;
    return float3(Y, Co, Cg);
}

static inline float3 t1_ycocg_to_rgb(float3 ycc) {
    float t = ycc.x - ycc.z * 0.5f;
    float g = ycc.z + t;
    float b = t - ycc.y * 0.5f;
    float r = b + ycc.y;
    return max(float3(r, g, b), float3(0.0f));
}

fragment float4 t1_c11_taa_frag(
    FullscreenOut       in          [[stage_in]],
    constant T1TaaUbo&  taa         [[buffer(0)]],
    texture2d<float>    uCurrHdr    [[texture(0)]],
    texture2d<float>    uPrevHist   [[texture(1)]],
    texture2d<float>    uCurrDepth  [[texture(2)]],
    texture2d<float>    uPrevDepth  [[texture(3)]],
    texture2d<float>    uMotion     [[texture(4)]]
) {
    constexpr sampler lin_s(coord::normalized, address::clamp_to_edge, filter::linear);
    int2 dims = int2(max(int(taa.params.z), 1), max(int(taa.params.w), 1));
    int2 px   = clamp(int2(in.position.xy), int2(0), dims - int2(1));
    float2 uv = (float2(px) + 0.5f) / float2(dims);

    float3 curr = max(uCurrHdr.read(uint2(px)).rgb, float3(0.0f));
    if (taa.params.y < 0.5f) {
        return float4(curr, 1.0f);
    }

    // 3x3 YCoCg neighborhood min/max (Reinhard-weighted for HDR firefly stability) + closest-depth velocity dilation
    float3 nb_min = float3( 1e9f);
    float3 nb_max = float3(-1e9f);
    float  best_d = 0.0f;
    int2   best_p = px;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 q = clamp(px + int2(dx, dy), int2(0), dims - int2(1));
            float3 s_rgb = max(uCurrHdr.read(uint2(q)).rgb, float3(0.0f));
            float3 s_tm  = s_rgb / (1.0f + max(s_rgb.r, max(s_rgb.g, s_rgb.b)));
            float3 ycc   = t1_rgb_to_ycocg(s_tm);
            nb_min = min(nb_min, ycc);
            nb_max = max(nb_max, ycc);
            float d = uCurrDepth.read(uint2(q)).r;
            if (d > best_d) { best_d = d; best_p = q; }
        }
    }

    float2 prev_uv = uv;
    bool valid_hist = true;
    if (best_d > 1e-7f) {
        // Use per-instance + skinned motion vector from G-Buffer color(7) at closest-depth pixel
        float2 d_uv   = (float2(best_p) + 0.5f) / float2(dims);
        float2 vel_uv = uMotion.read(uint2(best_p)).xy;
        float2 prev_d_uv = d_uv + vel_uv;
        float  vel_px = length(vel_uv * float2(dims));
        prev_uv = uv + vel_uv;
        if (prev_uv.x < 0.0f || prev_uv.x > 1.0f || prev_uv.y < 0.0f || prev_uv.y > 1.0f) {
            valid_hist = false;
        } else if (vel_px > 1.5f) {
            // Check camera-reprojected static velocity to distinguish static camera disocclusion from dynamic object motion
            float4 clip = float4(d_uv.x * 2.0f - 1.0f, 1.0f - d_uv.y * 2.0f, best_d, 1.0f);
            float4 wp4  = taa.curr_unjit_inv_vp * clip;
            float3 wp   = wp4.xyz / max(abs(wp4.w), 1e-6f) * sign(wp4.w);
            float4 pc   = taa.prev_unjit_vp * float4(wp, 1.0f);
            if (pc.w > 1e-5f) {
                float3 pndc = pc.xyz / pc.w;
                float2 static_vel = float2(pndc.x * 0.5f + 0.5f, 0.5f - pndc.y * 0.5f) - d_uv;
                float  dyn_px = length((vel_uv - static_vel) * float2(dims));
                if (dyn_px < 0.5f) {
                    int2 prev_c = clamp(int2(prev_d_uv * float2(dims)), int2(0), dims - int2(1));
                    float min_diff = 1e9f;
                    for (int dy = -1; dy <= 1; ++dy) {
                        for (int dx = -1; dx <= 1; ++dx) {
                            int2 pq = clamp(prev_c + int2(dx, dy), int2(0), dims - int2(1));
                            float pd = uPrevDepth.read(uint2(pq)).r;
                            min_diff = min(min_diff, abs(pd - pndc.z));
                        }
                    }
                    if (min_diff > max(0.08f * max(best_d, pndc.z), 0.008f)) {
                        valid_hist = false;
                    }
                }
            }
        }
    }

    if (!valid_hist) {
        return float4(curr, 1.0f);
    }

    float3 hist_rgb   = max(uPrevHist.sample(lin_s, prev_uv).rgb, float3(0.0f));
    float3 hist_tm    = hist_rgb / (1.0f + max(hist_rgb.r, max(hist_rgb.g, hist_rgb.b)));
    float3 hist_ycc   = clamp(t1_rgb_to_ycocg(hist_tm), nb_min, nb_max);
    float3 clamped_tm = t1_ycocg_to_rgb(hist_ycc);
    float3 curr_tm    = curr / (1.0f + max(curr.r, max(curr.g, curr.b)));
    float  alpha      = clamp(taa.params.x, 0.02f, 0.5f);
    float3 out_tm     = mix(clamped_tm, curr_tm, alpha);
    float  denom      = max(1.0f - max(out_tm.r, max(out_tm.g, out_tm.b)), 1e-4f);
    return float4(max(out_tm / denom, float3(0.0f)), 1.0f);
}

// Pre-tonemap Linear HDR Screen-Space Contact Shadow pass using real G-Buffer world normal & instance flags!
// When directTonemap != 0, fuses ACES + sRGB tonemap directly into uLdrOut to avoid an extra full-screen pass.
kernel void t1_c11_sscs_main(
    constant T1FrameUbo&                 ubo           [[buffer(0)]],
    constant uint&                       directTonemap [[buffer(1)]],
    texture2d<uint>                      uObjectId     [[texture(0)]],
    texture2d<float>                     uDepth        [[texture(1)]],
    texture2d<float, access::read_write> uHdrOut       [[texture(2)]],
    texture2d<float, access::read_write> uShadowMask   [[texture(3)]],
    texture2d<uint>                      uOctNFlags    [[texture(4)]],
    texture2d<float, access::write>      uLdrOut       [[texture(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint2 dims = ubo.dims_counts.xy;
    if (gid.x >= dims.x || gid.y >= dims.y) return;

    float4 col = uHdrOut.read(gid);
    float3 final_hdr = max(col.rgb, float3(0.0f));
    uint shade_mode = uint(max(ubo.ambient_ground.w, 0.0f) + 0.5f);
    bool is_sil = (shade_mode == 2u) || (shade_mode == 3u && gid.x < (dims.x / 2u));

    if (ubo.flags_pad.y != 0u && ubo.sun_dir.w > 1e-6f && !is_sil) {
        uint obj_id = uObjectId.read(gid).r;
        float depth = (obj_id != 0u) ? uDepth.read(gid).r : 0.0f;
        if (obj_id != 0u && depth > 1e-7f) {
            uint packed_nf = uOctNFlags.read(gid).r;
            uint inst_fl   = t1_unpack_flags_from_u32(packed_nf);
            bool recv_sh      = ((inst_fl & 2u) != 0u);
            bool is_preshaded = ((inst_fl & 8u) != 0u);
            if (recv_sh && !is_preshaded) {
                float2 uv = (float2(gid) + 0.5f) / float2(dims);
                float3 wp = reconstruct_world_pos(uv, depth, ubo);
                float3 N  = t1_unpack_octn_from_u32(packed_nf);
                const bool is_ortho = (ubo.proj[3][3] > 0.5f);
                float3 V_dir;
                if (is_ortho) {
                    V_dir = normalize(reconstruct_world_pos(uv, 1.0f, ubo) - reconstruct_world_pos(uv, 0.0f, ubo));
                } else {
                    V_dir = normalize(ubo.cam_pos.xyz - wp);
                }

                float3 Lsun = normalize(ubo.sun_dir.xyz);
                float sscs = eval_screen_space_contact_shadow_ex(wp, N, Lsun, V_dir, is_ortho, int2(gid),
                                                                 ubo, uObjectId, uOctNFlags, uDepth);
                if (sscs < 0.999f) {
                    float csm = uShadowMask.read(gid).r;
                    float sun_share    = clamp(col.a, 0.0f, 1.0f);
                    float direct_scale = (csm > 1e-4f) ? (min(csm, sscs) / csm) : 1.0f;
                    float amb_scale    = mix(0.62f, 1.0f, sscs);
                    float linear_scale = sun_share * direct_scale + (1.0f - sun_share) * amb_scale;
                    final_hdr = max(col.rgb * linear_scale, float3(0.0f));
                    uShadowMask.write(float4(min(csm, sscs), 0.0f, 0.0f, 1.0f), gid);
                }
            }
        }
    }

    if (directTonemap != 0u) {
        if (is_sil) {
            uLdrOut.write(float4(clamp(final_hdr, float3(0.0f), float3(1.0f)), 1.0f), gid);
        } else {
            float exposure = max(ubo.post_params.x, 0.01f);
            uLdrOut.write(float4(t1_linear_to_srgb(t1_aces_tonemap(final_hdr * exposure)), 1.0f), gid);
        }
    } else {
        uHdrOut.write(float4(final_hdr, 1.0f), gid);
    }
}

struct T1C11UiOut {
    float4 color_out [[color(5)]];
};

fragment T1C11UiOut t1_c11_ui_tbdr_frag(
    FullscreenOut                in          [[stage_in]],
    float4                       dst_in      [[color(5)]],
    constant T1FrameUbo&         ubo         [[buffer(0)]],
    device const T1UiDrawCmdGpu* cmds        [[buffer(1)]],
    device const uint*           uiTileData  [[buffer(2)]],
    array<texture2d<float>, 16>  uUiTextures [[texture(0)]]
) {
    T1C11UiOut out;
    out.color_out = dst_in;
    uint count = ubo.flags_pad.w;
    if (count == 0u) return out;
    uint tiles_x = uiTileData[0], tiles_y = uiTileData[1];
    uint num_tiles = tiles_x * tiles_y;
    uint2 gid = uint2(in.position.xy);
    uint tx = min(gid.x / T1_UI_TILE_SIZE, tiles_x - 1u);
    uint ty = min(gid.y / T1_UI_TILE_SIZE, tiles_y - 1u);
    uint tile_id = ty * tiles_x + tx;
    uint tile_cnt = min(uiTileData[4u + tile_id * 2u], T1_UI_TILE_MAX_CMDS);
    uint packed_ov = uiTileData[4u + tile_id * 2u + 1u];
    uint ov_beg = packed_ov & 0xFFFFu;
    uint ov_end = min(packed_ov >> 16u, count);
    if (tile_cnt == 0u && ov_beg >= ov_end) return out;
    float2 fp = float2(gid) + 0.5f;
    float4 dst = dst_in;
    uint list_base = 4u + num_tiles * 2u + tile_id * T1_UI_TILE_MAX_CMDS;
    for (uint k = 0u; k < tile_cnt; ++k) apply_ui_cmd(cmds[uiTileData[list_base + k]], fp, dst, uUiTextures);
    for (uint i = ov_beg; i < ov_end; ++i) apply_ui_cmd(cmds[i], fp, dst, uUiTextures);
    dst.a = 1.0f;
    out.color_out = dst;
    return out;
}

kernel void t1_c11_ui_overlay_main(
    constant T1FrameUbo&                 ubo         [[buffer(0)]],
    device const T1UiDrawCmdGpu*         cmds        [[buffer(1)]],
    device const uint*                   uiTileData  [[buffer(2)]],
    array<texture2d<float>, 16>          uUiTextures [[texture(0)]],
    texture2d<float, access::read_write> uColorImage [[texture(16)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint count = ubo.flags_pad.w;
    uint2 dims = uint2(uColorImage.get_width(), uColorImage.get_height());
    if (count == 0u || gid.x >= dims.x || gid.y >= dims.y) return;
    uint tiles_x = uiTileData[0], tiles_y = uiTileData[1];
    uint num_tiles = tiles_x * tiles_y;
    uint tx = min(gid.x / T1_UI_TILE_SIZE, tiles_x - 1u);
    uint ty = min(gid.y / T1_UI_TILE_SIZE, tiles_y - 1u);
    uint tile_id = ty * tiles_x + tx;
    uint tile_cnt = min(uiTileData[4u + tile_id * 2u], T1_UI_TILE_MAX_CMDS);
    uint packed_ov = uiTileData[4u + tile_id * 2u + 1u];
    uint ov_beg = packed_ov & 0xFFFFu;
    uint ov_end = min(packed_ov >> 16u, count);
    if (tile_cnt == 0u && ov_beg >= ov_end) return;
    float2 fp = float2(gid) + 0.5f;
    float4 dst = uColorImage.read(gid);
    uint list_base = 4u + num_tiles * 2u + tile_id * T1_UI_TILE_MAX_CMDS;
    for (uint k = 0u; k < tile_cnt; ++k) apply_ui_cmd(cmds[uiTileData[list_base + k]], fp, dst, uUiTextures);
    for (uint i = ov_beg; i < ov_end; ++i) apply_ui_cmd(cmds[i], fp, dst, uUiTextures);
    dst.a = 1.0f;
    uColorImage.write(dst, gid);
}

kernel void t1_c11_ui_overlay_inspect_main(
    constant T1FrameUbo&                 ubo            [[buffer(0)]],
    device const T1UiDrawCmdGpu*         cmds           [[buffer(1)]],
    device const uint*                   uiTileData     [[buffer(2)]],
    array<texture2d<float>, 16>          uUiTextures    [[texture(0)]],
    texture2d<float, access::read_write> uColorImage    [[texture(16)]],
    texture2d<uint,  access::write>      uInspectUiId   [[texture(17)]],
    texture2d<uint,  access::write>      uInspectUiHits [[texture(18)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint2 dims = uint2(uColorImage.get_width(), uColorImage.get_height());
    if (gid.x >= dims.x || gid.y >= dims.y) return;
    uint count = ubo.flags_pad.w;
    if (count == 0u) {
        uInspectUiId.write(uint4(0u, 0u, 0u, 0u), gid);
        uInspectUiHits.write(uint4(0u, 0u, 0u, 0u), gid);
        return;
    }
    uint tiles_x = uiTileData[0], tiles_y = uiTileData[1];
    uint num_tiles = tiles_x * tiles_y;
    uint tx = min(gid.x / T1_UI_TILE_SIZE, tiles_x - 1u);
    uint ty = min(gid.y / T1_UI_TILE_SIZE, tiles_y - 1u);
    uint tile_id = ty * tiles_x + tx;
    uint tile_cnt = min(uiTileData[4u + tile_id * 2u], T1_UI_TILE_MAX_CMDS);
    uint packed_ov = uiTileData[4u + tile_id * 2u + 1u];
    uint ov_beg = packed_ov & 0xFFFFu;
    uint ov_end = min(packed_ov >> 16u, count);
    if (tile_cnt == 0u && ov_beg >= ov_end) {
        uInspectUiId.write(uint4(0u, 0u, 0u, 0u), gid);
        uInspectUiHits.write(uint4(0u, 0u, 0u, 0u), gid);
        return;
    }
    float2 fp = float2(gid) + 0.5f;
    float4 dst = uColorImage.read(gid);
    uint top_ui_id = 0u;
    uint ui_hits   = 0u;
    uint list_base = 4u + num_tiles * 2u + tile_id * T1_UI_TILE_MAX_CMDS;
    for (uint k = 0u; k < tile_cnt; ++k) {
        uint idx = uiTileData[list_base + k];
        if (apply_ui_cmd(cmds[idx], fp, dst, uUiTextures)) {
            top_ui_id = 0x80000000u | ((idx + 1u) & 0x7FFFFFFFu);
            ++ui_hits;
        }
    }
    for (uint i = ov_beg; i < ov_end; ++i) {
        if (apply_ui_cmd(cmds[i], fp, dst, uUiTextures)) {
            top_ui_id = 0x80000000u | ((i + 1u) & 0x7FFFFFFFu);
            ++ui_hits;
        }
    }
    dst.a = 1.0f;
    uColorImage.write(dst, gid);
    uInspectUiId.write(uint4(top_ui_id, 0u, 0u, 0u), gid);
    uInspectUiHits.write(uint4(ui_hits, 0u, 0u, 0u), gid);
}

struct PresentOut {
    float4 position [[position]];
    float2 uv;
};

vertex PresentOut t1_c11_present_vert(uint vid [[vertex_id]]) {
    float2 pos = float2((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? 3.0f : -1.0f);
    PresentOut out;
    out.position = float4(pos, 0.0f, 1.0f);
    out.uv = float2(pos.x * 0.5f + 0.5f, 0.5f - pos.y * 0.5f);
    return out;
}

fragment float4 t1_c11_present_frag(
    PresentOut       in      [[stage_in]],
    texture2d<float> uColor  [[texture(0)]]
) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    return uColor.sample(s, in.uv);
}
)MSL";
