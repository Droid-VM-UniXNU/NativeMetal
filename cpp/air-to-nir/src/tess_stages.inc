// The two fixed stages in front of a post-tessellation vertex function. A patch is drawn as one point of a patch list: the vertex
// stage hands on which patch and instance it is, the control stage turns the patch's tessellation factors into the hardware's and
// leaves {patch, instance} for the evaluation stage. They address their shared memory themselves (16 bytes a patch between vertex
// and control, NM_AIR_TESS_PARAM_STRIDE behind param_bo_va), so they need no driver constants.

static nir_def *tess_header_field(nir_builder *b, unsigned start) {
    return nir_ubitfield_extract_imm(b, nir_load_tcs_header_ir3(b), start, 6);
}

static nir_def *tess_load_dwords(nir_builder *b, nir_def *va, unsigned comps) {
    struct _nir_load_global_indices idx{};
    idx.access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
    idx.align_mul = 4;
    return _nir_build_load_global(b, comps, 32, va, idx);
}

static void tess_store_dwords(nir_builder *b, nir_def *value, nir_def *va) {
    struct _nir_store_global_indices idx{};
    idx.write_mask = nir_component_mask(value->num_components);
    idx.align_mul = 4;
    _nir_build_store_global(b, value, va, idx);
}

static nir_shader *build_tess_vertex(struct ir3_compiler *compiler, const NmAirTessRequest &, bool) {
    nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, ir3_get_compiler_options(compiler), "tess vertex");
    nir_def *at = nir_ishl_imm(&b, tess_header_field(&b, 0), 4);
    const struct _nir_store_shared_ir3_indices idx{};
    _nir_build_store_shared_ir3(&b, nir_load_vertex_id(&b), at, idx);
    _nir_build_store_shared_ir3(&b, nir_load_instance_id(&b), nir_iadd_imm(&b, at, 4), idx);
    return b.shader;
}

static nir_shader *build_tess_control(struct ir3_compiler *compiler, const NmAirTessRequest &req, bool quad) {
    nir_builder bld = nir_builder_init_simple_shader(MESA_SHADER_TESS_CTRL, ir3_get_compiler_options(compiler), "tess control");
    nir_builder *b = &bld;
    b->shader->info.tess.tcs_vertices_out = 1;
    b->shader->info.tess._primitive_mode = quad ? TESS_PRIMITIVE_QUADS : TESS_PRIMITIVE_TRIANGLES;
    nir_def *in = nir_ishl_imm(b, tess_header_field(b, compiler->info->props.tess_use_shared ? 16 : 0), 4);
    const struct _nir_load_shared_ir3_indices idx{};
    nir_def *patch = _nir_build_load_shared_ir3(b, 1, 32, in, idx);
    nir_def *instance = _nir_build_load_shared_ir3(b, 1, 32, nir_iadd_imm(b, in, 4), idx);

    struct _nir_bindless_resource_ir3_indices table{};
    struct _nir_load_ubo_indices ubo{};
    ubo.align_mul = 8;
    ubo.range = 256;
    nir_def *draw = nir_pack_64_2x32(b, _nir_build_load_ubo(b, 2, 32, _nir_build_bindless_resource_ir3(b, 32, nir_imm_int(b, 31), table),
                                                           nir_imm_int(b, NM_AIR_TESS_DRAW_TABLE_OFFSET), ubo));
    auto field = [&](size_t offset, unsigned comps) { return tess_load_dwords(b, nir_iadd_imm(b, draw, offset), comps); };
    nir_def *vas = field(offsetof(NmAirTessDraw, factor_va), 4), *bos = field(offsetof(NmAirTessDraw, factor_bo_va), 4);
    nir_def *factor_va = nir_pack_64_2x32(b, nir_channels(b, vas, 0x3)), *index_va = nir_pack_64_2x32(b, nir_channels(b, vas, 0xc));
    nir_def *factor_bo = nir_pack_64_2x32(b, nir_channels(b, bos, 0x3)), *param_bo = nir_pack_64_2x32(b, nir_channels(b, bos, 0xc));
    nir_def *stride_scale = field(offsetof(NmAirTessDraw, factor_instance_stride), 2);

    // The factors belong to the patch as drawn, before the patch index buffer.
    const unsigned outer = quad ? 4 : 3, inner = quad ? 2 : 1;
    nir_def *offset = nir_imm_int(b, 0);
    if (req.factor_step & 1) offset = nir_imul_imm(b, patch, 2 * (outer + inner));
    if (req.factor_step & 2) offset = nir_iadd(b, offset, nir_imul(b, instance, nir_channel(b, stride_scale, 0)));
    nir_def *halves = tess_load_dwords(b, nir_iadd(b, factor_va, nir_u2u64(b, offset)), (outer + inner) / 2);

    const uint32_t requested = req.max_factor ? std::min(req.max_factor, 64u) : 64u;
    const uint32_t max_factor = req.partition == 2 ? (requested - 1) | 1 : req.partition == 3 ? std::max(requested & ~1u, 2u) : requested;
    nir_def *zero = nir_imm_float(b, 0.0f), *one = nir_imm_float(b, 1.0f), *out[8] = {nir_load_primitive_id(b)};
    for (unsigned i = 0; i < outer + inner; ++i) {
        nir_def *dword = nir_channel(b, halves, i / 2);
        nir_def *f = nir_f2f32(b, i & 1 ? nir_unpack_32_2x16_split_y(b, dword) : nir_unpack_32_2x16_split_x(b, dword));
        if (req.factor_scale) f = nir_fmul(b, f, nir_channel(b, stride_scale, 1));
        nir_def *used = nir_flt(b, zero, f);  // false for NaN: an edge without a factor drops the patch, an inside counts as 1
        f = nir_fmin(b, f, nir_imm_float(b, static_cast<float>(max_factor)));
        if (req.partition == 0) {
            nir_def *n = nir_f2u32(b, nir_fceil(b, nir_fmax(b, f, one)));
            f = nir_u2f32(b, nir_ishl(b, nir_imm_int(b, 1), nir_iadd_imm(b, nir_ufind_msb(b, nir_iadd_imm(b, n, -1)), 1)));
        }
        out[1 + i] = nir_bcsel(b, used, f, i < outer ? zero : one);
    }

    nir_def *rel = nir_load_rel_patch_id_ir3(b);
    nir_def *factors = nir_iadd(b, factor_bo, nir_u2u64(b, nir_imul_imm(b, rel, NM_AIR_TESS_FACTOR_STRIDE(quad))));
    tess_store_dwords(b, nir_vec(b, out, 4), factors);
    tess_store_dwords(b, nir_vec(b, out + 4, outer + inner - 3), nir_iadd_imm(b, factors, 16));

    nir_if *indexed = nir_push_if(b, nir_ine_imm(b, nir_ior(b, nir_channel(b, vas, 2), nir_channel(b, vas, 3)), 0));
    nir_def *looked_up = tess_load_dwords(b, nir_iadd(b, index_va, nir_u2u64(b, nir_ishl_imm(b, patch, 2))), 1);
    nir_pop_if(b, indexed);
    nir_def *patch_id = nir_if_phi(b, looked_up, patch);
    tess_store_dwords(b, nir_vec2(b, patch_id, instance),
                      nir_iadd(b, param_bo, nir_u2u64(b, nir_imul_imm(b, rel, NM_AIR_TESS_PARAM_STRIDE))));
    return b->shader;
}

LoweringResult compile_tess_stage(void *mesa_ir3_compiler, uint32_t chip_id, const NmAirTessRequest &req, bool quad, bool control,
                                  bool capture_disasm) {
    LoweringResult res;
    auto *compiler = static_cast<struct ir3_compiler *>(mesa_ir3_compiler);
    nir_shader *nir = control ? build_tess_control(compiler, req, quad) : build_tess_vertex(compiler, req, quad);
    nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
    struct ir3_shader_nir_options nir_opts{};
    ir3_finalize_nir(compiler, &nir_opts, nir);
    struct ir3_shader_options opts{};
    opts.api_wavesize = opts.real_wavesize = IR3_SINGLE_ONLY;
    struct ir3_shader *shader = ir3_shader_from_nir(compiler, nir, &opts);
    struct ir3_shader_key key{};
    key.tessellation = quad ? IR3_TESS_QUADS : IR3_TESS_TRIANGLES;
    struct ir3_shader_variant *v = shader ? ir3_shader_get_variant(shader, &key, false, capture_disasm, nullptr, nullptr) : nullptr;
    const bool usable = v && v->bin && v->info.size && !v->pvtmem_size && !v->constant_data_size &&
                        (!v->imm_state.count || compiler->info->props.load_shader_consts_via_preamble);
    if (!usable) {
        res.status = NM_AIR_ERR_IR3_COMPILE_FAILED;
        res.error_detail = !v ? "the fixed tessellation stage did not compile"
                              : "the fixed tessellation stage needs constants or private memory (" +
                                    std::to_string(v->imm_state.count) + ", " + std::to_string(v->pvtmem_size) + ")";
        if (shader) ir3_shader_destroy(shader);
        return res;
    }
    res.ir3_bytes.assign(reinterpret_cast<const uint8_t *>(v->bin), reinterpret_cast<const uint8_t *>(v->bin) + v->info.size);
    if (capture_disasm && v->disasm_info.disasm) res.disasm_text = v->disasm_info.disasm;
    NmAirReflection &r = res.reflection;
    r.chip_id = chip_id;
    r.stage = NM_AIR_STAGE_VERTEX;
    r.sizedwords = v->info.sizedwords;
    r.binary_bytes = v->info.size;
    r.constlen_vec4s = v->constlen;
    r.instrlen_blocks = v->instrlen;
    r.max_full_reg = v->info.max_reg;
    r.max_half_reg = v->info.max_half_reg;
    r.full_reg_footprint = static_cast<uint32_t>(v->info.max_reg + 1);
    r.half_reg_footprint = static_cast<uint32_t>(v->info.max_half_reg + 1);
    r.branchstack = ir3_shader_branchstack_hw(v);
    r.consts_ubo_idx = -1;
    r.flags = NM_AIR_REFL_USES_BINDLESS;
    if (v->mergedregs) r.flags |= NM_AIR_REFL_MERGED_REGS;
    if (v->early_preamble) r.flags |= NM_AIR_REFL_EARLY_PREAMBLE;
    r.vs_vertex_id_regid = ir3_find_sysval_regid(v, SYSTEM_VALUE_VERTEX_ID);
    r.vs_instance_id_regid = ir3_find_sysval_regid(v, SYSTEM_VALUE_INSTANCE_ID);
    // Always the same: ir3 pins them for the chained stages. Checked here because the emitter relies on it.
    if (ir3_find_sysval_regid(v, SYSTEM_VALUE_TCS_HEADER_IR3) != NM_AIR_TESS_HEADER_REGID ||
        ir3_find_sysval_regid(v, SYSTEM_VALUE_REL_PATCH_ID_IR3) != NM_AIR_TESS_REL_PATCH_REGID ||
        (!control && ir3_find_sysval_regid(v, SYSTEM_VALUE_PRIMITIVE_ID) != NM_AIR_TESS_PRIMITIVE_REGID)) {
        res.status = NM_AIR_ERR_IR3_COMPILE_FAILED;
        res.error_detail = "the fixed tessellation stage has its system values in unexpected registers";
    }
    ir3_shader_destroy(shader);
    return res;
}
