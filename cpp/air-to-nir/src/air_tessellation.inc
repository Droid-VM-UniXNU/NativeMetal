    // Post-tessellation vertex functions: the evaluation stage of a patch. The control stage (tess_stages.cpp) leaves the patch
    // and the instance in the parameter buffer; everything else a patch has is read here from the vertex buffers.

    nir_def *tess_load(nir_def *va, unsigned comps, unsigned bits, unsigned align) {
        struct _nir_load_global_indices idx{};
        idx.access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
        idx.align_mul = align;
        return _nir_build_load_global(&b_, comps, bits, va, idx);
    }

    nir_def *tess_draw_field(size_t offset, unsigned comps) {
        if (!tess_draw_va_) {
            uses_buffer_va_table_ = true;
            meta_.uses_bindless = true;
            struct _nir_load_ubo_indices idx{};
            idx.align_mul = 8u;
            idx.range = 256u;
            tess_draw_va_ = nir_pack_64_2x32(&b_, _nir_build_load_ubo(&b_, 2, 32, make_bindless_handle(stage_desc_set(), 31u),
                                                                    nir_imm_int(&b_, NM_AIR_TESS_DRAW_TABLE_OFFSET), idx));
        }
        return tess_load(nir_iadd_imm(&b_, tess_draw_va_, offset), comps, 32, comps == 2u ? 8u : 4u);
    }

    // Called while the arguments are bound, so what it loads is available in the whole function.
    bool tess_init() {
        if (tess_patch_) return true;
        if (!opts_.tess || !opts_.bindless || entry_.patch_type == AirPatchType::None) {
            return fail(NM_AIR_ERR_UNSUPPORTED_STAGE, "a post-tessellation vertex function needs the pipeline's tessellation state");
        }
        nir_def *params = nir_pack_64_2x32(&b_, tess_draw_field(offsetof(NmAirTessDraw, param_bo_va), 2));
        nir_def *rel = nir_u2u64(&b_, nir_imul_imm(&b_, nir_load_rel_patch_id_ir3(&b_), NM_AIR_TESS_PARAM_STRIDE));
        nir_def *patch = tess_load(nir_iadd(&b_, params, rel), 2, 32, 4);
        tess_patch_ = nir_channel(&b_, patch, 0);
        tess_instance_ = nir_channel(&b_, patch, 1);
        const uint32_t fixed = entry_.patch_control_points ? entry_.patch_control_points : opts_.tess->control_points;
        tess_control_points_ = fixed ? nir_imm_int(&b_, static_cast<int>(fixed))
                                     : tess_draw_field(offsetof(NmAirTessDraw, control_points), 1);
        if (opts_.tess->cp_index_type) {
            tess_cp_index_va_ = nir_pack_64_2x32(&b_, tess_draw_field(offsetof(NmAirTessDraw, cp_index_va), 2));
        }
        for (uint32_t a = 0; a < opts_.tess->attr_count && a < NM_AIR_TESS_MAX_ATTRS; ++a) {
            const uint32_t buffer = opts_.tess->attrs[a].buffer_index;
            if (buffer >= 31u) return fail(NM_AIR_ERR_INVALID_ARGUMENT, "vertex attribute buffer index out of range");
            if (tess_buffer_va_[buffer]) continue;
            PointerRef p{};
            p.kind = PtrKind::DeviceBuffer;
            p.metal_index = buffer;
            tess_buffer_va_[buffer] = materialize_buffer_va(p);
            AirArgMeta arg{};
            arg.location_index = buffer;
            arg.access = NM_AIR_ACCESS_READ;
            arg.address_space = 1;
            arg.arg_name = "vertexBuffer." + std::to_string(buffer);
            mark_compact_slot_used(buffer);
            record_binding(NM_AIR_BIND_BUFFER_DEVICE, arg, buffer);
        }
        return true;
    }

    // Four 32-bit components in the format's own type; missing ones are 0, 0, 0, 1.
    nir_def *tess_unpack_vertex(nir_def *va, uint32_t format) {
        enum Kind : uint8_t { Uint, Sint, Unorm, Snorm, Half, Float, Packed10Snorm, Packed10Unorm, Bgra, Rg11b10, Rgb9e5 };
        struct Layout { uint8_t kind, bits, comps; };
        static constexpr Layout kLayouts[] = {  // by MTLVertexFormat
            {}, {Uint, 8, 2}, {Uint, 8, 3}, {Uint, 8, 4}, {Sint, 8, 2}, {Sint, 8, 3}, {Sint, 8, 4},
            {Unorm, 8, 2}, {Unorm, 8, 3}, {Unorm, 8, 4}, {Snorm, 8, 2}, {Snorm, 8, 3}, {Snorm, 8, 4},
            {Uint, 16, 2}, {Uint, 16, 3}, {Uint, 16, 4}, {Sint, 16, 2}, {Sint, 16, 3}, {Sint, 16, 4},
            {Unorm, 16, 2}, {Unorm, 16, 3}, {Unorm, 16, 4}, {Snorm, 16, 2}, {Snorm, 16, 3}, {Snorm, 16, 4},
            {Half, 16, 2}, {Half, 16, 3}, {Half, 16, 4}, {Float, 32, 1}, {Float, 32, 2}, {Float, 32, 3}, {Float, 32, 4},
            {Sint, 32, 1}, {Sint, 32, 2}, {Sint, 32, 3}, {Sint, 32, 4}, {Uint, 32, 1}, {Uint, 32, 2}, {Uint, 32, 3}, {Uint, 32, 4},
            {Packed10Snorm, 32, 1}, {Packed10Unorm, 32, 1}, {Bgra, 32, 1}, {}, {},
            {Uint, 8, 1}, {Sint, 8, 1}, {Unorm, 8, 1}, {Snorm, 8, 1}, {Uint, 16, 1}, {Sint, 16, 1}, {Unorm, 16, 1}, {Snorm, 16, 1},
            {Half, 16, 1}, {Rg11b10, 32, 1}, {Rgb9e5, 32, 1},
        };
        if (format >= ARRAY_SIZE(kLayouts) || !kLayouts[format].comps) return nullptr;
        const Layout l = kLayouts[format];
        const uint32_t bytes = l.bits * l.comps / 8u;
        nir_def *raw;
        if (bytes < 4u) {  // may start inside a dword
            nir_def *shift = nir_ishl_imm(&b_, nir_iand_imm(&b_, nir_unpack_64_2x32_split_x(&b_, va), 3), 3);
            raw = nir_ushr(&b_, tess_load(nir_iand_imm(&b_, va, ~3ull), 1, 32, 4), shift);
        } else {
            raw = tess_load(va, DIV_ROUND_UP(bytes, 4u), 32, 4);
        }
        const bool integer = l.kind == Uint || l.kind == Sint;
        nir_def *zero = nir_imm_int(&b_, 0);
        nir_def *c[4] = {zero, zero, zero, integer ? nir_imm_int(&b_, 1) : nir_imm_float(&b_, 1.0f)};
        auto normalize = [&](nir_def *v, uint32_t bits, bool is_signed) {
            const float scale = 1.0f / static_cast<float>((1u << (is_signed ? bits - 1u : bits)) - 1u);
            return is_signed ? nir_fmax(&b_, nir_fmul_imm(&b_, nir_i2f32(&b_, v), scale), nir_imm_float(&b_, -1.0f))
                             : nir_fmul_imm(&b_, nir_u2f32(&b_, v), scale);
        };
        if (l.kind == Rg11b10 || l.kind == Rgb9e5) {
            nir_def *rgb = l.kind == Rg11b10 ? nir_format_unpack_11f11f10f(&b_, raw) : nir_format_unpack_r9g9b9e5(&b_, raw);
            for (unsigned i = 0; i < 3; ++i) c[i] = nir_channel(&b_, rgb, i);
        } else if (l.kind == Packed10Snorm || l.kind == Packed10Unorm) {
            for (unsigned i = 0; i < 4; ++i) {
                const unsigned bits = i == 3 ? 2 : 10;
                const bool s = l.kind == Packed10Snorm;
                c[i] = normalize(s ? nir_ibitfield_extract_imm(&b_, raw, i * 10, bits) : nir_ubitfield_extract_imm(&b_, raw, i * 10, bits), bits, s);
            }
        } else if (l.kind == Bgra) {
            for (unsigned i = 0; i < 4; ++i) c[i < 3 ? 2 - i : 3] = normalize(nir_ubitfield_extract_imm(&b_, raw, i * 8, 8), 8, false);
        } else {
            for (unsigned i = 0; i < l.comps; ++i) {
                nir_def *word = nir_channel(&b_, raw, i * l.bits / 32u);
                if (l.bits == 32) { c[i] = word; continue; }
                const bool s = l.kind == Sint || l.kind == Snorm;
                nir_def *v = s ? nir_ibitfield_extract_imm(&b_, word, i * l.bits % 32u, l.bits)
                               : nir_ubitfield_extract_imm(&b_, word, i * l.bits % 32u, l.bits);
                c[i] = l.kind == Half ? nir_f2f32(&b_, nir_unpack_32_2x16_split_x(&b_, v)) : integer ? v : normalize(v, l.bits, s);
            }
        }
        return nir_vec4(&b_, c[0], c[1], c[2], c[3]);
    }

    // One attribute of a patch (control_point null) or of one of its control points.
    bool tess_attribute(uint32_t location, nir_def *control_point, uint32_t tid, AirVal &out) {
        const NmAirPatchAttr *attr = nullptr;
        for (uint32_t a = 0; a < opts_.tess->attr_count && a < NM_AIR_TESS_MAX_ATTRS; ++a) {
            if (opts_.tess->attrs[a].location == location) attr = &opts_.tess->attrs[a];
        }
        if (!attr) {
            return fail(NM_AIR_ERR_INVALID_ARGUMENT, "the vertex descriptor has no attribute " + std::to_string(location));
        }
        nir_def *va = nir_iadd_imm(&b_, tess_buffer_va_[attr->buffer_index], attr->offset);
        nir_def *index = nullptr;
        if (attr->step == NM_AIR_PATCH_STEP_CONTROL_POINT) {
            if (!control_point) return fail(NM_AIR_ERR_INVALID_ARGUMENT, "a per-patch input is stored per control point");
            index = nir_iadd(&b_, nir_imul(&b_, tess_patch_, tess_control_points_), control_point);
            if (tess_cp_index_va_) {
                const unsigned bytes = opts_.tess->cp_index_type == 1u ? 2u : 4u;
                nir_def *at = nir_iadd(&b_, tess_cp_index_va_, nir_u2u64(&b_, nir_imul_imm(&b_, index, bytes)));
                if (bytes == 2u) {  // two indices in each dword
                    nir_def *shift = nir_ishl_imm(&b_, nir_iand_imm(&b_, nir_unpack_64_2x32_split_x(&b_, at), 2), 3);
                    index = nir_iand_imm(&b_, nir_ushr(&b_, tess_load(nir_iand_imm(&b_, at, ~3ull), 1, 32, 4), shift), 0xffff);
                } else {
                    index = tess_load(at, 1, 32, 4);
                }
            }
        } else if (attr->step == NM_AIR_PATCH_STEP_PATCH) {
            index = tess_patch_;
        } else if (attr->step == NM_AIR_PATCH_STEP_INSTANCE) {
            index = tess_instance_;
        }
        if (index) va = nir_iadd(&b_, va, nir_u2u64(&b_, nir_imul_imm(&b_, index, attr->stride)));
        nir_def *v = tess_unpack_vertex(va, attr->format);
        if (!v) return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "unsupported vertex format " + std::to_string(attr->format));
        out = AirVal{};
        out.type_id = tid;
        out.ssa = cast_sysval_to_type(v, tid);
        return true;
    }

    // <type>.MTL_CONTROL_POINT_FN(index, patch): every attribute of one control point.
    bool tess_control_point(nir_def *index, uint32_t ret_tid, AirVal &out) {
        const AirArgMeta *arg = nullptr;
        for (const AirArgMeta &a : entry_.inputs) if (a.kind == AirArgKind::PatchControlPoints) arg = &a;
        if (!arg || !tess_patch_ || ret_tid >= cur_mod_->types.size()) {
            return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "control point read outside a post-tessellation vertex function");
        }
        const AirType &ret = cur_mod_->types[ret_tid];
        index = as_u32(index);
        if (ret.kind != TypeKind::Struct) {
            return !arg->control_point_attrs.empty() && tess_attribute(arg->control_point_attrs[0].location, index, ret_tid, out);
        }
        out = AirVal{};
        out.is_agg = true;
        out.type_id = ret_tid;
        out.agg.resize(ret.fields.size());
        if (ret.fields.size() != arg->control_point_attrs.size()) {
            return fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "control point layout does not match its metadata");
        }
        for (size_t f = 0; f < ret.fields.size(); ++f) {
            if (!tess_attribute(arg->control_point_attrs[f].location, index, ret.fields[f], out.agg[f])) return false;
        }
        return true;
    }
