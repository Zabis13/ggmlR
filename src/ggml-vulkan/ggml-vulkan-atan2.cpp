// Direct dispatch. Both directions carry binary32 as uint32 words.
extern "C" bool ggml_vk_atan2_f32_run(ggml_backend_t backend, const void * y,
                                     const void * x, void * out, uint32_t n) {
    if (!ggml_backend_is_vk(backend)) return false;
    auto * ctx = static_cast<ggml_backend_vk_context *>(backend->context);
    vk_device & device = ctx->device;
    if (!device->float_controls_rte_fp32) return false;
    if (n == 0) return true;
    const size_t bytes = size_t(n) * sizeof(uint32_t);
    if (bytes > device->properties.limits.maxStorageBufferRange ||
        CEIL_DIV(n, 128u) > device->properties.limits.maxComputeWorkGroupCount[0]) return false;

    ctx->pipeline_descriptor_set_requirements = 0;
    ctx->descriptor_set_idx = 0;
    ggml_pipeline_request_descriptor_sets(ctx, device->pipeline_atan2_f32, 1);
    if (!device->atan2_spirv_verified) return false;
    vk_buffer by = ggml_vk_create_buffer_device(device, bytes);
    vk_buffer bx = ggml_vk_create_buffer_device(device, bytes);
    vk_buffer bo = ggml_vk_create_buffer_device(device, bytes);
    ggml_vk_buffer_write(by, 0, y, bytes);
    ggml_vk_buffer_write(bx, 0, x, bytes);

    vk_context subctx = ggml_vk_create_context(ctx, ctx->compute_cmd_pool);
    ggml_vk_ctx_begin(device, subctx);
    struct Params { uint32_t count; };
    ggml_vk_dispatch_pipeline(ctx, subctx, device->pipeline_atan2_f32,
        {vk_subbuffer{by, 0, bytes}, vk_subbuffer{bx, 0, bytes}, vk_subbuffer{bo, 0, bytes}},
        Params{n}, {n, 1, 1});
    ggml_vk_ctx_end(subctx);
    ggml_vk_submit(subctx, ctx->fence);
    ggml_vk_wait_for_fence(ctx);
    ggml_vk_buffer_read(bo, 0, out, bytes);
    ggml_vk_destroy_buffer(bo);
    ggml_vk_destroy_buffer(bx);
    ggml_vk_destroy_buffer(by);
    return true;
}
