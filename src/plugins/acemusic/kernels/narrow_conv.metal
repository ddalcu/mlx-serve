    // A stride-1 2-D convolution with at most 16 output channels (the decoder's output layer), turned around so the
    // primitive's wide side carries positions: [OUT, taps * channels] @ [taps * channels, positions]. A simdgroup
    // owns 32 consecutive positions of one image row.
    const int row0 = (int(threadgroup_position_in_grid.x) * 8 + int(simdgroup_index_in_threadgroup)) * 32;
    if (row0 >= POSITIONS) return;
    const uint lane = thread_index_in_simdgroup;
    const int quad = int(lane >> 2);
    const int fm = (quad & 4) | int((lane >> 1) & 3);
    const int fn = ((quad & 2) | int(lane & 1)) * 4;
    const int column0 = row0 & (WIDTH - 1);
    const int height = (row0 >> LOG_WIDTH) & (HEIGHT - 1);

    float sum[2][8];
    #pragma clang loop unroll(full)
    for (int f = 0; f < 2; f++)
    #pragma clang loop unroll(full)
    for (int i = 0; i < 8; i++) sum[f][i] = 0;

    for (int tap_height = 0; tap_height < KERNEL_HEIGHT; tap_height++)
    for (int tap_width = 0; tap_width < KERNEL_WIDTH; tap_width++) {
        const int tap = tap_height * KERNEL_WIDTH + tap_width;
        const int step_height = tap_height - LOW_HEIGHT;
        const int step_width = tap_width - LOW_WIDTH;
        const bool inside_height = uint(height + step_height) < uint(HEIGHT);
        // This thread's eight positions; a tap outside the image reads zeros.
        const device half* source[8];
        #pragma clang loop unroll(full)
        for (int f = 0; f < 2; f++)
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; j++) {
            const int offset = f * 16 + fn + j;
            const bool inside = inside_height && uint(column0 + offset + step_width) < uint(WIDTH);
            const int from = row0 + offset + step_height * WIDTH + step_width;
            source[f * 4 + j] = inside ? (const device half*)x + size_t(from) * CHANNELS + fm : (const device half*)zeros;
        }
        for (int channel = 0; channel < CHANNELS; channel += 16) {
            half a[8];
            half b[2][8];
            #pragma clang loop unroll(full)
            for (int i = 0; i < 2; i++) {
                const int out = fm + i * 8;
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; j++)
                    a[i * 4 + j] = out < OUT ? w[(size_t(out) * TAPS + tap) * CHANNELS + channel + fn + j] : half(0);
            }
            #pragma clang loop unroll(full)
            for (int f = 0; f < 2; f++)
            #pragma clang loop unroll(full)
            for (int i = 0; i < 2; i++)
            #pragma clang loop unroll(full)
            for (int j = 0; j < 4; j++) b[f][i * 4 + j] = source[f * 4 + j][channel + i * 8];
            msv_acemusic_tensor_mma(sum[0], sum[1], a, b[0], b[1]);
        }
    }

    #pragma clang loop unroll(full)
    for (int f = 0; f < 2; f++)
    #pragma clang loop unroll(full)
    for (int i = 0; i < 2; i++) {
        const int out = fm + i * 8;
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; j++)
            if (out < OUT) y[size_t(row0 + f * 16 + fn + j) * OUT + out] = half(sum[f][i * 4 + j] + float(bias[out]));
    }
