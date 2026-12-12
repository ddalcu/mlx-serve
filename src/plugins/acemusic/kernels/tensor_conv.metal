    // A stride-1 2-D convolution as the implicit GEMM [positions, taps * channels] @ [taps * channels, OUT] on the
    // tensor matmul primitive (the reference's `tensor_conv.py`). A simdgroup owns 32 output positions by 32 output
    // channels; pairs of threadgroups along x share their output columns. Output channels come in up to two groups
    // with their own low padding along the width (the phases of a transposed convolution, stored interleaved).
    // Epilogue: bias, then SHORTCUT (at the input resolution, per phase), SNAKE (this layer's, per column), and
    // SNAKE_NEXT (the next block's, a second output z).
    const uint3 block = threadgroup_position_in_grid;
    const uint group = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int block_row = (int(block.y) << 1) + (int(block.x) & 1);
    const int block_column = int(block.x) >> 1;
    const int row0 = block_row * 64 + 32 * int(group / 4);
    const int col0 = block_column * 128 + 32 * int(group % 4);
    if (row0 >= POSITIONS || col0 >= OUT) return;
    // This thread's values inside a 16x16 fragment: rows fm, fm + 8; columns fn .. fn + 3.
    const int quad = int(lane >> 2);
    const int fm = (quad & 4) | int((lane >> 1) & 3);
    const int fn = ((quad & 2) | int(lane & 1)) * 4;

    int position[4];
    int height[4];
    int column[4];
    const device half* origin[4];
    #pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) {
        position[r] = row0 + (r >> 1) * 16 + fm + (r & 1) * 8;
        column[r] = position[r] & (WIDTH - 1);
        height[r] = (position[r] >> LOG_WIDTH) & (HEIGHT - 1);
        origin[r] = (const device half*)x + size_t(position[r]) * CHANNELS + fn;
    }
    const int low_width = col0 >= GROUP_OUT ? LOW_WIDTH_1 : LOW_WIDTH_0;

    float sum[2][2][8];
    #pragma clang loop unroll(full)
    for (int m = 0; m < 2; m++)
    #pragma clang loop unroll(full)
    for (int n = 0; n < 2; n++)
    #pragma clang loop unroll(full)
    for (int i = 0; i < 8; i++) sum[m][n][i] = 0;

    for (int tap_height = 0; tap_height < KERNEL_HEIGHT; tap_height++)
    for (int tap_width = 0; tap_width < KERNEL_WIDTH; tap_width++) {
        const int tap = tap_height * KERNEL_WIDTH + tap_width;
        const int step_height = tap_height - LOW_HEIGHT;
        const int step_width = tap_width - low_width;
        const int shift = (step_height * WIDTH + step_width) * CHANNELS;
        // A tap outside the image reads zeros.
        const device half* row[4];
        #pragma clang loop unroll(full)
        for (int r = 0; r < 4; r++) {
            const bool inside = uint(height[r] + step_height) < uint(HEIGHT) && uint(column[r] + step_width) < uint(WIDTH);
            row[r] = inside ? origin[r] + shift : (const device half*)zeros + fn;
        }
        const device half* weight = (const device half*)w + (size_t(tap) * CHANNELS + fm) * OUT + col0 + fn;
        for (int channel = 0; channel < CHANNELS; channel += 32) {
            half a[2][2][8];
            half b[2][2][8];
            #pragma clang loop unroll(full)
            for (int m = 0; m < 2; m++)
            #pragma clang loop unroll(full)
            for (int k = 0; k < 2; k++)
            #pragma clang loop unroll(full)
            for (int i = 0; i < 2; i++) {
                const device half* source = row[m * 2 + i] + (channel + k * 16);
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; j++) a[m][k][i * 4 + j] = source[j];
            }
            #pragma clang loop unroll(full)
            for (int k = 0; k < 2; k++)
            #pragma clang loop unroll(full)
            for (int n = 0; n < 2; n++)
            #pragma clang loop unroll(full)
            for (int i = 0; i < 2; i++) {
                const device half* source = weight + ((channel + k * 16 + i * 8) * OUT + n * 16);
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; j++) b[k][n][i * 4 + j] = source[j];
            }
            #pragma clang loop unroll(full)
            for (int m = 0; m < 2; m++)
            #pragma clang loop unroll(full)
            for (int k = 0; k < 2; k++)
                msv_acemusic_tensor_mma(sum[m][0], sum[m][1], a[m][k], b[k][0], b[k][1]);
        }
    }

    #pragma clang loop unroll(full)
    for (int m = 0; m < 2; m++)
    #pragma clang loop unroll(full)
    for (int n = 0; n < 2; n++)
    #pragma clang loop unroll(full)
    for (int i = 0; i < 2; i++) {
        const int r = m * 2 + i;
        const int first = col0 + n * 16 + fn;
        const size_t at = size_t(position[r]) * OUT + first;
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; j++) {
            float value = sum[m][n][i * 4 + j] + float(bias[first + j]);
            if (SHORTCUT) value += float(shortcut[size_t(position[r]) * SHORTCUT_CHANNELS + ((first + j) & (SHORTCUT_CHANNELS - 1))]);
            if (SNAKE) {
                // On the value as it would have been stored, per frequency bin.
                value = float(half(value));
                const float wave = sin(value * float(alpha[column[r]]));
                value = fma(float(inverse_beta[column[r]]) * wave, wave, value);
            }
            if (SNAKE_NEXT) {
                // In the interleaved layout a value's bin is its column times the phases, plus its phase.
                const float stored = float(half(value));
                const int bin = column[r] * PHASES + ((first + j) / SHORTCUT_CHANNELS);
                const float wave = sin(stored * float(next_alpha[bin]));
                z[at + j] = half(fma(float(next_inverse_beta[bin]) * wave, wave, stored));
            }
            y[at + j] = half(value);
        }
    }
