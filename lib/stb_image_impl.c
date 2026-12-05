#define STB_IMAGE_IMPLEMENTATION
/* libmtmd also exports stb_image symbols. Keep this decoder private. */
#define STB_IMAGE_STATIC
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_GIF
#define STBI_ONLY_BMP
#define STBI_NO_LINEAR
#define STBI_NO_HDR
#include "stb_image.h"

stbi_uc *mlxserve_stbi_load_from_memory(const stbi_uc *buffer, int len,
                                       int *x, int *y, int *channels, int desired_channels) {
    return stbi_load_from_memory(buffer, len, x, y, channels, desired_channels);
}

int mlxserve_stbi_info_from_memory(const stbi_uc *buffer, int len, int *x, int *y, int *channels) {
    return stbi_info_from_memory(buffer, len, x, y, channels);
}

void mlxserve_stbi_image_free(void *pixels) {
    stbi_image_free(pixels);
}
