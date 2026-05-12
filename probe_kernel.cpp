#include <stdint.h>

extern "C" int start_probe_kernel(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes, void *stream, void *extra) {
    int64_t* in_ptr = (int64_t*)(params[0]);
    volatile uint8_t* flags = (volatile uint8_t*)(in_ptr[0]);
    
    flags[0] = 1;
    
    // 动态获取输出指针位置 (最后一个参数)
    if (nparam > 0 && params[nparam - 1] != nullptr) {
        uint8_t* out_ptr = (uint8_t*)(params[nparam - 1]);
        *out_ptr = 1;
    }
    return 0;
}

extern "C" int end_probe_kernel(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes, void *stream, void *extra) {
    int64_t* in_ptr = (int64_t*)(params[0]);
    volatile uint8_t* flags = (volatile uint8_t*)(in_ptr[0]);
    
    while (flags[1] == 0) {
        __asm__ volatile("yield" ::: "memory");
    }
    flags[1] = 0;
    
    // 动态获取输出指针位置
    if (nparam > 0 && params[nparam - 1] != nullptr) {
        uint8_t* out_ptr = (uint8_t*)(params[nparam - 1]);
        *out_ptr = 1;
    }
    return 0;
}