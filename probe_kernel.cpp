#include <stdint.h>
#include <stdio.h>
#include <unistd.h> 

extern "C" int probe_kernel(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes, void *stream, void *extra) {
    
    int64_t* in_ptr = (int64_t*)(params[0]);
    uint64_t target_addr = (uint64_t)(in_ptr[0]);

    printf(">>> [C++ Probe] Executed! Received memory address: 0x%lx\n", target_addr);
    
    printf(">>> [C++ Probe] HOLD THE LINE! Sleeping for 500ms...\n");
    fflush(stdout); 
    
    usleep(500000); 
    
    printf(">>> [C++ Probe] Sleep finished. Releasing pipeline.\n");
    fflush(stdout);

    if (target_addr != 0) {
        volatile uint8_t* flag = (volatile uint8_t*)target_addr;
        *flag = 1;
    }

    if (nparam > 1 && params[1] != nullptr) {
        uint8_t* out_ptr = (uint8_t*)(params[1]);
        *out_ptr = 1;
    }

    return 0;
}