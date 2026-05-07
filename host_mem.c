#include <stdio.h>
#include <stdint.h>
#include <pthread.h>
#include <sys/time.h>
#include "acl/acl.h"

volatile uint8_t* global_flag = NULL;

uint64_t get_time_us() {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec * 1000000ULL + tv.tv_usec;
}

// 真实的异步 I/O 扳机线程！
void* listener_worker(void* arg) {
    printf("[C Listener] Background thread started, watching NPU signals...\n");
    int step_count = 1;
    
    // 无限循环，死盯每一个 Step
    while(1) {
        while (*global_flag == 0) {
            __asm__ volatile("yield" ::: "memory");
        }
        
        uint64_t trigger_time = get_time_us();
        printf("\n======================================================\n");
        printf(">>> [C Listener] NPU PROBE FIRED for Step %d at %lu us!\n", step_count, trigger_time);
        printf(">>> [C Listener] Forward Pass Ended. SPDK DMA can start NOW!\n");
        printf("======================================================\n");
        
        // 重置 Flag，准备迎接下一个 Step 的信号
        *global_flag = 0; 
        step_count++;
    }
    return NULL;
}

uint64_t alloc_pinned_mem() {
    // 绑定当前上下文
    aclError set_rt = aclrtSetDevice(0);
    
    void* host_shared_mem = NULL;
    aclError ret = aclrtMallocHost(&host_shared_mem, 64);
    if (ret != ACL_SUCCESS) return 0;
    
    global_flag = (volatile uint8_t*)host_shared_mem;
    *global_flag = 0;
    
    // 启动后台轮询线程，并将其与主线程分离 (Detach)
    pthread_t tid;
    pthread_create(&tid, NULL, listener_worker, NULL);
    pthread_detach(tid);
    
    return (uint64_t)host_shared_mem;
}