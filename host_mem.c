#include <stdio.h>
#include <stdint.h>
#include <pthread.h>
#include <unistd.h>
#include "acl/acl.h"

volatile uint8_t* shared_flags = NULL;

void* listener_worker(void* arg) {
    printf("[C Listener] Thread started.\n");
    int step_count = 1;
    
    while(1) {
        // 等待 NPU 的启动信号 (Start Probe)
        while (shared_flags[0] == 0) {
            __asm__ volatile("yield" ::: "memory");
        }
        
        shared_flags[0] = 0; // 重置启动信号
        
        // 模拟控制面逻辑：每 5 步执行一次耗时 IO
        if (step_count % 5 == 0) {
            printf("[C Listener] Step %d: Executing IO (2s)...\n", step_count);
            usleep(2000000); 
            printf("[C Listener] Step %d: IO Completed.\n", step_count);
        } else {
            printf("[C Listener] Step %d: Skipped IO.\n", step_count);
        }
        
        // 发送完成信号给 NPU (End Probe)
        shared_flags[1] = 1; 
        step_count++;
    }
    return NULL;
}

uint64_t alloc_pinned_mem() {
    aclError set_rt = aclrtSetDevice(0);
    
    void* host_shared_mem = NULL;
    aclError ret = aclrtMallocHost(&host_shared_mem, 64);
    if (ret != ACL_SUCCESS) return 0;
    
    shared_flags = (volatile uint8_t*)host_shared_mem;
    shared_flags[0] = 0;
    shared_flags[1] = 0;
    
    pthread_t tid;
    pthread_create(&tid, NULL, listener_worker, NULL);
    pthread_detach(tid);
    
    return (uint64_t)host_shared_mem;
}