#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <unistd.h>
#include <pthread.h>
#include <sys/time.h>
#include "acl/acl.h"

uint64_t get_time_us() {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec * 1000000ULL + tv.tv_usec;
}

void* listener_thread(void* arg) {
    // volatile防止编译器把while循环优化成死循环
    volatile uint8_t* probe_flag = (volatile uint8_t*)arg;
    
    printf("[Listener] Spinlock started. Polling memory address: %p\n", probe_flag);
    printf("[Listener] Waiting for NPU signal (0 -> 1)...\n");

    while (*probe_flag == 0) {
        // 【关键细节】在 ARM64 (鲲鹏) 架构下，使用 yield 指令
        // 既能保证纳秒级响应，又能防止纯死循环把 CPU 核心彻底烧死/导致总线拥塞
        __asm__ volatile("yield" ::: "memory"); 
    }

    // 瞬间捕捉到了信号！
    uint64_t trigger_time = get_time_us();
    printf("\n======================================================\n");
    printf("[Listener] PROBE TRIGGERED! Signal caught at %lu us\n", trigger_time);
    printf("[Listener] SPDK DMA should start RIGHT NOW!\n");
    printf("======================================================\n");

    *probe_flag = 0; 
    
    return NULL;
}

int main() {
    printf("[Main] Initializing CANN Environment...\n");
    
    if (aclInit(NULL) != ACL_SUCCESS) {
        fprintf(stderr, "aclInit failed\n");
        return -1;
    }
    aclrtSetDevice(0);
    aclrtContext context;
    aclrtCreateContext(&context, 0);

    void* host_shared_mem = NULL;
    // 申请 64 字节（对齐 CPU 的 Cache Line 大小，防止伪共享降低性能）
    // 这块内存是双视角的：CPU 可以直接读，NPU 可以通过 PCIe 直接写！
    aclError ret = aclrtMallocHost(&host_shared_mem, 64);
    if (ret != ACL_SUCCESS) {
        fprintf(stderr, "aclrtMallocHost failed\n");
        return -1;
    }

    // 将指针转换为 volatile uint8_t* (1个字节)
    volatile uint8_t* probe_flag = (volatile uint8_t*)host_shared_mem;
    *probe_flag = 0; // 初始化为 0

    printf("[Main] Pinned memory successfully allocated.\n");

    pthread_t tid;
    pthread_create(&tid, NULL, listener_thread, (void*)probe_flag);

    // 模拟 NPU 前向传播耗时
    printf("\n[Main] Model Forward Pass started. Simulating NPU computation for 3 seconds...\n");
    sleep(3);

    // 模拟 NPU 探针算子执行 
    uint64_t write_time = get_time_us();
    printf("[Main] Forward Pass ended at %lu us. NPU writing '1' to memory...\n", write_time);
    
    *probe_flag = 1;

    pthread_join(tid, NULL);

    aclrtFreeHost(host_shared_mem);
    aclrtDestroyContext(context);
    aclrtResetDevice(0);
    aclFinalize();
    
    printf("[Main] Demo Finished Successfully.\n");
    return 0;
}