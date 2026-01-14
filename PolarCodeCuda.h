// PolarCodeCuda.h
#pragma once

#include <cstdint>
#include <vector>
#include <stdexcept>
#include <cuda_runtime.h>
#include <bits/stdc++.h>

#include "PolarCode.h"

// ========== CUDA 错误检查（新手非常建议用） ==========
#ifndef CUDA_CHECK
#define CUDA_CHECK(call) do {                                    \
    cudaError_t _e = (call);                                     \
    if (_e != cudaSuccess) {                                     \
        throw std::runtime_error(std::string("CUDA error: ") +   \
            cudaGetErrorString(_e) + " @ " + __FILE__ + ":" +    \
            std::to_string(__LINE__));                           \
    }                                                            \
} while(0)
#endif

class PolarCodeCudaDecoder {
public:
    // 你可以先用 double 保持和 CPU 一致；后续要性能再切 float/half
    using llr_t = double;

    // max_batch：你一次 micro-batch 最多塞多少帧（B）
    PolarCodeCudaDecoder(const PolarCode& pc,
                         uint16_t list_size,
                         int max_batch,
                         bool enable_crc_check = false);

    ~PolarCodeCudaDecoder();

    // 单帧 decode（batch=1）——方便你先验证正确性
    // 输入 llr: 长度 N
    // 输出：长度 N 的 u_hat（对应原 CPU _arrayPointer_Info[l][phi]）
    // 注意：最终提取 K 个 info bit，仍可以复用你 CPU 的 channel_order_descending 做 gather
    std::vector<uint8_t> decode_scl_llr_single(const std::vector<llr_t>& llr);

    // 批量 decode：llr_batch 按 [B][N] row-major 展平
    // out_u_hat 按 [B][N] row-major 输出
    void decode_scl_llr_batch(const llr_t* h_llr_batch, int B,
                              uint8_t* h_out_u_hat);

    // 方便：直接输出 info bits（长度 K），内部会用 channel_order_descending 做 gather
    void decode_scl_llr_batch_to_info(const llr_t* h_llr_batch, int B,
                                      uint8_t* h_out_info_bits /*[B*K]*/);

private:
    // ====== 码参数（host side）======
    uint8_t  n_ = 0;
    uint16_t N_ = 0;
    uint16_t K_ = 0;
    uint16_t L_ = 0;
    uint16_t crc_ = 0;
    bool     enable_crc_ = false;

    // device buffer 是按 max_batch 预分配的，decode 时需要保证 B <= max_batch_
    int      max_batch_ = 0;

    std::vector<uint8_t>  frozen_bits_h_;
    std::vector<uint16_t> channel_order_desc_h_;

    // ====== GPU 常量/参数（device side）======
    // frozen_bits / channel_order_desc 拷到 device
    uint8_t*  d_frozen_bits_ = nullptr;          // [N]
    uint16_t* d_channel_order_desc_ = nullptr;   // [N]（只用前 K）

    // ====== 内存池：按层的“slot 池”，每层每帧最多 L 个 slot（和你 CPU 完全一致）======
    // 为了避免 device 端“指针数组”，我们把所有层的 pool 拼成一个大数组 + offset 表。
    // llr_pool_all_：包含所有 lambda 的 LLR pool
    // c_pool_all_  ：包含所有 lambda 的 C pool
    llr_t*   d_llr_pool_all_ = nullptr;
    uint8_t* d_c_pool_all_   = nullptr;

    // offsets：长度 (n+1)，表示每层在大数组里的起始 offset（单位：元素数，不是字节）
    int* d_llr_off_ = nullptr; // [n+1]
    int* d_c_off_   = nullptr; // [n+1]

    // ====== 映射/引用计数/空闲栈（这是 9.2 的核心）======
    // path_to_slot[lambda][frame][path] -> slot_index(0..L-1)
    uint16_t* d_path_to_slot_ = nullptr; // [(n+1)*maxB*L]

    // slot_refcount[lambda][frame][slot] -> refcount
    // 注意：refcount 需要原子加减。CUDA 原子操作不支持对 uint8_t 直接 atomicAdd/atomicSub，
    // 也不应对 1-byte 地址做 (unsigned int*) 强转原子（可能不对齐/结果错误）。
    // 因此这里用 32-bit 计数（unsigned int），先保证能稳定跑起来。
    unsigned int* d_slot_ref_ = nullptr; // [(n+1)*maxB*L]

    // 每层每帧一个 free stack（内容是 slot id 0..L-1），以及 top 指针
    int16_t*  d_slot_free_stack_ = nullptr; // [(n+1)*maxB*L]
    // top 也需要原子加减。CUDA 不支持对 int16_t 做 atomicAdd，因此 top 用 int。
    int*      d_slot_free_top_   = nullptr; // [(n+1)*maxB]

    // path 活跃管理（对应你 CPU 的 _activePath + _inactivePathIndices）
    uint8_t*  d_path_active_     = nullptr;  // [maxB*L] (0/1)
    int16_t*  d_path_free_stack_ = nullptr;  // [maxB*L]
    // 同理，path free top 需要原子操作，用 int。
    int*      d_path_free_top_   = nullptr;  // [maxB]

    // 路径度量 PM（对应 _pathMetric_LLR）
    llr_t*    d_pm_ = nullptr;               // [maxB*L]

    // 每条 path 的判决 u_hat（对应 _arrayPointer_Info[l][phi]）
    // 先按 CPU 的“每 path 一份数组”做，后续你想也可以把 Info 做成 pool + copy-on-write
    uint8_t*  d_info_ = nullptr;             // [maxB*L*N]

    // ====== unfrozen 时的候选/选择缓存 ======
    llr_t*    d_cand_score_  = nullptr;   // [maxB*(2L)]
    uint16_t* d_cand_parent_ = nullptr;   // [maxB*(2L)]  候选来自哪个 parent path
    uint8_t*  d_cand_bit_    = nullptr;   // [maxB*(2L)]  候选比特 0/1

    // 选择结果：每帧保留至多 L 个 survivor
    uint16_t* d_surv_parent_ = nullptr;   // [maxB*L] parent path
    uint8_t*  d_surv_bit_    = nullptr;   // [maxB*L] bit 0/1
    uint16_t* d_surv_count_  = nullptr;   // [maxB]   rho（本帧本 phi 实际保留的条数）

    // 输入/输出 buffer
    llr_t*    d_llr_in_   = nullptr;      // [maxB*N]
    uint8_t*  d_u_out_    = nullptr;      // [maxB*N] 最终输出 u_hat（best path）

    cudaStream_t stream_ = nullptr;

private:
    void alloc_device_buffers_(int max_batch);
    void free_device_buffers_();

    // host helper：从 d_u_out_ gather K 个 info bits
    void gather_info_bits_host_(const uint8_t* h_u_hat_BN, int B, uint8_t* h_info_BK);
};
