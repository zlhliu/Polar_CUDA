// PolarCodeCuda.cu
#include "PolarCodeCuda.h"
#include <algorithm>
#include <cmath>
#include <limits>

// ========================
// 设备端：索引/辅助函数
// ========================

// 计算 (lambda, frame, path) 在 path_to_slot 数组中的线性下标
__device__ __forceinline__
int idx_path_to_slot(int lambda, int frame, int path, int B, int L) {
    return ((lambda * B + frame) * L + path);
}

// 计算 (lambda, frame, slot) 在 slot_ref / free_stack 的线性下标
__device__ __forceinline__
int idx_slot(int lambda, int frame, int slot, int B, int L) {
    return ((lambda * B + frame) * L + slot);
}

// 计算 (lambda, frame) 在 free_top 的线性下标
__device__ __forceinline__
int idx_lambda_frame(int lambda, int frame, int B) {
    return (lambda * B + frame);
}

// LLR pool：取某层、某帧、某 slot、某元素 idx 的地址
__device__ __forceinline__
int llr_pool_index(int lambda, int frame, int slot, int idx,
    const int* llr_off, int n, int B, int L) {
    int size = 1 << (n - lambda); // 这一层 LLR 长度
    int base = llr_off[lambda];
    return base + ((frame * L + slot) * size + idx);
}

// C pool：取某层、某帧、某 slot、某元素 idx 的地址
__device__ __forceinline__
int c_pool_index(int lambda, int frame, int slot, int idx,
    const int* c_off, int n, int B, int L) {
    int size = 2 * (1 << (n - lambda)); // 这一层 C 长度（interleaving：2*size_lambda）
    int base = c_off[lambda];
    return base + ((frame * L + slot) * size + idx);
}

// 计算 trailing zeros（phi 末尾 0 个数）——用于把递归转迭代
__device__ __forceinline__
int tz_count_u32(unsigned int x) {
#if __CUDA_ARCH__
    return __ffs(x) - 1; // ffs 返回最低位 1 的位置（1-based）
#else
    // host fallback（理论不会走到）
    int c = 0; while (((x >> c) & 1u) == 0u && c < 32) ++c; return c;
#endif
}

// ============ 9.2 核心：free slot 栈（每层每帧一个）===========
// pop 一个 slot（返回 0..L-1）
// 注意：这里用 atomicSub，适合“多个 block 同一帧同一层”同时 pop 的情况
__device__ __forceinline__
int pop_slot(int lambda, int frame, int B, int L,
    int* free_top, int16_t* free_stack) {
    int lf = idx_lambda_frame(lambda, frame, B);
    int old_top = atomicAdd(&free_top[lf], -1);
    // old_top 是 pop 前的 top 值
    if (old_top < 0) return -1; // 空（理论上不该发生）
    int base = (lf * L);
    return (int)free_stack[base + old_top];
}

__device__ __forceinline__
void push_slot(int lambda, int frame, int slot, int B, int L,
    int* free_top, int16_t* free_stack) {
    int lf = idx_lambda_frame(lambda, frame, B);
    int new_top = atomicAdd(&free_top[lf], +1) + 1;
    int base = (lf * L);
    free_stack[base + new_top] = (int16_t)slot;
}

// ============ 9.2 核心：copy-on-write（同时复制 LLR + C）===========
// “确保 (lambda, frame, path) 对应的 slot 是独占的”
// 如果 refcount>1：分配新 slot，把旧 slot 的 LLR/C 拷过去，refcount--，新 slot ref=1，更新映射。
// 注意：为了避免同一个 path/lambda 被多个线程重复做 ensure_unique，建议由一个线程做，结果 broadcast。
template<typename llr_t>
__device__ __forceinline__
int ensure_unique_slot(int lambda, int frame, int path,
    int n, int B, int L,
    const int* llr_off, const int* c_off,
    uint16_t* path_to_slot,
    unsigned int* slot_ref,
    int* slot_free_top,
    int16_t* slot_free_stack,
    llr_t* llr_pool_all,
    uint8_t* c_pool_all) {

    int p2s = idx_path_to_slot(lambda, frame, path, B, L);
    int old_slot = (int)path_to_slot[p2s];

    int sidx = idx_slot(lambda, frame, old_slot, B, L);
    unsigned int rc = slot_ref[sidx];

    if (rc == 1) return old_slot; // 已经独占

    // 需要 copy-on-write（注意：本参考实现假定由单个线程调用 ensure_unique_slot；
    // 为了“先跑起来”，这里用串行拷贝，避免 __syncthreads 相关的死锁/竞态。）
    int new_slot = pop_slot(lambda, frame, B, L, slot_free_top, slot_free_stack);
    if (new_slot < 0) return old_slot; // 理论不该发生，先容错

    int llr_size = 1 << (n - lambda);
    int c_size = 2 * llr_size;

    // 拷贝 LLR（串行）
    for (int i = 0; i < llr_size; ++i) {
        int src = llr_pool_index(lambda, frame, old_slot, i, llr_off, n, B, L);
        int dst = llr_pool_index(lambda, frame, new_slot, i, llr_off, n, B, L);
        llr_pool_all[dst] = llr_pool_all[src];
    }
    // 拷贝 C（串行）
    for (int i = 0; i < c_size; ++i) {
        int src = c_pool_index(lambda, frame, old_slot, i, c_off, n, B, L);
        int dst = c_pool_index(lambda, frame, new_slot, i, c_off, n, B, L);
        c_pool_all[dst] = c_pool_all[src];
    }

    // 更新 refcount + 映射（refcount 用原子；新 slot 仅当前线程持有）
    atomicSub(&slot_ref[sidx], 1);
    int nidx = idx_slot(lambda, frame, new_slot, B, L);
    slot_ref[nidx] = 1;
    path_to_slot[p2s] = (uint16_t)new_slot;
    return new_slot;
}


// ============ ensure_unique_slot（block 内并行 CoW）===========
// “确保 (lambda, frame, path) 对应的 slot 是独占的”
// - 若 refcount==1：直接返回 old_slot（无需复制）
// - 若 refcount>1：分配 new_slot，把 old_slot 的 LLR/C 并行拷贝到 new_slot，然后把本 path 的映射切到 new_slot
//   最后 old_slot 的 refcount--（如果变 0，则回收 old_slot）
//
// ⚠️重要约束：该函数内部使用了 __syncthreads()，因此 **必须由同一个 block 内的所有线程一起调用**，
//              不能把它放在 if(threadIdx.x==0) 里，也不能放在会产生线程分歧的分支里。
template<typename llr_t>
__device__ __forceinline__
int ensure_unique_slot_block(int lambda, int frame, int path,
    int n, int B, int L,
    const int* llr_off, const int* c_off,
    uint16_t* path_to_slot,
    unsigned int* slot_ref,
    int* slot_free_top,
    int16_t* slot_free_stack,
    llr_t* llr_pool_all,
    uint8_t* c_pool_all) {

    __shared__ int          sh_old_slot;
    __shared__ int          sh_new_slot;
    __shared__ unsigned int sh_rc;

    int p2s = idx_path_to_slot(lambda, frame, path, B, L);

    // 1) thread0 读 old_slot + rc，并决定是否需要 CoW
    if (threadIdx.x == 0) {
        sh_old_slot = (int)path_to_slot[p2s];
        int sidx = idx_slot(lambda, frame, sh_old_slot, B, L);
        sh_rc = slot_ref[sidx];
        sh_new_slot = sh_old_slot;

        if (sh_rc > 1u) {
            int ns = pop_slot(lambda, frame, B, L, slot_free_top, slot_free_stack);
            if (ns >= 0) sh_new_slot = ns;
            // ns<0 属于异常情况：不复制，继续用 old_slot（容错）
        }
    }
    __syncthreads();

    // 注意，不同block之间竞争slot的关系是不知道的，所以rc=2的时候，会导致两个block去取得新的slot，所以可能同时进
    // 入pop_slot，此时原本的slot的rc变成0

    // 不需要 CoW 或者分配失败：直接返回 old_slot
    if (sh_rc <= 1u || sh_new_slot == sh_old_slot) {
        return sh_old_slot;
    }

    // 2) block 内并行拷贝 LLR/C
    const int llr_size = 1 << (n - lambda);
    const int c_size = 2 * llr_size;

    for (int i = threadIdx.x; i < llr_size; i += blockDim.x) {
        int src = llr_pool_index(lambda, frame, sh_old_slot, i, llr_off, n, B, L);
        int dst = llr_pool_index(lambda, frame, sh_new_slot, i, llr_off, n, B, L);
        llr_pool_all[dst] = llr_pool_all[src];
    }

    for (int i = threadIdx.x; i < c_size; i += blockDim.x) {
        int src = c_pool_index(lambda, frame, sh_old_slot, i, c_off, n, B, L);
        int dst = c_pool_index(lambda, frame, sh_new_slot, i, c_off, n, B, L);
        c_pool_all[dst] = c_pool_all[src];
    }
    __syncthreads();

    // 3) thread0：切映射 + 更新 refcount（顺序很关键，避免“还在拷贝就被回收”）
    if (threadIdx.x == 0) {
        // 先把本 path 映射切到 new_slot
        path_to_slot[p2s] = (uint16_t)sh_new_slot;

        // new_slot 现在只被当前 path 持有，refcount=1
        int nidx = idx_slot(lambda, frame, sh_new_slot, B, L);
        atomicExch(&slot_ref[nidx], 1u);

        // old_slot 少一个引用；如果变 1，回收 old_slot
        // 对于某一个block而言，old_slot可能会是0，但是不同block使用同一个slot栈的时候，返回不同数值，所以old_slot不会同时为0
        int sidx = idx_slot(lambda, frame, sh_old_slot, B, L);

        // 注意到，atomicSub发生在复制之后，所以当判断old=1开始push的时候，之前的path都已经复制好了
        unsigned int old = atomicSub(&slot_ref[sidx], 1u);
        if (old == 1u) {
            push_slot(lambda, frame, sh_old_slot, B, L, slot_free_top, slot_free_stack);
        }
    }
    __syncthreads();

    return sh_new_slot;
}

// ============ ensure_unique_slot（thread0-only wrapper）===========
// 用于“单线程”场景（例如 ApplySelection/SelectTopL 这种 block 内只让 thread0 工作的 kernel）。
// 注意：这个 wrapper **只能**在“保证只有一个线程会调用”的路径里使用；否则请用 ensure_unique_slot_block。
template<typename llr_t>
__device__ __forceinline__
int ensure_unique_slot_thread0(int lambda, int frame, int path,
    int n, int B, int L,
    const int* llr_off, const int* c_off,
    uint16_t* path_to_slot,
    unsigned int* slot_ref,
    int* slot_free_top,
    int16_t* slot_free_stack,
    llr_t* llr_pool_all,
    uint8_t* c_pool_all) {
    return ensure_unique_slot<llr_t>(lambda, frame, path,
        n, B, L,
        llr_off, c_off,
        path_to_slot, slot_ref,
        slot_free_top, slot_free_stack,
        llr_pool_all, c_pool_all);
}

// ============ path free stack（每帧一个）===========
__device__ __forceinline__
int pop_path(int frame, int B, int L, int* path_free_top, int16_t* path_free_stack) {
    int old_top = atomicAdd(&path_free_top[frame], -1);
    if (old_top < 0) return -1;
    return (int)path_free_stack[frame * L + old_top];
}

__device__ __forceinline__
void push_path(int frame, int path, int B, int L, int* path_free_top, int16_t* path_free_stack) {
    int new_top = atomicAdd(&path_free_top[frame], +1) + 1;
    path_free_stack[frame * L + new_top] = (int16_t)path;
}

// ============ clonePath / killPath（语义对齐 CPU）===========
// clone：给 new_path 分配 path id，并让它引用 parent 的所有层 slot（refcount++）
template<typename llr_t>
__device__ __forceinline__
int clone_path(int frame, int parent_path,
    int n, int B, int L,
    uint16_t* path_to_slot, unsigned int* slot_ref,
    int* path_free_top, int16_t* path_free_stack,
    uint8_t* path_active,
    llr_t* pm,
    uint8_t* info, int N) {

    int new_path = pop_path(frame, B, L, path_free_top, path_free_stack);
    if (new_path < 0) return -1;

    // 标记 active
    path_active[frame * L + new_path] = 1;
    pm[frame * L + new_path] = pm[frame * L + parent_path];

    // 复制 info[0..phi-1] 在 ApplySelection 里做（因为需要 phi）
    // 这里先不动

    // 映射所有层的 slot，并 refcount++
    for (int lambda = 0; lambda <= n; ++lambda) {
        int p_old = idx_path_to_slot(lambda, frame, parent_path, B, L);
        int p_new = idx_path_to_slot(lambda, frame, new_path, B, L);
        uint16_t slot = path_to_slot[p_old];
        path_to_slot[p_new] = slot;

        int sidx = idx_slot(lambda, frame, (int)slot, B, L);
        atomicAdd(&slot_ref[sidx], 1u);
    }

    return new_path;
}

__device__ __forceinline__
void kill_path(int frame, int path,
    int n, int B, int L,
    uint16_t* path_to_slot, unsigned int* slot_ref,
    int* slot_free_top, int16_t* slot_free_stack,
    int* path_free_top, int16_t* path_free_stack,
    uint8_t* path_active) {

    path_active[frame * L + path] = 0;
    push_path(frame, path, B, L, path_free_top, path_free_stack);

    // 每一层 slot_ref--，如果到 0，回收到该层 free_stack
    for (int lambda = 0; lambda <= n; ++lambda) {
        int p2s = idx_path_to_slot(lambda, frame, path, B, L);
        int slot = (int)path_to_slot[p2s];
        int sidx = idx_slot(lambda, frame, slot, B, L);
        unsigned int old = atomicSub(&slot_ref[sidx], 1u);
        if (old == 1) {
            // refcount 从 1 -> 0，slot 可回收
            push_slot(lambda, frame, slot, B, L, slot_free_top, slot_free_stack);
        }
    }
}

// ========================
// kernel：初始化一个 batch
// ========================
template<typename llr_t>
__global__
void k_init_batch(int n, int N, int B, int L,
    const llr_t* llr_in,  // [B*N]
    uint16_t* path_to_slot,
    unsigned int* slot_ref,
    int16_t* slot_free_stack,
    int* slot_free_top,
    int16_t* path_free_stack,
    int* path_free_top,
    uint8_t* path_active,
    llr_t* pm,
    uint8_t* info,
    const int* llr_off, const int* c_off,
    llr_t* llr_pool_all,
    uint8_t* c_pool_all) {

    int frame = blockIdx.x;
    if (frame >= B) return;

    // 1) 初始化 path free stack：0..L-1
    if (threadIdx.x == 0) {
        for (int i = 0; i < L; ++i) path_free_stack[frame * L + i] = (int16_t)i;
        path_free_top[frame] = (L - 1);
        for (int l = 0; l < L; ++l) path_active[frame * L + l] = 0;
    }
    __syncthreads();

    // 2) 初始化每层的 slot free stack：0..L-1，refcount=0
    for (int lambda = 0; lambda <= n; ++lambda) {
        int lf = idx_lambda_frame(lambda, frame, B);
        int base = lf * L;

        for (int i = threadIdx.x; i < L; i += blockDim.x) {
            slot_free_stack[base + i] = (int16_t)i;
            slot_ref[base + i] = 0;
        }
        if (threadIdx.x == 0) slot_free_top[lf] = (L - 1);
        __syncthreads();
    }

    // 3) assignInitialPath：pop 一个 path + 每层 pop 一个 slot
    __shared__ int init_path;
    if (threadIdx.x == 0) {
        init_path = pop_path(frame, B, L, path_free_top, path_free_stack);
        path_active[frame * L + init_path] = 1;
        pm[frame * L + init_path] = (llr_t)0;
    }
    __syncthreads();

    int l = init_path;

    // 每层分配 slot，并建立映射 + refcount=1
    for (int lambda = 0; lambda <= n; ++lambda) {
        __shared__ int slot;
        if (threadIdx.x == 0) slot = pop_slot(lambda, frame, B, L, slot_free_top, slot_free_stack);
        __syncthreads();

        int p2s = idx_path_to_slot(lambda, frame, l, B, L);
        if (threadIdx.x == 0) {
            path_to_slot[p2s] = (uint16_t)slot;
            int sidx = idx_slot(lambda, frame, slot, B, L);
            slot_ref[sidx] = 1;
        }
        __syncthreads();

        // 重要：把该层该 slot 的 C 数组清零。
        // 否则在 g(...) 计算时会读取到未初始化的 u_p（cudaMalloc 不会置零），导致译码错误。
        int c_size = 2 * (1 << (n - lambda));
        for (int i = threadIdx.x; i < c_size; i += blockDim.x) {
            int cidx = c_pool_index(lambda, frame, slot, i, c_off, n, B, L);
            c_pool_all[cidx] = 0;
        }
        __syncthreads();
    }

    // 4) 把输入 llr 写到 lambda=0 的 LLR 数组
    // 对齐 CPU：llr_0[beta] = llr[beta]
    int slot0 = (int)path_to_slot[idx_path_to_slot(0, frame, l, B, L)];
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        int dst = llr_pool_index(0, frame, slot0, i, llr_off, n, B, L);
        llr_pool_all[dst] = llr_in[frame * N + i];
    }

    // info 清零（按 [L*N] 扁平化清零）
    for (int idx = threadIdx.x; idx < L * N; idx += blockDim.x) {
        info[(frame * L * N) + idx] = 0;
    }
}

// ========================
// kernel：CalcLLR（递归转迭代）
// 每个 block 处理一个 (frame, path)
// ========================
template<typename llr_t>
__global__
void k_calc_llr(int n, int N, int B, int L, int phi,
    uint16_t* path_to_slot,
    unsigned int* slot_ref,
    int* slot_free_top,
    int16_t* slot_free_stack,
    const int* llr_off, const int* c_off,
    llr_t* llr_pool_all,
    uint8_t* c_pool_all,
    const uint8_t* path_active) {

    int frame = blockIdx.x;
    int path = blockIdx.y;
    if (frame >= B || path >= L) return;
    if (path_active[frame * L + path] == 0) return;

    // trailing zeros 决定需要更新到多深（对应递归）
    int tz = (phi == 0) ? n : min(tz_count_u32((unsigned)phi), n);
    int lambda_start = max(1, n - tz);

    for (int lambda = lambda_start; lambda <= n; ++lambda) {
        int phi_local = (phi >> (n - lambda)) & 1;
        int group = 1 << (n - lambda);

        // 写 llr_lambda：必须 ensure_unique(lambda) —— block 内并行 CoW
        int slot = ensure_unique_slot_block<llr_t>(lambda, frame, path,
            n, B, L,
            llr_off, c_off,
            path_to_slot, slot_ref,
            slot_free_top, slot_free_stack,
            llr_pool_all, c_pool_all);

        // 取 llr_lambda / llr_lambda_1 / c_lambda 的起始指针（用 index 访问即可）
        // 实际上，和slot是一个
        int slot_l1 = (int)path_to_slot[idx_path_to_slot(lambda - 1, frame, path, B, L)];
        /*int slot_c = (int)path_to_slot[idx_path_to_slot(lambda, frame, path, B, L)];*/

        // TODO：继续
        // f / g 更新（对齐你 cpp 里的实现：索引是 2*beta 和 2*beta+1）
        for (int beta = threadIdx.x; beta < group; beta += blockDim.x) {
            llr_t a = llr_pool_all[llr_pool_index(lambda - 1, frame, slot_l1, 2 * beta, llr_off, n, B, L)];
            llr_t b = llr_pool_all[llr_pool_index(lambda - 1, frame, slot_l1, 2 * beta + 1, llr_off, n, B, L)];

            llr_t out;
            if (phi_local == 0) {
                // f
                // 和 CPU 一样：|a|/|b| 小则用 log/exp，太大用 min-sum 近似防溢出
                llr_t ma = fabs((double)a), mb = fabs((double)b);
                if (40.0 > max(ma, mb)) {
                    out = (llr_t)log((exp((double)(a + b)) + 1.0) /
                        (exp((double)a) + exp((double)b)));
                }
                else {
                    llr_t sa = (a < 0) ? (llr_t)-1 : (llr_t)1;
                    llr_t sb = (b < 0) ? (llr_t)-1 : (llr_t)1;
                    out = sa * sb * (llr_t)min(ma, mb);
                }
            }
            else {
                // g：u_p = c_lambda[2*beta]
                int cidx = c_pool_index(lambda, frame, slot, 2 * beta, c_off, n, B, L);
                uint8_t u_p = c_pool_all[cidx];
                out = (llr_t)(1 - 2 * (int)u_p) * a + b;
            }

            int dst = llr_pool_index(lambda, frame, slot, beta, llr_off, n, B, L);
            llr_pool_all[dst] = out;
        }
        __syncthreads();
    }
}

// ========================
// kernel：FrozenBit（对应 continuePaths_FrozenBit）
// 每个 block 处理一个 (frame, path)
// ========================
template<typename llr_t>
__global__
void k_continue_frozen(int n, int N, int B, int L, int phi,
    uint16_t* path_to_slot,
    unsigned int* slot_ref,
    int* slot_free_top,
    int16_t* slot_free_stack,
    const int* llr_off, const int* c_off,
    llr_t* llr_pool_all,
    uint8_t* c_pool_all,
    llr_t* pm,
    uint8_t* info,
    const uint8_t* path_active) {

    int frame = blockIdx.x;
    int path = blockIdx.y;
    if (frame >= B || path >= L) return;
    if (path_active[frame * L + path] == 0) return;

    // 写 C(n) 的 c_m[phi%2]：需要 ensure_unique(n) —— block 内并行 CoW
    int slotn = ensure_unique_slot_block<llr_t>(n, frame, path,
        n, B, L,
        llr_off, c_off,
        path_to_slot, slot_ref,
        slot_free_top, slot_free_stack,
        llr_pool_all, c_pool_all);
    if (threadIdx.x == 0) {
        int idx = c_pool_index(n, frame, slotn, (phi & 1), c_off, n, B, L);
        c_pool_all[idx] = 0;
    }

    // PM += log(1 + exp(-llr_root))
    if (threadIdx.x == 0) {
        // ensure_unique_slot 可能把 lambda=n 的 slot 换成新的，因此这里直接用 slotn 读 root LLR
        llr_t llr_root = llr_pool_all[llr_pool_index(n, frame, slotn, 0, llr_off, n, B, L)];
        pm[frame * L + path] += (llr_t)log(1.0 + exp(-(double)llr_root));
        // info 的布局是 [B][L][N] 展平：每条 (frame,path) 有一段长度 N 的 u_hat
        info[(frame * L + path) * N + phi] = 0;
    }
}

// ========================
// kernel：MakeCandidates（对应 continuePaths_UnfrozenBit 的 probForks）
// 输出 2L 个候选（score 越大越好）
// ========================
template<typename llr_t>
__global__
void k_make_candidates(int n, int B, int L, int phi,
    const uint16_t* path_to_slot,
    const int* llr_off,
    const llr_t* llr_pool_all,
    const llr_t* pm,
    const uint8_t* path_active,
    llr_t* cand_score, uint16_t* cand_parent, uint8_t* cand_bit) {

    int frame = blockIdx.x;
    int path = blockIdx.y;
    if (frame >= B || path >= L) return;

    int out0 = frame * (2 * L) + (2 * path);
    int out1 = out0 + 1;

    if (path_active[frame * L + path] == 0) {
        // 用一个足够小的值表示无效候选（避免 device 端依赖 std::numeric_limits）
        cand_score[out0] = (llr_t)-1e300;
        cand_score[out1] = (llr_t)-1e300;
        cand_parent[out0] = cand_parent[out1] = (uint16_t)path;
        cand_bit[out0] = 0; cand_bit[out1] = 1;
        return;
    }

    int slot_llr = (int)path_to_slot[idx_path_to_slot(n, frame, path, B, L)];
    llr_t llr_root = llr_pool_all[llr_pool_index(n, frame, slot_llr, 0, llr_off, n, B, L)];
    llr_t pm0 = pm[frame * L + path];

    // 和 CPU 对齐：
    // probForks[2l]   = -(PM + log(1+exp(-llr)))
    // probForks[2l+1] = -(PM + log(1+exp(+llr)))
    llr_t score0 = -(pm0 + (llr_t)log(1.0 + exp(-(double)llr_root)));
    llr_t score1 = -(pm0 + (llr_t)log(1.0 + exp((double)llr_root)));

    cand_score[out0] = score0;
    cand_score[out1] = score1;
    cand_parent[out0] = cand_parent[out1] = (uint16_t)path;
    cand_bit[out0] = 0;
    cand_bit[out1] = 1;
}

// ========================
// kernel：SelectTopL（每帧一个 block）
// 先给框架：用“简单排序”占位（L<=32 时 2L<=64），后续你可以替换成 bitonic/warp sort
// 输出：surv_parent[k], surv_bit[k], surv_count=rho
// ========================
template<typename llr_t>
__global__
void k_select_topL(int B, int L,
    const uint8_t* path_active,
    const llr_t* cand_score, const uint16_t* cand_parent, const uint8_t* cand_bit,
    uint16_t* surv_parent, uint8_t* surv_bit, uint16_t* surv_count) {

    int frame = blockIdx.x;
    if (frame >= B) return;

    // 只让一个线程做（框架先这样；后续优化再并行化/bitonic）
    if (threadIdx.x != 0) return;

    // 计算 active_count -> rho = min(L, 2*active_count)
    int active_cnt = 0;
    for (int l = 0; l < L; ++l) active_cnt += (path_active[frame * L + l] != 0);
    int rho = min(L, 2 * active_cnt);
    surv_count[frame] = (uint16_t)rho;

    // 把 2L 个候选拉到本地数组并排序（按 score 降序）
    const int M = 64; // 2L 最大 64（假设 L<=32）
    llr_t score[M];
    int idx[M];
    for (int i = 0; i < 2 * L; ++i) {
        score[i] = cand_score[frame * (2 * L) + i];
        idx[i] = i;
    }

    // 简单选择排序（框架用；后续替换 bitonic）
    for (int i = 0; i < rho; ++i) {
        int best = i;
        for (int j = i + 1; j < 2 * L; ++j) {
            if (score[j] > score[best]) best = j;
        }
        // swap
        llr_t ts = score[i]; score[i] = score[best]; score[best] = ts;
        int   ti = idx[i];   idx[i] = idx[best];   idx[best] = ti;
    }

    // 写出 survivor 列表
    for (int k = 0; k < rho; ++k) {
        int ci = idx[k];
        surv_parent[frame * L + k] = cand_parent[frame * (2 * L) + ci];
        surv_bit[frame * L + k] = cand_bit[frame * (2 * L) + ci];
    }
    // rho..L-1 标成无效
    for (int k = rho; k < L; ++k) {
        surv_parent[frame * L + k] = 0xFFFF;
        surv_bit[frame * L + k] = 0;
    }
}

// ========================
// kernel：ApplySelection（每帧一个 block）
// 这里实现 CPU continuePaths_UnfrozenBit 的“kill/clone/写 decision/更新 PM/复制 info”语义。
// 重点：clone/kill 使用 9.2 的 pool+refcount，不复制 LLR/C；只有写某层时才 copy-on-write。
// ========================
template<typename llr_t>
__global__
void k_apply_selection(int n, int N, int B, int L, int phi,
    // 9.2 pool stuff
    uint16_t* path_to_slot,
    unsigned int* slot_ref,
    int* slot_free_top,
    int16_t* slot_free_stack,
    int* path_free_top,
    int16_t* path_free_stack,
    uint8_t* path_active,
    const int* llr_off, const int* c_off,
    llr_t* llr_pool_all,
    uint8_t* c_pool_all,
    llr_t* pm,
    uint8_t* info,
    // survivor list
    const uint16_t* surv_parent, const uint8_t* surv_bit, const uint16_t* surv_count) {

    int frame = blockIdx.x;
    if (frame >= B) return;
    if (threadIdx.x != 0) return; // 框架：一个线程做（L 很小）

    // 1) 把 survivor 列表转成 contForks[2L]（和 CPU 一样）
    // contForks[2*l + b] = 1 表示 parent path l 的分支 b 被保留
    uint8_t contForks[64] = { 0 }; // 2L<=64
    int rho = (int)surv_count[frame];
    for (int k = 0; k < rho; ++k) {
        uint16_t p = surv_parent[frame * L + k];
        uint8_t  b = surv_bit[frame * L + k];
        if (p != 0xFFFF && p < (uint16_t)L) contForks[2 * p + b] = 1;
    }

    // 2) kill：两个分支都不保留的 path
    for (int l = 0; l < L; ++l) {
        if (path_active[frame * L + l] == 0) continue;
        if (contForks[2 * l] == 0 && contForks[2 * l + 1] == 0) {
            kill_path(frame, l, n, B, L,
                path_to_slot, slot_ref,
                slot_free_top, slot_free_stack,
                path_free_top, path_free_stack,
                path_active);
        }
    }

    // 3) 对每个 parent path：按 contForks 做“保留/clone/写 bit/更新 PM/复制 info”
    for (int l = 0; l < L; ++l) {
        if (contForks[2 * l] == 0 && contForks[2 * l + 1] == 0) continue;
        if (path_active[frame * L + l] == 0) continue;

        // 读 root llr
        int slot_llr = (int)path_to_slot[idx_path_to_slot(n, frame, l, B, L)];
        llr_t llr_root = llr_pool_all[llr_pool_index(n, frame, slot_llr, 0, llr_off, n, B, L)];

        auto write_decision = [&](int path_id, uint8_t bit) {
            // 写 C(n) 的 c_m[phi%2]：需要 ensure_unique(n)
            int slotn = ensure_unique_slot_thread0<llr_t>(n, frame, path_id,
                n, B, L,
                llr_off, c_off,
                path_to_slot, slot_ref,
                slot_free_top, slot_free_stack,
                llr_pool_all, c_pool_all);
            int cidx = c_pool_index(n, frame, slotn, (phi & 1), c_off, n, B, L);
            c_pool_all[cidx] = bit;

            // 写 info[phi]
            info[(frame * L + path_id) * N + phi] = bit;

            // 更新 PM（对齐 CPU）
            if (bit == 0) pm[frame * L + path_id] += (llr_t)log(1.0 + exp(-(double)llr_root));
            else          pm[frame * L + path_id] += (llr_t)log(1.0 + exp((double)llr_root));
            };

        if (contForks[2 * l] && contForks[2 * l + 1]) {
            // 两个分支都保留：当前 path 走 bit=0；clone 出一个 path 走 bit=1
            // 先给 l 写 bit=0
            write_decision(l, 0);

            // clone
            int lp = clone_path<llr_t>(frame, l, n, B, L,
                path_to_slot, slot_ref,
                path_free_top, path_free_stack,
                path_active, pm, info, N);
            if (lp >= 0) {
                // 复制 info[0..phi-1]（对齐 CPU 的 std::copy）
                for (int i = 0; i < phi; ++i)
                    info[(frame * L + lp) * N + i] = info[(frame * L + l) * N + i];

                // lp 写 bit=1
                write_decision(lp, 1);
            }
        }
        else if (contForks[2 * l]) {
            write_decision(l, 0);
        }
        else { // contForks[2*l+1]
            write_decision(l, 1);
        }
    }
}

// ========================
// kernel：UpdateC（递归转迭代）
// 对齐你 cpp：recursivelyUpdateC(lambda,phi) 写到 lambda-1 的 C
// 每个 block 处理 (frame,path)
// ========================
template<typename llr_t>
__global__
void k_update_c(int n, int B, int L, int phi,
    uint16_t* path_to_slot,
    unsigned int* slot_ref,
    int* slot_free_top,
    int16_t* slot_free_stack,
    const int* llr_off, const int* c_off,
    llr_t* llr_pool_all,
    uint8_t* c_pool_all,
    const uint8_t* path_active) {

    int frame = blockIdx.x;
    int path = blockIdx.y;
    if (frame >= B || path >= L) return;
    if (path_active[frame * L + path] == 0) return;

    // 只在 phi odd 调用（host 侧保证）
    int lambda = n;
    int phi_local = phi;

    while (lambda >= 1) {
        int psi = phi_local >> 1;
        int group = 1 << (n - lambda);

        // 写 c_{lambda-1}：需要 ensure_unique(lambda-1) —— block 内并行 CoW
        int slot_low = ensure_unique_slot_block<llr_t>(lambda - 1, frame, path,
            n, B, L,
            llr_off, c_off,
            path_to_slot, slot_ref,
            slot_free_top, slot_free_stack,
            llr_pool_all, c_pool_all);

        int slot_high = (int)path_to_slot[idx_path_to_slot(lambda, frame, path, B, L)];

        for (int beta = threadIdx.x; beta < group; beta += blockDim.x) {
            // 对齐 cpp：
            // c_lambda_1[2*(2*beta)   + (psi%2)] = (c_lambda[2*beta] + c_lambda[2*beta+1]) %2
            // c_lambda_1[2*(2*beta+1) + (psi%2)] =  c_lambda[2*beta+1]
            int a0 = c_pool_index(lambda, frame, slot_high, 2 * beta, c_off, n, B, L);
            int a1 = c_pool_index(lambda, frame, slot_high, 2 * beta + 1, c_off, n, B, L);
            uint8_t u0 = c_pool_all[a0];
            uint8_t u1 = c_pool_all[a1];

            int dst0 = c_pool_index(lambda - 1, frame, slot_low, 2 * (2 * beta) + (psi & 1), c_off, n, B, L);
            int dst1 = c_pool_index(lambda - 1, frame, slot_low, 2 * (2 * beta + 1) + (psi & 1), c_off, n, B, L);

            c_pool_all[dst0] = (uint8_t)((u0 + u1) & 1);
            c_pool_all[dst1] = u1;
        }
        __syncthreads();

        if ((psi & 1) == 1) {
            phi_local = psi;
            lambda--;
        }
        else {
            break;
        }
    }
}

// ========================
// kernel：Finalize（找 best path + 导出 u_hat）
// 框架先：选 PM 最小的 active path（忽略 CRC）
// ========================
template<typename llr_t>
__global__
void k_finalize(int N, int B, int L,
    const uint8_t* path_active,
    const llr_t* pm,
    const uint8_t* info,
    uint8_t* u_out) {

    int frame = blockIdx.x;
    if (frame >= B) return;
    if (threadIdx.x != 0) return;

    int best = -1;
    llr_t best_pm = (llr_t)1e300;

    for (int l = 0; l < L; ++l) {
        if (!path_active[frame * L + l]) continue;
        llr_t v = pm[frame * L + l];
        if (v < best_pm) { best_pm = v; best = l; }
    }
    if (best < 0) best = 0;

    // 导出 u_hat（长度 N）
    for (int i = 0; i < N; ++i) {
        u_out[frame * N + i] = info[(frame * L + best) * N + i];
    }
}

// ========================
// Host side：PolarCodeCudaDecoder 实现
// ========================
PolarCodeCudaDecoder::PolarCodeCudaDecoder(const PolarCode& pc,
    uint16_t list_size,
    int max_batch,
    bool enable_crc_check)
    : n_(pc.n()), N_(pc.N()), K_(pc.K()), L_(list_size),
    crc_(pc.crc_size()), enable_crc_(enable_crc_check),
    max_batch_(max_batch),
    frozen_bits_h_(pc.frozen_bits()),
    channel_order_desc_h_(pc.channel_order_descending()) {

    CUDA_CHECK(cudaStreamCreate(&stream_));
    alloc_device_buffers_(max_batch);

    // 拷 frozen_bits / channel_order_desc 到 device
    CUDA_CHECK(cudaMemcpyAsync(d_frozen_bits_, frozen_bits_h_.data(),
        N_ * sizeof(uint8_t),
        cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_channel_order_desc_, channel_order_desc_h_.data(),
        N_ * sizeof(uint16_t),
        cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

PolarCodeCudaDecoder::~PolarCodeCudaDecoder() {
    free_device_buffers_();
    if (stream_) cudaStreamDestroy(stream_);
}

void PolarCodeCudaDecoder::alloc_device_buffers_(int max_batch) {
    int B = max_batch;

    // 1) offsets（host 先算好，再拷到 device）
    std::vector<int> llr_off_h(n_ + 1, 0), c_off_h(n_ + 1, 0);

    // llr_pool_all 的总大小：sum_lambda (B*L*size_lambda)
    // c_pool_all   的总大小：sum_lambda (B*L*(2*size_lambda))
    long long llr_total = 0;
    long long c_total = 0;
    for (int lambda = 0; lambda <= n_; ++lambda) {
        llr_off_h[lambda] = (int)llr_total;
        c_off_h[lambda] = (int)c_total;
        int size = 1 << (n_ - lambda);
        llr_total += (long long)B * L_ * size;
        c_total += (long long)B * L_ * (2 * size);
    }

    CUDA_CHECK(cudaMalloc(&d_llr_off_, (n_ + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_c_off_, (n_ + 1) * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_llr_off_, llr_off_h.data(), (n_ + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_c_off_, c_off_h.data(), (n_ + 1) * sizeof(int), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMalloc(&d_llr_pool_all_, llr_total * sizeof(llr_t)));
    CUDA_CHECK(cudaMalloc(&d_c_pool_all_, c_total * sizeof(uint8_t)));

    // 2) mapping/ref/stack
    CUDA_CHECK(cudaMalloc(&d_path_to_slot_, (n_ + 1) * B * L_ * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_slot_ref_, (n_ + 1) * B * L_ * sizeof(unsigned int)));

    CUDA_CHECK(cudaMalloc(&d_slot_free_stack_, (n_ + 1) * B * L_ * sizeof(int16_t)));
    CUDA_CHECK(cudaMalloc(&d_slot_free_top_, (n_ + 1) * B * sizeof(int)));

    CUDA_CHECK(cudaMalloc(&d_path_active_, B * L_ * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_path_free_stack_, B * L_ * sizeof(int16_t)));
    CUDA_CHECK(cudaMalloc(&d_path_free_top_, B * sizeof(int)));

    CUDA_CHECK(cudaMalloc(&d_pm_, B * L_ * sizeof(llr_t)));
    CUDA_CHECK(cudaMalloc(&d_info_, B * L_ * N_ * sizeof(uint8_t)));

    // 3) candidates/survivors
    CUDA_CHECK(cudaMalloc(&d_cand_score_, B * (2 * L_) * sizeof(llr_t)));
    CUDA_CHECK(cudaMalloc(&d_cand_parent_, B * (2 * L_) * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_cand_bit_, B * (2 * L_) * sizeof(uint8_t)));

    CUDA_CHECK(cudaMalloc(&d_surv_parent_, B * L_ * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_surv_bit_, B * L_ * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_surv_count_, B * sizeof(uint16_t)));

    // 4) IO
    CUDA_CHECK(cudaMalloc(&d_llr_in_, B * N_ * sizeof(llr_t)));
    CUDA_CHECK(cudaMalloc(&d_u_out_, B * N_ * sizeof(uint8_t)));

    CUDA_CHECK(cudaMalloc(&d_frozen_bits_, N_ * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_channel_order_desc_, N_ * sizeof(uint16_t)));
}

void PolarCodeCudaDecoder::free_device_buffers_() {
    auto fre = [&](void* p) { if (p) cudaFree(p); };
    fre(d_frozen_bits_);
    fre(d_channel_order_desc_);
    fre(d_llr_pool_all_);
    fre(d_c_pool_all_);
    fre(d_llr_off_);
    fre(d_c_off_);
    fre(d_path_to_slot_);
    fre(d_slot_ref_);
    fre(d_slot_free_stack_);
    fre(d_slot_free_top_);
    fre(d_path_active_);
    fre(d_path_free_stack_);
    fre(d_path_free_top_);
    fre(d_pm_);
    fre(d_info_);
    fre(d_cand_score_);
    fre(d_cand_parent_);
    fre(d_cand_bit_);
    fre(d_surv_parent_);
    fre(d_surv_bit_);
    fre(d_surv_count_);
    fre(d_llr_in_);
    fre(d_u_out_);
}

std::vector<uint8_t> PolarCodeCudaDecoder::decode_scl_llr_single(const std::vector<llr_t>& llr) {
    if ((int)llr.size() != N_) throw std::runtime_error("llr size != N");
    std::vector<uint8_t> u_hat(N_);
    decode_scl_llr_batch(llr.data(), 1, u_hat.data());
    return u_hat;
}

void PolarCodeCudaDecoder::decode_scl_llr_batch(const llr_t* h_llr_batch, int B,
    uint8_t* h_out_u_hat) {
    if (B <= 0) return;

    if (B > max_batch_) {
        throw std::runtime_error("B > max_batch_ (device buffers not large enough)");
    }
    // 这个参考版本里 k_select_topL / contForks 使用了固定大小的本地数组 (2L<=64)
    // 为了先跑起来，这里先限制 L<=32。后续要支持更大 L，再把这些数组改成动态/shared。
    if (L_ > 32) {
        throw std::runtime_error("This CUDA reference SCL decoder currently supports L<=32.");
    }

    // 1) H2D：输入 llr
    CUDA_CHECK(cudaMemcpyAsync(d_llr_in_, h_llr_batch, (size_t)B * N_ * sizeof(llr_t),
        cudaMemcpyHostToDevice, stream_));

    // 2) init batch
    // 一个 frame 一个 block，256 threads
    k_init_batch<llr_t> <<<B, 256, 0, stream_ >>> (
        n_, N_, B, L_,
        d_llr_in_,
        d_path_to_slot_, d_slot_ref_,
        d_slot_free_stack_, d_slot_free_top_,
        d_path_free_stack_, d_path_free_top_,
        d_path_active_, d_pm_, d_info_,
        d_llr_off_, d_c_off_,
        d_llr_pool_all_, d_c_pool_all_
        );

    // 3) 主循环：phi=0..N-1（形态A：host 控制）
    dim3 grid_llr(B, L_, 1);

    for (int phi = 0; phi < N_; ++phi) {
        // 3.1 CalcLLR
        k_calc_llr<llr_t> <<<grid_llr, 256, 0, stream_ >>> (
            n_, N_, B, L_, phi,
            d_path_to_slot_, d_slot_ref_,
            d_slot_free_top_, d_slot_free_stack_,
            d_llr_off_, d_c_off_,
            d_llr_pool_all_, d_c_pool_all_,
            d_path_active_
            );

        // 3.2 frozen / unfrozen
        // 框架版：我们直接把 frozen_bits 拷到 host 也行，但更推荐把 frozen_bits 放 device，做一个 kernel 判断分支。
        // 为了先给你“结构”，这里先用 host 判断（后续你会改成 device-side 分支以减少 launch）
        uint8_t is_frozen = frozen_bits_h_[phi];

        if (is_frozen) {
            // frozen
            k_continue_frozen<llr_t> <<<grid_llr, 128, 0, stream_ >>> (
                n_, N_, B, L_, phi,
                d_path_to_slot_, d_slot_ref_,
                d_slot_free_top_, d_slot_free_stack_,
                d_llr_off_, d_c_off_,
                d_llr_pool_all_, d_c_pool_all_,
                d_pm_, d_info_,
                d_path_active_
                );
        }
        else {
            // unfrozen：MakeCandidates -> SelectTopL -> ApplySelection
            k_make_candidates<llr_t> <<<grid_llr, 128, 0, stream_ >>> (
                n_, B, L_, phi,
                d_path_to_slot_, d_llr_off_, d_llr_pool_all_, d_pm_, d_path_active_,
                d_cand_score_, d_cand_parent_, d_cand_bit_
                );

            k_select_topL<llr_t> <<<B, 128, 0, stream_ >>> (
                B, L_,
                d_path_active_,
                d_cand_score_, d_cand_parent_, d_cand_bit_,
                d_surv_parent_, d_surv_bit_, d_surv_count_
                );

            k_apply_selection<llr_t> <<<B, 256, 0, stream_ >>> (
                n_, N_, B, L_, phi,
                d_path_to_slot_, d_slot_ref_,
                d_slot_free_top_, d_slot_free_stack_,
                d_path_free_top_, d_path_free_stack_,
                d_path_active_,
                d_llr_off_, d_c_off_,
                d_llr_pool_all_, d_c_pool_all_,
                d_pm_, d_info_,
                d_surv_parent_, d_surv_bit_, d_surv_count_
                );
        }

        // 3.3 UpdateC（phi odd）
        if (phi & 1) {
            k_update_c<llr_t> <<<grid_llr, 256, 0, stream_ >>> (
                n_, B, L_, phi,
                d_path_to_slot_, d_slot_ref_,
                d_slot_free_top_, d_slot_free_stack_,
                d_llr_off_, d_c_off_,
                d_llr_pool_all_, d_c_pool_all_,
                d_path_active_
                );
        }
    }

    // 4) finalize：best path + 导出 u_hat（忽略 CRC 的框架版）
    k_finalize<llr_t> <<<B, 64, 0, stream_ >>> (
        N_, B, L_,
        d_path_active_, d_pm_, d_info_, d_u_out_
        );

    // 5) D2H：拷回 u_hat
    CUDA_CHECK(cudaMemcpyAsync(h_out_u_hat, d_u_out_, (size_t)B * N_ * sizeof(uint8_t),
        cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void PolarCodeCudaDecoder::gather_info_bits_host_(const uint8_t* h_u_hat_BN, int B, uint8_t* h_info_BK) {
    // 对齐你 CPU decode_scl 最后的 gather：info_bits[beta] = u_hat[channel_order_desc[beta]]
    for (int f = 0; f < B; ++f) {
        for (int b = 0; b < K_; ++b) {
            uint16_t pos = channel_order_desc_h_[b];
            h_info_BK[f * K_ + b] = h_u_hat_BN[f * N_ + pos];
        }
    }
}

void PolarCodeCudaDecoder::decode_scl_llr_batch_to_info(const llr_t* h_llr_batch, int B,
    uint8_t* h_out_info_bits) {
    std::vector<uint8_t> tmp((size_t)B * N_);
    decode_scl_llr_batch(h_llr_batch, B, tmp.data());
    gather_info_bits_host_(tmp.data(), B, h_out_info_bits);
}
