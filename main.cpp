#include <iostream>
#include <iomanip>      // std::setprecision
#include <vector>
#include <algorithm>
#include <random>
#include <chrono>

#include "PolarCode.h"
#include "PolarCodeCuda.h"

int main(int argc, char* argv[])
{
    // ====== 1) 构造 PolarCode（和你原 main.cpp 一样） ======
    uint8_t  n = 10;
    uint16_t info_len = (uint16_t)(1 << (n - 1));
    uint16_t crc_size = 0;
    double   design_eps = 0.32;

    PolarCode polar_code(n, info_len, design_eps, crc_size);

    const int N = polar_code.N();
    const int K = polar_code.K();

    // ====== 2) 构造 CUDA SCL Decoder ======
    // 说明：当前参考实现限制 list_size <= 32（见 PolarCodeCuda.cu 里的检查）。
    uint16_t list_size = 8;

    // 一次 micro-batch 的最大帧数（B）。越大 GPU 吞吐越好，但也更耗显存。
    int max_batch = 256;
    PolarCodeCudaDecoder cuda_dec(polar_code, list_size, max_batch, /*enable_crc_check=*/true);

    // ====== 3) 做一个简单的 BLER 小测试（用 CUDA 解码替代 CPU decode_scl_llr） ======
    // 你可以按需调整这些参数。
    double ebno_log_min = 4.00;
    double ebno_log_max = 8;
    double ebno_log_step = 1;

    int max_err = 10000;   // 每个 EbNo 最多累计多少个块错误就停止
    int max_runs = 10000;  // 每个 EbNo 最多跑多少帧

    std::mt19937 rng(12345);
    std::uniform_int_distribution<int> bit01(0, 1);
    std::normal_distribution<double> gauss(0.0, 1.0);

    std::vector<double> llr_batch;        // [B*N]
    std::vector<uint8_t> tx_info_batch;   // [B*K]
    std::vector<uint8_t> dec_info_batch;  // [B*K]

    std::cout << "EbNo(dB)\tBLER(CUDA,SCL,L=" << list_size << ")" << std::endl;

    const double bpsk_allzero = -1.0;

    for (double ebno_db = ebno_log_min; ebno_db <= ebno_log_max + 1e-9; ebno_db += ebno_log_step) {
        int err = 0;
        int runs = 0;

        auto t_start = std::chrono::high_resolution_clock::now();

        // 与 PolarCode.cpp::get_bler_quick 保持一致的 SNR / LLR 公式
        double N0 = 1.0;
        double snr_sqrt_linear = std::pow(10.0, ebno_db / 20.0) * std::sqrt((double)K / (double)N);
        double noise_scale = std::sqrt(N0 / 2.0);

        while (runs < max_runs && err < max_err) {
            int B = std::min(max_batch, max_runs - runs);

            llr_batch.assign((size_t)B * N, 0.0);
            dec_info_batch.assign((size_t)B * K, 0);

            // 生成 B 帧：全零码字 -> AWGN -> LLR
            for (int f = 0; f < B; ++f) {
                for (int i = 0; i < N; ++i) {
                    double noise = gauss(rng);
                    double y = snr_sqrt_linear * bpsk_allzero + noise_scale * noise;
                    llr_batch[(size_t)f * N + i] = -4.0 * y * snr_sqrt_linear / N0;
                }
            }

            // CUDA 批量解码：直接输出 info bits（长度 K）
            cuda_dec.decode_scl_llr_batch_to_info(llr_batch.data(), B, dec_info_batch.data());
            auto ret = polar_code.decode_scl_llr(llr_batch, 8);

            // 统计块错误：全零发送时，只要解出来有任意 info bit = 1 就算 block error
            for (int f = 0; f < B; ++f) {
                bool block_err = false;
                for (int i = 0; i < K; ++i) {
                    if (dec_info_batch[(size_t)f * K + i] != 0) {
                        block_err = true;
                        break;
                    }
                }
                if (block_err) err++;
            }

            runs += B;
        }

        double bler = (runs > 0) ? (double)err / (double)runs : 0.0;
        auto t_end = std::chrono::high_resolution_clock::now();
        double sec = std::chrono::duration_cast<std::chrono::duration<double>>(t_end - t_start).count();

        std::cout << std::fixed << std::setprecision(3) << ebno_db << "\t";
        std::cout << std::fixed << std::setprecision(6) << bler;
        std::cout << "\t(" << runs << " runs, " << err << " err, " << std::setprecision(2) << sec << " s)";
        std::cout << std::endl;
    }

    return 0;
}
