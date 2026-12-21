/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mc2_mega_moe_moe_token_unpermute.h
 * \brief
 */

#ifndef MOE_TOKEN_UNPERMUTE_MC2
#define MOE_TOKEN_UNPERMUTE_MC2

#include "kernel_operator.h"
#include "mc2_mega_moe_moe_token_unpermute_tiling.h"
using namespace AscendC;

template <typename T1, typename T2, typename T3, bool PROBS>
class KernelMoeTokenUnpermute {
public:
    __aicore__ inline KernelMoeTokenUnpermute() {}

    __aicore__ inline void Init(GM_ADDR permuted_tokens, GM_ADDR sorted_indices, GM_ADDR probs,
                                GM_ADDR unpermuted_tokens, const MoeTokenUnpermuteTilingData* __restrict tiling_data,
                                bool useAllVectorCore = false);
    __aicore__ inline void Process();
    __aicore__ inline void EnablePlaneOutput(GM_ADDR expertIds, GM_ADDR output) {
        this->tpMode = true;
        const int64_t skip=CoreElementOffset(this->hidden_size);
        outGM.SetGlobalBuffer(reinterpret_cast<__gm__ T1*>(output)+skip,4*768*this->hidden_size-skip);
        int64_t count = this->tokens_core_length * 6;
        this->pipe.InitBuffer(groupIdsQ,1,((count*4+31)/32)*32);
        this->pipe.InitBuffer(groupSumsB,8*this->hidden_splited_length*sizeof(float));
        this->pipe.InitBuffer(roundedB,2*this->hidden_splited_length*sizeof(T1));
        GlobalTensor<int32_t> ids;
        ids.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(expertIds)+CoreElementOffset(6));
        auto local=groupIdsQ.template AllocTensor<int32_t>();
        DataCopyExtParams cp{1,static_cast<uint32_t>(count*sizeof(int32_t)),0,0,0};
        DataCopyPadExtParams<int32_t> ext{false,0,0,0};
        DataCopyPad(local,ids,cp,ext);
        groupIdsQ.template EnQue<int32_t>(local);
        this->groupIds=groupIdsQ.template DeQue<int32_t>();
    }


protected:
    __aicore__ inline void LoadTilingData(const MoeTokenUnpermuteTilingData* __restrict tiling_data);
    __aicore__ inline void InitLocalBuffers(const MoeTokenUnpermuteTilingData* __restrict tiling_data, GM_ADDR probs,
                                            int64_t blockOffset, int64_t blockLength);
    __aicore__ inline int64_t CoreElementOffset(int64_t elementsPerToken) const;
    __aicore__ inline void CalMultiOutToken(const int64_t out_offset, const int64_t out_tokens_number);
    __aicore__ inline void CalSingleOutToken(const int64_t start_token, const int64_t out_token_idx);
    __aicore__ inline void CalPartOutToken(const int64_t start_token, const int64_t h_index, const int64_t h_length,
                                           const int64_t out_token_index);
    template <bool FIRST>
    __aicore__ inline void AccumulateValidToken(T2 tokenIndex, int64_t probIndex, int64_t hIndex, int64_t hLength);
    __aicore__ inline void CopyTokenIn(const T2 in_token_index, const int64_t h_index, const int64_t h_length);
    __aicore__ inline void CalFirstToken(const float prob_value, const int64_t h_length);
    __aicore__ inline void CalToken(const float prob_value, const int64_t h_length);
    __aicore__ inline void CopyOut(const int64_t out_token_index, const int64_t h_index, const int64_t h_length);

    bool tpMode = false;
    TQue<QuePosition::VECIN, 1> groupIdsQ;
    TBuf<TPosition::VECCALC> groupSumsB, roundedB;
    LocalTensor<int32_t> groupIds;

    __aicore__ inline void WriteFourPlanes(int64_t start, int64_t tile, int64_t n, int64_t row) {
        const int64_t stride = this->hidden_splited_length;
        auto sums=groupSumsB.template Get<float>();
        auto halves=roundedB.template Get<T1>();
        bool active[8]={false,false,false,false,false,false,false,false};
        for (int s=0;s<6;++s) {
            T2 idx=this->indicesLocal.GetValue(start+s);
            int32_t physical=this->groupIds.GetValue(row*6+s);
            if (idx<0 || idx>=this->num_out_tokens || physical<0 || physical>=384) continue;
            int g=physical/48;
            float weight=this->probs_tensor.GetValue(start+s);
            CopyTokenIn(idx,tile,n);
            auto input=this->tokens_inque.template DeQue<T1>();
            Cast(this->token_tensor1,input,RoundMode::CAST_NONE,n);
            this->tokens_inque.FreeTensor(input);
            PipeBarrier<PIPE_V>();
            if (!active[g]) {
                Muls(sums[g*stride],this->token_tensor1,weight,n);
                active[g]=true;
            } else {
                Muls(this->token_tensor1,this->token_tensor1,weight,n);
                PipeBarrier<PIPE_V>();
                Add(sums[g*stride],sums[g*stride],this->token_tensor1,n);
            }
            PipeBarrier<PIPE_V>();
        }
        for (int t=0;t<4;++t) {
            auto result=this->outque.template AllocTensor<T1>();
            if (active[t] && active[t+4]) {
                Cast(halves,sums[t*stride],RoundMode::CAST_RINT,n);
                Cast(halves[stride],sums[(t+4)*stride],RoundMode::CAST_RINT,n);
                PipeBarrier<PIPE_V>();
                Cast(this->token_tensor0,halves,RoundMode::CAST_NONE,n);
                Cast(this->token_tensor1,halves[stride],RoundMode::CAST_NONE,n);
                PipeBarrier<PIPE_V>();
                Add(this->token_tensor0,this->token_tensor0,this->token_tensor1,n);
                PipeBarrier<PIPE_V>();
                Cast(result,this->token_tensor0,RoundMode::CAST_RINT,n);
            } else if (active[t] || active[t+4]) {
                const int g=active[t]?t:t+4;
                Cast(result,sums[g*stride],RoundMode::CAST_RINT,n);
            } else {
                Duplicate(this->token_tensor0,0.0f,n);
                PipeBarrier<PIPE_V>();
                Cast(result,this->token_tensor0,RoundMode::CAST_RINT,n);
            }
            this->outque.template EnQue<T1>(result);
            result=this->outque.template DeQue<T1>();
            DataCopy(this->outGM[(static_cast<int64_t>(t)*768+row)*this->hidden_size+tile*stride],result,n);
            this->outque.FreeTensor(result);
        }
    }

    TPipe pipe;
    TQue<QuePosition::VECIN, 1> tokens_inque, indices_inque, probs_inque;
    TBuf<TPosition::VECCALC> temp_buffer0, temp_buffer1, temp_buffer2;
    TQue<QuePosition::VECOUT, 1> outque;
    GlobalTensor<T1> tokensGM, outGM;
    GlobalTensor<T2> indicesGM;
    GlobalTensor<T3> probsGM;
    LocalTensor<T2> indicesLocal;
    LocalTensor<float> token_tensor0, token_tensor1, probs_tensor;
    DataCopyPadExtParams<T1> extParams1{false, 0, 0, 0};
    DataCopyPadExtParams<T2> extParams2{false, 0, 0, 0};
    DataCopyPadExtParams<T3> extParams3{false, 0, 0, 0};
    DataCopyExtParams copyParams{1, 0, 0, 0, 0};

    constexpr static uint32_t BLOCK_SIZE = 32;
    constexpr static uint32_t ALIGN_512 = 512;

    int64_t hidden_size;
    int64_t top_k;
    int64_t num_out_tokens;
    int64_t hidden_splited_length;
    int64_t hidden_splited_num;
    int64_t hidden_splited_remain;
    int64_t tokens_core_length;
    int64_t tokens_core_remain;
    int64_t tokens_splited_length;
    int64_t tokens_splited_num;
    int64_t tokens_splited_remain;
    int32_t blockIdx;
    int32_t blockNum;
};

template <typename T1, typename T2, typename T3, bool PROBS>
__aicore__ inline void KernelMoeTokenUnpermute<T1, T2, T3, PROBS>::Init(
    GM_ADDR permuted_tokens, GM_ADDR sorted_indices, GM_ADDR probs, GM_ADDR unpermuted_tokens,
    const MoeTokenUnpermuteTilingData* __restrict tiling_data, bool useAllVectorCore)
{
    if (useAllVectorCore) {
        this->blockIdx = get_block_idx() + get_subblockid() * get_block_num();
        this->blockNum = get_block_num() * get_subblockdim();
    } else {
        this->blockIdx = get_block_idx();
        this->blockNum = get_block_num();
    }

    if (blockIdx >= blockNum) {
        return;
    }
    ASSERT(blockNum != 0 && "block dim can not be zero!");
    LoadTilingData(tiling_data);

    int64_t block_length = this->tokens_core_length * this->top_k;

    int64_t block_offset = CoreElementOffset(this->top_k);

    this->tokensGM.SetGlobalBuffer((__gm__ T1*)permuted_tokens);
    this->indicesGM.SetGlobalBuffer((__gm__ T2*)sorted_indices + block_offset, block_length);

    int64_t out_block_offset = CoreElementOffset(this->hidden_size);

    this->outGM.SetGlobalBuffer((__gm__ T1*)unpermuted_tokens + out_block_offset,
                                this->tokens_core_length * this->hidden_size);

    InitLocalBuffers(tiling_data, probs, block_offset, block_length);
};

template <typename T1, typename T2, typename T3, bool PROBS>
__aicore__ inline void KernelMoeTokenUnpermute<T1, T2, T3, PROBS>::LoadTilingData(
    const MoeTokenUnpermuteTilingData* __restrict tiling_data)
{
    this->hidden_size = tiling_data->hidden_size;
    this->top_k = tiling_data->top_k;
    this->num_out_tokens = tiling_data->num_out_tokens;
    this->hidden_splited_length = tiling_data->hidden_splited_length;
    this->hidden_splited_num = tiling_data->hidden_splited_num;
    this->hidden_splited_remain = tiling_data->hidden_splited_remain;
    this->tokens_core_length = tiling_data->tokens_core_length;
    this->tokens_core_remain = tiling_data->tokens_core_remain;
    this->tokens_splited_length = tiling_data->tokens_splited_length;
    this->tokens_splited_num = tiling_data->tokens_splited_num;
    this->tokens_splited_remain = tiling_data->tokens_splited_remain;

    if (this->tokens_core_remain > 0 && blockIdx < this->tokens_core_remain) {
        this->tokens_core_length += 1;
        this->tokens_splited_remain += 1;
    }
}

template <typename T1, typename T2, typename T3, bool PROBS>
__aicore__ inline void KernelMoeTokenUnpermute<T1, T2, T3, PROBS>::InitLocalBuffers(
    const MoeTokenUnpermuteTilingData* __restrict tiling_data, GM_ADDR probs, int64_t blockOffset, int64_t blockLength)
{
    int64_t hidden_splited_length_align512 = (this->hidden_splited_length + ALIGN_512 - 1) & ~(ALIGN_512 - 1);
    int64_t block_splited_length = this->tokens_splited_length * this->top_k;
    this->pipe.InitBuffer(tokens_inque, tiling_data->buffer_num, hidden_splited_length_align512 * sizeof(T1));
    this->pipe.InitBuffer(indices_inque, 1, block_splited_length * (sizeof(T2)));
    this->pipe.InitBuffer(outque, 1, hidden_splited_length_align512 * sizeof(T1));

    if constexpr (!IsSameType<T1, float>::value) {
        this->pipe.InitBuffer(temp_buffer0, hidden_splited_length_align512 * sizeof(float) + 256);
        this->pipe.InitBuffer(temp_buffer1, hidden_splited_length_align512 * sizeof(float));
        this->token_tensor0 = this->temp_buffer0.template Get<float>();
        this->token_tensor1 = this->temp_buffer1.template Get<float>();
    }

    if constexpr (PROBS) {
        this->probsGM.SetGlobalBuffer((__gm__ T3*)probs + blockOffset, blockLength);
        this->pipe.InitBuffer(probs_inque, 1, block_splited_length * (sizeof(T3)));
        if constexpr (!IsSameType<T3, float>::value) {
            this->pipe.InitBuffer(temp_buffer2, block_splited_length * sizeof(float));
            this->probs_tensor = this->temp_buffer2.template Get<float>();
        }
    }
}

template <typename T1, typename T2, typename T3, bool PROBS>
__aicore__ inline int64_t KernelMoeTokenUnpermute<T1, T2, T3, PROBS>::CoreElementOffset(int64_t elementsPerToken) const
{
    const int64_t blockLength = tokens_core_length * elementsPerToken;
    if (tokens_core_remain > 0 && blockIdx >= tokens_core_remain) {
        return (blockLength + elementsPerToken) * tokens_core_remain + blockLength * (blockIdx - tokens_core_remain);
    }
    return blockLength * blockIdx;
}

template <typename T1, typename T2, typename T3, bool PROBS>
__aicore__ inline void KernelMoeTokenUnpermute<T1, T2, T3, PROBS>::Process()
{
    if (blockIdx >= blockNum) {
        return;
    }
    for (int64_t i = 0; i < this->tokens_splited_num; ++i) {
        CalMultiOutToken(i * this->tokens_splited_length, this->tokens_splited_length);
    }
    // Handle the tail block when tokens_num is not evenly divisible by core count
    if (this->tokens_splited_remain > 0) {
        CalMultiOutToken(this->tokens_splited_num * this->tokens_splited_length, this->tokens_splited_remain);
    }
    if (tpMode) groupIdsQ.FreeTensor(groupIds);
}

template <typename T1, typename T2, typename T3, bool PROBS>
__aicore__ inline void KernelMoeTokenUnpermute<T1, T2, T3, PROBS>::CalMultiOutToken(const int64_t out_offset,
                                                                                    const int64_t out_tokens_number)
{
    this->indicesLocal = this->indices_inque.template AllocTensor<T2>();
    int64_t in_offset = out_offset * this->top_k;
    this->copyParams.blockLen = out_tokens_number * this->top_k * sizeof(T2);
    DataCopyPad(this->indicesLocal, this->indicesGM[in_offset], this->copyParams, this->extParams2);
    this->indices_inque.template EnQue(this->indicesLocal);

    if constexpr (PROBS) {
        LocalTensor<T3> temp_probs_tensor = this->probs_inque.template AllocTensor<T3>();
        this->copyParams.blockLen = out_tokens_number * this->top_k * sizeof(T3);
        DataCopyPad(temp_probs_tensor, this->probsGM[in_offset], this->copyParams, this->extParams3);
        this->probs_inque.template EnQue(temp_probs_tensor);
        temp_probs_tensor = this->probs_inque.template DeQue<T3>();
        if constexpr (!IsSameType<T3, float>::value) {
            Cast(this->probs_tensor, temp_probs_tensor, RoundMode::CAST_NONE, out_tokens_number * this->top_k);
            this->probs_inque.FreeTensor(temp_probs_tensor);
            PipeBarrier<PIPE_V>();
        } else {
            this->probs_tensor = temp_probs_tensor;
        }
    }
    this->indicesLocal = this->indices_inque.template DeQue<T2>();

    for (int64_t out_token_idx = 0; out_token_idx < out_tokens_number; ++out_token_idx) {
        CalSingleOutToken(out_token_idx * this->top_k, out_offset + out_token_idx);
    }
    // Free Tensor
    this->indices_inque.FreeTensor(this->indicesLocal);
    if constexpr (PROBS && IsSameType<T3, float>::value) {
        this->probs_inque.FreeTensor(this->probs_tensor);
    }
}

template <typename T1, typename T2, typename T3, bool PROBS>
__aicore__ inline void KernelMoeTokenUnpermute<T1, T2, T3, PROBS>::CalSingleOutToken(const int64_t start_token,
                                                                                     const int64_t out_token_idx)
{
    for (int64_t h_index = 0; h_index < this->hidden_splited_num; ++h_index) {
        CalPartOutToken(start_token, h_index, this->hidden_splited_length, out_token_idx);
    }
    // Handle the tail block when a full hidden_size does not fit in one pass
    if (this->hidden_splited_remain > 0) {
        CalPartOutToken(start_token, this->hidden_splited_num, this->hidden_splited_remain, out_token_idx);
    }
}

template <typename T1, typename T2, typename T3, bool PROBS>
__aicore__ inline void KernelMoeTokenUnpermute<T1, T2, T3, PROBS>::CalPartOutToken(const int64_t start_token,
                                                                                   const int64_t h_index,
                                                                                   const int64_t h_length,
                                                                                   const int64_t out_token_index)
{
    if constexpr (IsSameType<T1, float>::value) {
        this->token_tensor0 = this->outque.template AllocTensor<T1>();
    }
    PipeBarrier<PIPE_ALL>();
    if (tpMode) {
        WriteFourPlanes(start_token,h_index,h_length,out_token_index);
        return;
    }
    int64_t end_token = start_token + this->top_k;
    T2 cal_token_idx = this->indicesLocal.GetValue(start_token);

    // Handle the first token
    // 无效索引哨兵（< 0 或 >= num_out_tokens）跳过累加：permute 侧对 masked token /
    // 非法 topk_ids 条目写 -1，必须补下界，否则 -1 < num_out_tokens 误判有效，
    // CopyTokenIn 负偏移越界读且垃圾值污染输出行
    if (cal_token_idx >= 0 && cal_token_idx < this->num_out_tokens) {
        AccumulateValidToken<true>(cal_token_idx, start_token, h_index, h_length);
    } else {
        PipeBarrier<PIPE_V>();
        Duplicate(this->token_tensor0, static_cast<float>(0), h_length);
    }

    // Handle the remaining tokens
    for (int64_t token_index = start_token + 1; token_index < end_token; ++token_index) {
        cal_token_idx = this->indicesLocal.GetValue(token_index);
        // 与首 token 一致：-1 等无效哨兵必须跳过，否则负偏移越界读
        if (cal_token_idx >= 0 && cal_token_idx < this->num_out_tokens) {
            AccumulateValidToken<false>(cal_token_idx, token_index, h_index, h_length);
        }
    }

    // Write out the computed result
    CopyOut(out_token_index, h_index, h_length);
}

template <typename T1, typename T2, typename T3, bool PROBS>
template <bool FIRST>
__aicore__ inline void KernelMoeTokenUnpermute<T1, T2, T3, PROBS>::AccumulateValidToken(T2 tokenIndex,
                                                                                        int64_t probIndex,
                                                                                        int64_t hIndex, int64_t hLength)
{
    float probsValue = 0;
    if constexpr (PROBS) {
        probsValue = this->probs_tensor.GetValue(probIndex);
    }

    CopyTokenIn(tokenIndex, hIndex, hLength);
    PipeBarrier<PIPE_V>();
    if constexpr (FIRST) {
        CalFirstToken(probsValue, hLength);
    } else {
        CalToken(probsValue, hLength);
    }
}

template <typename T1, typename T2, typename T3, bool PROBS>
__aicore__ inline void KernelMoeTokenUnpermute<T1, T2, T3, PROBS>::CopyTokenIn(const T2 in_token_index,
                                                                               const int64_t h_index,
                                                                               const int64_t h_length)
{
    LocalTensor<T1> tokensLocal = this->tokens_inque.template AllocTensor<T1>();
    int64_t offset = in_token_index * this->hidden_size + h_index * this->hidden_splited_length;

    if (likely((h_length * sizeof(T1)) % BLOCK_SIZE == 0)) {
        DataCopy(tokensLocal, this->tokensGM[offset], h_length);
    } else {
        this->copyParams.blockLen = h_length * sizeof(T1);
        DataCopyPad(tokensLocal, this->tokensGM[offset], this->copyParams, this->extParams1);
    }

    this->tokens_inque.template EnQue(tokensLocal);
}

template <typename T1, typename T2, typename T3, bool PROBS>
__aicore__ inline void KernelMoeTokenUnpermute<T1, T2, T3, PROBS>::CalFirstToken(const float prob_value,
                                                                                 const int64_t h_length)
{
    LocalTensor<T1> tokensLocal = this->tokens_inque.template DeQue<T1>();

    if constexpr (!IsSameType<T1, float>::value) {
        Cast(this->token_tensor0, tokensLocal, RoundMode::CAST_NONE, h_length);
    } else {
        uint64_t byteAlign32 = (h_length * sizeof(float) + BLOCK_SIZE - 1) & ~(BLOCK_SIZE - 1);
        DataCopy(this->token_tensor0, tokensLocal, byteAlign32 / sizeof(float));
    }

    this->tokens_inque.FreeTensor(tokensLocal);

    if constexpr (PROBS) {
        PipeBarrier<PIPE_V>();
        Muls(this->token_tensor0, this->token_tensor0, prob_value, h_length);
    }
}

template <typename T1, typename T2, typename T3, bool PROBS>
__aicore__ inline void KernelMoeTokenUnpermute<T1, T2, T3, PROBS>::CalToken(const float prob_value,
                                                                            const int64_t h_length)
{
    LocalTensor<T1> tokensLocal = this->tokens_inque.template DeQue<T1>();

    if constexpr (!IsSameType<T1, float>::value) {
        Cast(this->token_tensor1, tokensLocal, RoundMode::CAST_NONE, h_length);
        this->tokens_inque.FreeTensor(tokensLocal);
        if constexpr (PROBS) {
            PipeBarrier<PIPE_V>();
            Muls(this->token_tensor1, this->token_tensor1, prob_value, h_length);
        }
        PipeBarrier<PIPE_V>();
        Add(this->token_tensor0, this->token_tensor0, this->token_tensor1, h_length);
    } else {
        if constexpr (PROBS) {
            Muls(tokensLocal, tokensLocal, prob_value, h_length);
            PipeBarrier<PIPE_V>();
        }
        Add(this->token_tensor0, this->token_tensor0, tokensLocal, h_length);
        this->tokens_inque.FreeTensor(tokensLocal);
    }
}

template <typename T1, typename T2, typename T3, bool PROBS>
__aicore__ inline void KernelMoeTokenUnpermute<T1, T2, T3, PROBS>::CopyOut(const int64_t out_token_index,
                                                                           const int64_t h_index,
                                                                           const int64_t h_length)
{
    LocalTensor<T1> temp_out_tensors;
    if constexpr (!IsSameType<T1, float>::value) {
        temp_out_tensors = this->outque.template AllocTensor<T1>();
        PipeBarrier<PIPE_V>();
        Cast(temp_out_tensors, this->token_tensor0, RoundMode::CAST_RINT, h_length);
    } else {
        temp_out_tensors = this->token_tensor0;
    }

    this->outque.template EnQue<T1>(temp_out_tensors);
    temp_out_tensors = this->outque.template DeQue<T1>();

    int64_t offset = out_token_index * this->hidden_size + h_index * this->hidden_splited_length;
    if (likely((h_length * sizeof(T1)) % BLOCK_SIZE == 0)) {
        DataCopy(this->outGM[offset], temp_out_tensors, h_length);
    } else {
        this->copyParams.blockLen = h_length * sizeof(T1);
        DataCopyPad(this->outGM[offset], temp_out_tensors, this->copyParams);
    }

    this->outque.FreeTensor(temp_out_tensors);
}
#endif // MOE_TOKEN_UNPERMUTE_MC2
