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
 * \file mega_moe_kernel_a3.hpp
 * \brief
 */

#ifndef MEGA_MOE_KERNEL_A3_HPP
#define MEGA_MOE_KERNEL_A3_HPP

// Guard against 3rdparty copy_l0c_to_gm.hpp so the custom PER_CHANNEL
// specialization in copy_l0c_to_gm_custom.hpp takes precedence.
#define CATLASS_GEMM_TILE_COPY_L0C_TO_GM_HPP
#include <limits>
#include "kernel_operator.h"

#include "utils/copy_l0c_to_gm_custom.hpp"

#include "catlass/catlass.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/coord.hpp"
#include "catlass/detail/callback.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "catlass/epilogue/tile/tile_copy.hpp"

#include "utils/block_mmad_w4a4.hpp"
#include "utils/block_mmad_preload_async_fixpipe_quant.hpp"
#include "utils/copy_gm_to_l1_custom.hpp"
#include "utils/block_epilogue_w4a8post_pertoken_v2.hpp"
#include "utils/block_epilogue_w4a8post_pertoken_swiglu.hpp"
#include "utils/block_epilogue_pertoken_v2.hpp"
#include "utils/block_epilogue_pertoken_swiglu.hpp"
#include "utils/block_epilogue_pertoken_row.hpp"
#include "utils/hccl_shmem.hpp"
#include "utils/routing_count_utils.hpp"
#include "utils/const_args.hpp"
#include "utils/layout3d.hpp"

#include "moe_permute_prologue/moe_permute_prologue.hpp"
#include "moe_permute_prologue/moe_permute_prologue_dedup.hpp"
#include "utils/block_epilogue_w4a8post_pertoken_dedup.hpp"
#include "unpermute/mc2_mega_moe_moe_token_unpermute.h"
#include "utils/get_tensor_addr.hpp"
#include "utils/weight_l2_prefetch.hpp"
#include "mega_moe_exception_dump_policy.h"
#include "a2_a3_copy_helpers.hpp"
#include "a2_routing_helpers.hpp"

namespace Catlass::Gemm::Kernel {

using namespace AscendC;
using namespace Mc2Tiling;

constexpr uint16_t SYNCFLAGC2V = 9;
constexpr uint16_t SYNCFLAGV2C = 10;
constexpr int32_t UB_MOVE_NUM = 16 * 1024;

// 发送侧逐 chunk 处理的 chunk 大小（= moe_permute_prologue 的 MAX_TOKENS=1024）
constexpr int64_t PERMUTE_CHUNK = 16384;
// 相邻 chunk 通过 SyncAll<false> 全核屏障串行化，不同时执行，因此 C2V/V2C 固定占用 flag 9/10，
// 每 chunk 复用同一组 flag（syncgmm 流 0-8、C2V=9、V2C=10、GMM2-combine 0-8）。
// 注意 mode0/1/2 下 flagId 仅 0-15，超出截取低 4bit；若改为按 chunk 偏移必须满足
// C2V(chunk n) != V2C(chunk m) 且不落入 syncgmm 流 0-8 与 SyncAll<false> 的 11-13。
constexpr uint16_t PERMUTE_CHUNK_FLAG_STRIDE = 0;
// prologue 每核计数区按 AIV 核数上限分配（host 侧 workspace 须按实际 aivNum 分配且 <= 此值）
constexpr int64_t PERMUTE_MAX_CORES = 128;

// Atlas A3 (910_93) kernel.
// DedupOn_：通信零冗余实例；false = 基线实例（if constexpr 裁剪后与基线逐位一致）。
// 仅 W4A8 链双实例化（入口按 tilingData.common.dedupOn 运行时选择）。
template<class T, class = void>
struct HasKey1092InnerB1 : std::false_type {};

template<class T>
struct HasKey1092InnerB1<T, std::void_t<typename T::InnerB1Marker>> : std::true_type {};

template <class BlockMmad_, class BlockScheduler_, class ElementGroupList_, class BlockEpilogue1_,
          class BlockEpilogue2_, class BlockEpilogue3_, class BlockEpilogueDedup_, bool DedupOn_ = false>
class MegaMoeKernel {
public:
    using BlockMmad = BlockMmad_;
    using BlockEpilogueDedup = BlockEpilogueDedup_;
    using ArchTag = typename BlockMmad::ArchTag;
    using L1TileShape = typename BlockMmad::L1TileShape;
    using ElementA = typename BlockMmad::ElementA;
    using LayoutA = typename BlockMmad::LayoutA;
    using ElementB = typename BlockMmad::ElementB;
    using LayoutB = typename BlockMmad::LayoutB;
    // Producer tile ownership and paired AIV consumption must use the
    // identical schedule for every supported shape. A core's PIPE_FIX
    // completion flag does not certify tiles owned by other AICs.
    static constexpr bool PACKED_W4_TILE_ORDER =
        std::is_same_v<ElementB, AscendC::int4b_t> &&
        (std::is_same_v<LayoutB, layout::nZ> || std::is_same_v<LayoutB, layout::zN>);
    using ElementC = typename BlockMmad::ElementC;
    using LayoutC = typename BlockMmad::LayoutC;
    using ElementAccumulator = typename BlockMmad::ElementAccumulator;
    using ElementScale = uint64_t;
    using LayoutScale = typename layout::VectorLayout;
    using ElementPerTokenScale = float;
    using LayoutPerTokenScale = typename layout::VectorLayout;
    using BlockScheduler = BlockScheduler_;
    using BlockEpilogue1 = BlockEpilogue1_;
    using BlockEpilogue2 = BlockEpilogue2_;
    using BlockEpilogue3 = BlockEpilogue3_;
    using ElementD1 = typename BlockEpilogue1::ElementD;
    using LayoutD1 = typename BlockEpilogue1::LayoutD;
    using ElementD2 = typename BlockEpilogue2::ElementD;
    using LayoutD2 = typename BlockEpilogue2::LayoutD;
    using ElementABefore = std::conditional_t<std::is_same_v<ElementA, AscendC::int4b_t>, int8_t, ElementA>;

    /// Parameters structure
    struct Params {
        // Data members
        GemmCoord problemShape;
        __gm__ ElementABefore* ptrA;
        LayoutA layoutA;
        LayoutA layoutA2;
        __gm__ ElementB* ptrB1;
        LayoutB layoutB1;
        __gm__ float* ptrBias1;
        __gm__ ElementB* ptrB2;
        LayoutB layoutB2;
        __gm__ float* ptrBias2;
        // The unified op def exposes optional bias1/bias2 inputs; when absent
        // ptrBias1/ptrBias2 are nullptr. Per-channel scale info is fully carried
        // by `weight_scales1` / `weight_scales2` (forwarded as `ptrScale1` / `ptrScale2`).
        __gm__ ElementScale* ptrScale1;
        LayoutScale layoutScale1;
        __gm__ ElementScale* ptrScale2;
        LayoutScale layoutScale2;
        __gm__ ElementD2* ptrOutput;
        LayoutD1 layoutD1;
        LayoutD2 layoutD2;
        GM_ADDR ptrWorkspace;
        GM_ADDR ptrExpertTokenNums;
        int32_t EP;
        int32_t listLen;
        int32_t expertPerRank;
        uint64_t maxOutputSize;
        // 接收端轮次切分：轮表份数上限（host 下发 recvRoundsMax）。
        // maxOutputSize 语义为单轮接收预算 B；单个发送 chunk 内接收行数 R>B 时，
        // 由 AIV/AIC 各自从 chunk cumsumMM + B 推导轮数（ceil(R/B)）并串行多轮处理。
        uint64_t recvRoundsMax{1};
        // for reuse workspace, gmm1 out preRow Stride use max(n,k)
        // single axis must lower than uint32, layoutC need uint32
        uint32_t gmmOutPreRowStride;
        // GMM1 input reuses the SwiGLU output workspace. Inputs are K-dense
        // inside each expert, while every expert reserves currentM * max(K, K2)
        // elements. The tail gap prevents an earlier expert's K2-wide SwiGLU
        // output from overwriting a later expert's unconsumed GMM1 input.
        uint32_t gmm1InputExpertSlotWidth;
        //--------------
        GM_ADDR expertIdx;
        GM_ADDR moeInitRoutingQuantV2Scale;
        GM_ADDR moeInitRoutingQuantV2Offset;
        GM_ADDR expandedX;
        GM_ADDR expandedRowIdx;
        GM_ADDR expertTokensCountOrCumsum;
        GM_ADDR expertTokensBeforeCapacity;
        GM_ADDR dynamicQuantScale;
        GM_ADDR probs;
        GM_ADDR ptrXActiveMask;
        GM_ADDR ptrScales;
        int64_t topK;
        uint32_t epilogueCoreNum;
        // Epilogue scheduling granularity. Default 0 keeps the legacy W4A8
        // behavior (no special throttling). INT8 path historically uses
        // `expertPerRank - 1`; BF16 path historically uses `expertPerRank - 2`.
        uint32_t epilogueGranularity{0};
        float swigluLimit;
        uint32_t activationCode{0};
        float activationParams1{Epilogue::SwigluOaiActivation::DEFAULT_ALPHA};
        float activationParams2{Epilogue::SituActivation::DEFAULT_BETA};
        GM_ADDR contextGM{nullptr};
        // 算子tiling数据地址（GM），ADump启动时由0核dump到Tiling段
        GM_ADDR tilingGM{nullptr};
        GM_ADDR ptrMaskBuffer{nullptr};
        //--------------
        // 通信零冗余：构造后由 Process 赋值。dedupOn=0 时下列字段全 0、布局与
        // 基线逐位一致；=1 时偏移由 host mega_moe_dedup_layout 计算经 tilingData 透传。
        uint32_t dedupOn{0};
        int64_t offsetExpandedDstToSrcRow{0}; // peermem 打包区基址（rank 段 [slots|probs]）
        int64_t dedupOffsetD{0};              // Dedup D 区基址（发送方 rank 分段）
        int64_t distTokenFirstPosSize{0};     // workspace FP 表段字节数（EP·chunkTokens·4B）
        int64_t distTokenLastPosSize{0};      // workspace LP 表段字节数
        int64_t dedupRowMetaSize{0};          // workspace rowMeta 段字节数（recvRoundBudget·32B）

        // Methods
        CATLASS_HOST_DEVICE
        Params() {}

        CATLASS_HOST_DEVICE
        Params(GemmCoord problemShape_, uint32_t EP_, uint32_t listLen_, uint32_t expertPerRank_,
               uint64_t maxOutputSize_, int64_t topK_, uint32_t epilogueCoreNum_, GM_ADDR contextGM_, GM_ADDR ptrA_,
               LayoutA layoutA_, LayoutA layoutA2_, GM_ADDR ptrB1_, LayoutB layoutB1_, GM_ADDR ptrBias1_,
               GM_ADDR ptrB2_, LayoutB layoutB2_, GM_ADDR ptrBias2_, GM_ADDR ptrScale1_, LayoutScale layoutScale1_,
               GM_ADDR ptrScale2_, LayoutScale layoutScale2_, GM_ADDR ptrOutput_, LayoutD1 layoutD1_,
               LayoutD2 layoutD2_, GM_ADDR expertIdx_, GM_ADDR moeInitRoutingQuantV2Scale_,
               GM_ADDR moeInitRoutingQuantV2Offset_, GM_ADDR expertTokensBeforeCapacity_, GM_ADDR probs_,
               GM_ADDR ptrWorkspace_, GM_ADDR gmExpertTokenNums_, GM_ADDR ptrXActiveMask_, GM_ADDR ptrScales_,
               uint32_t epilogueGranularity_ = 0, float swigluLimit_ = std::numeric_limits<float>::infinity(),
               uint32_t activationCode_ = 0, float activationParams1_ = Epilogue::SwigluOaiActivation::DEFAULT_ALPHA,
               float activationParams2_ = Epilogue::SituActivation::DEFAULT_BETA, GM_ADDR tilingGM_ = nullptr,
               GM_ADDR ptrMaskBuffer_ = nullptr)
            : problemShape(problemShape_),
              EP(EP_),
              listLen(listLen_),
              expertPerRank(expertPerRank_),
              maxOutputSize(maxOutputSize_),
              topK(topK_),
              epilogueCoreNum(epilogueCoreNum_),
              epilogueGranularity(epilogueGranularity_),
              swigluLimit(swigluLimit_),
              activationCode(activationCode_),
              activationParams1(activationParams1_),
              activationParams2(activationParams2_),
              contextGM(contextGM_),
              tilingGM(tilingGM_),
              ptrMaskBuffer(ptrMaskBuffer_),
              ptrA(reinterpret_cast<__gm__ ElementABefore*>(ptrA_)),
              layoutA(layoutA_),
              layoutA2(layoutA2_),
              ptrB1(reinterpret_cast<__gm__ ElementB*>(ptrB1_)),
              layoutB1(layoutB1_),
              ptrBias1(reinterpret_cast<__gm__ float*>(ptrBias1_)),
              ptrB2(reinterpret_cast<__gm__ ElementB*>(ptrB2_)),
              layoutB2(layoutB2_),
              ptrBias2(reinterpret_cast<__gm__ float*>(ptrBias2_)),
              ptrScale1(reinterpret_cast<__gm__ ElementScale*>(ptrScale1_)),
              layoutScale1(layoutScale1_),
              ptrScale2(reinterpret_cast<__gm__ ElementScale*>(ptrScale2_)),
              layoutScale2(layoutScale2_),
              ptrOutput(reinterpret_cast<__gm__ ElementD2*>(ptrOutput_)),
              layoutD1(layoutD1_),
              layoutD2(layoutD2_),
              expertIdx(expertIdx_),
              moeInitRoutingQuantV2Scale(moeInitRoutingQuantV2Scale_),
              moeInitRoutingQuantV2Offset(moeInitRoutingQuantV2Offset_),
              expertTokensBeforeCapacity(expertTokensBeforeCapacity_),
              probs(probs_),
              ptrXActiveMask(ptrXActiveMask_),
              ptrScales(ptrScales_),
              ptrWorkspace(ptrWorkspace_),
              ptrExpertTokenNums(gmExpertTokenNums_)
        {
            gmmOutPreRowStride = problemShape.n() > problemShape.k() ? problemShape.n() : problemShape.k();
            uint32_t k2 = problemShape.n() / 2;
            gmm1InputExpertSlotWidth = problemShape.k() > k2 ? problemShape.k() : k2;
        }
    };

    // Methods
    CATLASS_DEVICE
    MegaMoeKernel(Params const& params)
    {
        if ASCEND_IS_AIC {
            coreIdx = AscendC::GetBlockIdx();
            coreNum = AscendC::GetBlockNum();
        }

        if ASCEND_IS_AIV {
            coreIdx = get_block_idx() + get_subblockid() * get_block_num();
            coreNum = get_block_num() * get_subblockdim();
        }

        initBuffer(params);
    }

    CATLASS_DEVICE
    ~MegaMoeKernel() {}

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const& params);

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIC>(Params const& params)
    {
        if (IsRankMasked(RuntimeRank(params))) {
            return;
        }
        syncgmmIdx = 0;
        const int64_t bs = params.problemShape.m();
        const int64_t numChunks = NumChunks(bs);
        const bool compactActivation = UseCompactM1Activation(params);
        for (int64_t chunkIdx = 0; chunkIdx < numChunks; ++chunkIdx) {
            // cumsumMM 每 chunk 指向独立缓冲区（不复用，规避跨 chunk cache 陈旧读）；
            // chunkCumsumMM 保持 chunk 级指向，供轮数推导与轮表生成读取。
            GM_ADDR chunkCumsumPtr = ChunkCumsumPtr(params, chunkIdx);
            chunkCumsumMM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(chunkCumsumPtr));
            cumsumMM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(chunkCumsumPtr));
            // 接收端轮次切分：R ≤ B 时单轮（退化零回归）；R > B 时每轮等待 AIV 轮表就绪后
            // 切换 cumsumMM 到轮表。syncgmmIdx/syncgmm1Idx 按轮归零，flag 槽位按轮复用。
            int64_t numRecvRounds = 1;
            for (int64_t roundIdx = 0;; ++roundIdx) {
                // 原 GMM1 入口的初始等待外移到轮级：rounds==1 时即 chunk cumsum/路由就绪信号，
                // rounds>1 时为 BuildRoundTables 完成后的轮表就绪信号
                AscendC::CrossCoreWaitFlag<0x2>(syncgmmIdx / CROSS_CORE_FLAG_MAX_SET_COUNT);
                syncgmmIdx++;
                // W1 冷启动：flag0 后、GMM1 组 0 wait 前入队哑拷贝，与 pull g0 并发排空；
                // 仅首轮发射一次（权重静态）
                if (chunkIdx == 0 && roundIdx == 0 && params.problemShape.m() <= WEIGHT_L2_PREFETCH_MAX_BS) {
                    // 空专家过滤
                    uint32_t currentM0 = cumsumMM.GetValue((params.EP - 1) * params.expertPerRank);
                    if (currentM0 > 0) {
                        BlockMmad l1EndProbe(resource);
                        uint32_t w1ScratchOffset = AlignUp(l1EndProbe.GetL1EndOffset(), WEIGHT_L2_PREFETCH_CHUNK_BYTES);
                        if (w1ScratchOffset + WEIGHT_L2_PREFETCH_CHUNK_BYTES <= ArchTag::L1_SIZE) {
                            WeightL2PrefetchAicColdStartW1(
                                reinterpret_cast<GM_ADDR>(params.ptrB1), params.listLen != 1,
                                WeightL2PrefetchBytesPerExpert<ElementB>(params.problemShape.k(),
                                                                         params.problemShape.n()),
                                static_cast<uint32_t>(params.expertPerRank),
                                resource.l1Buf.template GetBufferByByte<uint8_t>(w1ScratchOffset));
                        }
                    }
                }
                if (roundIdx == 0) {
                    numRecvRounds = ComputeNumRecvRounds(params);
                }
                if (numRecvRounds > 1) {
                    SetRoundTableBuffers(params, chunkIdx, roundIdx);
                }
                uint32_t activationMask;
                if constexpr (SUPPORTS_INNER_PACKED_B1) {
                    activationMask = GMM1WithFirstPackedB(params, chunkIdx, compactActivation);
                } else {
                    activationMask = GMM1(params, chunkIdx, compactActivation);
                }
                if constexpr (!std::is_same_v<ElementB, AscendC::int4b_t>) {
                    AscendC::CrossCoreWaitFlag<0x2>(SYNCFLAGV2C + chunkIdx * PERMUTE_CHUNK_FLAG_STRIDE);
                }
                if constexpr (SUPPORTS_INNER_PACKED_B1) {
                    GMM2WithFirstPackedB(params, chunkIdx, compactActivation, activationMask);
                } else {
                    GMM2(params, chunkIdx, compactActivation, activationMask);
                }
                syncgmmIdx = 0; // 轮间从 flag 0 复用 syncgmm 握手（与 AIV syncgmm1Idx 对称）
                if (roundIdx + 1 >= numRecvRounds) {
                    break;
                }
            }
        }
    }

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIV>(Params const& params)
    {
        if (IsRankMasked(RuntimeRank(params))) {
            return;
        }
        DispatchAndCombine(params);
    }

private:
    CATLASS_DEVICE
    int32_t RuntimeRank(Params const& params) const
    {
        (void)params;
        return shmem.Rank();
    }

    CATLASS_DEVICE void initBuffer(Params const& params)
    {
        auto tmpContext = reinterpret_cast<__gm__ Mc2Aclnn::Mc2MoeContext*>(params.contextGM);
        shmem.initShmem(tmpContext);
        if ASCEND_IS_AIV {
            GM_ADDR dumpBase = shmem();
            exceptionDump_.Init(dumpBase, params.tilingGM);
        }
        workspaceInfo = WorkspaceInfo(params);
        peermemInfo = PeermemInfo(params, shmem);

        cumsumMM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspaceInfo.ptrcumsumMM));

        if constexpr (std::is_same_v<ElementB, AscendC::int4b_t>) {
            gmS.SetGlobalBuffer(params.ptrScale1);
            gmA1I4.SetGlobalBuffer(reinterpret_cast<__gm__ int4b_t*>(workspaceInfo.ptrA1Int4));
            gmA1I4_I8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(workspaceInfo.ptrA1Int4));
            gmA2I4.SetGlobalBuffer(reinterpret_cast<__gm__ int4b_t*>(workspaceInfo.ptrA2Int4));
            gmA2I4_I8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(workspaceInfo.ptrA2Int4));
            gmS2.SetGlobalBuffer(params.ptrScale2);
        } else {
            gmA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementABefore*>(workspaceInfo.ptrA));
            gmPermutedToken.SetGlobalBuffer(reinterpret_cast<__gm__ ElementD1*>(workspaceInfo.ptrPermutedToken));
        }

        gmC.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC*>(workspaceInfo.ptrC));
        if constexpr (DedupOn_ && std::is_same_v<ElementB, AscendC::int4b_t>) {
            if (params.problemShape.m() == 16384 && params.problemShape.k() == 5120) {
                gmC.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            }
        }
        gmC2.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC*>(workspaceInfo.ptrC2));
        if constexpr (DedupOn_ && std::is_same_v<ElementB, AscendC::int4b_t>) {
            if (params.problemShape.m() == 16384 && params.problemShape.k() == 5120) {
                gmC2.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            }
        }

        gmPerTokenScale1.SetGlobalBuffer(
            reinterpret_cast<__gm__ ElementPerTokenScale*>(workspaceInfo.ptrPerTokenScale));
        gmPerTokenScale2.SetGlobalBuffer(
            reinterpret_cast<__gm__ ElementPerTokenScale*>(workspaceInfo.ptrPerTokenScale2));

        tokenPerExpert.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(shmem() + peermemInfo.offsetPeerTokenPerExpert));

        paddedExpertNumAligned = AlignUp(params.EP * params.expertPerRank + 1, ALIGN_128);
        tokenPerExpertLayout = Layout3D(paddedExpertNumAligned, params.expertPerRank);
        preSumBeforeRank.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspaceInfo.ptrSumBeforeRank));
        maskBufferAddr = params.ptrMaskBuffer;
        InitRankMask(params);

        if ASCEND_IS_AIV {
            InitRouteCache(params);
        }

        InitCombineMode(params);
    }

    CATLASS_DEVICE void InitRankMask(Params const& params)
    {
        if (maskBufferAddr != nullptr) {
            uint32_t rankMaskBytes = AlignUp(params.EP * sizeof(int32_t), BYTE_PER_BLK);
            uint32_t rankMaskUbOffset = ArchTag::UB_SIZE - rankMaskBytes;
            rankMaskLocal = resource.ubBuf.template GetBufferByByte<int32_t>(rankMaskUbOffset);
            rankMaskLocal.SetSize(rankMaskBytes / sizeof(int32_t));
            CopyRankMaskToLocal(params);
        }
    }

    CATLASS_DEVICE void InitRouteCache(Params const& params)
    {
        // UB 顶部保留 rankMask、preSumBeforeRank 和 tokenPerExpert 缓存。
        routeCacheNum = params.EP * params.expertPerRank;
        expertPerRankAligned = AlignUp(params.expertPerRank, 8);
        uint32_t tpeCacheBytes = AlignUp(params.EP * expertPerRankAligned * sizeof(int32_t), BYTE_PER_BLK);
        uint32_t routeCacheBytes = AlignUp(routeCacheNum * sizeof(int32_t), BYTE_PER_BLK);
        uint32_t rankMaskReserved = AlignUp(params.EP * sizeof(int32_t), BYTE_PER_BLK);
        uint32_t routeCacheUbOffset = ArchTag::UB_SIZE - rankMaskReserved - tpeCacheBytes - routeCacheBytes;
        ubTokenPerExpertCache = resource.ubBuf.template GetBufferByByte<int32_t>(routeCacheUbOffset);
        ubPreSumBeforeRankCache = resource.ubBuf.template GetBufferByByte<int32_t>(routeCacheUbOffset + tpeCacheBytes);
    }

    CATLASS_DEVICE void InitCombineMode(Params const& params)
    {
        isCombineV1 = false;
        if constexpr (std::is_same_v<ElementB, int8_t>) {
            isCombineV1 = true;
            if (params.problemShape.m() * params.topK <= 4096) {
                isCombineV1 = false;
            }
        }
    }

    CATLASS_DEVICE
    void CopyRankMaskToLocal(Params const& params)
    {
        if (maskBufferAddr == nullptr) {
            return;
        }
        AscendC::GlobalTensor<int32_t> rankMaskGm;
        rankMaskGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(maskBufferAddr));
        AscendC::DataCopyPad(rankMaskLocal, rankMaskGm, {1, static_cast<uint16_t>(params.EP * sizeof(int32_t)), 0, 0},
                             {});
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    }

    CATLASS_DEVICE
    bool IsRankMasked(int32_t rank)
    {
        if (maskBufferAddr == nullptr) {
            return false;
        }
        return rankMaskLocal.GetValue(rank) != 0;
    }

    template <typename T>
    CATLASS_DEVICE void CopyGMToGM(AscendC::GlobalTensor<T> dst, AscendC::GlobalTensor<T> src, int32_t elemNum,
                                   int32_t ubMoveNum)
    {
        Detail::CopyGMToGMShared<ArchTag>(resource, dst, src, elemNum, ubMoveNum);
    }

    template <typename T>
    CATLASS_DEVICE void CopyGMToGMPerToken(AscendC::GlobalTensor<T> dst, AscendC::GlobalTensor<float> dstScale,
                                           AscendC::GlobalTensor<T> src, int32_t rows, int32_t hiddenSize,
                                           int32_t ubMoveNum, int32_t& pingpongId)
    {
        constexpr int32_t BufferNum = 2;
        AscendC::LocalTensor<T> tmpBuffer1 = resource.ubBuf.template GetBufferByByte<T>(0);
        constexpr int tmpBufferOffset = 96 * 1024;
        AscendC::LocalTensor<T> tmpBuffer2 = resource.ubBuf.template GetBufferByByte<T>(tmpBufferOffset);
        // quant 路径远端 expandedX 行步长 = hiddenSize + 512（行尾含 per-token float scale + padding）
        uint32_t copyInNum = hiddenSize + ALIGN_512;
        auto processCount = CeilDiv(rows, ubMoveNum);
        for (uint32_t processIndex = 0; processIndex < processCount; ++processIndex) {
            pingpongId = (pingpongId + 1) % BufferNum;
            AscendC::TEventID EVENT_ID = pingpongId == 0 ? EVENT_ID0 : EVENT_ID1;
            AscendC::LocalTensor<T> buf = pingpongId == 0 ? tmpBuffer1 : tmpBuffer2;
            AscendC::LocalTensor<float> bufScale = buf[hiddenSize].template ReinterpretCast<float>();
            auto inputOffset = processIndex * ubMoveNum * copyInNum;

            int32_t rowNum = ubMoveNum;
            if (processIndex == processCount - 1) {
                rowNum = rows - processIndex * ubMoveNum;
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID);
            int64_t dataLen = rowNum * copyInNum;
            AscendC::DataCopy(buf, src[inputOffset], dataLen);

            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID);
            auto outputOffset = processIndex * ubMoveNum * hiddenSize;
            // DataCopyExtParams UB 侧 block 间距 = srcStride*32 + blockLen（向上 32B 对齐），
            // 必须等于 UB 内实际行距 copyInNum（hiddenSize + ALIGN_512），否则 blockCount>=2 时
            // 第二行会读到上一行行尾 padding。
            // payload: blockLen=hiddenSize，srcStride = (copyInNum-hiddenSize)/32 = ALIGN_512/32
            // scale:   blockLen=4，srcStride = copyInNum/32 - 1，使 srcStride*32+4 对齐后 = copyInNum
#define U16(x) static_cast<uint16_t>(x)
            AscendC::DataCopyPad(dst[outputOffset], buf, {U16(rowNum), U16(hiddenSize), U16(ALIGN_512 / 32), 0, 0});
            AscendC::DataCopyPad(dstScale[processIndex * ubMoveNum], bufScale,
                                 {U16(rowNum), U16(sizeof(float)), U16(copyInNum / 32 - 1), 0, 0});
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID);
        }
    }

    CATLASS_DEVICE void FetchAndPreprocessInt8ToInt4(uint64_t gmOffsetA, AscendC::GlobalTensor<float> dstScale,
                                                     AscendC::GlobalTensor<int8_t> src, int32_t rows,
                                                     int32_t hiddenSize)
    {
        Detail::FetchAndPreprocessInt8ToInt4Shared<ArchTag>(resource, gmA1I4_I8, gmOffsetA, dstScale, src, rows,
                                                            hiddenSize, static_cast<uint32_t>(hiddenSize), coreNum);
    }

    CATLASS_DEVICE
    void GetCumsumForMMAIV(AscendC::GlobalTensor<int32_t>& tokenPerExpert, AscendC::GlobalTensor<int32_t>& result,
                           uint32_t expertPerRank, uint32_t rankId, uint32_t EP)
    {
        int32_t expertPerRankAligned = AlignUp(expertPerRank, 8);
        AscendC::LocalTensor<int32_t> tmpBuffer1 = resource.ubBuf.template GetBufferByByte<int32_t>(0);
        AscendC::LocalTensor<int32_t> tmpResult =
            resource.ubBuf.template GetBufferByByte<int32_t>(EP * expertPerRank * sizeof(int32_t));
#define U16(x) static_cast<uint16_t>(x)

        AscendC::DataCopyPad(tmpBuffer1, tokenPerExpert[rankId * expertPerRank],
                             {U16(EP), U16(expertPerRank * sizeof(int32_t)),
                              U16((paddedExpertNumAligned - expertPerRank) * sizeof(int32_t)), 0},
                             {});

        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        for (uint32_t i = 1; i < EP; ++i) {
            AscendC::Add(tmpBuffer1[i * expertPerRankAligned], tmpBuffer1[i * expertPerRankAligned],
                         tmpBuffer1[(i - 1) * expertPerRankAligned], expertPerRank);
            AscendC::PipeBarrier<PIPE_V>();
        }

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

        AscendC::DataCopyPad(result, tmpBuffer1, {U16(EP), U16((expertPerRank) * sizeof(int32_t)), 0, 0});
        // cumsumMM 写出落盘后再返回，消费方（dispatch/GMM）经 SyncAll 读取时数据已就绪
        AscendC::PipeBarrier<PIPE_MTE3>();
    }

    // 将 tokenPerExpert / preSumBeforeRank 从 GM 搬入本核 UB 缓存（每 chunk 在
    // AllGather + cumsum + SyncAll 之后由全部 AIV 核各刷一份），后续 dispatch /
    // combine / epilogue 的标量读取一律走 UB，不再直接读 GM。
    CATLASS_DEVICE void CacheRouteTablesToUb(Params const& params)
    {
        if (routeCacheNum == 0) {
            return;
        }
        // tokenPerExpert 紧凑化：[dstEpIdx][runtimeRank][groupIdx] -> UB[dstEpIdx*expertPerRank+groupIdx]
        // 与 GetCumsumForMMAIV 相同的 2D DataCopyPad（跨 dstEpIdx 取 runtimeRank 平面）
        uint32_t runtimeRank = static_cast<uint32_t>(RuntimeRank(params));
        AscendC::DataCopyPad(
            ubTokenPerExpertCache, tokenPerExpert[runtimeRank * params.expertPerRank],
            {static_cast<uint16_t>(params.EP), static_cast<uint16_t>(params.expertPerRank * sizeof(int32_t)),
             static_cast<uint16_t>((paddedExpertNumAligned - params.expertPerRank) * sizeof(int32_t)), 0},
            {});
        // preSumBeforeRank 连续存放，整段搬入
        AscendC::DataCopyPad(ubPreSumBeforeRankCache, preSumBeforeRank,
                             {1, static_cast<uint16_t>(routeCacheNum * sizeof(int32_t)), 0, 0}, {});
        // 标量读取前确保 MTE2 搬入完成（与 CopyRankMaskToLocal 一致）
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    }

    // 发送侧 chunk 总数
    CATLASS_DEVICE static int64_t NumChunks(int64_t bs)
    {
        return (bs + PERMUTE_CHUNK - 1) / PERMUTE_CHUNK;
    }

    // 每 chunk 的 cumsum 独立缓冲基址（按 chunk 数分配多份，规避跨 chunk cache 陈旧读）
    CATLASS_DEVICE GM_ADDR ChunkCumsumPtr(Params const& params, int64_t chunkIdx) const
    {
        return workspaceInfo.ptrcumsumMM +
               chunkIdx * static_cast<int64_t>(params.EP) * params.EP * params.expertPerRank * sizeof(int32_t);
    }

    // 接收端轮次切分
    // 单个发送 chunk 内本卡待接收总行数 R = Σ_g cumsumMM[(EP-1)*epr+g]，
    // 轮数 = ceil(R / B)，B = params.maxOutputSize（单轮接收预算）。
    // 调用前提：cumsumMM 已指向 chunk 级缓冲。AIV/AIC 两侧独立调用，结果一致。
    CATLASS_DEVICE int64_t ComputeNumRecvRounds(Params const& params)
    {
        const int64_t roundBudget = static_cast<int64_t>(params.maxOutputSize);
        int64_t totalRows = 0;
        for (uint32_t g = 0; g < params.expertPerRank; ++g) {
            totalRows += cumsumMM.GetValue((params.EP - 1) * params.expertPerRank + g);
        }
        int64_t rounds = (totalRows + roundBudget - 1) / roundBudget;
        return rounds < 1 ? 1 : rounds;
    }

    // 轮表段索引：每份三段 [cumsumMM_r | tokenPerExpert_r | preSumBeforeRank_r]
    enum class RoundTableSeg : int32_t {
        kCumsum = 0,
        kTokenPerExpert = 1,
        kPreSum = 2
    };
    // 轮表每份段数（host 侧 workspace 公式按同值分配）
    static constexpr int64_t ROUND_TABLE_SEGMENTS = 3;

    // (chunk, round) 轮表基址：每份三段 [cumsumMM_r | tokenPerExpert_r | preSumBeforeRank_r]，
    // 各 EP*expertPerRank int32。
    CATLASS_DEVICE GM_ADDR RoundTablePtr(Params const& params, int64_t chunkIdx, int64_t roundIdx,
                                         RoundTableSeg which) const
    {
        const int64_t seg =
            static_cast<int64_t>(params.EP) * static_cast<int64_t>(params.expertPerRank) * sizeof(int32_t);
        return workspaceInfo.ptrRoundTables +
               ((chunkIdx * static_cast<int64_t>(params.recvRoundsMax) + roundIdx) * ROUND_TABLE_SEGMENTS +
                static_cast<int64_t>(which)) *
                   seg;
    }

    // 轮表生成（仅 numRecvRounds > 1 时由 core0 调用）：由 chunk 级 cumsumMM 推导 (chunk, roundIdx)
    // 的三张轮表并写 GM。count[s][g] = cumsumMM[s*epr+g] - cumsumMM[(s-1)*epr+g]，不依赖 UB 缓存
    // （其内容已被上一轮轮表覆盖）。第 r 轮覆盖行区间 [r*B, min((r+1)*B, R))：
    //   tokenPerExpert_r[s][g] = max(0, min((r+1)*B, blkLo+cnt) - max(r*B, blkLo))
    //   preSumBeforeRank_r[s][g] = max(r*B, blkLo)，即块内偏移（仍是 chunk A/D 行空间全局偏移）
    //   cumsumMM_r[(s-1)*epr+g] = Σ_{s'<s} tokenPerExpert_r[g][s']，[(EP-1)*epr+g] = 轮内 group 行数
    CATLASS_DEVICE void FillRoundTables(AscendC::LocalTensor<int32_t>& ubCumR, AscendC::LocalTensor<int32_t>& ubTpeR,
                                        AscendC::LocalTensor<int32_t>& ubPreSumR, int64_t epr, int64_t ep,
                                        int64_t roundLo, int64_t roundHi)
    {
        for (int64_t g = 0; g < epr; ++g) {
            int64_t prevGroupSum = 0;
            for (int64_t gg = 0; gg < g; ++gg) {
                prevGroupSum += chunkCumsumMM.GetValue((ep - 1) * epr + gg);
            }
            int64_t pre = 0;
            for (int64_t s = 0; s < ep; ++s) {
                const int64_t cumCur = chunkCumsumMM.GetValue(s * epr + g);
                const int64_t cumPrev = s > 0 ? chunkCumsumMM.GetValue((s - 1) * epr + g) : 0;
                const int64_t blkLo = prevGroupSum + cumPrev;     // 块起点（chunk 行空间）
                const int64_t blkHi = blkLo + (cumCur - cumPrev); // 块终点（开区间）
                const int64_t lo = roundLo > blkLo ? roundLo : blkLo;
                const int64_t hi = blkHi < roundHi ? blkHi : roundHi;
                const int64_t m = hi > lo ? (hi - lo) : 0;
                if (s > 0) {
                    ubCumR.SetValue((s - 1) * epr + g, static_cast<int32_t>(pre));
                }
                ubTpeR.SetValue(s * epr + g, static_cast<int32_t>(m));
                ubPreSumR.SetValue(s * epr + g, static_cast<int32_t>(lo)); // = blkLo + slice_r
                pre += m;
            }
            ubCumR.SetValue((ep - 1) * epr + g, static_cast<int32_t>(pre));
        }
    }

    CATLASS_DEVICE void BuildRoundTables(Params const& params, int64_t chunkIdx, int64_t roundIdx)
    {
        if (coreIdx != 0) {
            return;
        }
        const int64_t B = static_cast<int64_t>(params.maxOutputSize);
        const int64_t epr = static_cast<int64_t>(params.expertPerRank);
        const int64_t ep = static_cast<int64_t>(params.EP);
        const int64_t roundLo = roundIdx * B;
        const int64_t roundHi = roundLo + B; // 轮右界（开区间）
        const int64_t n = ep * epr;

        AscendC::LocalTensor<int32_t> ubCumR = resource.ubBuf.template GetBufferByByte<int32_t>(0);
        AscendC::LocalTensor<int32_t> ubTpeR = resource.ubBuf.template GetBufferByByte<int32_t>(n * sizeof(int32_t));
        AscendC::LocalTensor<int32_t> ubPreSumR =
            resource.ubBuf.template GetBufferByByte<int32_t>(2 * n * sizeof(int32_t));
        FillRoundTables(ubCumR, ubTpeR, ubPreSumR, epr, ep, roundLo, roundHi);

        // UB 标量写完成后再发起 MTE3 搬出（与 AllGatherTokenPerExpert 的 S_MTE3 同步一致）
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::GlobalTensor<int32_t> gmDst;
        AscendC::DataCopyParams cpParams{1, static_cast<uint16_t>(n * sizeof(int32_t)), 0, 0};
        gmDst.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(RoundTablePtr(params, chunkIdx, roundIdx, RoundTableSeg::kCumsum)));
        AscendC::DataCopyPad(gmDst, ubCumR, cpParams);
        gmDst.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(
            RoundTablePtr(params, chunkIdx, roundIdx, RoundTableSeg::kTokenPerExpert)));
        AscendC::DataCopyPad(gmDst, ubTpeR, cpParams);
        gmDst.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(RoundTablePtr(params, chunkIdx, roundIdx, RoundTableSeg::kPreSum)));
        AscendC::DataCopyPad(gmDst, ubPreSumR, cpParams);
        // 轮表 GM 写出落盘后再返回，消费方（其他 AIV 的 MTE2 搬入 / AIC 标量读）经 SyncAll 读取
        // （与 GetCumsumForMMAIV 的 cumsumMM 写出约束一致）
        AscendC::PipeBarrier<PIPE_MTE3>();
    }

    // 将成员 cumsumMM 切换到 (chunk, round) 轮表，并设置轮表 tpe_r / preSum_r 的 GT
    // （chunkCumsumMM 保持指向 chunk 级缓冲，供下一轮 BuildRoundTables 使用）
    CATLASS_DEVICE void SetRoundTableBuffers(Params const& params, int64_t chunkIdx, int64_t roundIdx)
    {
        cumsumMM.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(RoundTablePtr(params, chunkIdx, roundIdx, RoundTableSeg::kCumsum)));
        roundTokenPerExpertGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(
            RoundTablePtr(params, chunkIdx, roundIdx, RoundTableSeg::kTokenPerExpert)));
        roundPreSumBeforeRankGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(RoundTablePtr(params, chunkIdx, roundIdx, RoundTableSeg::kPreSum)));
        // CombineV2 的 epilogue 以成员 GT 读 D 区写回偏移表，轮内切到 preSum_r
        // （= 全局 chunk 行偏移，D 区布局不受轮次影响）；
        // 调用方须在下一 chunk 的 AllGather 前恢复其 chunk 级指向
        preSumBeforeRank.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(RoundTablePtr(params, chunkIdx, roundIdx, RoundTableSeg::kPreSum)));
    }

    // 将本轮轮表 tpe_r / preSum_r 刷新到本核 UB 路由缓存（布局与 chunk 级紧凑缓存一致，
    // dispatch / CombineV1 / CombineV2 / BlockEpilogue3 读取路径零改动）。仅 rounds>1 时调用。
    CATLASS_DEVICE void CacheRoundTablesToUb(Params const& params)
    {
        if (routeCacheNum == 0) {
            return;
        }
        AscendC::DataCopyPad(
            ubTokenPerExpertCache, roundTokenPerExpertGm,
            {static_cast<uint16_t>(params.EP), static_cast<uint16_t>(params.expertPerRank * sizeof(int32_t)), 0, 0},
            {});
        AscendC::DataCopyPad(ubPreSumBeforeRankCache, roundPreSumBeforeRankGm,
                             {1, static_cast<uint16_t>(routeCacheNum * sizeof(int32_t)), 0, 0}, {});
        // 标量读取前确保 MTE2 搬入完成（与 CacheRouteTablesToUb 一致）
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    }

    static constexpr bool TTR_MEGA_INNER_GMM1_B1 = true;
    static constexpr bool TTR_MEGA_INNER_GMM2_B1 = true;
    static constexpr bool SUPPORTS_INNER_PACKED_B1 =
        HasKey1092InnerB1<BlockMmad>::value && !DedupOn_ && std::is_same_v<ElementB, AscendC::int4b_t> &&
        std::is_same_v<LayoutB, layout::zN> && BlockMmad::DispatchPolicy::ASYNC &&
        L1TileShape::K == 512 && L1TileShape::N == 256;

    CATLASS_DEVICE
    void WaitInnerGmm1Dispatch(uint32_t& syncGroupIdx, uint32_t readyEvents)
    {
        for (; syncGroupIdx < readyEvents; ++syncGroupIdx) {
            AscendC::CrossCoreWaitFlag<0x2>(syncgmmIdx / CROSS_CORE_FLAG_MAX_SET_COUNT);
            ++syncgmmIdx;
        }
    }

    CATLASS_DEVICE
    void WaitInnerGmm2Activation(int64_t chunkIdx)
    {
        AscendC::CrossCoreWaitFlag<0x2>(SYNCFLAGV2C + chunkIdx * PERMUTE_CHUNK_FLAG_STRIDE);
    }

    CATLASS_DEVICE
    bool UseInnerPackedB1(Params const& params) const
    {
        return SUPPORTS_INNER_PACKED_B1 && params.EP == 8 &&
               params.expertPerRank == 48 && params.topK == 6 &&
               (params.problemShape.m() == 1 || params.problemShape.m() == 6) &&
               params.problemShape.k() == 5120 && params.problemShape.n() == 4608;
    }

    CATLASS_DEVICE
    bool UseCompactM1Activation(Params const& params) const
    {
        return !DedupOn_ && std::is_same_v<ElementB, AscendC::int4b_t> &&
               params.problemShape.m() == 1 && params.EP == 8 && params.topK == 6 &&
               params.expertPerRank == 48 && params.maxOutputSize >= 48;
    }

    CATLASS_DEVICE
    uint32_t GMM1(Params const& params, int64_t chunkIdx, bool compactActivation)
    {
        icache_preload(ICACHE_PRELOAD_LINES);
        BlockScheduler blockScheduler;
        BlockMmad blockMmad(resource);

        int64_t gmGroupOffsetA = 0;
        int64_t gmGroupOffsetB = 0;
        int64_t gmGroupOffsetC = 0;
        uint32_t startCoreIdx = 0;
        uint32_t syncGroupIdx = 0;
        uint32_t dispatchEventCount = 0;
        int64_t preCurrentmSum = 0;
        int32_t syncLoopIdx = -1;
        uint32_t activationSegment = 0;
        uint32_t activationMask = 0;
        bool segmentLive = false;

        // 说明：原 GMM1 入口的 "等待 AIV 完成 cumsum" 初始等待已外移到 AIC operator() 的
        // 轮循环内（轮表就绪信号），syncgmmIdx 由调用方维护并已指向第一个 per-group 信号。

        // W1 预取激活时 gmB1 恒 NORMAL（DISABLE 双向 bypass 使预取失效）；
        // 未激活（超门槛）恢复 DISABLE（单 M-tile 组权重单次读）；门槛算式与 AicRange 同源。
        const uint64_t w1PrefetchCap = static_cast<uint64_t>(WEIGHT_L2_PREFETCH_COLDSTART_CHUNKS) *
                                       AscendC::GetBlockNum() * WEIGHT_L2_PREFETCH_CHUNK_BYTES;
        const bool w1Prefetched =
            WeightL2PrefetchBytesPerExpert<ElementB>(params.problemShape.k(), params.problemShape.n()) <= w1PrefetchCap;

        AscendC::GlobalTensor<ElementB> gmB1;

        for (uint32_t groupIdx = 0; groupIdx < params.expertPerRank; ++groupIdx) {
            uint32_t currentM = cumsumMM.GetValue((params.EP - 1) * params.expertPerRank + groupIdx);
            if (preCurrentmSum >= params.maxOutputSize) {
                currentM = 0;
            } else if (preCurrentmSum + currentM >= params.maxOutputSize) {
                currentM = params.maxOutputSize - preCurrentmSum;
            }

            if constexpr (std::is_same_v<ElementB, AscendC::int4b_t>) {
                if (compactActivation) {
                    segmentLive = segmentLive || currentM != 0;
                    // Retain the last dispatch event even for an empty final expert.
                    if (currentM != 0 || groupIdx + 1 == params.expertPerRank) {
                        ++dispatchEventCount;
                    }
                }
                currentM = currentM * GATE_UP_ROWS_PER_TOKEN;
            }

            GemmCoord inGroupProblemShape{currentM, params.problemShape.n(), params.problemShape.k()};
            // At most 48 routed rows, expanded to the W4 pair width. Every live
            // expert still applies the same cache hint as in the original path.
            const bool skipEmptySetup = compactActivation && currentM == 0 &&
                L1TileShape::M >= 48 * GATE_UP_ROWS_PER_TOKEN;
            uint32_t coreLoops = 0;
            if (!skipEmptySetup) {
                int32_t arrayGroupIdx = params.listLen == 1 ? 0 : groupIdx;
                gmB1.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB*>(
                    GetTensorAddr<ElementB>(arrayGroupIdx, reinterpret_cast<GM_ADDR>(params.ptrB1))));
                gmS.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale*>(
                    GetTensorAddr<int64_t>(arrayGroupIdx, reinterpret_cast<GM_ADDR>(params.ptrScale1))));

                if constexpr (!std::is_same_v<ElementB, AscendC::int4b_t>) {
                    AscendC::PipeBarrier<PIPE_ALL>();
                }

                if (!w1Prefetched && currentM <= L1TileShape::M) {
                    gmB1.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                }

                LayoutA layoutA = params.layoutA.GetTileLayout(inGroupProblemShape.GetCoordMK());
                LayoutB layoutB1 = params.layoutB1;
                LayoutScale layoutScale = params.layoutScale1;
                LayoutC layoutC(inGroupProblemShape.m(), inGroupProblemShape.n(), params.gmmOutPreRowStride);
                blockScheduler.Update(inGroupProblemShape, MakeCoord(L1TileShape::M, L1TileShape::N));
                coreLoops = blockScheduler.GetCoreLoops();
                // Determine the starting loopIdx of the current core under the current groupIdx
                uint32_t startLoopIdx = ((coreIdx < startCoreIdx) ? (coreIdx + coreNum) : coreIdx) - startCoreIdx;
                // Loop through the matmul of each groupIdx

                uint32_t mTile = 0;
                uint32_t nTile = 0;
                uint32_t nTiles = 0;
                if constexpr (PACKED_W4_TILE_ORDER) {
                    nTiles = CeilDiv<L1TileShape::N>(inGroupProblemShape.n());
                    const uint32_t extra = coreLoops % coreNum;
                    const uint32_t first = startLoopIdx * (coreLoops / coreNum) +
                                           (startLoopIdx < extra ? startLoopIdx : extra);
                    mTile = first / nTiles;
                    nTile = first % nTiles;
                }
                for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += coreNum) {
                    const uint32_t readyEvents = compactActivation ? dispatchEventCount : groupIdx + 1;
                    for (; syncGroupIdx < readyEvents; syncGroupIdx++) {
                        AscendC::CrossCoreWaitFlag<0x2>(syncgmmIdx / CROSS_CORE_FLAG_MAX_SET_COUNT);
                        syncgmmIdx++;
                    }
                    // Compute block location
                    GemmCoord blockCoord;
                    if constexpr (PACKED_W4_TILE_ORDER) {
                        blockCoord = GemmCoord{mTile, nTile, 0};
                        if (++nTile == nTiles) {
                            nTile = 0;
                            ++mTile;
                        }
                    } else {
                        blockCoord = blockScheduler.GetBlockCoord(loopIdx);
                    }
                    GemmCoord actualBlockShape = blockScheduler.GetActualBlockShape(blockCoord);
                    // Compute initial location in logical coordinates
                    int64_t gmOffsetA, gmOffsetB, gmOffsetC;
                    Detail::GetGmmTileOffsets<L1TileShape>(blockCoord, layoutA, layoutB1, layoutC, gmOffsetA, gmOffsetB,
                                                           gmOffsetC);
                    if constexpr (PACKED_W4_TILE_ORDER) {
                        gmOffsetB = static_cast<int64_t>(blockCoord.n()) * L1TileShape::N * inGroupProblemShape.k();
                    }
                    if (currentM > 0) {
                        if constexpr (std::is_same_v<ElementB, AscendC::int4b_t>) {
                            int64_t gmOffsetS = blockCoord.n() * L1TileShape::N +
                                                (params.listLen == 1 ? groupIdx * params.problemShape.n() : 0);
                            if constexpr (BlockMmad::DispatchPolicy::ASYNC) {
                                blockMmad(gmS[gmOffsetS], layoutScale, gmA1I4[gmGroupOffsetA + gmOffsetA], layoutA,
                                          gmB1[gmGroupOffsetB + gmOffsetB], layoutB1, gmC[gmGroupOffsetC + gmOffsetC],
                                          layoutC, actualBlockShape, Callback{}, Callback{});
                            } else {
                                blockMmad(gmS[gmOffsetS], layoutScale, gmA1I4[gmGroupOffsetA + gmOffsetA], layoutA,
                                          gmB1[gmGroupOffsetB + gmOffsetB], layoutB1, gmC[gmGroupOffsetC + gmOffsetC],
                                          layoutC, actualBlockShape);
                            }
                        } else if constexpr (std::is_same_v<ElementA, int8_t>) {
                            int64_t gmOffsetS = blockCoord.n() * L1TileShape::N +
                                                (params.listLen == 1 ? groupIdx * params.problemShape.n() : 0);
                            blockMmad(gmA[gmGroupOffsetA + gmOffsetA], layoutA, gmB1[gmGroupOffsetB + gmOffsetB], layoutB1,
                                      gmC[gmGroupOffsetC + gmOffsetC], layoutC, gmS[gmOffsetS], layoutScale,
                                      actualBlockShape);
                        } else {
                            blockMmad(gmA[gmGroupOffsetA + gmOffsetA], layoutA, gmB1[gmGroupOffsetB + gmOffsetB], layoutB1,
                                      gmC[gmGroupOffsetC + gmOffsetC], layoutC, gmS, layoutScale, actualBlockShape);
                        }
                    }
                }
            }

            if constexpr (std::is_same_v<ElementB, AscendC::int4b_t>) {
                if (IsSyncTask(groupIdx, params.expertPerRank)) {
                    if (!compactActivation || segmentLive) {
                        syncLoopIdx++;
                        if constexpr (BlockMmad::DispatchPolicy::ASYNC) {
                            blockMmad.SynchronizeBlock();
                        }
                        blockMmad.Finalize(syncLoopIdx, SYNCFLAGC2V + chunkIdx * PERMUTE_CHUNK_FLAG_STRIDE);
                    }
                    if (compactActivation) {
                        if (segmentLive) {
                            activationMask |= 1U << activationSegment;
                        }
                        ++activationSegment;
                        segmentLive = false;
                    }
                }
            } else {
                if ((groupIdx + 1) == params.epilogueGranularity && (groupIdx < params.expertPerRank - 1)) {
                    syncLoopIdx++;
                    if constexpr (BlockMmad::DispatchPolicy::ASYNC) {
                        blockMmad.SynchronizeBlock();
                    }
                    blockMmad.Finalize(syncLoopIdx, SYNCFLAGC2V + chunkIdx * PERMUTE_CHUNK_FLAG_STRIDE);
                }
            }

            if constexpr (std::is_same_v<ElementB, AscendC::int4b_t>) {
                preCurrentmSum += currentM / GATE_UP_ROWS_PER_TOKEN;
            } else {
                preCurrentmSum += currentM;
            }
            // 每个专家之间在k小于k2的时候不是密排，所以这里不取k
            gmGroupOffsetA += inGroupProblemShape.m() * params.gmm1InputExpertSlotWidth;
            if (params.listLen == 1) {
                gmGroupOffsetB += inGroupProblemShape.k() * inGroupProblemShape.n();
            }
            gmGroupOffsetC += inGroupProblemShape.m() * params.gmmOutPreRowStride;
            if (!skipEmptySetup) {
                startCoreIdx = (startCoreIdx + coreLoops) % coreNum;
            }
        }

        const uint32_t eventCount = compactActivation ? dispatchEventCount : params.expertPerRank;
        for (; syncGroupIdx < eventCount; syncGroupIdx++) {
            AscendC::CrossCoreWaitFlag<0x2>(syncgmmIdx / CROSS_CORE_FLAG_MAX_SET_COUNT);
            syncgmmIdx++;
        }

        if constexpr (!std::is_same_v<ElementB, AscendC::int4b_t>) {
            if constexpr (BlockMmad::DispatchPolicy::ASYNC) {
                blockMmad.SynchronizeBlock();
            }
            blockMmad.Finalize(syncLoopIdx + 1, SYNCFLAGC2V + chunkIdx * PERMUTE_CHUNK_FLAG_STRIDE);
        }
        return activationMask;
    }

    CATLASS_DEVICE
    uint32_t GMM1WithFirstPackedB(Params const& params, int64_t chunkIdx, bool compactActivation)
    {
        icache_preload(ICACHE_PRELOAD_LINES);
        BlockScheduler blockScheduler;
        BlockMmad blockMmad(resource);
        const bool earlyB1 = UseInnerPackedB1(params);

        int64_t gmGroupOffsetA = 0;
        int64_t gmGroupOffsetB = 0;
        int64_t gmGroupOffsetC = 0;
        uint32_t startCoreIdx = 0;
        uint32_t syncGroupIdx = 0;
        uint32_t dispatchEventCount = 0;
        int64_t preCurrentmSum = 0;
        int32_t syncLoopIdx = -1;
        uint32_t activationSegment = 0;
        uint32_t activationMask = 0;
        bool segmentLive = false;

        // 说明：原 GMM1 入口的 "等待 AIV 完成 cumsum" 初始等待已外移到 AIC operator() 的
        // 轮循环内（轮表就绪信号），syncgmmIdx 由调用方维护并已指向第一个 per-group 信号。

        // W1 预取激活时 gmB1 恒 NORMAL（DISABLE 双向 bypass 使预取失效）；
        // 未激活（超门槛）恢复 DISABLE（单 M-tile 组权重单次读）；门槛算式与 AicRange 同源。
        const uint64_t w1PrefetchCap = static_cast<uint64_t>(WEIGHT_L2_PREFETCH_COLDSTART_CHUNKS) *
                                       AscendC::GetBlockNum() * WEIGHT_L2_PREFETCH_CHUNK_BYTES;
        const bool w1Prefetched =
            WeightL2PrefetchBytesPerExpert<ElementB>(params.problemShape.k(), params.problemShape.n()) <= w1PrefetchCap;

        AscendC::GlobalTensor<ElementB> gmB1;

        for (uint32_t groupIdx = 0; groupIdx < params.expertPerRank; ++groupIdx) {
            uint32_t currentM = cumsumMM.GetValue((params.EP - 1) * params.expertPerRank + groupIdx);
            if (preCurrentmSum >= params.maxOutputSize) {
                currentM = 0;
            } else if (preCurrentmSum + currentM >= params.maxOutputSize) {
                currentM = params.maxOutputSize - preCurrentmSum;
            }

            if constexpr (std::is_same_v<ElementB, AscendC::int4b_t>) {
                if (compactActivation) {
                    segmentLive = segmentLive || currentM != 0;
                    // Retain the last dispatch event even for an empty final expert.
                    if (currentM != 0 || groupIdx + 1 == params.expertPerRank) {
                        ++dispatchEventCount;
                    }
                }
                currentM = currentM * GATE_UP_ROWS_PER_TOKEN;
            }

            GemmCoord inGroupProblemShape{currentM, params.problemShape.n(), params.problemShape.k()};
            // At most 48 routed rows, expanded to the W4 pair width. Every live
            // expert still applies the same cache hint as in the original path.
            const bool skipEmptySetup = compactActivation && currentM == 0 &&
                L1TileShape::M >= 48 * GATE_UP_ROWS_PER_TOKEN;
            uint32_t coreLoops = 0;
            if (!skipEmptySetup) {
                int32_t arrayGroupIdx = params.listLen == 1 ? 0 : groupIdx;
                gmB1.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB*>(
                    GetTensorAddr<ElementB>(arrayGroupIdx, reinterpret_cast<GM_ADDR>(params.ptrB1))));
                gmS.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale*>(
                    GetTensorAddr<int64_t>(arrayGroupIdx, reinterpret_cast<GM_ADDR>(params.ptrScale1))));

                if constexpr (!std::is_same_v<ElementB, AscendC::int4b_t>) {
                    AscendC::PipeBarrier<PIPE_ALL>();
                }

                if (!w1Prefetched && currentM <= L1TileShape::M) {
                    gmB1.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                }

                LayoutA layoutA = params.layoutA.GetTileLayout(inGroupProblemShape.GetCoordMK());
                LayoutB layoutB1 = params.layoutB1;
                LayoutScale layoutScale = params.layoutScale1;
                LayoutC layoutC(inGroupProblemShape.m(), inGroupProblemShape.n(), params.gmmOutPreRowStride);
                blockScheduler.Update(inGroupProblemShape, MakeCoord(L1TileShape::M, L1TileShape::N));
                coreLoops = blockScheduler.GetCoreLoops();
                // Determine the starting loopIdx of the current core under the current groupIdx
                uint32_t startLoopIdx = ((coreIdx < startCoreIdx) ? (coreIdx + coreNum) : coreIdx) - startCoreIdx;
                // Loop through the matmul of each groupIdx

                uint32_t mTile = 0;
                uint32_t nTile = 0;
                uint32_t nTiles = 0;
                if constexpr (PACKED_W4_TILE_ORDER) {
                    nTiles = CeilDiv<L1TileShape::N>(inGroupProblemShape.n());
                    const uint32_t extra = coreLoops % coreNum;
                    const uint32_t first = startLoopIdx * (coreLoops / coreNum) +
                                           (startLoopIdx < extra ? startLoopIdx : extra);
                    mTile = first / nTiles;
                    nTile = first % nTiles;
                }
                for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += coreNum) {
                    const uint32_t readyEvents = compactActivation ? dispatchEventCount : groupIdx + 1;
                    bool firstBStaged = false;
                    const bool stageBeforeDispatch = earlyB1 &&
                        currentM != 0 && syncGroupIdx < readyEvents;
                    if (!stageBeforeDispatch) {
                        WaitInnerGmm1Dispatch(syncGroupIdx, readyEvents);
                    }
                    // Compute block location
                    GemmCoord blockCoord;
                    if constexpr (PACKED_W4_TILE_ORDER) {
                        blockCoord = GemmCoord{mTile, nTile, 0};
                        if (++nTile == nTiles) {
                            nTile = 0;
                            ++mTile;
                        }
                    } else {
                        blockCoord = blockScheduler.GetBlockCoord(loopIdx);
                    }
                    GemmCoord actualBlockShape = blockScheduler.GetActualBlockShape(blockCoord);
                    // Compute initial location in logical coordinates
                    int64_t gmOffsetA, gmOffsetB, gmOffsetC;
                    Detail::GetGmmTileOffsets<L1TileShape>(blockCoord, layoutA, layoutB1, layoutC, gmOffsetA, gmOffsetB,
                                                           gmOffsetC);
                    if constexpr (PACKED_W4_TILE_ORDER) {
                        gmOffsetB = static_cast<int64_t>(blockCoord.n()) * L1TileShape::N * inGroupProblemShape.k();
                    }
                    if (currentM > 0) {
                        if constexpr (std::is_same_v<ElementB, AscendC::int4b_t>) {
                            int64_t gmOffsetS = blockCoord.n() * L1TileShape::N +
                                                (params.listLen == 1 ? groupIdx * params.problemShape.n() : 0);
                            if constexpr (BlockMmad::DispatchPolicy::ASYNC) {
                                if constexpr (SUPPORTS_INNER_PACKED_B1) {
                                    auto gmWeightTile = gmB1[gmGroupOffsetB + gmOffsetB];
                                    if constexpr (TTR_MEGA_INNER_GMM1_B1) {
                                        if (stageBeforeDispatch) {
                                            blockMmad.StageFirstPackedB(gmWeightTile, layoutB1);
                                            firstBStaged = true;
                                            WaitInnerGmm1Dispatch(syncGroupIdx, readyEvents);
                                        }
                                    }
                                    blockMmad.RunWithFirstPackedB(gmS[gmOffsetS], layoutScale, gmA1I4[gmGroupOffsetA + gmOffsetA], layoutA,
                                                                 gmWeightTile, layoutB1, gmC[gmGroupOffsetC + gmOffsetC],
                                              layoutC, actualBlockShape, Callback{}, Callback{}, -1, 0, firstBStaged);
                                } else {
                                    blockMmad(gmS[gmOffsetS], layoutScale, gmA1I4[gmGroupOffsetA + gmOffsetA], layoutA,
                                              gmB1[gmGroupOffsetB + gmOffsetB], layoutB1, gmC[gmGroupOffsetC + gmOffsetC],
                                              layoutC, actualBlockShape, Callback{}, Callback{});
                                }
                            } else {
                                blockMmad(gmS[gmOffsetS], layoutScale, gmA1I4[gmGroupOffsetA + gmOffsetA], layoutA,
                                          gmB1[gmGroupOffsetB + gmOffsetB], layoutB1, gmC[gmGroupOffsetC + gmOffsetC],
                                          layoutC, actualBlockShape);
                            }
                        } else if constexpr (std::is_same_v<ElementA, int8_t>) {
                            int64_t gmOffsetS = blockCoord.n() * L1TileShape::N +
                                                (params.listLen == 1 ? groupIdx * params.problemShape.n() : 0);
                            blockMmad(gmA[gmGroupOffsetA + gmOffsetA], layoutA, gmB1[gmGroupOffsetB + gmOffsetB], layoutB1,
                                      gmC[gmGroupOffsetC + gmOffsetC], layoutC, gmS[gmOffsetS], layoutScale,
                                      actualBlockShape);
                        } else {
                            blockMmad(gmA[gmGroupOffsetA + gmOffsetA], layoutA, gmB1[gmGroupOffsetB + gmOffsetB], layoutB1,
                                      gmC[gmGroupOffsetC + gmOffsetC], layoutC, gmS, layoutScale, actualBlockShape);
                        }
                    }
                }
            }

            if constexpr (std::is_same_v<ElementB, AscendC::int4b_t>) {
                if (IsSyncTask(groupIdx, params.expertPerRank)) {
                    if (!compactActivation || segmentLive) {
                        syncLoopIdx++;
                        if constexpr (BlockMmad::DispatchPolicy::ASYNC) {
                            blockMmad.SynchronizeBlock();
                        }
                        blockMmad.Finalize(syncLoopIdx, SYNCFLAGC2V + chunkIdx * PERMUTE_CHUNK_FLAG_STRIDE);
                    }
                    if (compactActivation) {
                        if (segmentLive) {
                            activationMask |= 1U << activationSegment;
                        }
                        ++activationSegment;
                        segmentLive = false;
                    }
                }
            } else {
                if ((groupIdx + 1) == params.epilogueGranularity && (groupIdx < params.expertPerRank - 1)) {
                    syncLoopIdx++;
                    if constexpr (BlockMmad::DispatchPolicy::ASYNC) {
                        blockMmad.SynchronizeBlock();
                    }
                    blockMmad.Finalize(syncLoopIdx, SYNCFLAGC2V + chunkIdx * PERMUTE_CHUNK_FLAG_STRIDE);
                }
            }

            if constexpr (std::is_same_v<ElementB, AscendC::int4b_t>) {
                preCurrentmSum += currentM / GATE_UP_ROWS_PER_TOKEN;
            } else {
                preCurrentmSum += currentM;
            }
            // 每个专家之间在k小于k2的时候不是密排，所以这里不取k
            gmGroupOffsetA += inGroupProblemShape.m() * params.gmm1InputExpertSlotWidth;
            if (params.listLen == 1) {
                gmGroupOffsetB += inGroupProblemShape.k() * inGroupProblemShape.n();
            }
            gmGroupOffsetC += inGroupProblemShape.m() * params.gmmOutPreRowStride;
            if (!skipEmptySetup) {
                startCoreIdx = (startCoreIdx + coreLoops) % coreNum;
            }
        }

        const uint32_t eventCount = compactActivation ? dispatchEventCount : params.expertPerRank;
        for (; syncGroupIdx < eventCount; syncGroupIdx++) {
            AscendC::CrossCoreWaitFlag<0x2>(syncgmmIdx / CROSS_CORE_FLAG_MAX_SET_COUNT);
            syncgmmIdx++;
        }

        if constexpr (!std::is_same_v<ElementB, AscendC::int4b_t>) {
            if constexpr (BlockMmad::DispatchPolicy::ASYNC) {
                blockMmad.SynchronizeBlock();
            }
            blockMmad.Finalize(syncLoopIdx + 1, SYNCFLAGC2V + chunkIdx * PERMUTE_CHUNK_FLAG_STRIDE);
        }
        return activationMask;
    }

    CATLASS_DEVICE
    void GMM2(Params const& params, int64_t chunkIdx, bool compactActivation, uint32_t activationMask)
    {
        icache_preload(ICACHE_PRELOAD_LINES);
        BlockScheduler blockScheduler;
        BlockMmad blockMmad(resource);

        uint32_t n2 = params.problemShape.k();
        uint32_t k2 = params.problemShape.n() / 2;

        int64_t gmGroupOffsetA = 0;
        int64_t gmGroupOffsetB = 0;
        int64_t gmGroupOffsetC = 0;

        uint32_t startCoreIdx = 0;

        if constexpr (std::is_same_v<ElementB, AscendC::int4b_t>) {
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        int64_t preCurrentmSum = 0;
        int32_t syncLoopIdx = -1;
        constexpr bool supportsCompactCombine =
            std::is_same_v<ElementB, AscendC::int4b_t> && BlockMmad::DispatchPolicy::ASYNC;
        bool compactCombine = false;
        if constexpr (supportsCompactCombine) {
            compactCombine = UseCompactM1Activation(params);
        }
        int32_t combineEventCount = 0;
        uint32_t activationSegment = 0;
        uint32_t lastDequantExpertNum = params.expertPerRank;
        if constexpr (!std::is_same_v<ElementB, AscendC::int4b_t>) {
            if (params.epilogueGranularity < params.expertPerRank) {
                lastDequantExpertNum = params.expertPerRank - params.epilogueGranularity;
            }
        }

        for (uint32_t groupIdx = 0; groupIdx < params.expertPerRank; ++groupIdx) {
            uint32_t currentM = cumsumMM.GetValue((params.EP - 1) * params.expertPerRank + groupIdx);
            if (preCurrentmSum >= params.maxOutputSize) {
                currentM = 0;
            } else if (preCurrentmSum + currentM > params.maxOutputSize) {
                currentM = params.maxOutputSize - preCurrentmSum;
            }

            // Count clipped live experts on every lane, regardless of tile ownership.
            // An empty last expert needs the original terminal event after the FIX drain.
            if (compactCombine && (currentM != 0 || groupIdx + 1 == params.expertPerRank)) {
                ++combineEventCount;
            }

            if constexpr (std::is_same_v<ElementB, AscendC::int4b_t>) {
                currentM = currentM * GATE_UP_ROWS_PER_TOKEN;
            }

            if constexpr (std::is_same_v<ElementB, AscendC::int4b_t>) {
                if (compactActivation && currentM == 0 && L1TileShape::M >= 48 * GATE_UP_ROWS_PER_TOKEN) {
                    // Empty leading experts still advance the original segment ordinal.
                    if (groupIdx == 0 || IsSyncTask(groupIdx - 1, params.expertPerRank)) {
                        if ((activationMask & (1U << activationSegment)) != 0) {
                            AscendC::CrossCoreWaitFlag<0x2>(SYNCFLAGV2C + chunkIdx * PERMUTE_CHUNK_FLAG_STRIDE);
                        }
                        ++activationSegment;
                    }
                    if (params.listLen == 1) {
                        gmGroupOffsetB += k2 * n2;
                    }
                    // A/C extents and the tile rotation have a zero increment.
                    continue;
                }
            }

            AscendC::GlobalTensor<ElementB> gmB2;
            int32_t arrayGroupIdx = params.listLen == 1 ? 0 : groupIdx;
            gmB2.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB*>(
                GetTensorAddr<ElementB>(arrayGroupIdx, reinterpret_cast<GM_ADDR>(params.ptrB2))));
            gmS2.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale*>(
                GetTensorAddr<int64_t>(arrayGroupIdx, reinterpret_cast<GM_ADDR>(params.ptrScale2))));
            if (currentM <= L1TileShape::M) {
                gmB2.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            }
            GemmCoord inGroupProblemShape{currentM, n2, k2}; // M N K

            LayoutA layoutA = params.layoutA2.GetTileLayout(inGroupProblemShape.GetCoordMK());
            LayoutB layoutB2 = params.layoutB2;
            LayoutScale layoutScale = params.layoutScale2;
            LayoutC layoutC = LayoutC(inGroupProblemShape.m(), inGroupProblemShape.n());

            blockScheduler.Update(inGroupProblemShape, MakeCoord(L1TileShape::M, L1TileShape::N));
            uint32_t coreLoops = blockScheduler.GetCoreLoops();

            // Determine the starting loopIdx of the current core under the current groupIdx
            uint32_t startLoopIdx = ((coreIdx < startCoreIdx) ? (coreIdx + coreNum) : coreIdx) - startCoreIdx;

            if constexpr (std::is_same_v<ElementB, AscendC::int4b_t>) {
                if (groupIdx == 0 || IsSyncTask(groupIdx - 1, params.expertPerRank)) {
                    // The mask uses original segment ordinals. Hardware flags contain only live segments.
                    if (!compactActivation || (activationMask & (1U << activationSegment)) != 0) {
                        AscendC::CrossCoreWaitFlag<0x2>(SYNCFLAGV2C + chunkIdx * PERMUTE_CHUNK_FLAG_STRIDE);
                    }
                    if (compactActivation) {
                        ++activationSegment;
                    }
                }
            } else {
                if (params.expertPerRank > lastDequantExpertNum &&
                    groupIdx + 1 == params.expertPerRank - lastDequantExpertNum) {
                    AscendC::CrossCoreWaitFlag<0x2>(SYNCFLAGV2C + chunkIdx * PERMUTE_CHUNK_FLAG_STRIDE);
                }
            }

            uint32_t mTile = 0;
            uint32_t nTile = 0;
            uint32_t nTiles = 0;
            if constexpr (PACKED_W4_TILE_ORDER) {
                nTiles = CeilDiv<L1TileShape::N>(inGroupProblemShape.n());
                const uint32_t extra = coreLoops % coreNum;
                const uint32_t first = startLoopIdx * (coreLoops / coreNum) +
                                       (startLoopIdx < extra ? startLoopIdx : extra);
                mTile = first / nTiles;
                nTile = first % nTiles;
            }
            for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += coreNum) {
                if (loopIdx + coreNum >= coreLoops) {
                    syncLoopIdx = compactCombine ? combineEventCount - 1 : groupIdx;
                }
                // Compute block location
                GemmCoord blockCoord;
                if constexpr (PACKED_W4_TILE_ORDER) {
                    blockCoord = GemmCoord{mTile, nTile, 0};
                    if (++nTile == nTiles) {
                        nTile = 0;
                        ++mTile;
                    }
                } else {
                    blockCoord = blockScheduler.GetBlockCoord(loopIdx);
                }
                GemmCoord actualBlockShape = blockScheduler.GetActualBlockShape(blockCoord);

                // Compute initial location in logical coordinates
                int64_t gmOffsetA, gmOffsetB, gmOffsetC;
                Detail::GetGmmTileOffsets<L1TileShape>(blockCoord, layoutA, layoutB2, layoutC, gmOffsetA, gmOffsetB,
                                                       gmOffsetC);
                if constexpr (PACKED_W4_TILE_ORDER) {
                    gmOffsetB = static_cast<int64_t>(blockCoord.n()) * L1TileShape::N * inGroupProblemShape.k();
                }
                if (currentM > 0) {
                    if constexpr (std::is_same_v<ElementB, AscendC::int4b_t>) {
                        int64_t gmOffsetS = blockCoord.n() * L1TileShape::N + (params.listLen == 1 ? groupIdx * n2 : 0);
                        if constexpr (BlockMmad::DispatchPolicy::ASYNC) {
                            blockMmad(gmS2[gmOffsetS], layoutScale, gmA2I4[gmGroupOffsetA + gmOffsetA], layoutA,
                                      gmB2[gmGroupOffsetB + gmOffsetB], layoutB2, gmC2[gmGroupOffsetC + gmOffsetC],
                                      layoutC, actualBlockShape, Callback{}, Callback{}, syncLoopIdx, 0);
                        }
                    } else if constexpr (std::is_same_v<ElementA, int8_t>) {
                        int64_t gmOffsetS = blockCoord.n() * L1TileShape::N + (params.listLen == 1 ? groupIdx * n2 : 0);
                        blockMmad(gmPermutedToken[gmGroupOffsetA + gmOffsetA], layoutA,
                                  gmB2[gmGroupOffsetB + gmOffsetB], layoutB2, gmC2[gmGroupOffsetC + gmOffsetC], layoutC,
                                  gmS2[gmOffsetS], layoutScale, actualBlockShape, syncLoopIdx, 0);
                    } else {
                        blockMmad(gmPermutedToken[gmGroupOffsetA + gmOffsetA], layoutA,
                                  gmB2[gmGroupOffsetB + gmOffsetB], layoutB2, gmC2[gmGroupOffsetC + gmOffsetC], layoutC,
                                  gmS2, layoutScale, actualBlockShape, syncLoopIdx, 0);
                    }
                }
            }
            if constexpr (std::is_same_v<ElementB, AscendC::int4b_t>) {
                preCurrentmSum += currentM / GATE_UP_ROWS_PER_TOKEN;
            } else {
                preCurrentmSum += currentM;
            }
            gmGroupOffsetA += inGroupProblemShape.m() * inGroupProblemShape.k();
            if (params.listLen == 1) {
                gmGroupOffsetB += inGroupProblemShape.k() * inGroupProblemShape.n();
            }
            gmGroupOffsetC += inGroupProblemShape.m() * inGroupProblemShape.n();

            startCoreIdx = (startCoreIdx + coreLoops) % coreNum;
        }
        if constexpr (BlockMmad::DispatchPolicy::ASYNC) {
            blockMmad.SynchronizeBlock();
            if constexpr (std::is_same_v<ElementB, AscendC::int4b_t>) {
                const int32_t lastCombineEvent = compactCombine ? combineEventCount - 1 : params.expertPerRank - 1;
                blockMmad.Finalize(lastCombineEvent, 0);
            }
        }
        if constexpr (std::is_same_v<ElementB, int8_t>) {
            if (isCombineV1) {
                blockMmad.Finalize(params.expertPerRank - 1, 0);
            }
        }
    }

    CATLASS_DEVICE
    void GMM2WithFirstPackedB(Params const& params, int64_t chunkIdx, bool compactActivation, uint32_t activationMask)
    {
        icache_preload(ICACHE_PRELOAD_LINES);
        BlockScheduler blockScheduler;
        BlockMmad blockMmad(resource);
        const bool earlyB1 = UseInnerPackedB1(params);

        uint32_t n2 = params.problemShape.k();
        uint32_t k2 = params.problemShape.n() / 2;

        int64_t gmGroupOffsetA = 0;
        int64_t gmGroupOffsetB = 0;
        int64_t gmGroupOffsetC = 0;

        uint32_t startCoreIdx = 0;

        if constexpr (std::is_same_v<ElementB, AscendC::int4b_t>) {
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        int64_t preCurrentmSum = 0;
        int32_t syncLoopIdx = -1;
        constexpr bool supportsCompactCombine =
            std::is_same_v<ElementB, AscendC::int4b_t> && BlockMmad::DispatchPolicy::ASYNC;
        bool compactCombine = false;
        if constexpr (supportsCompactCombine) {
            compactCombine = UseCompactM1Activation(params);
        }
        int32_t combineEventCount = 0;
        uint32_t activationSegment = 0;
        uint32_t lastDequantExpertNum = params.expertPerRank;
        if constexpr (!std::is_same_v<ElementB, AscendC::int4b_t>) {
            if (params.epilogueGranularity < params.expertPerRank) {
                lastDequantExpertNum = params.expertPerRank - params.epilogueGranularity;
            }
        }

        for (uint32_t groupIdx = 0; groupIdx < params.expertPerRank; ++groupIdx) {
            uint32_t currentM = cumsumMM.GetValue((params.EP - 1) * params.expertPerRank + groupIdx);
            if (preCurrentmSum >= params.maxOutputSize) {
                currentM = 0;
            } else if (preCurrentmSum + currentM > params.maxOutputSize) {
                currentM = params.maxOutputSize - preCurrentmSum;
            }

            // Count clipped live experts on every lane, regardless of tile ownership.
            // An empty last expert needs the original terminal event after the FIX drain.
            if (compactCombine && (currentM != 0 || groupIdx + 1 == params.expertPerRank)) {
                ++combineEventCount;
            }

            if constexpr (std::is_same_v<ElementB, AscendC::int4b_t>) {
                currentM = currentM * GATE_UP_ROWS_PER_TOKEN;
            }

            if constexpr (std::is_same_v<ElementB, AscendC::int4b_t>) {
                if (compactActivation && currentM == 0 && L1TileShape::M >= 48 * GATE_UP_ROWS_PER_TOKEN) {
                    // Empty leading experts still advance the original segment ordinal.
                    if (groupIdx == 0 || IsSyncTask(groupIdx - 1, params.expertPerRank)) {
                        if ((activationMask & (1U << activationSegment)) != 0) {
                            WaitInnerGmm2Activation(chunkIdx);
                        }
                        ++activationSegment;
                    }
                    if (params.listLen == 1) {
                        gmGroupOffsetB += k2 * n2;
                    }
                    // A/C extents and the tile rotation have a zero increment.
                    continue;
                }
            }

            AscendC::GlobalTensor<ElementB> gmB2;
            int32_t arrayGroupIdx = params.listLen == 1 ? 0 : groupIdx;
            gmB2.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB*>(
                GetTensorAddr<ElementB>(arrayGroupIdx, reinterpret_cast<GM_ADDR>(params.ptrB2))));
            gmS2.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale*>(
                GetTensorAddr<int64_t>(arrayGroupIdx, reinterpret_cast<GM_ADDR>(params.ptrScale2))));
            if (currentM <= L1TileShape::M) {
                gmB2.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            }
            GemmCoord inGroupProblemShape{currentM, n2, k2}; // M N K

            LayoutA layoutA = params.layoutA2.GetTileLayout(inGroupProblemShape.GetCoordMK());
            LayoutB layoutB2 = params.layoutB2;
            LayoutScale layoutScale = params.layoutScale2;
            LayoutC layoutC = LayoutC(inGroupProblemShape.m(), inGroupProblemShape.n());

            blockScheduler.Update(inGroupProblemShape, MakeCoord(L1TileShape::M, L1TileShape::N));
            uint32_t coreLoops = blockScheduler.GetCoreLoops();

            // Determine the starting loopIdx of the current core under the current groupIdx
            uint32_t startLoopIdx = ((coreIdx < startCoreIdx) ? (coreIdx + coreNum) : coreIdx) - startCoreIdx;

            bool stageBeforeActivation = false;
            if constexpr (std::is_same_v<ElementB, AscendC::int4b_t>) {
                if (groupIdx == 0 || IsSyncTask(groupIdx - 1, params.expertPerRank)) {
                    // The mask uses original segment ordinals. Hardware flags contain only live segments.
                    if (!compactActivation || (activationMask & (1U << activationSegment)) != 0) {
                        stageBeforeActivation = earlyB1 && currentM != 0 &&
                            startLoopIdx < coreLoops && startLoopIdx < 4U;
                        if (!stageBeforeActivation) {
                            WaitInnerGmm2Activation(chunkIdx);
                        }
                    }
                    if (compactActivation) {
                        ++activationSegment;
                    }
                }
            } else {
                if (params.expertPerRank > lastDequantExpertNum &&
                    groupIdx + 1 == params.expertPerRank - lastDequantExpertNum) {
                    WaitInnerGmm2Activation(chunkIdx);
                }
            }

            uint32_t mTile = 0;
            uint32_t nTile = 0;
            uint32_t nTiles = 0;
            if constexpr (PACKED_W4_TILE_ORDER) {
                nTiles = CeilDiv<L1TileShape::N>(inGroupProblemShape.n());
                const uint32_t extra = coreLoops % coreNum;
                const uint32_t first = startLoopIdx * (coreLoops / coreNum) +
                                       (startLoopIdx < extra ? startLoopIdx : extra);
                mTile = first / nTiles;
                nTile = first % nTiles;
            }
            for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += coreNum) {
                if (loopIdx + coreNum >= coreLoops) {
                    syncLoopIdx = compactCombine ? combineEventCount - 1 : groupIdx;
                }
                // Compute block location
                GemmCoord blockCoord;
                if constexpr (PACKED_W4_TILE_ORDER) {
                    blockCoord = GemmCoord{mTile, nTile, 0};
                    if (++nTile == nTiles) {
                        nTile = 0;
                        ++mTile;
                    }
                } else {
                    blockCoord = blockScheduler.GetBlockCoord(loopIdx);
                }
                GemmCoord actualBlockShape = blockScheduler.GetActualBlockShape(blockCoord);

                // Compute initial location in logical coordinates
                int64_t gmOffsetA, gmOffsetB, gmOffsetC;
                Detail::GetGmmTileOffsets<L1TileShape>(blockCoord, layoutA, layoutB2, layoutC, gmOffsetA, gmOffsetB,
                                                       gmOffsetC);
                if constexpr (PACKED_W4_TILE_ORDER) {
                    gmOffsetB = static_cast<int64_t>(blockCoord.n()) * L1TileShape::N * inGroupProblemShape.k();
                }
                if (currentM > 0) {
                    if constexpr (std::is_same_v<ElementB, AscendC::int4b_t>) {
                        int64_t gmOffsetS = blockCoord.n() * L1TileShape::N + (params.listLen == 1 ? groupIdx * n2 : 0);
                        if constexpr (BlockMmad::DispatchPolicy::ASYNC) {
                            if constexpr (SUPPORTS_INNER_PACKED_B1) {
                                auto gmWeightTile = gmB2[gmGroupOffsetB + gmOffsetB];
                                if constexpr (TTR_MEGA_INNER_GMM2_B1) {
                                    if (stageBeforeActivation) {
                                        blockMmad.StageFirstPackedB(gmWeightTile, layoutB2);
                                        WaitInnerGmm2Activation(chunkIdx);
                                    }
                                }
                                blockMmad.RunWithFirstPackedB(gmS2[gmOffsetS], layoutScale, gmA2I4[gmGroupOffsetA + gmOffsetA], layoutA,
                                                             gmWeightTile, layoutB2, gmC2[gmGroupOffsetC + gmOffsetC],
                                          layoutC, actualBlockShape, Callback{}, Callback{}, syncLoopIdx, 0,
                                          stageBeforeActivation);
                                stageBeforeActivation = false;
                            } else {
                                blockMmad(gmS2[gmOffsetS], layoutScale, gmA2I4[gmGroupOffsetA + gmOffsetA], layoutA,
                                          gmB2[gmGroupOffsetB + gmOffsetB], layoutB2, gmC2[gmGroupOffsetC + gmOffsetC],
                                          layoutC, actualBlockShape, Callback{}, Callback{}, syncLoopIdx, 0);
                            }
                        }
                    } else if constexpr (std::is_same_v<ElementA, int8_t>) {
                        int64_t gmOffsetS = blockCoord.n() * L1TileShape::N + (params.listLen == 1 ? groupIdx * n2 : 0);
                        blockMmad(gmPermutedToken[gmGroupOffsetA + gmOffsetA], layoutA,
                                  gmB2[gmGroupOffsetB + gmOffsetB], layoutB2, gmC2[gmGroupOffsetC + gmOffsetC], layoutC,
                                  gmS2[gmOffsetS], layoutScale, actualBlockShape, syncLoopIdx, 0);
                    } else {
                        blockMmad(gmPermutedToken[gmGroupOffsetA + gmOffsetA], layoutA,
                                  gmB2[gmGroupOffsetB + gmOffsetB], layoutB2, gmC2[gmGroupOffsetC + gmOffsetC], layoutC,
                                  gmS2, layoutScale, actualBlockShape, syncLoopIdx, 0);
                    }
                }
            }
            if constexpr (std::is_same_v<ElementB, AscendC::int4b_t>) {
                preCurrentmSum += currentM / GATE_UP_ROWS_PER_TOKEN;
            } else {
                preCurrentmSum += currentM;
            }
            gmGroupOffsetA += inGroupProblemShape.m() * inGroupProblemShape.k();
            if (params.listLen == 1) {
                gmGroupOffsetB += inGroupProblemShape.k() * inGroupProblemShape.n();
            }
            gmGroupOffsetC += inGroupProblemShape.m() * inGroupProblemShape.n();

            startCoreIdx = (startCoreIdx + coreLoops) % coreNum;
        }
        if constexpr (BlockMmad::DispatchPolicy::ASYNC) {
            blockMmad.SynchronizeBlock();
            if constexpr (std::is_same_v<ElementB, AscendC::int4b_t>) {
                const int32_t lastCombineEvent = compactCombine ? combineEventCount - 1 : params.expertPerRank - 1;
                blockMmad.Finalize(lastCombineEvent, 0);
            }
        }
        if constexpr (std::is_same_v<ElementB, int8_t>) {
            if (isCombineV1) {
                blockMmad.Finalize(params.expertPerRank - 1, 0);
            }
        }
    }

    CATLASS_DEVICE
    void AllGatherTokenPerExpert(Params const& params, int64_t localTokenPerExpertOffset)
    {
        uint32_t numPerCore = paddedExpertNumAligned;
        AscendC::LocalTensor<int32_t> tmpBuffer = resource.ubBuf.template GetBufferByByte<int32_t>(0);
        AscendC::LocalTensor<int32_t> prevSumBuf = tmpBuffer[numPerCore];

        int32_t runtimeRank = RuntimeRank(params);
        // Dedup 打包段元素数（slots+probs 两段，N = layoutChunkTokens·topK）
        const int64_t dedupLayoutChunkTokens =
            (params.problemShape.m() < PERMUTE_CHUNK) ? params.problemShape.m() : PERMUTE_CHUNK;
        const int32_t dedupPackElems =
            static_cast<int32_t>(DEDUP_PACK_SECTION_COUNT * dedupLayoutChunkTokens * params.topK);
        for (int32_t dstEpIdx = coreIdx; dstEpIdx < params.EP; dstEpIdx += coreNum) {
            if (dstEpIdx == runtimeRank || IsRankMasked(dstEpIdx)) {
                continue;
            }
            AscendC::GlobalTensor<int32_t> srcAddress;
            srcAddress.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(shmem() + localTokenPerExpertOffset));
            AscendC::GlobalTensor<int32_t> dstAddress;
            __gm__ void* dstPeermemPtr = shmem(localTokenPerExpertOffset, dstEpIdx);
            dstAddress.SetGlobalBuffer((__gm__ int32_t*)dstPeermemPtr);

            if constexpr (DedupOn_) {
                // 打包段先于 TPE 推送：同核同源同目的 MTE3 按序，远端见 TPE flag 即知打包段
                // 已落地，不新增跨卡同步点
                const int64_t packOffset = peermemInfo.offsetExpandedDstToSrcRow +
                                           runtimeRank * static_cast<int64_t>(dedupPackElems) * sizeof(int32_t);
                AscendC::GlobalTensor<int32_t> packSrc;
                packSrc.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(shmem() + packOffset));
                AscendC::GlobalTensor<int32_t> packDst;
                packDst.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(shmem(packOffset, dstEpIdx)));
                CopyGMToGM<int32_t>(packDst, packSrc, dedupPackElems, DEDUP_PACK_UB_MOVE_ELEMS);
            }

            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            using TType = Gemm::GemmType<int32_t, layout::RowMajor>;
            using CopyGmToUb = Epilogue::Tile::CopyGm2Ub<ArchTag, TType>;
            using CopyUbToGm = Epilogue::Tile::CopyUb2Gm<ArchTag, TType>;
            CopyGmToUb copyGmToUb;
            CopyUbToGm copyUbToGm;
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            copyGmToUb(tmpBuffer, srcAddress, layout::RowMajor{1, numPerCore}, layout::RowMajor{1, numPerCore});
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Adds(tmpBuffer, tmpBuffer, 0x800000, numPerCore);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            copyUbToGm(dstAddress, tmpBuffer, layout::RowMajor{1, numPerCore}, layout::RowMajor{1, numPerCore});
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
        for (int32_t dstEpIdx = coreIdx; dstEpIdx < params.EP; dstEpIdx += coreNum) {
            bool rankAvailable = !IsRankMasked(dstEpIdx);
            if (dstEpIdx != runtimeRank) {
                int32_t intPer512 = CACHE_LINE / sizeof(int);
                for (int32_t checkIdx = 0; checkIdx < paddedExpertNumAligned; checkIdx += intPer512) {
                    __gm__ int32_t* sync_check =
                        reinterpret_cast<__gm__ int32_t*>(shmem() + peermemInfo.offsetPeerTokenPerExpert) +
                        tokenPerExpertLayout(dstEpIdx, 0, checkIdx);
                    if (!rankAvailable) {
                        break;
                    }
                    gm_signal_wait_until_ne(sync_check, 0);
                }
                if (rankAvailable) {
                    AscendC::DataCopy(tmpBuffer, tokenPerExpert[tokenPerExpertLayout(dstEpIdx, 0, 0)], numPerCore);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                    AscendC::Adds(tmpBuffer, tmpBuffer, -0x800000, numPerCore);
                } else {
                    AscendC::Duplicate(tmpBuffer, 0, numPerCore);
                }

                AscendC::PipeBarrier<PIPE_V>();
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::DataCopy(tokenPerExpert[tokenPerExpertLayout(dstEpIdx, 0, 0)], tmpBuffer, numPerCore);
            } else {
                AscendC::DataCopy(tmpBuffer, tokenPerExpert[tokenPerExpertLayout(dstEpIdx, 0, 0)], numPerCore);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            int32_t prevSum = 0;
            int32_t start = runtimeRank * params.expertPerRank;
            for (int32_t i = 0; i < start; i++) {
                prevSum += tmpBuffer(i);
            }
            for (int32_t k = 0; k < params.expertPerRank; k++) {
                prevSumBuf(k) = prevSum;
                prevSum += tmpBuffer(start + k);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::DataCopyPad(
                preSumBeforeRank[dstEpIdx * params.expertPerRank], prevSumBuf,
                AscendC::DataCopyParams{1, static_cast<uint16_t>(params.expertPerRank * sizeof(int32_t)), 0, 0});
            // preSum 为 DMA 写，消费侧经 UB 缓存读取，由函数尾 SyncAll 收口可见，无需
            // DCCI；若改为跨核标量直读 GM，须加 DCCI 清洗。
        }

        AscendC::SyncAll<true>();
    }

    CATLASS_DEVICE
    void ResetTokenPerExpert(int32_t num)
    {
        if (coreIdx != coreNum - 1 || num <= 0) {
            return;
        }
        // The full EP-by-padded-expert region can exceed UB, so reuse one UB-sized zero tile for all GM chunks.
        int32_t resetNumPerLoop = num < UB_MOVE_NUM ? num : UB_MOVE_NUM;
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::LocalTensor<int32_t> tmp = resource.ubBuf.template GetBufferByByte<int32_t>(0);
        AscendC::Duplicate(tmp, 0, resetNumPerLoop);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        for (int32_t offset = 0; offset < num; offset += resetNumPerLoop) {
            int32_t remainingNum = num - offset;
            int32_t currentNum = remainingNum < resetNumPerLoop ? remainingNum : resetNumPerLoop;
            AscendC::DataCopy(tokenPerExpert[offset], tmp, currentNum);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    }

    CATLASS_DEVICE
    void CombineSetFlag()
    {
        if constexpr (std::is_same_v<ElementB, int8_t>) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID2);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID3);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        } else if constexpr (!std::is_same_v<ElementB, AscendC::int4b_t>) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
        }
    }

    CATLASS_DEVICE
    void CombineWaitFlag()
    {
        if constexpr (std::is_same_v<ElementB, int8_t>) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        } else if constexpr (!std::is_same_v<ElementB, AscendC::int4b_t>) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
        }
    }

    CATLASS_DEVICE
    void UpdateDequantSums(Params const& params, int32_t groupIdx, uint32_t currentM, uint32_t& dequantSumTemp,
                           uint32_t& dequantSum1, uint32_t& dequantSum2)
    {
        if constexpr (std::is_same_v<ElementB, AscendC::int4b_t>) {
            AccumulateSingleDequantRows(currentM, params.maxOutputSize, dequantSumTemp);

            if (IsSyncTask(groupIdx, params.expertPerRank)) {
                nSyncSwiglu++;
                dequantSum[nSyncSwiglu] = dequantSumTemp;
            }
        } else {
            AccumulateSplitDequantRows(currentM, groupIdx, params.epilogueGranularity, params.maxOutputSize,
                                       dequantSum1, dequantSum2);
        }
    }

    // Dedup 构件：此处仅声明，定义在 mega_moe_kernel_a3_dedup.hpp（本文件末尾包含）
    CATLASS_DEVICE
    void ResetDistTokenFirstPosV2(GM_ADDR distTokenFirstPos, GM_ADDR distTokenLastPos, int32_t num, uint32_t coreIdx,
                                  uint32_t coreNum);

    CATLASS_DEVICE
    int32_t DedupGroupOf(int32_t row, const AscendC::LocalTensor<int32_t>& groupBase, int32_t er);

    CATLASS_DEVICE
    void DedupTokenDispatchV2(Params const& params, uint16_t& syncgmm1Idx, uint32_t& dequantSumTemp);

    // ================= Dedup Combine v2 =================
    // 切片发射：组第 s 片 = 组内行 [s·SR, min((s+1)·SR, coreLenG))，rowMeta 与 scale2
    // 一次 MTE2_S Set 覆盖，缓冲/事件按 s 奇偶轮转（EVENT_ID6/7）。片宽/缓冲常量见
    // const_args.hpp（DEDUP_COMBINE_SLICE_*）。
    CATLASS_DEVICE
    void DedupIssueRowMetaSlice(AscendC::GlobalTensor<int32_t>& rowMetaGm, int32_t preGroupSumG, uint32_t coreOffsetG,
                                uint32_t coreLenG, uint32_t sliceRows, uint32_t s,
                                AscendC::LocalTensor<int32_t> (&ubRowMetaSl)[2],
                                AscendC::LocalTensor<float> (&ubScale2Sl)[2], AscendC::DataCopyExtParams& sliceParamsRM,
                                AscendC::DataCopyExtParams& sliceParamsS2);

    CATLASS_DEVICE
    typename BlockEpilogueDedup::RowCtx DedupDeriveRow(
        AscendC::GlobalTensor<int32_t>& rowMetaGm, AscendC::LocalTensor<int32_t> (&ubRowMetaSl)[2],
        AscendC::LocalTensor<float> (&ubRowMetaSlF)[2], AscendC::LocalTensor<float> (&ubScale2Sl)[2],
        AscendC::DataCopyExtParams& sliceParamsRM, AscendC::DataCopyExtParams& sliceParamsS2, uint32_t i,
        uint32_t coreOffsetG, uint32_t coreLenG, int32_t preGroupSumG, int32_t n2T, int32_t layoutChunkTokensT,
        uint32_t& issued, uint32_t totalSlices);

    CATLASS_DEVICE
    void DedupCombineV2(Params const& params);

    // 接收轮处理：轮内复用原有 dispatch → swiglu → combine 流水。
    // 前置条件：cumsumMM / preSumBeforeRank / UB 路由缓存已指向本轮数据
    // （rounds==1 时为 chunk 级表，rounds>1 时调用方已切换到轮表并刷新 UB 缓存）。
    // 入口发出轮就绪信号（与 AIC 轮级 CrossCoreWaitFlag 配对），轮末 SyncAll
    // 保证轮间串行，C2V/V2C 与 syncgmm flag 槽位按轮复用（AIC 侧每轮同样归零）。
    CATLASS_DEVICE
    void ProcessRecvRound(Params const& params, int64_t chunkIdx)
    {
        int32_t runtimeRank = RuntimeRank(params);
        // 轮就绪信号：rounds==1 时即 chunk cumsum/路由就绪信号，rounds>1 时为轮表就绪信号
        uint16_t syncgmm1Idx = 0;
        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(syncgmm1Idx / CROSS_CORE_FLAG_MAX_SET_COUNT);
        syncgmm1Idx++;

        // dispatch（接收轮局部）；Dedup 实例改走 DedupTokenDispatchV2，下列基线局部量
        // 在 if constexpr 裁剪后不引用
        [[maybe_unused]] uint32_t prevGroupSum1 = 0;
        nSyncSwiglu = 0;
        dequantSum[0] = 0;
        uint32_t dequantSumTemp = 0;
        [[maybe_unused]] uint32_t dequantSum1 = 0;
        [[maybe_unused]] uint32_t dequantSum2 = 0;
        [[maybe_unused]] int32_t pingpongIdx = 0;
        icache_preload(ICACHE_PRELOAD_LINES);
        if constexpr (std::is_same_v<ElementB, int8_t>) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
        }
        exceptionDump_.UpdateStage(MC2MegaMoeAdump::Stage::DISPATCH);
        if constexpr (DedupOn_) {
            // Dedup Dispatch v2：token 粒度去重 dispatch
            DedupTokenDispatchV2(params, syncgmm1Idx, dequantSumTemp);
        } else {
            const bool compactDispatch = UseCompactM1Activation(params);
            for (int32_t groupIdx = 0; groupIdx < params.expertPerRank; ++groupIdx) {
                // ----------------------------------------------------------
                // Each core pulls its `dstEpIdx`'s tokens out of the remote
                // rank's local peer-mem and runs the pre-process step.
                // ----------------------------------------------------------
                uint32_t currentM = cumsumMM.GetValue((params.EP - 1) * params.expertPerRank + groupIdx);
                // All AIVs already own the same fresh chunk/round route-count
                // cache (DataCopyPad + MTE2_S after the published table barrier).
                // A truly empty received expert has no activation writes and
                // needs no cross-AIV rendezvous.
                bool hasDispatchRows = true;
                if constexpr (std::is_same_v<ElementB, AscendC::int4b_t>) {
                    if (compactDispatch) {
                        // The final cumulative row is the sum of the same nonnegative peer counts.
                        hasDispatchRows = currentM != 0;
                    } else {
                        hasDispatchRows = false;
                        for (uint32_t peer = 0; peer < params.EP; ++peer) {
                            if (ubTokenPerExpertCache.GetValue(peer * expertPerRankAligned + groupIdx) != 0) {
                                hasDispatchRows = true;
                                break;
                            }
                        }
                    }
                }
                if (hasDispatchRows) {
                    // Keep each source peer's original lane; add up to five lanes for longer row lists.
                    const bool shardPeerRows = std::is_same_v<ElementB, AscendC::int4b_t> &&
                        params.problemShape.m()==768 && params.problemShape.k()==5120 && params.topK==6 &&
                        params.EP==8 && params.expertPerRank==48 && coreNum==48 && params.maxOutputSize==36864;
                    for (int32_t dstEpIdx = shardPeerRows ? coreIdx % 8 : coreIdx; dstEpIdx < params.EP; dstEpIdx += coreNum) {
                        if (IsRankMasked(dstEpIdx)) {
                            continue;
                        }
                        uint32_t rowStartInGroup =
                            dstEpIdx == 0 ? 0 : cumsumMM.GetValue((dstEpIdx - 1) * params.expertPerRank + groupIdx);
                        uint32_t rowStart = rowStartInGroup + prevGroupSum1;
                        if (rowStart < params.maxOutputSize) {
                            uint32_t rows = ubTokenPerExpertCache.GetValue(dstEpIdx * expertPerRankAligned + groupIdx);
                            if (rowStart + rows > params.maxOutputSize) {
                                rows = params.maxOutputSize - rowStart;
                            }
                            uint32_t rowSrc = ubPreSumBeforeRankCache.GetValue(dstEpIdx * params.expertPerRank + groupIdx);
                            if (shardPeerRows) {
                                // Keep the original call for empty pairs. Scope each split to whole destination
                                // scale cache lines; both packed data planes are already row aligned.
                                const uint32_t peersPerLaneGroup = 8;
                                const uint32_t shard = coreIdx / peersPerLaneGroup;
                                const uint32_t chunkCount = rows==0 ? 1U : (rows + 63U) / 64U;
                                const uint32_t shards = chunkCount < 6U ? chunkCount : 6U;
                                if (shard >= shards) continue;
                                const uint32_t first = shard==0 ? 0 :
                                    AlignUp(rowStart + (rows*shard)/shards,16U)-rowStart;
                                const uint32_t last = shard+1==shards ? rows :
                                    AlignUp(rowStart + (rows*(shard+1))/shards,16U)-rowStart;
                                rowStart += first;
                                rowStartInGroup += first;
                                rowSrc += first;
                                rows = last - first;
                            }
                            GM_ADDR otherRankPtr = shmem(0, dstEpIdx);
                            AscendC::GlobalTensor<ElementABefore> gmRemoteA;
                            gmRemoteA.SetGlobalBuffer(
                                reinterpret_cast<__gm__ ElementABefore*>(otherRankPtr + peermemInfo.offsetA));

                            // 在做dispatch的时候，因为复用了gmm1的A矩阵与swiglu的输出
                            // 所以dispatch的时候每个专家之间间隔从密排改为max（k， k2）
                            // 但是专家之内仍然是密排的
                            int64_t gmOffsetA = static_cast<int64_t>(prevGroupSum1) * params.gmm1InputExpertSlotWidth +
                                                static_cast<int64_t>(rowStartInGroup) * params.problemShape.k();
                            if constexpr (std::is_same_v<ElementB, AscendC::int4b_t>) {
                                int64_t gmOffsetPeer = rowSrc * (params.problemShape.k() + ALIGN_512);
                                FetchAndPreprocessInt8ToInt4(static_cast<uint64_t>(gmOffsetA), gmPerTokenScale1[rowStart],
                                                             gmRemoteA[gmOffsetPeer], rows, params.problemShape.k());
                            } else if constexpr (std::is_same_v<ElementB, int8_t>) {
                                // quant 路径：远端行步长 k+512（行尾含 per-token scale）
                                int64_t gmOffsetPeer = rowSrc * (params.problemShape.k() + ALIGN_512);
                                int32_t ubMoveNum = 2;
                                CopyGMToGMPerToken(gmA[gmOffsetA], gmPerTokenScale1[rowStart], gmRemoteA[gmOffsetPeer],
                                                   rows, params.problemShape.k(), ubMoveNum, pingpongIdx);
                            } else {
                                // 非 quant 路径：远端 expandedX 行步长 = k（密排），可直接连续拷贝 rows * k
                                int64_t gmOffsetPeer = rowSrc * params.problemShape.k();
                                CopyGMToGM(gmA[gmOffsetA], gmRemoteA[gmOffsetPeer], rows * params.problemShape.k(),
                                           UB_MOVE_NUM);
                            }
                        }
                    }
                    AscendC::SyncAll<true>();
                }
                // The published raw prefix is below capacity exactly when
                // GMM1's clipped prefix still admits a row from this expert.
                const bool hasClippedRows = currentM != 0 && prevGroupSum1 < params.maxOutputSize;
                if (!compactDispatch || hasClippedRows || groupIdx + 1 == params.expertPerRank) {
                    AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(syncgmm1Idx / CROSS_CORE_FLAG_MAX_SET_COUNT);
                    syncgmm1Idx++;
                }

                prevGroupSum1 += currentM;

                UpdateDequantSums(params, groupIdx, currentM, dequantSumTemp, dequantSum1, dequantSum2);
            }
        } // end else（基线 dispatch 组循环）
        if constexpr (std::is_same_v<ElementB, int8_t>) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
        }

        uint32_t n2 = params.problemShape.k();

        typename BlockEpilogue2::Params epilogueParams2{
            static_cast<int32_t>(params.EP), static_cast<int32_t>(params.expertPerRank),
            reinterpret_cast<__gm__ int32_t*>(shmem() + peermemInfo.offsetPeerTokenPerExpert),
            static_cast<int32_t>(n2)};

        typename BlockEpilogue3::Params epilogueParams3{
            static_cast<int32_t>(params.EP),
            static_cast<int32_t>(params.expertPerRank),
            runtimeRank,
            reinterpret_cast<__gm__ int32_t*>(shmem() + peermemInfo.offsetPeerTokenPerExpert),
            params.layoutD2,
            static_cast<int32_t>(n2),
            static_cast<int32_t>(L1TileShape::N),
            shmem,
            peermemInfo.offsetD,
            tokenPerExpertLayout};
        // epilogue 内 tokenPerExpert / preSumBeforeRank 标量读取走本核 UB 缓存
        epilogueParams3.useUbRouteCache = true;
        epilogueParams3.ubTokenPerExpert = ubTokenPerExpertCache;
        epilogueParams3.ubPreSumBeforeRank = ubPreSumBeforeRankCache;
        epilogueParams3.ubRouteStride = static_cast<int32_t>(expertPerRankAligned);

        uint32_t n = params.problemShape.n();
        BlockEpilogue2 blockEpilogue2(resource, epilogueParams2);
        BlockEpilogue3 blockEpilogue3(resource, epilogueParams3);
        exceptionDump_.UpdateStage(MC2MegaMoeAdump::Stage::SWIGLU);
        BlockEpilogue1 blockEpilogue1(resource, n);
        if constexpr (std::is_same_v<ElementB, AscendC::int4b_t>) {
            const bool compactActivation = UseCompactM1Activation(params);
            for (int32_t syncIdx = 0; syncIdx < nSyncSwiglu; syncIdx++) {
                // Every AIV sees the same receive-table prefix. An empty segment has no activation work.
                if (compactActivation && dequantSum[syncIdx + 1] == dequantSum[syncIdx]) {
                    continue;
                }
                AscendC::CrossCoreWaitFlag<0x2>(SYNCFLAGC2V + chunkIdx * PERMUTE_CHUNK_FLAG_STRIDE);
                AscendC::SyncAll<true>();
                uint32_t curRowNum = dequantSum[syncIdx + 1] - dequantSum[syncIdx];
                if (curRowNum > 0) {
                    uint32_t rowStartThisCore = dequantSum[syncIdx];
                    MatrixCoord offsetC{rowStartThisCore, 0};
                    MatrixCoord shapeC{curRowNum, params.problemShape.n()};
                    LayoutC layoutC{curRowNum, params.gmmOutPreRowStride};
                    int64_t gmOffsetC = layoutC.GetOffset(offsetC);
                    int64_t gmOffsetD = params.layoutD1.GetOffset(offsetC);
                    blockEpilogue1(gmC[gmOffsetC * 2], shapeC, gmPerTokenScale1[rowStartThisCore],
                                   reinterpret_cast<__gm__ float*>(params.ptrBias1), gmA2I4_I8[gmOffsetD], cumsumMM,
                                   rowStartThisCore, gmPerTokenScale2[rowStartThisCore], params.expertPerRank,
                                   params.EP, runtimeRank, params.listLen, resource, params.epilogueCoreNum,
                                   params.swigluLimit, params.activationCode, params.activationParams1,
                                   params.activationParams2, params.gmmOutPreRowStride);
                }
                AscendC::SyncAll<true>();
                AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(SYNCFLAGV2C + chunkIdx * PERMUTE_CHUNK_FLAG_STRIDE);
            }
        } else {
            AscendC::CrossCoreWaitFlag<0x2>(SYNCFLAGC2V + chunkIdx * PERMUTE_CHUNK_FLAG_STRIDE);
            AscendC::SyncAll<true>();
            if (dequantSum1 > 0) {
                uint32_t rowStartThisCore = 0;
                MatrixCoord offsetC{0U, 0};
                MatrixCoord shapeC{dequantSum1, params.problemShape.n()};
                LayoutC layoutC;
                layoutC = LayoutC{dequantSum1, params.gmmOutPreRowStride};
                int64_t gmOffsetC = layoutC.GetOffset(offsetC);
                int64_t gmOffsetD = params.layoutD1.GetOffset(offsetC);
                if constexpr (std::is_same_v<ElementB, int8_t>) {
                    blockEpilogue1(gmC[gmOffsetC], shapeC, gmPerTokenScale1[rowStartThisCore],
                                   gmPermutedToken[gmOffsetD], gmPerTokenScale2[rowStartThisCore], resource,
                                   params.epilogueCoreNum, params.swigluLimit, params.activationCode,
                                   params.activationParams1, params.activationParams2, params.gmmOutPreRowStride);
                } else {
                    blockEpilogue1(gmC[gmOffsetC], shapeC, gmPermutedToken[gmOffsetD], resource, params.epilogueCoreNum,
                                   params.swigluLimit, params.activationCode, params.activationParams1,
                                   params.activationParams2, params.gmmOutPreRowStride);
                }
            }
            AscendC::SyncAll<true>();
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(SYNCFLAGV2C + chunkIdx * PERMUTE_CHUNK_FLAG_STRIDE);

            if ((params.epilogueGranularity < params.expertPerRank && params.epilogueGranularity > 0)) {
                AscendC::CrossCoreWaitFlag<0x2>(SYNCFLAGC2V + chunkIdx * PERMUTE_CHUNK_FLAG_STRIDE);
                AscendC::SyncAll<true>();
                if (dequantSum2 > 0) {
                    uint32_t rowStartThisCore = dequantSum1;
                    MatrixCoord offsetC{rowStartThisCore, 0};
                    uint32_t dequantLen = dequantSum2;
                    MatrixCoord shapeC{dequantLen, params.problemShape.n()};
                    LayoutC layoutC;
                    layoutC = LayoutC{dequantLen, params.gmmOutPreRowStride};
                    int64_t gmOffsetC = layoutC.GetOffset(offsetC);
                    int64_t gmOffsetD = params.layoutD1.GetOffset(offsetC);
                    if constexpr (std::is_same_v<ElementB, int8_t>) {
                        blockEpilogue1(gmC[gmOffsetC], shapeC, gmPerTokenScale1[rowStartThisCore],
                                       gmPermutedToken[gmOffsetD], gmPerTokenScale2[rowStartThisCore], resource,
                                       coreNum, params.swigluLimit, params.activationCode, params.activationParams1,
                                       params.activationParams2, params.gmmOutPreRowStride);
                    } else {
                        blockEpilogue1(gmC[gmOffsetC], shapeC, gmPermutedToken[gmOffsetD], resource, coreNum,
                                       params.swigluLimit, params.activationCode, params.activationParams1,
                                       params.activationParams2, params.gmmOutPreRowStride);
                    }
                }
                AscendC::SyncAll<true>();
                // mode2 语义：40 逻辑核全部 SetFlag（每 block 2 次 Set → AIC 1 次 Wait）
                AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(SYNCFLAGV2C + chunkIdx * PERMUTE_CHUNK_FLAG_STRIDE);
            }
        }
        blockEpilogue1.Finalize();
        exceptionDump_.UpdateStage(MC2MegaMoeAdump::Stage::COMBINE);
        if constexpr (std::is_same_v<ElementB, AscendC::int4b_t>) {
            if constexpr (DedupOn_) {
                // Dedup Combine v2：token 粒度锚点累加（FP32 (hi,lo) 双半行拆分）+ last 行
                // 远端直传 D 区 + 组 flag 数据驱动消费。blockEpilogue3 构造仅记 UB 偏移、
                // Dedup 实例不调用（零物理冲突）。
                DedupCombineV2(params);
            } else {
                blockEpilogue3.InitFlag();
                CombineV2(params, blockEpilogue3);
            }
        } else if (isCombineV1) {
            blockEpilogue2.SetFlag();
            CombineV1(params, blockEpilogue2);
        } else {
            CombineSetFlag();
            CombineV2(params, blockEpilogue3);
        }

        AscendC::SyncAll<true>();
    }

    CATLASS_DEVICE
    void DispatchAndCombine(Params const& params)
    {
        icache_preload(ICACHE_PRELOAD_LINES);
        exceptionDump_.Dump(shmem() + peermemInfo.offsetPeerTokenPerExpert,
                            static_cast<size_t>(paddedExpertNumAligned) * params.expertPerRank *
                                static_cast<uint32_t>(shmem.RankSize()) * sizeof(int32_t));
        shmem.DumpSyncRegions(exceptionDump_);
        int32_t runtimeRank = RuntimeRank(params);
        int64_t localTokenPerExpertOffset =
            peermemInfo.offsetPeerTokenPerExpert + tokenPerExpertLayout(runtimeRank, 0, 0) * sizeof(int32_t);
        GM_ADDR localTokenPerExpert = shmem() + localTokenPerExpertOffset;

        constexpr bool kRoutingIsQuant = std::is_same_v<ElementB, AscendC::int4b_t> || std::is_same_v<ElementB, int8_t>;
        using PrologueSrc = bfloat16_t;
        using PrologueDst = std::conditional_t<kRoutingIsQuant, int8_t, bfloat16_t>;
        using ProloguePolicy = std::conditional_t<kRoutingIsQuant, MoePermute::MoePermuteProloguePolicy,
                                                  MoePermute::MoePermutePrologueNonQuantPolicy>;
        const int64_t hidden = params.problemShape.k();
        const int64_t topK = params.topK;
        const int64_t bs = params.problemShape.m();
        const int64_t numChunks = (bs + PERMUTE_CHUNK - 1) / PERMUTE_CHUNK;
        const uint32_t n2 = params.problemShape.k(); // unpermute 的隐藏维（GMM2 输出列数）

        // ExpertTokenNums 输出清零（进入 chunk 循环前一次）
        {
            AscendC::GlobalTensor<int32_t> gmExpertTokenNums;
            gmExpertTokenNums.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.ptrExpertTokenNums));
            if (coreIdx == 0) {
                AscendC::LocalTensor<int32_t> zeroBuf = resource.ubBuf.template GetBufferByByte<int32_t>(0);
                AscendC::Duplicate(zeroBuf, 0, params.expertPerRank);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::DataCopyPad(gmExpertTokenNums[0], zeroBuf,
                                     {1, static_cast<uint16_t>(params.expertPerRank * sizeof(int32_t)), 0, 0});
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            }
        }
        CopyRankMaskToLocal(params);

        for (int64_t chunkIdx = 0; chunkIdx < numChunks; ++chunkIdx) {
            const int64_t tokenBase = chunkIdx * PERMUTE_CHUNK;
            const int64_t chunkTokens = (bs - tokenBase) < PERMUTE_CHUNK ? (bs - tokenBase) : PERMUTE_CHUNK;
            // cumsumMM 每 chunk 指向独立缓冲区（不复用，规避跨 chunk cache 陈旧读）
            cumsumMM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(
                workspaceInfo.ptrcumsumMM +
                chunkIdx * static_cast<int64_t>(params.EP) * params.EP * params.expertPerRank * sizeof(int32_t)));
            // chunkCumsumMM 保持 chunk 级指向，供轮数推导与轮表生成读取
            chunkCumsumMM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(
                workspaceInfo.ptrcumsumMM +
                chunkIdx * static_cast<int64_t>(params.EP) * params.EP * params.expertPerRank * sizeof(int32_t)));
            // 上一 chunk 轮次可能已将 preSumBeforeRank 切至轮表，恢复 chunk 级指向
            // （本 chunk 的 AllGatherTokenPerExpert / CacheRouteTablesToUb 依赖 chunk 级缓冲）
            preSumBeforeRank.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspaceInfo.ptrSumBeforeRank));

            // 发送侧 Permute Prologue（chunk 范围，x_active_mask 融合于 prologue，
            // 不改写输入 topk_ids）
            exceptionDump_.UpdateStage(MC2MegaMoeAdump::Stage::MOE_INIT_ROUTING);
            {
                if constexpr (DedupOn_) {
                    // Dedup Prologue（与基线 prologue 同调用形态）：原始序量化写 A 区 + 计数
                    // 散射元数据排序流 + 打包段 + TPE
                    typename MegaMoeDedup::DedupPrologue<PrologueSrc>::Params dedupPrologueParams(
                        chunkTokens, hidden, topK, params.expertPerRank * params.EP, params.expertPerRank);
                    MegaMoeDedup::DedupPrologue<PrologueSrc> dedupPrologue(resource, dedupPrologueParams);
                    AscendC::GlobalTensor<PrologueSrc> gmDedupX;
                    gmDedupX.SetGlobalBuffer(reinterpret_cast<__gm__ PrologueSrc*>(
                        reinterpret_cast<GM_ADDR>(params.ptrA) + tokenBase * hidden * sizeof(PrologueSrc)));
                    AscendC::GlobalTensor<int32_t> gmDedupTopkIds;
                    gmDedupTopkIds.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(
                        reinterpret_cast<GM_ADDR>(params.expertIdx) + tokenBase * topK * sizeof(int32_t)));
                    AscendC::GlobalTensor<float> gmDedupProbs;
                    gmDedupProbs.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(
                        reinterpret_cast<GM_ADDR>(params.probs) + tokenBase * topK * sizeof(float)));
                    AscendC::GlobalTensor<int8_t> gmDedupA;
                    gmDedupA.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(shmem() + peermemInfo.offsetA));
                    // 打包段本 rank 槽：[slots N·i32 | probs N·f32]，段步长 2N·4B（rankOrdinal
                    // 内联 slots 高 8bit，不占独立平面）；N = layoutChunkTokens·topK
                    // （尾 chunk 不改步长，布局口径见 dedup_layout）
                    const int64_t layoutChunkTokens = (bs < PERMUTE_CHUNK) ? bs : PERMUTE_CHUNK;
                    GM_ADDR packBase =
                        shmem() + peermemInfo.offsetExpandedDstToSrcRow +
                        runtimeRank * DEDUP_PACK_SECTION_COUNT * layoutChunkTokens * topK * sizeof(int32_t);
                    AscendC::GlobalTensor<int32_t> gmPackSlots;
                    gmPackSlots.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(packBase));
                    AscendC::GlobalTensor<float> gmPackProbs;
                    gmPackProbs.SetGlobalBuffer(
                        reinterpret_cast<__gm__ float*>(packBase + layoutChunkTokens * topK * sizeof(int32_t)));
                    AscendC::GlobalTensor<int32_t> gmDedupTokenPerExpert;
                    gmDedupTokenPerExpert.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(localTokenPerExpert));
                    dedupPrologue(gmDedupX, gmDedupTopkIds, gmDedupProbs, gmDedupA, gmPackSlots, gmPackProbs,
                                  gmDedupTokenPerExpert, workspaceInfo.ptrPermuteCounts, workspaceInfo.expandedRowIdx,
                                  params.ptrXActiveMask != nullptr ? params.ptrXActiveMask + tokenBase : nullptr);
                } else {
                    const uint32_t totalExperts = params.expertPerRank * params.EP;
                    using MoePermutePrologueT =
                        MoePermute::MoePermutePrologue<PROLOGUE_UB_STAGES, ProloguePolicy, PrologueSrc, PrologueDst>;
                    typename MoePermutePrologueT::Params prologueParams(chunkTokens, hidden, topK, totalExperts);
                    MoePermutePrologueT prologue(resource, prologueParams);
                    AscendC::GlobalTensor<PrologueSrc> gmPermX;
                    gmPermX.SetGlobalBuffer(reinterpret_cast<__gm__ PrologueSrc*>(
                        reinterpret_cast<GM_ADDR>(params.ptrA) + tokenBase * hidden * sizeof(PrologueSrc)));
                    AscendC::GlobalTensor<int32_t> gmPermTopkIds;
                    gmPermTopkIds.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(
                        reinterpret_cast<GM_ADDR>(params.expertIdx) + tokenBase * topK * sizeof(int32_t)));
                    AscendC::GlobalTensor<PrologueDst> gmPermExpandX;
                    gmPermExpandX.SetGlobalBuffer(reinterpret_cast<__gm__ PrologueDst*>(shmem() + peermemInfo.offsetA));
                    AscendC::GlobalTensor<int32_t> gmTokenPerExpert;
                    gmTokenPerExpert.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(localTokenPerExpert));
                    AscendC::GlobalTensor<int32_t> gmPermExpandRowIdx;
                    gmPermExpandRowIdx.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspaceInfo.expandedRowIdx));
                    prologue(gmPermX, gmPermTopkIds, gmPermExpandX, gmPermExpandRowIdx, gmTokenPerExpert,
                             workspaceInfo.ptrPermuteCounts,
                             params.ptrXActiveMask != nullptr ? params.ptrXActiveMask + tokenBase : nullptr);
                }
            }
            AscendC::SyncAll<true>();

            // counts all-gather + cumsum（chunk 局部，覆盖重算）
            exceptionDump_.UpdateStage(MC2MegaMoeAdump::Stage::ALLGATHER_TOKEN_PER_EXPERT);
            AllGatherTokenPerExpert(params, localTokenPerExpertOffset);
            if (coreIdx == 0) {
                exceptionDump_.UpdateStage(MC2MegaMoeAdump::Stage::CUMSUM_TOKEN_PER_EXPERT);
                GetCumsumForMMAIV(tokenPerExpert, cumsumMM, params.expertPerRank, runtimeRank, params.EP);
            }
            AscendC::SyncAll<true>();
            if constexpr (DedupOn_) {
                // FP/LP 每 chunk 清零（cot 键空间 EP·layoutChunkTokens，尾 chunk 不改步长，
                // 布局口径见 dedup_layout）。函数自带写侧回执 + PipeBarrier；全核 barrier 由
                // 下方既有 SyncAll 合并收口，零新增 barrier。
                const int64_t dedupBs = params.problemShape.m();
                const int32_t dedupLayoutChunkTokens =
                    static_cast<int32_t>(dedupBs < PERMUTE_CHUNK ? dedupBs : PERMUTE_CHUNK);
                ResetDistTokenFirstPosV2(workspaceInfo.ptrDistTokenFirstPos, workspaceInfo.ptrDistTokenLastPos,
                                         static_cast<int32_t>(params.EP) * dedupLayoutChunkTokens, coreIdx, coreNum);
            }
            // 路由表刷新到本核 UB：此后 dispatch/combine/epilogue 的标量读取不再直接读 GM
            CacheRouteTablesToUb(params);

            // ExpertTokenNums 按 chunk 累加（core0，UB 读改写）
            {
                AscendC::GlobalTensor<int32_t> gmExpertTokenNums;
                gmExpertTokenNums.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.ptrExpertTokenNums));
                if (coreIdx == 0) {
                    AscendC::LocalTensor<int32_t> ubSum = resource.ubBuf.template GetBufferByByte<int32_t>(0);
                    AscendC::LocalTensor<int32_t> ubOut = resource.ubBuf.template GetBufferByByte<int32_t>(
                        AlignUp(params.expertPerRank * sizeof(int32_t), 32));
                    AscendC::DataCopyPad(ubSum, cumsumMM[(params.EP - 1) * params.expertPerRank],
                                         {1, static_cast<uint16_t>(params.expertPerRank * sizeof(int32_t)), 0, 0}, {});
                    AscendC::DataCopyPad(ubOut, gmExpertTokenNums[0],
                                         {1, static_cast<uint16_t>(params.expertPerRank * sizeof(int32_t)), 0, 0}, {});
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                    AscendC::Add(ubOut, ubOut, ubSum, params.expertPerRank);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::DataCopyPad(gmExpertTokenNums[0], ubOut,
                                         {1, static_cast<uint16_t>(params.expertPerRank * sizeof(int32_t)), 0, 0});
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
                }
            }
            AscendC::SyncAll<true>();
            // 接收端轮次切分：R = Σ_g chunk cumsum 行数，轮数 = ceil(R/B)。
            // 此处 cumsumMM 仍指向 chunk 级缓冲，轮数推导必须在切换轮表之前完成；
            // AIC/AIV 两侧独立推导，结果一致，无需额外跨核通信。
            const int64_t numRecvRounds = ComputeNumRecvRounds(params);
            // 接收轮次循环：rounds==1 时退化为原 chunk 局部流水（零回归）；rounds>1 时
            // 每轮先由 core0 生成轮表并切换全核视图，再执行轮内 dispatch/swiglu/combine。
            // 轮间串行由 ProcessRecvRound 末尾 SyncAll 保证，flag 槽位按轮复用。
            for (int64_t roundIdx = 0;; ++roundIdx) {
                if (numRecvRounds > 1) {
                    // 轮表生成（core0 读 chunkCumsumMM）→ SyncAll 全核可见 →
                    // 切换 cumsumMM / preSumBeforeRank 至轮表并刷新本核 UB 路由缓存
                    BuildRoundTables(params, chunkIdx, roundIdx);
                    AscendC::SyncAll<true>();
                    SetRoundTableBuffers(params, chunkIdx, roundIdx);
                    CacheRoundTablesToUb(params);
                }
                ProcessRecvRound(params, chunkIdx);
                if (roundIdx + 1 >= numRecvRounds) {
                    break;
                }
            }

            exceptionDump_.UpdateStage(MC2MegaMoeAdump::Stage::RESET_TOKEN_PER_EXPERT);
            ResetTokenPerExpert(params.EP * paddedExpertNumAligned);

            exceptionDump_.UpdateStage(MC2MegaMoeAdump::Stage::CROSS_RANK_SYNC);
            if constexpr (!std::is_same_v<ElementB, int8_t>) {
                shmem.InitStatusTargetSum();
                if (get_subblockid() == 0) {
                    AscendC::LocalTensor<int32_t> ctrBuffer = resource.ubBuf.template GetBufferByByte<int32_t>(0);
                    if (maskBufferAddr == nullptr) {
                        shmem.CrossRankSyncV2Set(ctrBuffer);
                    } else {
                        shmem.CrossRankSyncV2SetWithMask(ctrBuffer, rankMaskLocal);
                    }
                    if constexpr (DedupOn_) {
                        // 全核反排：s0 亦参与 token 分片（就绪确认 = V2Set 尾部 wait RECV_SYNC，
                        // 48 核上报齐 ⇒ 全部 EP 状态字已被见证，协议零改动）。全核编号 =
                        // block_idx + subblockid(0)·blockNum，核数 = coreNum；索引源 = prologue
                        // 行索引表，反排复用基线 kernel
                        const int64_t kHat = (topK < params.EP) ? topK : params.EP;
                        MoeTokenUnpermuteTilingData tilingData;
                        MoeTokenUnpermuteTiling(chunkTokens * topK, n2, topK, tilingData, coreNum);
                        tilingData.num_out_tokens = chunkTokens * kHat; // 行号上界（有效性判据）
                        KernelMoeTokenUnpermute<ElementD2, int32_t, float, false> kernelMoeTokenUnpermuteOp;
                        kernelMoeTokenUnpermuteOp.Init(
                            shmem() + peermemInfo.offsetD, workspaceInfo.expandedRowIdx, nullptr,
                            reinterpret_cast<GM_ADDR>(params.ptrOutput + tokenBase * hidden), &tilingData, true);
                        kernelMoeTokenUnpermuteOp.Process();
                    }
                } else {
                    uint32_t uboffset = 0;
                    uint32_t aicCoreNum = coreNum / AIV_PER_AIC;
                    uint32_t aicCoreIdx = get_block_idx();
                    uint32_t sendRankNum_ = params.EP / aicCoreNum;
                    uint32_t remainderRankNum = params.EP % aicCoreNum;
                    if (aicCoreIdx < remainderRankNum) {
                        sendRankNum_++;
                    }
                    AscendC::LocalTensor<float> statusTensor = resource.ubBuf.template GetBufferByByte<float>(uboffset);
                    uboffset += sendRankNum_ * UB_ALIGN;
                    AscendC::LocalTensor<float> gatherMaskOutTensor =
                        resource.ubBuf.template GetBufferByByte<float>(uboffset);
                    uboffset += AlignUp(params.EP * sizeof(float), 32);
                    AscendC::LocalTensor<uint32_t> gatherTmpTensor =
                        resource.ubBuf.template GetBufferByByte<uint32_t>(uboffset);
                    uboffset += AlignUp(sizeof(uint32_t), 32);
                    AscendC::LocalTensor<float> statusSumOutTensor =
                        resource.ubBuf.template GetBufferByByte<float>(uboffset);
                    uboffset += AlignUp(sizeof(float), 32);
                    if (maskBufferAddr == nullptr) {
                        shmem.CrossRankSyncV2Wait(statusTensor, gatherMaskOutTensor, gatherTmpTensor,
                                                  statusSumOutTensor);
                    } else {
                        shmem.CrossRankSyncV2WaitWithMask(rankMaskLocal);
                    }

                    exceptionDump_.UpdateStage(MC2MegaMoeAdump::Stage::UNPERMUTE);
                    if constexpr (DedupOn_) {
                        // 与 s0 共用全核分片（编号 = block_idx + subblockid(1)·blockNum，核数 =
                        // coreNum）；索引源 = prologue 行索引表，反排复用基线 kernel
                        const int64_t kHat = (topK < params.EP) ? topK : params.EP;
                        MoeTokenUnpermuteTilingData tilingData;
                        MoeTokenUnpermuteTiling(chunkTokens * topK, n2, topK, tilingData, coreNum);
                        tilingData.num_out_tokens = chunkTokens * kHat; // 行号上界（有效性判据）
                        KernelMoeTokenUnpermute<ElementD2, int32_t, float, false> kernelMoeTokenUnpermuteOp;
                        kernelMoeTokenUnpermuteOp.Init(
                            shmem() + peermemInfo.offsetD, workspaceInfo.expandedRowIdx, nullptr,
                            reinterpret_cast<GM_ADDR>(params.ptrOutput + tokenBase * hidden), &tilingData, true);
                        kernelMoeTokenUnpermuteOp.Process();
                    } else {
                        MoeTokenUnpermuteTilingData tilingData;
                        MoeTokenUnpermuteTiling(chunkTokens * topK, n2, topK, tilingData, coreNum / AIV_PER_AIC);
                        KernelMoeTokenUnpermute<ElementD2, int32_t, float, true> kernelMoeTokenUnpermuteOp;
                        kernelMoeTokenUnpermuteOp.Init(
                            shmem() + peermemInfo.offsetD, workspaceInfo.expandedRowIdx,
                            reinterpret_cast<GM_ADDR>(reinterpret_cast<__gm__ float*>(params.probs) + tokenBase * topK),
                            reinterpret_cast<GM_ADDR>(params.ptrOutput + tokenBase * hidden), &tilingData);
                        kernelMoeTokenUnpermuteOp.Process();
                    }
                }
            } else {
                if (maskBufferAddr == nullptr) {
                    shmem.CrossRankSync();
                } else {
                    shmem.CrossRankSyncWithMask(rankMaskLocal);
                }

                exceptionDump_.UpdateStage(MC2MegaMoeAdump::Stage::UNPERMUTE);
                MoeTokenUnpermuteTilingData tilingData;
                MoeTokenUnpermuteTiling(chunkTokens * topK, n2, topK, tilingData, coreNum);
                KernelMoeTokenUnpermute<ElementD2, int32_t, float, true> kernelMoeTokenUnpermuteOp;
                kernelMoeTokenUnpermuteOp.Init(
                    shmem() + peermemInfo.offsetD, workspaceInfo.expandedRowIdx,
                    reinterpret_cast<GM_ADDR>(reinterpret_cast<__gm__ float*>(params.probs) + tokenBase * topK),
                    reinterpret_cast<GM_ADDR>(params.ptrOutput + tokenBase * hidden), &tilingData, true);
                kernelMoeTokenUnpermuteOp.Process();
            }

            // chunk 边界：unpermute 读完 D/expandRowIdx 后才允许覆盖
            AscendC::SyncAll<true>();
            // chunk 边界无需 Mix 全核屏障（与 AIC 配对移除）：workspace 复用由 C2V/V2C + syncgmm 握手串行化
            // （syncgmm 握手已按接收轮归零复用，见接收轮次循环）
        } // for chunkIdx
    }

    CATLASS_DEVICE
    // CombineV1: selected when ElementB == int8_t && m * topK > 4096.
    void CombineV1(Params const& params, BlockEpilogue2& blockEpilogue)
    {
        uint32_t n2 = params.problemShape.k();
        int32_t prevGroupSum2 = 0;
        int32_t runtimeRank = RuntimeRank(params);

        icache_preload(ICACHE_PRELOAD_LINES);
        for (uint32_t t_groupIdx = 0; t_groupIdx < params.expertPerRank; ++t_groupIdx) {
            int32_t flagId = t_groupIdx / CROSS_CORE_FLAG_MAX_SET_COUNT;
            AscendC::CrossCoreWaitFlag<0x2>(flagId);
            AscendC::SyncAll<true>();

            uint32_t groupIdx = t_groupIdx;

            for (int32_t dstEpIdx = coreIdx; dstEpIdx < params.EP; dstEpIdx += coreNum) {
                if (IsRankMasked(dstEpIdx)) {
                    continue;
                }
                __gm__ void* dstPeermemPtr = shmem(peermemInfo.offsetD, dstEpIdx);
                AscendC::GlobalTensor<ElementD2> gmRemotePeer;
                gmRemotePeer.SetGlobalBuffer(reinterpret_cast<__gm__ ElementD2*>(dstPeermemPtr));
                uint32_t srcRowOffset =
                    (dstEpIdx == 0 ? 0 : cumsumMM.GetValue((dstEpIdx - 1) * params.expertPerRank + groupIdx)) +
                    prevGroupSum2;
                if (srcRowOffset < params.maxOutputSize) {
                    uint32_t dataRows = ubTokenPerExpertCache.GetValue(dstEpIdx * expertPerRankAligned + groupIdx);
                    if (srcRowOffset + dataRows > params.maxOutputSize) {
                        dataRows = params.maxOutputSize - srcRowOffset;
                    }
                    uint32_t dstRowOffset =
                        ubPreSumBeforeRankCache.GetValue(dstEpIdx * params.expertPerRank + groupIdx);
                    MatrixCoord offsetC{srcRowOffset, 0};
                    MatrixCoord offsetPeer{dstRowOffset, 0};
                    MatrixCoord shapeC{dataRows, n2};
                    int64_t gmOffsetC = params.layoutD2.GetOffset(offsetC);
                    int64_t gmOffsetPeer = params.layoutD2.GetOffset(offsetPeer);
                    if constexpr (std::is_same_v<ElementA, int8_t>) {
                        blockEpilogue(gmC2[gmOffsetC], shapeC, gmPerTokenScale2[srcRowOffset],
                                      gmRemotePeer[gmOffsetPeer]);
                    }
                }
            }
            prevGroupSum2 += cumsumMM.GetValue((params.EP - 1) * params.expertPerRank + groupIdx);
        }
        blockEpilogue.Finalize();
    }

    CATLASS_DEVICE
    // CombineV2: selected when W4A8 (int4b_t), or ElementB == int8_t && m * topK <= 4096,
    //   or BF16/FP16 (all non-INT8 paths).
    void CombineV2(Params const& params, BlockEpilogue3& blockEpilogue)
    {
        BlockScheduler blockScheduler;
        int32_t syncLoopIdx = 0;
        constexpr bool supportsCompactCombine =
            std::is_same_v<ElementB, AscendC::int4b_t> && BlockMmad::DispatchPolicy::ASYNC;
        bool compactCombine = false;
        if constexpr (supportsCompactCombine) {
            compactCombine = UseCompactM1Activation(params);
        }
        int32_t combineEventCount = 0;
        uint32_t startCoreIdx = 0;
        uint32_t aicCoreNum = coreNum / AIV_PER_AIC;
        uint32_t aicCoreIdx = get_block_idx();
        uint32_t aivSubCoreIdx = get_subblockid();
        uint32_t preSrcExpertSum = 0;
        uint32_t n2 = params.problemShape.k();
        uint32_t k2 = params.problemShape.n() / 2;

        int64_t gmGroupOffsetC = 0;
        uint32_t aivCoreNum = coreNum;
        uint32_t aivCoreIdx = coreIdx;

        int32_t m0 = 32;
        if constexpr (std::is_same_v<ElementB, int8_t>) {
            m0 = 16;
        }

        icache_preload(ICACHE_PRELOAD_LINES);
        for (uint32_t groupIdx = 0; groupIdx < params.expertPerRank; ++groupIdx) {
            uint32_t currentExpertM = cumsumMM.GetValue((params.EP - 1) * params.expertPerRank + groupIdx);
            if (preSrcExpertSum >= params.maxOutputSize) {
                currentExpertM = 0;
            } else if (preSrcExpertSum + currentExpertM > params.maxOutputSize) {
                currentExpertM = params.maxOutputSize - preSrcExpertSum;
            }

            // Count clipped live experts on every lane, regardless of tile ownership.
            // An empty last expert needs the original terminal event after the FIX drain.
            if (compactCombine && (currentExpertM != 0 || groupIdx + 1 == params.expertPerRank)) {
                ++combineEventCount;
            }

            if constexpr (std::is_same_v<ElementB, AscendC::int4b_t>) {
                currentExpertM = currentExpertM * GATE_UP_ROWS_PER_TOKEN;
            }
            GemmCoord inGroupProblemShape{currentExpertM, n2, k2}; // M N K
            blockScheduler.Update(inGroupProblemShape, MakeCoord(L1TileShape::M, L1TileShape::N));
            uint32_t coreLoops = blockScheduler.GetCoreLoops();

            uint32_t startLoopIdx =
                ((aicCoreIdx < startCoreIdx) ? (aicCoreIdx + aicCoreNum) : aicCoreIdx) - startCoreIdx;

            uint32_t packedFirst = 0, packedNTiles = 1;
            // Mirror GMM2's compile-time predicate and contiguous packed
            // interval exactly. W4's original 768-row paired route is
            // unchanged; other real M formerly waited on the wrong AIC.
            constexpr bool matchGmm2Core = PACKED_W4_TILE_ORDER;
            if constexpr (matchGmm2Core) {
                packedNTiles = CeilDiv<L1TileShape::N>(n2);
                const uint32_t extra = coreLoops % aicCoreNum;
                packedFirst = startLoopIdx * (coreLoops / aicCoreNum) +
                    (startLoopIdx < extra ? startLoopIdx : extra);
            }
            for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += aicCoreNum) {
                GemmCoord blockCoord;
                if constexpr (matchGmm2Core) {
                    blockCoord=GemmCoord{packedFirst / packedNTiles,packedFirst % packedNTiles,0};
                    ++packedFirst;
                } else {
                    blockCoord=blockScheduler.GetBlockCoord(loopIdx);
                }
                GemmCoord actualBlockShape = blockScheduler.GetActualBlockShape(blockCoord);

                int32_t m_rows = (actualBlockShape.m() + m0 - 1) / m0;
                int32_t aiv_m_rows = m_rows / SUBBLOCK_NUM_PER_AIC;
                if (aivSubCoreIdx == 1 && aiv_m_rows * SUBBLOCK_NUM_PER_AIC < m_rows) {
                    aiv_m_rows += 1;
                }
                uint32_t m_offset = blockCoord.m() * L1TileShape::M;
                if (aivSubCoreIdx == 1) {
                    m_offset += (m_rows / SUBBLOCK_NUM_PER_AIC) * m0;
                }

                const int32_t readyEvent = compactCombine ? combineEventCount - 1 : groupIdx;
                for (; syncLoopIdx <= readyEvent; syncLoopIdx++) {
                    int32_t flag_id = syncLoopIdx / CROSS_CORE_FLAG_MAX_SET_COUNT;
                    AscendC::CrossCoreWaitFlag<0x2>(flag_id);
                }

                for (int32_t cur_row = 0; cur_row < aiv_m_rows; cur_row++) {
                    GemmCoord realTileCoord{m_offset, blockCoord.n() * L1TileShape::N, 1};
                    uint32_t actualm = m0;
                    if (aivSubCoreIdx == 1 && cur_row == aiv_m_rows - 1) {
                        actualm = actualBlockShape.m() - (m_rows / SUBBLOCK_NUM_PER_AIC) * m0 - cur_row * m0;
                    }
                    GemmCoord realTileShape{actualm, actualBlockShape.n(), 1};
                    if constexpr (std::is_same_v<ElementB, AscendC::int4b_t>) {
                        blockEpilogue(gmC2, gmPerTokenScale2, reinterpret_cast<__gm__ float*>(params.ptrBias2),
                                      realTileCoord, realTileShape, groupIdx, preSrcExpertSum * 2, preSumBeforeRank,
                                      params.listLen);
                    } else if constexpr (std::is_same_v<ElementB, int8_t>) {
                        blockEpilogue(gmC2, gmPerTokenScale2, realTileCoord, realTileShape, groupIdx, preSrcExpertSum,
                                      preSumBeforeRank);
                    } else {
                        blockEpilogue(gmC2, realTileCoord, realTileShape, groupIdx, preSrcExpertSum, preSumBeforeRank);
                    }
                    m_offset += m0;
                }
            }

            if constexpr (std::is_same_v<ElementB, AscendC::int4b_t>) {
                preSrcExpertSum += currentExpertM / GATE_UP_ROWS_PER_TOKEN;
            } else {
                preSrcExpertSum += currentExpertM;
            }
            startCoreIdx = (startCoreIdx + coreLoops) % aicCoreNum;
        }

        if constexpr (std::is_same_v<ElementB, AscendC::int4b_t>) {
            const int32_t eventCount = compactCombine ? combineEventCount : params.expertPerRank;
            for (; syncLoopIdx < eventCount; syncLoopIdx++) {
                int32_t flag_id = syncLoopIdx / CROSS_CORE_FLAG_MAX_SET_COUNT;
                AscendC::CrossCoreWaitFlag<0x2>(flag_id);
            }
        }
        blockEpilogue.Finalize();
        CombineWaitFlag();
    }

private:
    struct WorkspaceInfo {
        GM_ADDR ptrA;
        GM_ADDR ptrPerTokenScale;
        GM_ADDR ptrcumsumMM;
        GM_ADDR ptrC;
        GM_ADDR ptrC2;
        GM_ADDR ptrPermutedToken;
        GM_ADDR ptrPerTokenScale2;
        GM_ADDR expandedRowIdx;
        GM_ADDR ptrA1Int4;
        GM_ADDR ptrA2Int4;
        GM_ADDR ptrPermuteCounts;
        GM_ADDR ptrSumBeforeRank;
        GM_ADDR ptrRoundTables;
        __gm__ float* ptrSoftFlagBase;
        // Dedup workspace 增量段（仅 DedupOn_=true 实例赋值，追加于基线段之后；
        // 段序与 host tiling 同源）
        GM_ADDR ptrDistTokenFirstPos;
        GM_ADDR ptrDistTokenLastPos;
        GM_ADDR ptrDedupRowMeta;

        CATLASS_DEVICE
        WorkspaceInfo() {}

        CATLASS_DEVICE
        WorkspaceInfo(const Params& params)
        {
            uint64_t workspaceOffset = 0;
            ptrPermuteCounts = params.ptrWorkspace;
            const int64_t alignedE = (static_cast<int64_t>(params.expertPerRank) * params.EP + 7) / 8 * 8;
            workspaceOffset +=
                static_cast<uint64_t>(PERMUTE_MAX_CORES) * static_cast<uint64_t>(alignedE) * sizeof(int32_t);

            // expandedRowIdx 按单 chunk 尺寸分配（逐 chunk 复用）
            expandedRowIdx = params.ptrWorkspace + workspaceOffset;
            workspaceOffset += AlignUp(PERMUTE_CHUNK, 256) * params.topK * sizeof(int32_t);

            // cumsum 按 chunk 数分配多份（不复用），规避 AIC 跨 chunk 读取旧 cumsumMM 的 cache 陈旧问题。
            // 每份尺寸 = EP*EP*expertPerRank int32；host 侧 workspace 分配必须同步放大。
            ptrcumsumMM = params.ptrWorkspace + workspaceOffset;
            const int64_t bs = params.problemShape.m();
            const int64_t numChunks = (bs + PERMUTE_CHUNK - 1) / PERMUTE_CHUNK;
            workspaceOffset += static_cast<uint64_t>(numChunks) * static_cast<uint64_t>(params.EP) *
                               static_cast<uint64_t>(params.EP) * static_cast<uint64_t>(params.expertPerRank) *
                               sizeof(int32_t);

            // 接收侧轮表区：每 (chunk, round) 独立一份 [cumsumMM_r | tokenPerExpert_r | preSumBeforeRank_r]，
            // 各 EP*expertPerRank int32（紧凑布局，与 chunk 级 UB 路由缓存同构），轮间不复用以规避
            // AIC 跨轮 cache 陈旧读。host 侧已按 numChunks*recvRoundsMax*3*EP*expertPerRank 同步分配。
            ptrRoundTables = params.ptrWorkspace + workspaceOffset;
            workspaceOffset += static_cast<uint64_t>(numChunks) * params.recvRoundsMax * 3UL *
                               static_cast<uint64_t>(params.EP) * static_cast<uint64_t>(params.expertPerRank) *
                               sizeof(int32_t);

            ptrPerTokenScale = params.ptrWorkspace + workspaceOffset;
            if constexpr (std::is_same_v<ElementB, AscendC::int4b_t> || std::is_same_v<ElementB, int8_t>) {
                workspaceOffset += params.maxOutputSize * sizeof(ElementPerTokenScale);
            }

            ptrPerTokenScale2 = params.ptrWorkspace + workspaceOffset;
            if constexpr (std::is_same_v<ElementB, AscendC::int4b_t> || std::is_same_v<ElementB, int8_t>) {
                workspaceOffset += params.maxOutputSize * sizeof(ElementPerTokenScale);
            }

            // gmm out resues workspace
            ptrC = params.ptrWorkspace + workspaceOffset;
            ptrC2 = params.ptrWorkspace + workspaceOffset;
            workspaceOffset += params.maxOutputSize * params.gmmOutPreRowStride * sizeof(ElementC);

            if constexpr (std::is_same_v<ElementB, AscendC::int4b_t>) {
                // when W4A8 M
                workspaceOffset += params.maxOutputSize * params.gmmOutPreRowStride * sizeof(ElementC);
            }

            if constexpr (std::is_same_v<ElementB, AscendC::int4b_t>) {
                // swiglu out and gmm2 prechannel dequant res reuse workspace
                ptrA1Int4 = params.ptrWorkspace + workspaceOffset;
                ptrA2Int4 = params.ptrWorkspace + workspaceOffset;
                // sizeof(ElementA) is 1
                workspaceOffset += params.maxOutputSize * params.gmm1InputExpertSlotWidth;
            } else {
                ptrA = params.ptrWorkspace + workspaceOffset;
                ptrPermutedToken = params.ptrWorkspace + workspaceOffset;
                workspaceOffset += params.maxOutputSize * params.gmm1InputExpertSlotWidth * sizeof(ElementA);
            }

            ptrSumBeforeRank = params.ptrWorkspace + workspaceOffset;
            workspaceOffset += params.EP * AlignUp(params.expertPerRank, 16) * sizeof(int32_t);

            // W4A8 not use
            if constexpr (!std::is_same_v<ElementB, AscendC::int4b_t>) {
                ptrSoftFlagBase = reinterpret_cast<__gm__ float*>(params.ptrWorkspace + workspaceOffset);
                workspaceOffset += params.EP * sizeof(int32_t) * FLAGSTRIDE;
            }

            // Dedup 增量段：FP → LP → rowMeta；段尺寸由 host dedup_layout 经 tilingData
            // 透传，kernel 不重算
            if constexpr (DedupOn_) {
                ptrDistTokenFirstPos = params.ptrWorkspace + workspaceOffset;
                workspaceOffset += static_cast<uint64_t>(params.distTokenFirstPosSize);
                ptrDistTokenLastPos = params.ptrWorkspace + workspaceOffset;
                workspaceOffset += static_cast<uint64_t>(params.distTokenLastPosSize);
                ptrDedupRowMeta = params.ptrWorkspace + workspaceOffset;
                workspaceOffset += static_cast<uint64_t>(params.dedupRowMetaSize);
            }
        }
    };

    struct PeermemInfo {
        int64_t offsetA;
        int64_t offsetPeerPerTokenScale;
        int64_t offsetPeerTokenPerExpert;
        int64_t offsetD;
        // Dedup 新增区（仅 DedupOn_=true 实例赋值）
        int64_t offsetExpandedDstToSrcRow; // 打包区基址（rank 段 [slots|probs]）

        CATLASS_DEVICE
        PeermemInfo() {}

        CATLASS_DEVICE
        PeermemInfo(const Params& params, const HcclShmem<false>& shmem)
        {
            // 布局：10MB reserved → A → scale → D → cumsum → flag
            const int64_t segSize = static_cast<int64_t>(shmem.SegmentSize());
            const int64_t EP = params.EP;
            const int64_t E = params.expertPerRank;
            const int64_t M = params.maxOutputSize;
            const int64_t h = params.problemShape.k();
            const int64_t topK = params.topK;

            constexpr bool RoutingIsQuant =
                std::is_same_v<ElementB, AscendC::int4b_t> || std::is_same_v<ElementB, int8_t>;

            // 尾部：CrossRankSync + tokenPerExpert
            int64_t tailSyncSize = static_cast<int64_t>(shmem.TailReservedSize());
            int64_t tokenPerExpertSize =
                EP * AlignUp(EP * MAX_EXPERTS_PER_RANK + 1, ALIGN_128) * static_cast<int64_t>(sizeof(int32_t));

            // A: dispatch 数据区（单 chunk 尺寸，逐 chunk 复用）
            // 单 chunk 实际行数：末尾 chunk 不足 PERMUTE_CHUNK 时按 bs 收缩，与 host 下限公式一致
            const int64_t bs = params.problemShape.m();
            const int64_t chunkTokens = bs < PERMUTE_CHUNK ? bs : static_cast<int64_t>(PERMUTE_CHUNK);
            // quant 路径：行步长 = h + 512（行尾含 per-token scale），ElementABefore=int8_t(1B)
            // 非 quant 路径：行步长 = h（密排），ElementABefore=bf16/fp16(2B)
            int64_t offsetASize = RoutingIsQuant ? (chunkTokens * topK * (h + ALIGN_512) * sizeof(ElementABefore)) :
                                                   (chunkTokens * topK * h * sizeof(ElementABefore));

            // scale: per-token 量化 scale 区（仅量化路径，本地侧独立 buffer，与远端 A 区行尾 scale 区分）
            int64_t perTokenScaleSize = RoutingIsQuant ? (chunkTokens * topK * sizeof(float)) : 0;

            // D: 输出区（单 chunk 尺寸，逐 chunk 复用）
            int64_t DSize = chunkTokens * topK * h * sizeof(int16_t);

            offsetA = RESERVED_SPACE_SIZE;
            if constexpr (DedupOn_) {
                // Dedup：A 区原始序 chunkTokens 行（行步长 h+512），后接打包区与 D 区；偏移由
                // host dedup_layout 经 tilingData 透传（kernel 不重算）；无 perTokenScale 保留区
                offsetPeerPerTokenScale = 0;
                offsetExpandedDstToSrcRow = params.offsetExpandedDstToSrcRow;
                offsetD = params.dedupOffsetD;
            } else if constexpr (RoutingIsQuant) {
                offsetPeerPerTokenScale = offsetA + offsetASize;
                offsetD = offsetPeerPerTokenScale + perTokenScaleSize;
            } else {
                offsetPeerPerTokenScale = 0;
                offsetD = offsetA + offsetASize;
            }
            // 两个offset倒排并固定大小防止清零的位置与下一个case需要的不相同
            // 这个flag在shmem中计算并使用
            const int64_t offsetFlag = shmem.SegmentSize() - shmem.TailReservedSize();
            offsetPeerTokenPerExpert = offsetFlag - tokenPerExpertSize;
        }
    };

    Arch::Resource<ArchTag> resource;

    uint32_t coreIdx;
    uint32_t coreNum;
    uint32_t nSyncSwiglu;
    // AIC 侧跨核 syncgmm flag 计数（与 AIV 侧 syncgmm1Idx 对齐；接收轮次切分后每轮归零，
    // flag 槽位按轮复用，见 AIC operator() 轮循环）
    uint16_t syncgmmIdx = 0;

    Params params;
    WorkspaceInfo workspaceInfo;
    PeermemInfo peermemInfo;

    uint32_t dequantSum[kMaxDequantSyncGroups] = {0};

    // ========== Common tensors (all types) ==========
    AscendC::GlobalTensor<ElementC> gmC;
    AscendC::GlobalTensor<ElementC> gmC2;
    AscendC::GlobalTensor<ElementPerTokenScale> gmPerTokenScale1;
    AscendC::GlobalTensor<ElementPerTokenScale> gmPerTokenScale2;
    AscendC::GlobalTensor<int32_t> tokenPerExpert;
    AscendC::GlobalTensor<int32_t> cumsumMM;
    // chunk 级 cumsumMM（不随后续接收轮次切换而重指，轮表生成 / 轮数推导统一从这里读）
    AscendC::GlobalTensor<int32_t> chunkCumsumMM;
    // 接收侧轮表（仅 rounds>1 时使用，紧凑 EP*expertPerRank 布局，与 UB 缓存同构）
    AscendC::GlobalTensor<int32_t> roundTokenPerExpertGm;
    AscendC::GlobalTensor<int32_t> roundPreSumBeforeRankGm;
    AscendC::GlobalTensor<int32_t> preSumBeforeRank;
    Layout3D tokenPerExpertLayout;
    HcclShmem<false> shmem;
    int32_t paddedExpertNumAligned;
    bool isCombineV1;
    GM_ADDR maskBufferAddr{nullptr};
    AscendC::LocalTensor<int32_t> rankMaskLocal;
    // 路由表 UB 缓存（仅 AIV 使用）：tokenPerExpert 取 [dstEpIdx][runtimeRank][groupIdx] 紧凑平面，
    // preSumBeforeRank 为连续 EP*expertPerRank；每 chunk 由 CacheRouteTablesToUb 刷新
    AscendC::LocalTensor<int32_t> ubTokenPerExpertCache;
    AscendC::LocalTensor<int32_t> ubPreSumBeforeRankCache;
    uint32_t routeCacheNum{0};
    uint32_t expertPerRankAligned{0};
    // ExceptionDump引擎：记录执行阶段时间戳，并提供Dump接口由host侧dump指定GM地址内容。
    // 基址取通信域首地址（shmem()()），根据kRoutingIsQuant选择对应tiling结构体的Policy，
    // ArchTag传入Policy供架构差异扩展。
    static constexpr bool kRoutingIsQuant =
        std::is_same_v<ElementB, AscendC::int4b_t> || std::is_same_v<ElementB, int8_t>;
    MC2MegaMoeAdump::ExceptionDumpEngine<kRoutingIsQuant, ArchTag> exceptionDump_;

    AscendC::GlobalTensor<ElementScale> gmS;
    AscendC::GlobalTensor<ElementScale> gmS2;
    AscendC::GlobalTensor<int4b_t> gmA1I4;
    AscendC::GlobalTensor<int8_t> gmA1I4_I8;
    AscendC::GlobalTensor<int4b_t> gmA2I4;
    AscendC::GlobalTensor<int8_t> gmA2I4_I8;

    AscendC::GlobalTensor<ElementABefore> gmA;
    AscendC::GlobalTensor<ElementD1> gmPermutedToken;
};
} // namespace Catlass::Gemm::Kernel

// Dedup 构件类外成员定义（须在 MegaMoeKernel 完整定义之后包含；本文件为唯一包含点）
#include "mega_moe_kernel_a3_dedup.hpp"

#endif // MEGA_MOE_KERNEL_HPP
