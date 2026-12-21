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
 * \file mega_moe_arch22.h
 * \brief Unified MegaMoe implementation that merges the three legacy paths:
 *          - mega_moe          (INT8 weight)
 *          - mega_moe_bf16     (FP16 / BF16 weight)
 *          - mega_moe_w4_a8    (INT4 weight, W4A8)
 *        Differences from the legacy single-dtype implementations:
 *          - Inputs use the new unified naming (x / topk_ids / topk_weights / weight1
 *            / weight_scales1 / ... ) following the unified op def.
 *          - The first input is `context` (replaces the removed `group` attribute).
 *          - The single legacy `transB` attribute is split into `transpose_weight1`
 *            and `transpose_weight2`, surfaced via two template flags.
 *          - The legacy `M` attribute is renamed to `max_recv_token_num`.
 *          - Tiling fields are read in the order defined in the unified op def.
 */

#ifndef MEGA_MOE_ARCH22_H
#define MEGA_MOE_ARCH22_H

using namespace AscendC;

#if ASC_DEVKIT_MAJOR >= 9
#include "basic_api/kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif

#include "../../../common/op_kernel/moe_distribute_base.h"

#include "mega_moe_tiling_a2a3.h"

#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"
#include "catlass/epilogue/block/block_epilogue.hpp"
#include "catlass/epilogue/tile/tile_copy.hpp"
#include "catlass/epilogue/tile/tile_elemwise_add.hpp"
#include "catlass/epilogue/tile/tile_elemwise_muls.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/kernel/matmul_epilogue.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"

#include "utils/select_helper.hpp"
#include "utils/const_args.hpp"
#include "utils/dispatch_policy_custom.hpp"
#include "mc2_moe_context.h"
#include "utils/block_epilogue_pertoken_v2.hpp"
#include "utils/block_epilogue_pertoken_swiglu.hpp"
#include "utils/block_epilogue_w4a8post_pertoken_v2.hpp"
#include "mega_moe_kernel_a2_int8.hpp"
#include "mega_moe_kernel_a2_bf16.hpp"
#include "mega_moe_kernel_a2_bf16_w4a8.hpp"
#include "mega_moe_kernel_a3.hpp"

namespace MegaMoeImpl {
using namespace AscendC;
using namespace AscendC::HcclContextDef;
using namespace Catlass;
using namespace Mc2Tiling;

// Template parameter pack used by the unified MegaMoe class.
//   AType_ : input X element type (DTYPE_X)
//   BType_ : weight element type   (DTYPE_WEIGHT1)
//   CType_ : output  element type  (DTYPE_Y)
//   TB1_   : transpose_weight1 attribute
//   TB2_   : transpose_weight2 attribute
//   Nz_    : whether weight1/2 is in FRACTAL_NZ format (both are the same)
//   IS_A2_ : whether running on Atlas A2 (910B); false means A3 (910_93)
//   DedupOn_    : 通信零冗余实例；false = 基线实例（if constexpr 裁剪后与基线逐位一致）。
//            仅 A3+W4A8 链双实例化，其余链缺省 false。
#define MegaMoeClass \
    typename AType_, typename BType_, typename CType_, bool TB1_, bool TB2_, bool Nz_, bool IS_A2_, bool DedupOn_, bool EnableInnerPackedB1_
#define MegaMoeFunc AType_, BType_, CType_, TB1_, TB2_, Nz_, IS_A2_, DedupOn_, EnableInnerPackedB1_

template <typename AType_, typename BType_, typename CType_, bool TB1_, bool TB2_, bool Nz_, bool IS_A2_,
          bool DedupOn_ = false, bool EnableInnerPackedB1_ = false>
class MegaMoe {
public:
    __aicore__ inline MegaMoe(){};
    __aicore__ inline void Init(GM_ADDR contextGM, GM_ADDR xGM, GM_ADDR topkIdsGM, GM_ADDR topkWeightsGM,
                                GM_ADDR weight1GM, GM_ADDR weight2GM, GM_ADDR weightScales1GM, GM_ADDR weightScales2GM,
                                GM_ADDR bias1GM, GM_ADDR bias2GM, GM_ADDR xActiveMaskGM, GM_ADDR scalesGM,
                                GM_ADDR maskBufferGM, GM_ADDR yGM, GM_ADDR expertTokenNumsGM, GM_ADDR workspaceGM,
                                GM_ADDR tilingGM);
    __aicore__ inline void Process();

private:
    GM_ADDR contextGM_;
    GM_ADDR xGM_;
    GM_ADDR topkIdsGM_;
    GM_ADDR topkWeightsGM_;
    GM_ADDR weight1GM_;
    GM_ADDR weight2GM_;
    GM_ADDR weightScales1GM_;
    GM_ADDR weightScales2GM_;
    GM_ADDR bias1GM_;
    GM_ADDR bias2GM_;
    GM_ADDR xActiveMaskGM_;
    GM_ADDR scalesGM_;
    GM_ADDR maskBufferGM_;
    GM_ADDR yGM_;
    GM_ADDR gmExpertTokenNums_;
    GM_ADDR workspaceGM_;
    GM_ADDR tilingGM_;

    GM_ADDR moeInitRoutingQuantV2Scale_ = nullptr;
    GM_ADDR moeInitRoutingQuantV2Offset_ = nullptr;
    GM_ADDR expertTokensBeforeCapacity_ = nullptr;

    TBuf<AscendC::TPosition::VECCALC> uBuf_;

    int32_t aivNum_;

    static constexpr int32_t UB_MOVE_NUM = 16 * 1024;

    int32_t m_;
    int32_t k_;
    int32_t n_;
    int32_t topK_;
    int32_t expertPerRank_;
    uint64_t maxOutputSize_;
    // 接收侧轮表份数上限 = ceil(PERMUTE_CHUNK*EP*min(topK,epr) / recvRoundBudget)，A3 接收端轮次切分用
    uint64_t recvRoundsMax_;
    int32_t epWorldSize_;
    int32_t listLen_;
    uint32_t activationCode_;
    float activationClamp_;
    float activationParams1_;
    float activationParams2_;
    // 通信零冗余：dedupOn_=0 时下列字段全 0（基线布局）；=1 时偏移由 host dedup_layout
    // 单一口径透传（kernel 不重算）
    uint32_t dedupOn_{0};
    int64_t offsetExpandedDstToSrcRow_{0};
    int64_t dedupOffsetD_{0};
    int64_t distTokenFirstPosSize_{0};
    int64_t distTokenLastPosSize_{0};
    int64_t dedupRowMetaSize_{0};

    // Quant/NonQuant 两种 tiling 结构的 common 字段类型一致，此处统一加载公共字段
    __aicore__ inline void LoadCommonTiling(const MegaMoeA2A3TilingData& common)
    {
        aivNum_ = common.aivNum;
        m_ = common.M;
        k_ = common.K;
        n_ = common.N;
        epWorldSize_ = common.worldSize;
        topK_ = common.topK;
        expertPerRank_ = common.expertPerRank;
        // maxOutputSize 语义 = 单轮接收预算 B（recvRoundBudget）；接收行超出 B 由 kernel 接收端轮次切分处理
        maxOutputSize_ = common.recvRoundBudget;
        recvRoundsMax_ = common.recvRoundsMax;
        // Dedup 布局透传（全路径读取；dedupOn=0 时全 0，kernel 走基线布局）
        dedupOn_ = common.dedupOn;
        offsetExpandedDstToSrcRow_ = common.offsetExpandedDstToSrcRow;
        dedupOffsetD_ = common.dedupOffsetD;
        distTokenFirstPosSize_ = common.distTokenFirstPosSize;
        distTokenLastPosSize_ = common.distTokenLastPosSize;
        dedupRowMetaSize_ = common.dedupRowMetaSize;
        listLen_ = common.listLen;
        activationCode_ = common.activationCode;
        activationClamp_ = common.activationClamp;
        activationParams1_ = common.activationParams1;
        activationParams2_ = common.activationParams2;
    }
};

template <MegaMoeClass>
__aicore__ inline void MegaMoe<MegaMoeFunc>::Init(GM_ADDR contextGM, GM_ADDR xGM, GM_ADDR topkIdsGM,
                                                  GM_ADDR topkWeightsGM, GM_ADDR weight1GM, GM_ADDR weight2GM,
                                                  GM_ADDR weightScales1GM, GM_ADDR weightScales2GM, GM_ADDR bias1GM,
                                                  GM_ADDR bias2GM, GM_ADDR xActiveMaskGM, GM_ADDR scalesGM,
                                                  GM_ADDR maskBufferGM, GM_ADDR yGM, GM_ADDR expertTokenNumsGM,
                                                  GM_ADDR workspaceGM, GM_ADDR tilingGM)
{
    constexpr bool kRoutingIsQuant =
        std::is_same_v<BType_, AscendC::int4b_t> || std::is_same_v<BType_, int32_t> || std::is_same_v<BType_, int8_t>;

    contextGM_ = contextGM;
    xGM_ = xGM;
    topkIdsGM_ = topkIdsGM;
    topkWeightsGM_ = topkWeightsGM;
    weight1GM_ = weight1GM;
    weight2GM_ = weight2GM;
    weightScales1GM_ = weightScales1GM;
    weightScales2GM_ = weightScales2GM;
    bias1GM_ = bias1GM;
    bias2GM_ = bias2GM;
    xActiveMaskGM_ = xActiveMaskGM;
    scalesGM_ = scalesGM;
    maskBufferGM_ = maskBufferGM;
    yGM_ = yGM;
    gmExpertTokenNums_ = expertTokenNumsGM;
    workspaceGM_ = workspaceGM;
    tilingGM_ = tilingGM;

    if constexpr (kRoutingIsQuant) {
        GET_TILING_DATA_WITH_STRUCT(MegaMoeTilingDataQuant, tilingData, tilingGM);
        LoadCommonTiling(tilingData.common);
    } else {
        GET_TILING_DATA_WITH_STRUCT(MegaMoeTilingDataNonQuant, tilingData, tilingGM);
        LoadCommonTiling(tilingData.common);
    }
}

template<class NativeBlockMmad>
struct Key1092InnerB1BlockMmad : public NativeBlockMmad {
    using NativeBlockMmad::NativeBlockMmad;
    using InnerB1Marker = std::true_type;
};

template <MegaMoeClass>
__aicore__ inline void MegaMoe<MegaMoeFunc>::Process()
{
    using ArchTag = Arch::AtlasA2;
    constexpr bool enableShuffleK = true;

    constexpr bool isW4A8 = std::is_same_v<BType_, AscendC::int4b_t> || std::is_same_v<BType_, int32_t>;
    constexpr bool enableUnitFlag = isW4A8;
    constexpr bool isInt8 = std::is_same_v<BType_, int8_t>;

    using AElement = std::conditional_t<isW4A8, AscendC::int4b_t, std::conditional_t<isInt8, int8_t, AType_>>;
    using BElement = std::conditional_t<isW4A8, AscendC::int4b_t, BType_>;
    using CElement = std::conditional_t<isW4A8 || isInt8, float16_t, CType_>;
    using D1Element = std::conditional_t<isW4A8 || isInt8, int8_t, CType_>;

    uint32_t k2 = n_ / 2;
    uint32_t n2 = k_;

    using LayoutA = layout::RowMajor;
    using LayoutB = std::conditional_t<isW4A8 && Nz_ && IS_A2_, layout::nZ,
        std::conditional_t<Nz_, layout::zN, std::conditional_t<TB1_, layout::ColumnMajor, layout::RowMajor>>>;
    const auto makeWeightLayout = [](uint32_t k, uint32_t n) {
        if constexpr (isW4A8 && Nz_) {
            return LayoutB::template MakeLayout<BElement>(k, n);
        } else {
            return LayoutBInitializer<LayoutB, BElement>::create(k, n);
        }
    };
    LayoutB layoutB1 = makeWeightLayout(k_, n_);
    LayoutB layoutB2 = makeWeightLayout(k2, n2);
    using LayoutC = layout::RowMajor;

    using L1TileShape =
        std::conditional_t<isW4A8, GemmShape<128, 256, 512>,
                           std::conditional_t<isInt8, GemmShape<128, 256, 512>, GemmShape<128, 256, 256>>>;
    if constexpr (isW4A8 && std::is_same_v<LayoutB, layout::nZ>) {
        constexpr uint32_t nTile = L1TileShape::N;
        layoutB1.stride(1) = nTile * layoutB1.shape(0);
        layoutB2.stride(1) = nTile * layoutB2.shape(0);
    }
    using L0TileShape =
        std::conditional_t<isW4A8, GemmShape<128, 256, 256>,
                           std::conditional_t<isInt8, GemmShape<128, 256, 128>, GemmShape<128, 256, 64>>>;

    constexpr uint32_t preloadStages = 1;
    constexpr uint32_t l1Stages = 2;
    constexpr uint32_t l0AStages = 2;
    constexpr uint32_t l0BStages = 2;
    constexpr uint32_t l0CStages = 1;

    using DispatchPolicy = Gemm::MmadDispatchPolicyFor_t<BElement, IS_A2_, preloadStages, l1Stages, l0AStages,
                                                         l0BStages, l0CStages, enableUnitFlag, enableShuffleK>;

    using AType = Gemm::GemmType<AElement, layout::RowMajor>;
    using BType = Gemm::GemmType<BElement, LayoutB>;
    using CType = Gemm::GemmType<CElement, layout::RowMajor>;
    using D1Type = Gemm::GemmType<D1Element, layout::RowMajor>;
    using D2Type = std::conditional_t<std::is_same_v<CType_, bfloat16_t>, Gemm::GemmType<bfloat16_t, layout::RowMajor>,
                                      Gemm::GemmType<CType_, layout::RowMajor>>;

    using ScaleGranularity = Catlass::Gemm::Tile::ScaleGranularity;
    using TileCopyMmad = Gemm::Tile::QuantTileCopy<ArchTag, AType, BType, CType, void, ScaleGranularity::PER_CHANNEL>;

    using BlockMmad = std::conditional_t<
        isW4A8,
        Gemm::Block::BlockMmad<DispatchPolicy, L1TileShape, L0TileShape, AType, BType, CType, void, TileCopyMmad>,
        Gemm::Block::BlockMmad<DispatchPolicy, L1TileShape, L0TileShape, AType, BType, CType>>;

    constexpr uint32_t ubStages = 2;

    using A2EpiloguePolicy1 =
        std::conditional_t<isInt8, Epilogue::EpilogueAtlasA2PerTokenDequantSwigluQuantInt8<ubStages>,
                           Epilogue::EpilogueAtlasA2PerTokenDequantSwigluQuantBF16<ubStages>>;
    using EpilogueDispatchPolicy1 = std::conditional_t<
        isW4A8, Epilogue::EpilogueAtlasA2W4A8PostPerTokenDequantSwigluQuant<ubStages>,
        std::conditional_t<IS_A2_, A2EpiloguePolicy1, Epilogue::EpilogueAtlasA2PerTokenDequantSwigluQuant<ubStages>>>;
    using A2EpiloguePolicy2 =
        std::conditional_t<isW4A8, Epilogue::EpilogueAtlasA2W4A8PostPerTokenDequantV2<ubStages>,
                           std::conditional_t<isInt8, Epilogue::EpilogueAtlasA2PerTokenDequantV2Int8<ubStages>,
                                              Epilogue::EpilogueAtlasA2PerTokenDequantV2BF16<ubStages>>>;
    using EpilogueDispatchPolicy2 =
        std::conditional_t<IS_A2_, A2EpiloguePolicy2, Epilogue::EpilogueAtlasA2PerTokenDequant<ubStages>>;
    using EpilogueDispatchPolicy3 =
        std::conditional_t<isW4A8, Epilogue::EpilogueAtlasA2W4A8PostPerTokenDequantV2<ubStages>,
                           Epilogue::EpilogueAtlasA2PerTokenDequantV2<ubStages>>;

    using ScaleType = Gemm::GemmType<uint64_t, layout::VectorLayout>;
    using PerTokenScaleType = Gemm::GemmType<float, layout::VectorLayout>;
    using ElementMulType = Gemm::GemmType<float, layout::RowMajor>;
    using TileElemWiseMuls = Epilogue::Tile::TileElemWiseMuls<ArchTag, ElementMulType, 0>;

    using TileCopy1 = Epilogue::Tile::TileCopy<ArchTag, CType, ScaleType, PerTokenScaleType, D1Type>;
    using BlockEpilogue1 = Epilogue::Block::BlockEpilogue<EpilogueDispatchPolicy1, CType, PerTokenScaleType, D1Type,
                                                          TileElemWiseMuls, TileCopy1>;

    using TileCopy2 = Epilogue::Tile::TileCopy<ArchTag, CType, ScaleType, PerTokenScaleType, D2Type>;
    using IS_A2 = Epilogue::Block::IS_A2_T<IS_A2_>;
    using BlockEpilogue2 = std::conditional_t<
        IS_A2_ && isW4A8,
        Epilogue::Block::BlockEpilogue<EpilogueDispatchPolicy2, CType, PerTokenScaleType, D2Type, TileCopy2, IS_A2>,
        Epilogue::Block::BlockEpilogue<EpilogueDispatchPolicy2, CType, PerTokenScaleType, D2Type, TileCopy2>>;
    using BlockEpilogue3 = std::conditional_t<
        isW4A8,
        Epilogue::Block::BlockEpilogue<EpilogueDispatchPolicy3, CType, PerTokenScaleType, D2Type, TileCopy2, IS_A2>,
        Epilogue::Block::BlockEpilogue<EpilogueDispatchPolicy3, CType, PerTokenScaleType, D2Type, TileCopy2, IS_A2>>;
    // Dedup combine 行级 epilogue，仅 DedupOn_=true 实例的 DedupCombineV2 使用
    using EpilogueDispatchPolicyDedup = Epilogue::EpilogueAtlasA2W4A8PostPerTokenDedup<ubStages>;
    using BlockEpilogueDedup =
        Epilogue::Block::BlockEpilogue<EpilogueDispatchPolicyDedup, CType, PerTokenScaleType, D2Type, TileCopy2>;

    using BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<9, 1>;
    using ElementGroupList = int64_t;

    // A2 W4A8 reuses the GMM1 input workspace; only this path pads its row stride.
    uint32_t layoutA1RowStride =
        IS_A2_ && isW4A8 ? static_cast<uint32_t>(k_ > k2 ? k_ : k2) : static_cast<uint32_t>(k_);
    LayoutA layoutA1{static_cast<uint32_t>(m_), static_cast<uint32_t>(k_), layoutA1RowStride};
    LayoutA layoutA2{static_cast<uint32_t>(m_), static_cast<uint32_t>(k2)};
    layout::VectorLayout layoutScale1{static_cast<uint32_t>(n_)};
    layout::VectorLayout layoutScale2{static_cast<uint32_t>(n2)};
    layout::RowMajor layoutD1{static_cast<uint32_t>(maxOutputSize_), static_cast<uint32_t>(k2)};
    layout::RowMajor layoutD2{static_cast<uint32_t>(m_ * topK_), static_cast<uint32_t>(n2)};

    GemmCoord problemShape{static_cast<uint32_t>(m_), static_cast<uint32_t>(n_), static_cast<uint32_t>(k_)};

    uint32_t epilogueCoreNum;
    uint32_t epilogueGranularity;
    if constexpr (isW4A8) {
        epilogueCoreNum = static_cast<uint32_t>(aivNum_);
        epilogueGranularity = 0U;
    } else if constexpr (isInt8) {
        if constexpr (IS_A2_) {
            epilogueCoreNum = aivNum_ / 2;
            epilogueGranularity = (expertPerRank_ > 1) ? static_cast<uint32_t>(expertPerRank_ - 1) : 1u;
        } else {
            epilogueCoreNum = static_cast<uint32_t>(aivNum_);
            epilogueGranularity = (expertPerRank_ > 4) ? static_cast<uint32_t>(expertPerRank_ - 3) :
                                  (expertPerRank_ > 1) ? static_cast<uint32_t>(expertPerRank_ - 1) :
                                                         1u;
        }
    } else {
        epilogueCoreNum = static_cast<uint32_t>(aivNum_); // BF16/FP16：所有 AIV 参与
        epilogueGranularity = (expertPerRank_ > 2) ? static_cast<uint32_t>(expertPerRank_ - 2) : 1u;
    }

    using A2MatmulKernel = std::conditional_t<
        isW4A8,
        Gemm::Kernel::MegaMoeKernelA2Bf16W4A8<BlockMmad, BlockScheduler, ElementGroupList, BlockEpilogue1,
                                              BlockEpilogue2>,
        std::conditional_t<isInt8,
                           Gemm::Kernel::MegaMoeKernelA2Int8<BlockMmad, BlockScheduler, ElementGroupList,
                                                             BlockEpilogue1, BlockEpilogue2>,
                           Gemm::Kernel::MegaMoeKernelA2BF16<BlockMmad, BlockScheduler, ElementGroupList,
                                                             BlockEpilogue1, BlockEpilogue2>>>;
    using A3BlockMmad = std::conditional_t<EnableInnerPackedB1_, Key1092InnerB1BlockMmad<BlockMmad>, BlockMmad>;
    using A3MatmulKernel = Gemm::Kernel::MegaMoeKernel<A3BlockMmad, BlockScheduler, ElementGroupList, BlockEpilogue1,
                                                       BlockEpilogue2, BlockEpilogue3, BlockEpilogueDedup, DedupOn_>;
    using MatmulKernel = std::conditional_t<IS_A2_, A2MatmulKernel, A3MatmulKernel>;

    typename MatmulKernel::Params params{problemShape,
                                         static_cast<uint32_t>(epWorldSize_),
                                         static_cast<uint32_t>(listLen_),
                                         static_cast<uint32_t>(expertPerRank_),
                                         static_cast<uint64_t>(maxOutputSize_),
                                         static_cast<uint32_t>(topK_),
                                         epilogueCoreNum,
                                         contextGM_,
                                         xGM_,
                                         layoutA1,
                                         layoutA2,
                                         weight1GM_,
                                         layoutB1,
                                         bias1GM_,
                                         weight2GM_,
                                         layoutB2,
                                         bias2GM_,
                                         weightScales1GM_,
                                         layoutScale1,
                                         weightScales2GM_,
                                         layoutScale2,
                                         yGM_,
                                         layoutD1,
                                         layoutD2,
                                         topkIdsGM_,
                                         moeInitRoutingQuantV2Scale_,
                                         moeInitRoutingQuantV2Offset_,
                                         expertTokensBeforeCapacity_,
                                         topkWeightsGM_,
                                         workspaceGM_,
                                         gmExpertTokenNums_,
                                         xActiveMaskGM_,
                                         scalesGM_,
                                         epilogueGranularity,
                                         activationClamp_,
                                         activationCode_,
                                         activationParams1_,
                                         activationParams2_,
                                         tilingGM_};
    if constexpr (!IS_A2_) {
        // A3 has two additional routing fields; its Params constructor otherwise matches A2.
        params.ptrMaskBuffer = maskBufferGM_;
        params.recvRoundsMax = recvRoundsMax_;
        // Dedup 布局透传（仅 A3 Params 具备 Dedup 字段；dedupOn=0 时全 0，
        // PeermemInfo/WorkspaceInfo 走基线布局）
        params.dedupOn = dedupOn_;
        params.offsetExpandedDstToSrcRow = offsetExpandedDstToSrcRow_;
        params.dedupOffsetD = dedupOffsetD_;
        params.distTokenFirstPosSize = distTokenFirstPosSize_;
        params.distTokenLastPosSize = distTokenLastPosSize_;
        params.dedupRowMetaSize = dedupRowMetaSize_;
    }

    MatmulKernel kernel(params);
    kernel(params);
}

} // namespace MegaMoeImpl
#endif // MEGA_MOE_H
