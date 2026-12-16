
#pragma once
// Native MatmulImpl owns every L1/L0/FP buffer and hard event. The B1 callback
// is passed its already allocated destination. No competing TPipe, events,
// L0, resident-A, or workspace ownership is constructed here.
#include <type_traits>

namespace AscendC {
namespace Impl {
namespace Detail {
template<class NativeTransT>
__aicore__ inline void TtrDirectNativeW4B1(
    const LocalTensor<int8_t>& b1, const __gm__ void* gm, int row, int col,
    int useK, int useN, const uint64_t tilingInfo, const uint64_t dataInfo)
{
    // Preserve exactly the A3 native non-transpose CopyTileToCube entry barrier
    // that the SDK's callback branch normally bypasses.
    Barrier();
    const uint64_t physK = static_cast<uint32_t>(dataInfo);
    const uint64_t baseK = static_cast<uint32_t>(tilingInfo >> 32);
    const uint64_t baseN = static_cast<uint32_t>(tilingInfo);
    constexpr uint64_t C0 = 64; // signed int4 values per native 32B NZ row
    static_assert(IsSupportB4<NativeTransT>() && AuxGetC0Size<NativeTransT>()==C0,
                  "The requested direct W4 bank must match the native Cube int4 operand");
    constexpr uint64_t C0Bytes = 32;
    const uint64_t physicalKRound = (physK + 15) / 16 * 16;
    const uint64_t k0 = static_cast<uint64_t>(row) * baseK;
    const uint64_t n0 = static_cast<uint64_t>(col) * baseN;
    const uint64_t blockLen = (static_cast<uint64_t>(useK) + 15) / 16 * 16;
    const uint64_t panelCount = (static_cast<uint64_t>(useN) + C0-1) / C0;
    // Non-transposed B is K-row-directed in the pinned native SDK.
    // Match exactly its compile-time C0 alignment rule for its transformed T.
    const uint64_t normalDstPitch = IsNeedC0Align<NativeTransT>() ?
        (static_cast<uint64_t>(useK)+C0-1)/C0*C0 : blockLen;
    // Original typed W4 GM descriptor was already sliced to the actual
    // group/N start/quant-group-K start by the untouched native MMCompute.
    const uint64_t start = (n0*physicalKRound)/2 + k0*C0Bytes;
    GlobalTensor<uint8_t> src;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ void*>(gm)) + start);
    // GM address received from native MatmulTensorInfo is already the
    // exact weightSlice.address_, including its native once-applied cache
    // alias. Never add g_opSystemRunCfg's L2-bypass offset a second time.
    const auto dst = b1.template ReinterpretCast<uint8_t>();
    const uint64_t srcStride = physicalKRound-blockLen;
    // The native SDK's large source-stride branch packs the L1 panels
    // compactly. Match native destination geometry for that branch as well.
    const uint64_t dstPitch = srcStride >= 65535 ? blockLen : normalDstPitch;
    const uint64_t dstStride = dstPitch-blockLen;
    if (panelCount <= 4095 && srcStride < 65535 && dstStride < 65535) {
        DataCopyParams p{static_cast<uint16_t>(panelCount),static_cast<uint16_t>(blockLen),
                         static_cast<uint16_t>(srcStride),static_cast<uint16_t>(dstStride)};
        DataCopy(dst,src,p);
    } else {
        // Same direct physical reader for a legal large stride. No native fallback.
        const DataCopyParams p{1,static_cast<uint16_t>(blockLen),0,0};
        for (uint64_t panel=0;panel<panelCount;++panel) {
            DataCopy(dst[panel*dstPitch*C0Bytes],src[panel*physicalKRound*C0Bytes],p);
        }
    }
}
}
}
}

namespace TtrNativeB1 {
template<class NativeMM, const auto& CFG>
struct NativeNzType : NativeMM {
    static constexpr bool TtrDirectB1 = true;
    static_assert(AscendC::Impl::Detail::MatmulFeatureTrait<CFG>::IsSupportUserDefine(),
                  "Native AIC must support its registered callback metadata");
    using NativeTransT = typename decltype(AscendC::GetTransBDataType<
        typename NativeMM::AT,typename NativeMM::BT,CFG>())::T;
    using MT = matmul::MatmulImpl<typename NativeMM::AT, typename NativeMM::BT,
        typename NativeMM::CT,typename NativeMM::BiasT,CFG,
        AscendC::MatmulCallBackFunc<nullptr,nullptr,AscendC::Impl::Detail::TtrDirectNativeW4B1<NativeTransT>>>;
};
template<class T,class = void> struct Enabled : std::false_type {};
template<class T> struct Enabled<T,std::void_t<decltype(T::TtrDirectB1)>> : std::true_type {};
template<class T, class Tiling>
__aicore__ inline void SetTiling(typename T::MT& mm,const Tiling& t)
{
    if constexpr (Enabled<T>::value) {
        mm.SetUserDefInfo((static_cast<uint64_t>(t.baseK)<<32)|static_cast<uint32_t>(t.baseN));
    }
}
template<class T>
__aicore__ inline void SetWeightCopyContext(typename T::MT& mm,uint64_t k,bool disableL2)
{
    if constexpr (Enabled<T>::value) {
        mm.SetSelfDefineData((static_cast<uint64_t>(disableL2)<<32)|static_cast<uint32_t>(k));
    }
}
}
