// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <acl/acl_rt.h>
struct HcclRootInfo { char data[4108]; };
struct HcclCommConfig { uint32_t hcclOpExpansionMode, hcclBufferSize; };
using HcclComm = void *;
enum HcclResult { HCCL_SUCCESS = 0 };
enum HcclDataType { HCCL_DATA_TYPE_INT8 = 0 };
inline void HcclCommConfigInit(HcclCommConfig *c) { *c = {}; }
inline HcclResult HcclGetRootInfo(HcclRootInfo *) { return HCCL_SUCCESS; }
inline HcclResult HcclCommDestroy(HcclComm) { return HCCL_SUCCESS; }
HcclResult HcclCommInitRootInfoConfig(uint32_t, const HcclRootInfo *, uint32_t, const HcclCommConfig *, HcclComm *);
HcclResult HcclAllGather(void *, void *, uint64_t, HcclDataType, HcclComm, aclrtStream);
HcclResult HcclAllGatherV(void *, uint64_t, void *, const void *, const void *,
                          HcclDataType, HcclComm, aclrtStream);
