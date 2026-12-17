// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstddef>
#include <cstdint>
using aclrtStream = void *;
using aclrtContext = void *;
using aclrtEvent = void *;
using aclError = int;
constexpr int ACL_SUCCESS = 0, ACL_STREAM_WAIT_VALUE_EQ = 1;
constexpr int ACL_STREAM_WAIT_VALUE_GEQ = 0;
constexpr int ACL_EVENT_TIME_LINE = 8;
enum aclrtMemcpyKind { ACL_MEMCPY_HOST_TO_DEVICE, ACL_MEMCPY_DEVICE_TO_HOST, ACL_MEMCPY_DEVICE_TO_DEVICE };
int aclrtMallocHost(void **, size_t);
int aclrtFreeHost(void *);
int aclrtGetCurrentContext(void **);
int aclrtGetDevice(int32_t *);
enum aclrtMemLocationType { ACL_MEM_LOCATION_TYPE_HOST, ACL_MEM_LOCATION_TYPE_DEVICE };
struct aclrtMemLocation { uint32_t id; aclrtMemLocationType type; };
struct aclrtMemcpyBatchAttr { aclrtMemLocation dstLoc, srcLoc; uint8_t rsv[16]; };
constexpr int ACL_ERROR_API_NOT_SUPPORT = 200001, ACL_ERROR_FEATURE_UNSUPPORTED = 200006;
constexpr int ACL_ERROR_RT_FEATURE_NOT_SUPPORT = 207000;
int aclrtMemcpyBatchAsync(void **, size_t *, void **, size_t *, size_t, aclrtMemcpyBatchAttr *,
                          size_t *, size_t, size_t *, void *);
int aclrtSetCurrentContext(void *);
int aclrtCreateStream(void **);
int aclrtDestroyStream(void *);
int aclrtSynchronizeStream(void *);
int aclrtStreamGetId(void *, int32_t *);
int aclrtValueWait(void *, uint64_t, uint32_t, void *);
int aclrtValueWrite(void *, uint64_t, uint32_t, void *);
int aclrtMemcpyAsync(void *, size_t, const void *, size_t, aclrtMemcpyKind, void *);
int aclrtLaunchHostFunc(void *, void (*)(void *), void *);
int aclrtCreateEventWithFlag(void **, int);
int aclrtDestroyEvent(void *);
int aclrtRecordEvent(void *, void *);
int aclrtEventElapsedTime(float *, void *, void *);
