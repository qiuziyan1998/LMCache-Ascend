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
enum aclrtMemcpyKind { ACL_MEMCPY_HOST_TO_DEVICE, ACL_MEMCPY_DEVICE_TO_HOST };
int aclrtMallocHost(void **, size_t);
int aclrtFreeHost(void *);
int aclrtGetCurrentContext(void **);
int aclrtSetCurrentContext(void *);
int aclrtCreateStream(void **);
int aclrtDestroyStream(void *);
int aclrtStreamGetId(void *, int32_t *);
int aclrtValueWait(void *, uint64_t, uint32_t, void *);
int aclrtValueWrite(void *, uint64_t, uint32_t, void *);
int aclrtMemcpyAsync(void *, size_t, const void *, size_t, aclrtMemcpyKind, void *);
int aclrtLaunchHostFunc(void *, void (*)(void *), void *);
int aclrtCreateEventWithFlag(void **, int);
int aclrtDestroyEvent(void *);
int aclrtRecordEvent(void *, void *);
int aclrtEventElapsedTime(float *, void *, void *);
