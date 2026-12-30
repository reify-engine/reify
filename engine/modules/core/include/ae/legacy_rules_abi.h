/* Single canonical C ABI header for legacy rules plugins (AE_RULES_ABI == 1).
 * Shared identically by engine/session/rules.h, legacy rule plugins (e.g. tests/toy/toy.cpp),
 * and engine/modules/core/src/abi/rules_v2_adapter.cpp so all function pointer types match
 * strictly under C/C++ and Clang UBSan (-fsanitize=function). */
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AE_RULES_ABI 1
#define AE_INPUT_ARGS 4

typedef struct ae_bytes {
    const uint8_t* data;
    int64_t size;
} ae_bytes;

typedef struct ae_input {
    int32_t code;
    int32_t args[AE_INPUT_ARGS];
} ae_input;

enum {
    AE_ADVANCED = 1,
    AE_ENDED    = 2
};

typedef struct ae_step {
    int32_t ms;
    int32_t flags;
    ae_bytes state;
    ae_bytes extra;
    ae_bytes save;
    ae_bytes error;
} ae_step;

typedef struct ae_rules {
    int32_t abi;
    ae_bytes (*describe)(void);
    void* (*open)(ae_bytes setup, ae_bytes save, ae_step* out);
    int32_t (*step)(void* run, const ae_input* inputs, int32_t count, ae_step* out);
    void (*close)(void* run);
} ae_rules;

typedef int32_t (*ae_rules_get_fn)(ae_rules* out);

#if defined(_WIN32)
__declspec(dllexport)
#else
__attribute__((visibility("default")))
#endif
int32_t ae_rules_get(ae_rules* out);

#ifdef __cplusplus
}
#endif
