// Cart fixture for the legacy rules adapter.
#include "modules/core/include/ae/legacy_rules_abi.h"
#include <cstdlib>
#include <cstring>
#include <string>
#ifndef TOY_ABI
#define TOY_ABI AE_RULES_ABI
#endif
namespace {
struct Cart { int32_t magic = 0x31594F54, size = sizeof(Cart), ms = 0, x = 0, v = 0, goal = 1000, seen = 0, trap = 0; Cart() { size = (int32_t)sizeof(Cart); } };   // "TOY1"
struct Run { Cart c; std::string error; };
ae_bytes give(const void* p, size_t n) { return {(const uint8_t*)p, (int64_t)n}; }
void out(Run* r, ae_step* o, int flags) { *o = {}; o->ms = r->c.ms; o->flags = flags | (r->c.x >= r->c.goal ? AE_ENDED : 0); o->state = o->save = give(&r->c, sizeof(Cart)); }
ae_bytes describe() { static const char t[] = R"({"name":"toy-cart","version":"2","tickMs":20,"inputs":{"Push":{"code":1,"args":["force"]},"Brake":{"code":2,"args":[]},"Break":{"code":3,"args":[]},"Crash":{"code":4,"args":[]},"Trap":{"code":5,"args":["ms"]}},"head":{"format":"YSF1","tickMs":20,"columns":{"cart":["ms","x","v","goal","seen","trap"]}}})"; return give(t, sizeof t - 1); }
void* open(ae_bytes setup, ae_bytes save, ae_step* o) {
    static std::string why; auto r = new Run; if (save.size == sizeof(Cart)) memcpy(&r->c, save.data, sizeof(Cart)); else if (save.size) { why = "cart save has a wrong size"; *o = {}; o->error = give(why.data(), why.size()); delete r; return nullptr; }
    else if (std::string s((const char*)setup.data, (size_t)setup.size); s.find("\"goal\":") != std::string::npos) r->c.goal = atoi(s.c_str() + s.find("\"goal\":") + 7);
    out(r, o, AE_ADVANCED); return r;
}
void die() { static volatile int* volatile nowhere = nullptr; *nowhere = 1; }   // Intentionally terminates the test process.
int32_t step(void* p, const ae_input* in, int32_t n, ae_step* o) {
    auto r = (Run*)p; for (int i = 0; i < n; i++) { if (in[i].code == 1) r->c.v += in[i].args[0]; if (in[i].code == 2) r->c.v = 0; if (in[i].code == 3) { r->error = "axle broke"; *o = {}; o->error = give(r->error.data(), r->error.size()); return 1; } if (in[i].code == 4) die(); if (in[i].code == 5) r->c.trap = in[i].args[0]; r->c.seen++; }
    if (r->c.trap && r->c.ms + 20 >= r->c.trap) die();
    r->c.x += r->c.v; r->c.ms += 20; out(r, o, AE_ADVANCED); return 0;
}
void close(void* p) { delete (Run*)p; }
}
extern "C" int32_t ae_rules_get(ae_rules* t) { *t = {TOY_ABI, describe, open, step, close}; return 0; }
