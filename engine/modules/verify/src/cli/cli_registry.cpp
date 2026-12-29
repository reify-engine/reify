// engine/modules/verify/src/cli/cli_registry.cpp — Modular CLI subcommand dispatcher for `reify`.

#include "ae/verify/cli_registry.hpp"
#include "ae/json.hpp"

#include <algorithm>
#include <iostream>
#include <map>
#include <utility>

namespace ae::verify {

CliCommandRegistry& CliCommandRegistry::instance() noexcept {
    static CliCommandRegistry g_registry;
    return g_registry;
}

bool CliCommandRegistry::register_command(CliCommandEntry entry) {
    if (entry.name.empty() || !entry.handler) return false;
    if (find(entry.name) != nullptr) return false;
    entries_.push_back(std::move(entry));
    return true;
}

bool CliCommandRegistry::unregister_command(const std::string& name) {
    auto it = std::find_if(entries_.begin(), entries_.end(),
                           [&](const CliCommandEntry& e) { return e.name == name; });
    if (it == entries_.end()) return false;
    entries_.erase(it);
    return true;
}

const CliCommandEntry* CliCommandRegistry::find(const std::string& name) const noexcept {
    for (const auto& e : entries_) {
        if (e.name == name) return &e;
    }
    return nullptr;
}

std::vector<const CliCommandEntry*> CliCommandRegistry::list_sorted() const {
    std::vector<const CliCommandEntry*> out;
    out.reserve(entries_.size());
    for (const auto& e : entries_) out.push_back(&e);
    std::sort(out.begin(), out.end(),
              [](const CliCommandEntry* a, const CliCommandEntry* b) { return a->name < b->name; });
    return out;
}

bool CliCommandRegistry::try_dispatch(const CliCommandContext& ctx, int& out_exit_code) const {
    const CliCommandEntry* entry = find(ctx.subcommand);
    if (!entry || !entry->handler) return false;
    out_exit_code = entry->handler(ctx);
    return true;
}

CliCommandRegistrar::CliCommandRegistrar(std::string name, std::string summary,
                                         std::string usage, CliCommandHandler handler) {
    (void)CliCommandRegistry::instance().register_command(
        CliCommandEntry{std::move(name), std::move(summary), std::move(usage), std::move(handler)});
}

int printCliCommandsJson() {
    struct BuiltinDesc {
        const char* name;
        const char* summary;
    };
    static constexpr BuiltinDesc kBuiltins[] = {
        {"abi",      "Emit ABI v3/v2/v1 and Scene ABI layout introspection JSON"},
        {"build",    "Configure and build a Reify game project against a precompiled SDK"},
        {"diff",     "Causal pre/post-build diff across state, audio, and render channels"},
        {"fuzz",     "Multi-threaded deterministic ABI v3 fuzzer with delta-debug shrinking"},
        {"gate",     "Evaluate a policy and bundle to issue a fail-closed promotion verdict"},
        {"inspect",  "Inspect frames, audio, meshes, or real-render 6-channel GPU game output"},
        {"new-game", "Scaffold a standalone ABI v3 game plugin project"},
        {"plan",     "Compute deterministic incremental module build DAG from game.spec"},
        {"play",     "Run interactive or headless real-time/replay game session"},
        {"run",      "Execute deterministic bot, replay, or pipe simulation"},
        {"schema",   "Emit authoritative JSON Schemas (Draft 2020-12)"},
        {"selfplay", "Run multi-seed deterministic bot self-play batch"},
    };

    std::map<std::string, Json> merged;
    for (const auto& b : kBuiltins) {
        Json c = Json::object();
        c["name"]    = std::string(b.name);
        c["summary"] = std::string(b.summary);
        c["source"]  = "builtin";
        merged[b.name] = std::move(c);
    }
    for (const CliCommandEntry* e : CliCommandRegistry::instance().list_sorted()) {
        Json c = Json::object();
        c["name"]    = e->name;
        c["summary"] = e->summary;
        if (!e->usage.empty()) c["usage"] = e->usage;
        c["source"]  = "registry";
        merged[e->name] = std::move(c);
    }

    Json arr = Json::array();
    for (auto& [_, entry] : merged) {
        arr.push(std::move(entry));
    }

    Json out = Json::object();
    out["protocol"]       = "reify.cli_commands/1";
    out["command_count"]  = static_cast<int64_t>(arr.asArray().size());
    out["registry_count"] = static_cast<int64_t>(CliCommandRegistry::instance().list_sorted().size());
    out["commands"]       = std::move(arr);
    std::cout << out.dump(2) << "\n";
    return 0;
}

} // namespace ae::verify
