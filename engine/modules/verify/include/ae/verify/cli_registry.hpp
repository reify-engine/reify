#pragma once
// ae/verify/cli_registry.hpp — Lightweight modular subcommand registry for `reify`.
// Enables independent translation units to register new CLI subcommands with 0 edits to main.cpp.

#include <functional>
#include <string>
#include <vector>

namespace ae::verify {

struct CliCommandContext {
    int         argc = 0;
    char**      argv = nullptr; // Full argv; subcommand is argv[1], options start at argv[2].
    std::string argv0;
    std::string subcommand;
};

using CliCommandHandler = std::function<int(const CliCommandContext&)>;

struct CliCommandEntry {
    std::string       name;
    std::string       summary;
    std::string       usage;
    CliCommandHandler handler;
};

class CliCommandRegistry {
public:
    static CliCommandRegistry& instance() noexcept;

    // Register a subcommand. Returns false on empty name, null handler, or duplicate name.
    bool register_command(CliCommandEntry entry);

    // Unregister a subcommand by name (for deterministic unit testing).
    bool unregister_command(const std::string& name);

    // Look up a registered subcommand by name; returns nullptr if absent.
    [[nodiscard]] const CliCommandEntry* find(const std::string& name) const noexcept;

    // Sorted view of all registered subcommand entries.
    [[nodiscard]] std::vector<const CliCommandEntry*> list_sorted() const;

    // Dispatch subcommand if registered. Returns true and writes out_exit_code when handled.
    bool try_dispatch(const CliCommandContext& ctx, int& out_exit_code) const;

private:
    std::vector<CliCommandEntry> entries_;
};

// Static self-registration helper for independent subcommand translation units.
struct CliCommandRegistrar {
    CliCommandRegistrar(std::string name, std::string summary, std::string usage, CliCommandHandler handler);
};

// Emits `reify.cli_commands/1` JSON listing all built-in and dynamically registered subcommands.
int printCliCommandsJson();

} // namespace ae::verify
