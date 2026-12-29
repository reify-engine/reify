// tests/platform/ae_purity_platform_test.cpp — Targeted Regression Proofs for Lane 1 Platform (A077-A082).

#include "ae/platform/action_map.hpp"
#include "ae/platform/window.hpp"

#ifdef AE_HAS_UI
#include "ae/platform/ui_bridge.hpp"
#endif

#include <cstdint>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void expect(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "[FAIL] line " << line << ": " << expr << "\n";
        ++g_failures;
    }
}

#define EXPECT(x) expect((x), #x, __LINE__)

void testPlatformPurity() {
    using namespace ae::platform;

    // A077: Incompatible headless + vulkanSurface rejected cleanly
    {
        WindowRequest bad{};
        bad.title         = "BadHeadlessVk";
        bad.width         = 320;
        bad.height        = 240;
        bad.headless      = true;
        bad.vulkanSurface = true;
        bool threw = false;
        try {
            Window w(bad);
        } catch (const std::exception&) {
            threw = true;
        }
        EXPECT(threw);
    }

    // A078, A079, A080: Multi-window SDL event routing isolation by windowID + confirmed resize + IME status
    {
        WindowRequest r1{};
        r1.title    = "WinA";
        r1.width    = 320;
        r1.height   = 240;
        r1.headless = true;
        WindowRequest r2 = r1;
        r2.title = "WinB";

        Window wA(r1);
        Window wB(r2);
        EXPECT(wA.injectKey("A", true));
        EXPECT(wB.injectKey("B", true));

        bool gotAOnA = false, gotBOnA = false;
        Happen h{};
        for (int i = 0; i < 32 && wA.next(h); ++i) {
            if (h.kind == Happen::Button && h.down && h.name == "A") gotAOnA = true;
            if (h.kind == Happen::Button && h.down && h.name == "B") gotBOnA = true;
        }
        bool gotBOnB = false, gotAOnB = false;
        for (int i = 0; i < 32 && wB.next(h); ++i) {
            if (h.kind == Happen::Button && h.down && h.name == "B") gotBOnB = true;
            if (h.kind == Happen::Button && h.down && h.name == "A") gotAOnB = true;
        }
        EXPECT(gotAOnA && !gotBOnA);
        EXPECT(gotBOnB && !gotAOnB);

        // A080: injectResize emits confirmed dimensions
        EXPECT(wA.injectResize(480, 360));
        bool gotResize = false;
        for (int i = 0; i < 32 && wA.next(h); ++i) {
            if (h.kind == Happen::Resized) {
                EXPECT(h.width == 480 && h.height == 360);
                gotResize = true;
            }
        }
        EXPECT(gotResize);

        // A079: startTextInput / stopTextInput return boolean matching actual active state
        const bool started = wA.startTextInput(0, 0, 100, 24, 0);
        EXPECT(wA.textInputActive() == started);
        if (started) {
            EXPECT(wA.stopTextInput());
            EXPECT(!wA.textInputActive());
        }

        // A082 (window mapping): distinct L/R modifier injection roundtrip
        EXPECT(wA.injectKey("LShift", true));
        EXPECT(wA.injectKey("RShift", true));
        EXPECT(wA.injectKey("LCtrl", true));
        EXPECT(wA.injectKey("RCtrl", true));
        EXPECT(wA.injectKey("LAlt", true));
        EXPECT(wA.injectKey("RAlt", true));
        bool sawShift = false, sawRShift = false, sawRCtrl = false, sawRAlt = false;
        for (int i = 0; i < 32 && wA.next(h); ++i) {
            if (h.kind == Happen::Button && h.down) {
                if (h.name == "Shift")  sawShift = true;
                if (h.name == "RShift") sawRShift = true;
                if (h.name == "RCtrl")  sawRCtrl = true;
                if (h.name == "RAlt")   sawRAlt = true;
            }
        }
        EXPECT(sawShift && sawRShift && sawRCtrl && sawRAlt);
    }

    // A081: AeActionMap captures commandId == 0 atomically from first emitted binding
    {
        AeActionMap am;
        AeActionBinding b{};
        b.buttonName     = "Space";
        b.actionId       = 42u;
        b.sourceId       = 0u;
        b.allowDuringIme = true;
        am.bindButton(b);

        Happen h{};
        h.kind = Happen::Button;
        h.down = true;
        h.name = "Space";
        uint32_t nextCmd = 0u; // Legitimate command_id == 0!
        std::vector<AeInputEventV3> outEv;
        std::vector<uint8_t> outPl;
        ActionTranslateReport rep{};
        const uint32_t emitted = am.translate(h, 5u, nextCmd, outEv, outPl, &rep, true);
        EXPECT(emitted == 1u);
        EXPECT(outEv.size() == 1u && outEv[0].command_id == 0u);
        EXPECT(rep.disposition == ActionTranslateDisposition::Emitted);
        EXPECT(rep.matchedActionId == 42u);
        EXPECT(rep.allowDuringIme == true);
        EXPECT(rep.firstCommandId == 0u);
    }

#ifdef AE_HAS_UI
    // A082: Left/Right modifier keys tracked independently in PlatformUiBridgeState
    {
        PlatformUiBridgeState st{};
        ae::ui::LayoutResult layout{};
        ae::ui::UiInputState uiState{};
        ae::ui::ImeTextBuffer ime{};
        ae::ui::ActionMapper mapper{};
        std::vector<ae::ui::UiEvent> uiEvs;
        std::vector<ae::ui::AeUiActionEvent> actEvs;

        auto sendBtn = [&](const char* name, bool down) {
            Happen ev{};
            ev.kind = Happen::Button;
            ev.name = name;
            ev.down = down;
            dispatchHappenToUi(ev, layout, st, uiState, ime, mapper, uiEvs, actEvs);
        };

        sendBtn("LShift", true);
        sendBtn("RShift", true);
        EXPECT((st.modMask & ae::ui::AE_MOD_SHIFT) != 0u);
        sendBtn("LShift", false);
        EXPECT((st.modMask & ae::ui::AE_MOD_SHIFT) != 0u); // RShift still held!
        sendBtn("RShift", false);
        EXPECT((st.modMask & ae::ui::AE_MOD_SHIFT) == 0u); // Both released -> cleared!

        sendBtn("LCtrl", true);
        sendBtn("RCtrl", true);
        sendBtn("RCtrl", false);
        EXPECT((st.modMask & ae::ui::AE_MOD_CTRL) != 0u);
        Happen blur{};
        blur.kind = Happen::Blur;
        dispatchHappenToUi(blur, layout, st, uiState, ime, mapper, uiEvs, actEvs);
        EXPECT(st.modMask == ae::ui::AE_MOD_NONE);
    }
#endif
}

} // namespace

int main() {
    testPlatformPurity();
    if (g_failures != 0) {
        std::cerr << "[FAIL] ae_purity_platform_test: " << g_failures << " assertion(s) failed\n";
        return 1;
    }
    std::cout << "[PASS] ae_purity_platform_test: all Lane 1 platform purity checks passed\n";
    return 0;
}
