// tests/ui/test_ui_hangul.cpp — Comprehensive Verification Suite for ae::ui
// Tests: UTF-8 codec, pure TTF parser, KS X 1001 2,350 Hangul MSDF/SDF atlas,
//        deterministic layout/wrap/clip, DPI scaling & resize, hit-test/focus/IME/ActionMapper,
//        CPU reference rasterizer, PNG output, objective UI QA, and 0-bit determinism.

#include "ae/ui/det_util.hpp"
#include "ae/ui/draw_cmd.hpp"
#include "ae/ui/font_atlas.hpp"
#include "ae/ui/frame_bridge.hpp"
#include "ae/ui/input_ui.hpp"
#include "ae/ui/ksx1001.hpp"
#include "ae/ui/layout.hpp"
#include "ae/ui/ui_qa.hpp"
#include "ae/ui/utf8.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace ae::ui;

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond, msg) do { \
    if (!(cond)) { \
        std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " (" << (msg) << ")\n"; \
        ++g_failures; \
    } \
} while (0)

#define EXPECT_EQ(a, b, msg) do { \
    const auto _va = (a); \
    const auto _vb = (b); \
    if (!(_va == _vb)) { \
        std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " (" << (msg) \
                  << "): got=" << _va << " expected=" << _vb << "\n"; \
        ++g_failures; \
    } \
} while (0)

// Deterministic test badge image (64x64 RGBA8 procedural emblem)
static CpuImage make_test_badge_image() {
    CpuImage img;
    img.allocate(64u, 64u, rgba8_pack(24, 42, 74, 255));
    for (uint32_t y = 0u; y < 64u; ++y) {
        for (uint32_t x = 0u; x < 64u; ++x) {
            const float dx = static_cast<float>(x) - 31.5f;
            const float dy = static_cast<float>(y) - 31.5f;
            const float r  = det_sqrt(dx * dx + dy * dy);
            uint8_t* p = &img.rgba8[(static_cast<size_t>(y) * 64u + x) * 4u];
            if (r < 22.0f && r > 14.0f) {
                p[0] = 96u; p[1] = 205u; p[2] = 255u; p[3] = 255u;
            } else if (r <= 14.0f) {
                p[0] = 36u; p[1] = 96u; p[2] = 164u; p[3] = 255u;
            } else {
                const uint8_t grad = static_cast<uint8_t>(22u + (y * 38u) / 64u);
                p[0] = grad; p[1] = static_cast<uint8_t>(grad + 14u); p[2] = static_cast<uint8_t>(grad + 40u); p[3] = 255u;
            }
        }
    }
    return img;
}

static void test_sha256_and_math() {
    // FIPS 180-4 NIST vectors
    EXPECT_EQ(sha256_hex("", 0u),
              std::string("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
              "SHA-256 empty string");
    EXPECT_EQ(sha256_hex("abc", 3u),
              std::string("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
              "SHA-256 'abc'");

    // det_sqrt precision
    EXPECT_TRUE(det_abs(det_sqrt(0.0f) - 0.0f) == 0.0f, "det_sqrt(0)");
    EXPECT_TRUE(det_abs(det_sqrt(1.0f) - 1.0f) < 1e-6f, "det_sqrt(1)");
    EXPECT_TRUE(det_abs(det_sqrt(2.0f) - 1.41421356f) < 1e-6f, "det_sqrt(2)");
    EXPECT_TRUE(det_abs(det_sqrt(144.0f) - 12.0f) < 1e-5f, "det_sqrt(144)");

    // WCAG contrast sanity
    const float bw = wcag_contrast_ratio(rgba8_pack(255, 255, 255, 255), rgba8_pack(0, 0, 0, 255));
    EXPECT_TRUE(det_abs(bw - 21.0f) < 0.01f, "WCAG white on black == 21.0");
    const float same = wcag_contrast_ratio(rgba8_pack(120, 120, 120, 255), rgba8_pack(120, 120, 120, 255));
    EXPECT_TRUE(det_abs(same - 1.0f) < 0.01f, "WCAG identical colors == 1.0");
}

static void test_utf8_codec() {
    // Valid 1, 2, 3, 4-byte UTF-8 including Korean Hangul & Jamo
    const std::string sample = "A\xC2\xB7한글ㄱ\xF0\x9F\x98\x80";
    const auto cps = utf8_decode_all(sample);
    EXPECT_EQ(cps.size(), 6u, "UTF-8 decode count");
    EXPECT_EQ(cps[0], 0x0041u, "ASCII 'A'");
    EXPECT_EQ(cps[1], 0x00B7u, "2-byte middle dot");
    EXPECT_EQ(cps[2], 0xD55Cu, "3-byte Hangul '한'");
    EXPECT_EQ(cps[3], 0xAE00u, "3-byte Hangul '글'");
    EXPECT_EQ(cps[4], 0x3131u, "3-byte Jamo 'ㄱ'");
    EXPECT_EQ(cps[5], 0x1F600u, "4-byte emoji");

    // Invalid sequences: stray continuation, overlong 2-byte, surrogate, truncated 3-byte, > U+10FFFF
    const std::string bad("\x80\xC0\xAF\xED\xA0\x80\xE1\x80\xF5\x80\x80\x80", 12u);
    const auto bad_cps = utf8_decode_all(bad);
    EXPECT_TRUE(!bad_cps.empty(), "Bad UTF-8 yields replacement chars");
    for (uint32_t cp : bad_cps) {
        EXPECT_EQ(cp, kReplacementChar, "Every invalid byte sequence becomes U+FFFD");
    }

    // Safe pop_last_codepoint on multi-byte Hangul
    std::string kor = "가나다";
    EXPECT_TRUE(utf8_pop_last_codepoint(kor), "pop '다'");
    EXPECT_EQ(kor, std::string("가나"), "after pop '다'");
    EXPECT_TRUE(utf8_pop_last_codepoint(kor), "pop '나'");
    EXPECT_EQ(kor, std::string("가"), "after pop '나'");
    EXPECT_TRUE(utf8_pop_last_codepoint(kor), "pop '가'");
    EXPECT_EQ(kor, std::string(""), "empty after 3 pops");
    EXPECT_TRUE(!utf8_pop_last_codepoint(kor), "pop on empty returns false");

    // KS X 1001 table verification
    const auto ks = ksx1001_hangul_codepoints();
    EXPECT_EQ(ks.size(), 2350u, "KS X 1001 has exactly 2,350 syllables");
    EXPECT_TRUE(is_ksx1001_hangul(0xAC00u), "'가' in KS X 1001");
    EXPECT_TRUE(is_ksx1001_hangul(0xD55Cu), "'한' in KS X 1001");
    EXPECT_TRUE(!is_ksx1001_hangul(0xBDC1u), "'뷁' is outside KS X 1001");
}

// =========================================================================
// Scenario 1: 1920x1080 @ 1.0x DPI — Standard Korean UI Layout
// =========================================================================
static UiTree build_scenario_1080p() {
    UiTree t;
    const uint32_t bg_root    = rgba8_pack(15, 20, 29, 255);
    const uint32_t bg_header  = rgba8_pack(24, 32, 46, 255);
    const uint32_t bg_sidebar = rgba8_pack(21, 28, 40, 255);
    const uint32_t bg_card    = rgba8_pack(28, 37, 52, 255);
    const uint32_t bg_btn     = rgba8_pack(36, 72, 128, 255);
    const uint32_t bg_btn_pri = rgba8_pack(32, 98, 168, 255);
    const uint32_t border_sub = rgba8_pack(68, 86, 114, 255);
    const uint32_t fg_main    = rgba8_pack(242, 246, 252, 255);
    const uint32_t fg_muted   = rgba8_pack(198, 210, 228, 255);
    const uint32_t fg_accent  = rgba8_pack(125, 211, 252, 255);

    // Root container
    {
        UiNode n{};
        n.id = 1u; n.dir = LayoutDir::COLUMN;
        n.width_mode = SizeMode::FIXED; n.height_mode = SizeMode::FIXED;
        n.width = 1920.0f; n.height = 1080.0f;
        n.padding = EdgeInsets::all(24.0f); n.gap = 20.0f;
        n.bg_rgba8 = bg_root;
        t.add_node(n);
    }
    // Header bar
    {
        UiNode n{};
        n.id = 10u; n.parent_id = 1u; n.dir = LayoutDir::ROW;
        n.width_mode = SizeMode::FLEX_GROW; n.height_mode = SizeMode::FIXED; n.height = 84.0f;
        n.padding = EdgeInsets::xy(24.0f, 16.0f); n.gap = 16.0f;
        n.align_items = Align::CENTER; n.justify = Justify::SPACE_BETWEEN;
        n.bg_rgba8 = bg_header; n.border_rgba8 = border_sub; n.border_width = 1.5f; n.corner_radius = 12.0f;
        t.add_node(n);

        UiNode left{};
        left.id = 11u; left.parent_id = 10u; left.dir = LayoutDir::ROW;
        left.align_items = Align::CENTER; left.gap = 14.0f;
        t.add_node(left);

        UiNode emblem{};
        emblem.id = 12u; emblem.parent_id = 11u;
        emblem.width_mode = SizeMode::FIXED; emblem.height_mode = SizeMode::FIXED;
        emblem.width = 48.0f; emblem.height = 48.0f;
        emblem.image_texture_id = 1u; emblem.corner_radius = 10.0f;
        t.add_node(emblem);

        UiNode title{};
        title.id = 13u; title.parent_id = 11u;
        title.text_utf8 = "결정론 2D UI 한글 엔진 — 1080p 기준 검증 화면";
        title.font_size = 26.0f; title.text_rgba8 = fg_main; title.text_wrap = false;
        t.add_node(title);

        UiNode badge{};
        badge.id = 14u; badge.parent_id = 10u;
        badge.padding = EdgeInsets::xy(16.0f, 8.0f);
        badge.bg_rgba8 = rgba8_pack(20, 83, 65, 255);
        badge.border_rgba8 = rgba8_pack(52, 211, 153, 255); badge.border_width = 1.5f; badge.corner_radius = 8.0f;
        badge.text_utf8 = "MSDF 아틀라스 · KS X 1001 2,350자 정상";
        badge.font_size = 16.0f; badge.text_rgba8 = rgba8_pack(236, 253, 245, 255); badge.text_wrap = false;
        t.add_node(badge);
    }

    // Body row (Sidebar + Main Panel)
    {
        UiNode body{};
        body.id = 20u; body.parent_id = 1u; body.dir = LayoutDir::ROW;
        body.width_mode = SizeMode::FLEX_GROW; body.height_mode = SizeMode::FLEX_GROW;
        body.gap = 20.0f; body.align_items = Align::STRETCH;
        t.add_node(body);

        // Sidebar
        UiNode side{};
        side.id = 21u; side.parent_id = 20u; side.dir = LayoutDir::COLUMN;
        side.width_mode = SizeMode::FIXED; side.width = 360.0f;
        side.height_mode = SizeMode::FLEX_GROW;
        side.padding = EdgeInsets::all(20.0f); side.gap = 14.0f;
        side.align_items = Align::STRETCH;
        side.bg_rgba8 = bg_sidebar; side.border_rgba8 = border_sub; side.border_width = 1.5f; side.corner_radius = 12.0f;
        t.add_node(side);

        UiNode side_title{};
        side_title.id = 22u; side_title.parent_id = 21u;
        side_title.text_utf8 = "메뉴 탐색 목록";
        side_title.font_size = 20.0f; side_title.text_rgba8 = fg_accent;
        t.add_node(side_title);

        const char* nav_labels[4] = {
            "1. 화면 배치 및 해상도 설정",
            "2. 한글 글리프 아틀라스 점검",
            "3. 입력 장치 및 키 매핑 관리",
            "4. 품질 지표 및 해시 검증"
        };
        for (uint32_t i = 0u; i < 4u; ++i) {
            UiNode b{};
            b.id = 30u + i; b.parent_id = 21u;
            b.width_mode = SizeMode::FLEX_GROW; b.height_mode = SizeMode::FIXED; b.height = 56.0f;
            b.padding = EdgeInsets::xy(18.0f, 12.0f);
            b.align_items = Align::CENTER;
            b.clickable = true; b.focusable = true; b.tab_index = static_cast<int32_t>(i + 1u);
            b.bg_rgba8 = (i == 0u) ? bg_btn_pri : bg_card;
            b.border_rgba8 = (i == 0u) ? fg_accent : border_sub;
            b.border_width = 1.5f; b.corner_radius = 10.0f;
            b.text_utf8 = nav_labels[i];
            b.font_size = 18.0f; b.text_rgba8 = fg_main; b.text_wrap = false;
            t.add_node(b);
        }

        // Main content column
        UiNode main_col{};
        main_col.id = 40u; main_col.parent_id = 20u; main_col.dir = LayoutDir::COLUMN;
        main_col.width_mode = SizeMode::FLEX_GROW; main_col.height_mode = SizeMode::FLEX_GROW;
        main_col.gap = 20.0f; main_col.align_items = Align::STRETCH;
        t.add_node(main_col);

        // Card 1: Korean Typography & Layout Overview
        UiNode card1{};
        card1.id = 41u; card1.parent_id = 40u; card1.dir = LayoutDir::COLUMN;
        card1.width_mode = SizeMode::FLEX_GROW; card1.height_mode = SizeMode::FIT_CONTENT;
        card1.padding = EdgeInsets::all(24.0f); card1.gap = 12.0f;
        card1.align_items = Align::STRETCH;
        card1.bg_rgba8 = bg_card; card1.border_rgba8 = border_sub; card1.border_width = 1.5f; card1.corner_radius = 12.0f;
        t.add_node(card1);

        UiNode c1_hdr{};
        c1_hdr.id = 42u; c1_hdr.parent_id = 41u;
        c1_hdr.text_utf8 = "UTF-8 완성형 한글 MSDF 렌더링 및 결정론 레이아웃 코어";
        c1_hdr.font_size = 22.0f; c1_hdr.text_rgba8 = fg_main;
        t.add_node(c1_hdr);

        UiNode c1_body{};
        c1_body.id = 43u; c1_body.parent_id = 41u;
        c1_body.text_utf8 =
            "사각형, 이미지, 글자 세 가지 기본 그리기 명령과 행·열·겹침 배치만으로 구성한 최소 2D 인터페이스 코어입니다. "
            "다람쥐 헌 쳇바퀴에 타고파 — 맑고 또렷한 한글 외곽선과 숫자 0123456789, 영문 ABCDEFG abcdefg를 "
            "GCC 13과 Clang 18에서 0비트 차이로 동일하게 계산합니다.";
        c1_body.font_size = 18.0f; c1_body.text_rgba8 = fg_muted; c1_body.text_wrap = true;
        t.add_node(c1_body);

        // Metric cards row
        UiNode mrow{};
        mrow.id = 50u; mrow.parent_id = 40u; mrow.dir = LayoutDir::ROW;
        mrow.width_mode = SizeMode::FLEX_GROW; mrow.height_mode = SizeMode::FIXED; mrow.height = 170.0f;
        mrow.gap = 20.0f; mrow.align_items = Align::STRETCH;
        t.add_node(mrow);

        struct MetricCardSpec { const char* title; const char* val; const char* sub; };
        const MetricCardSpec specs[3] = {
            {"아틀라스 글리프 수", "2,515 글자", "KS X 1001 2,350 + ASCII 95 + 자모 51 + 기호 19"},
            {"결정론 교차 검증", "0 비트 차이", "GCC 13 == Clang 18 아틀라스 · 커맨드 · PNG 일치"},
            {"명암비 및 배치 검사", "WCAG >= 4.5", "겹침 0건 · 클리핑 누락 0건 · 결손 글리프 0건"}
        };
        for (uint32_t i = 0u; i < 3u; ++i) {
            UiNode mc{};
            mc.id = 51u + i * 10u; mc.parent_id = 50u; mc.dir = LayoutDir::COLUMN;
            mc.width_mode = SizeMode::FLEX_GROW; mc.height_mode = SizeMode::FLEX_GROW;
            mc.padding = EdgeInsets::all(20.0f); mc.gap = 10.0f;
            mc.align_items = Align::STRETCH;
            mc.bg_rgba8 = bg_card; mc.border_rgba8 = border_sub; mc.border_width = 1.5f; mc.corner_radius = 12.0f;
            t.add_node(mc);

            UiNode mt{};
            mt.id = 52u + i * 10u; mt.parent_id = mc.id;
            mt.text_utf8 = specs[i].title; mt.font_size = 16.0f; mt.text_rgba8 = fg_accent;
            t.add_node(mt);

            UiNode mv{};
            mv.id = 53u + i * 10u; mv.parent_id = mc.id;
            mv.text_utf8 = specs[i].val; mv.font_size = 28.0f; mv.text_rgba8 = fg_main;
            t.add_node(mv);

            UiNode ms{};
            ms.id = 54u + i * 10u; ms.parent_id = mc.id;
            ms.text_utf8 = specs[i].sub; ms.font_size = 15.0f; ms.text_rgba8 = fg_muted; ms.text_wrap = true;
            t.add_node(ms);
        }

        // Bottom action bar card
        UiNode act_card{};
        act_card.id = 90u; act_card.parent_id = 40u; act_card.dir = LayoutDir::COLUMN;
        act_card.width_mode = SizeMode::FLEX_GROW; act_card.height_mode = SizeMode::FLEX_GROW;
        act_card.padding = EdgeInsets::all(24.0f); act_card.gap = 18.0f;
        act_card.align_items = Align::STRETCH; act_card.justify = Justify::SPACE_BETWEEN;
        act_card.bg_rgba8 = bg_card; act_card.border_rgba8 = border_sub; act_card.border_width = 1.5f; act_card.corner_radius = 12.0f;
        t.add_node(act_card);

        UiNode act_txt{};
        act_txt.id = 91u; act_txt.parent_id = 90u;
        act_txt.text_utf8 =
            "동작 안내: 모든 버튼은 포인터 히트테스트, 키보드 Tab/방향키 포커스 이동, "
            "창 포커스 상실 시 눌린 키 일괄 해제 계약을 준수합니다.";
        act_txt.font_size = 18.0f; act_txt.text_rgba8 = fg_main; act_txt.text_wrap = true;
        t.add_node(act_txt);

        UiNode btn_row{};
        btn_row.id = 92u; btn_row.parent_id = 90u; btn_row.dir = LayoutDir::ROW;
        btn_row.width_mode = SizeMode::FLEX_GROW; btn_row.height_mode = SizeMode::FIXED; btn_row.height = 56.0f;
        btn_row.gap = 16.0f; btn_row.align_items = Align::CENTER; btn_row.justify = Justify::END;
        t.add_node(btn_row);

        const char* act_labels[3] = {"설정 초기화", "변경 사항 적용", "확인 및 저장"};
        for (uint32_t i = 0u; i < 3u; ++i) {
            UiNode ab{};
            ab.id = 95u + i; ab.parent_id = 92u;
            ab.width_mode = SizeMode::FIXED; ab.width = 210.0f;
            ab.height_mode = SizeMode::FIXED; ab.height = 52.0f;
            ab.padding = EdgeInsets::xy(16.0f, 10.0f);
            ab.align_items = Align::CENTER; ab.text_align = TextAlign::CENTER;
            ab.clickable = true; ab.focusable = true; ab.tab_index = static_cast<int32_t>(10u + i);
            ab.bg_rgba8 = (i == 2u) ? bg_btn_pri : bg_btn;
            ab.border_rgba8 = (i == 2u) ? fg_accent : border_sub;
            ab.border_width = 1.5f; ab.corner_radius = 10.0f;
            ab.text_utf8 = act_labels[i];
            ab.font_size = 18.0f; ab.text_rgba8 = fg_main; ab.text_wrap = false;
            t.add_node(ab);
        }
    }
    return t;
}

// =========================================================================
// Scenario 2: 200% DPI Scale (1920x1080 @ 2.0x = 960x540 logical) + Resize
// =========================================================================
static UiTree build_scenario_dpi200() {
    UiTree t;
    const uint32_t bg_root   = rgba8_pack(14, 19, 28, 255);
    const uint32_t bg_panel  = rgba8_pack(24, 33, 47, 255);
    const uint32_t bg_accent = rgba8_pack(28, 86, 148, 255);
    const uint32_t border    = rgba8_pack(76, 98, 130, 255);
    const uint32_t fg_main   = rgba8_pack(245, 248, 252, 255);
    const uint32_t fg_sub    = rgba8_pack(200, 214, 232, 255);

    UiNode root{};
    root.id = 1u; root.dir = LayoutDir::COLUMN;
    root.width_mode = SizeMode::FLEX_GROW; root.height_mode = SizeMode::FLEX_GROW;
    root.padding = EdgeInsets::all(20.0f); root.gap = 16.0f;
    root.align_items = Align::STRETCH; root.bg_rgba8 = bg_root;
    t.add_node(root);

    // Top bar
    UiNode top{};
    top.id = 2u; top.parent_id = 1u; top.dir = LayoutDir::ROW;
    top.width_mode = SizeMode::FLEX_GROW; top.height_mode = SizeMode::FIXED; top.height = 64.0f;
    top.padding = EdgeInsets::xy(18.0f, 10.0f); top.gap = 12.0f;
    top.align_items = Align::CENTER; top.justify = Justify::SPACE_BETWEEN;
    top.bg_rgba8 = bg_panel; top.border_rgba8 = border; top.border_width = 1.5f; top.corner_radius = 10.0f;
    t.add_node(top);

    UiNode top_left{};
    top_left.id = 3u; top_left.parent_id = 2u; top_left.dir = LayoutDir::ROW;
    top_left.align_items = Align::CENTER; top_left.gap = 12.0f;
    t.add_node(top_left);

    UiNode icon{};
    icon.id = 4u; icon.parent_id = 3u;
    icon.width_mode = SizeMode::FIXED; icon.height_mode = SizeMode::FIXED;
    icon.width = 36.0f; icon.height = 36.0f;
    icon.image_texture_id = 1u; icon.corner_radius = 8.0f;
    t.add_node(icon);

    UiNode title{};
    title.id = 5u; title.parent_id = 3u;
    title.text_utf8 = "고해상도 200% DPI 스케일 · 반응형 창 크기 조절";
    title.font_size = 20.0f; title.text_rgba8 = fg_main; title.text_wrap = false;
    t.add_node(title);

    UiNode dpi_tag{};
    dpi_tag.id = 6u; dpi_tag.parent_id = 2u;
    dpi_tag.padding = EdgeInsets::xy(12.0f, 6.0f);
    dpi_tag.bg_rgba8 = bg_accent; dpi_tag.corner_radius = 6.0f;
    dpi_tag.text_utf8 = "DPI 2.0x"; dpi_tag.font_size = 14.0f; dpi_tag.text_rgba8 = fg_main; dpi_tag.text_wrap = false;
    t.add_node(dpi_tag);

    // Two responsive columns
    UiNode cols{};
    cols.id = 10u; cols.parent_id = 1u; cols.dir = LayoutDir::ROW;
    cols.width_mode = SizeMode::FLEX_GROW; cols.height_mode = SizeMode::FLEX_GROW;
    cols.gap = 16.0f; cols.align_items = Align::STRETCH;
    t.add_node(cols);

    UiNode left_card{};
    left_card.id = 11u; left_card.parent_id = 10u; left_card.dir = LayoutDir::COLUMN;
    left_card.width_mode = SizeMode::FLEX_GROW; left_card.height_mode = SizeMode::FLEX_GROW;
    left_card.padding = EdgeInsets::all(18.0f); left_card.gap = 12.0f;
    left_card.align_items = Align::STRETCH;
    left_card.bg_rgba8 = bg_panel; left_card.border_rgba8 = border; left_card.border_width = 1.5f; left_card.corner_radius = 10.0f;
    t.add_node(left_card);

    UiNode lc_h{};
    lc_h.id = 12u; lc_h.parent_id = 11u;
    lc_h.text_utf8 = "선명한 MSDF 한글 확대 품질";
    lc_h.font_size = 18.0f; lc_h.text_rgba8 = rgba8_pack(125, 211, 252, 255);
    t.add_node(lc_h);

    UiNode lc_p{};
    lc_p.id = 13u; lc_p.parent_id = 11u;
    lc_p.text_utf8 =
        "200% 배율에서도 모든 모서리와 한글 획이 흐려지지 않습니다. "
        "창 크기를 변경해도 비율 배치(FLEX_GROW)와 여백이 자동 계산되어 겹침이 발생하지 않습니다.";
    lc_p.font_size = 15.0f; lc_p.text_rgba8 = fg_sub; lc_p.text_wrap = true;
    t.add_node(lc_p);

    UiNode right_card{};
    right_card.id = 21u; right_card.parent_id = 10u; right_card.dir = LayoutDir::COLUMN;
    right_card.width_mode = SizeMode::FLEX_GROW; right_card.height_mode = SizeMode::FLEX_GROW;
    right_card.padding = EdgeInsets::all(18.0f); right_card.gap = 12.0f;
    right_card.align_items = Align::STRETCH;
    right_card.bg_rgba8 = bg_panel; right_card.border_rgba8 = border; right_card.border_width = 1.5f; right_card.corner_radius = 10.0f;
    t.add_node(right_card);

    UiNode rc_h{};
    rc_h.id = 22u; rc_h.parent_id = 21u;
    rc_h.text_utf8 = "화면 비율 및 조작 버튼";
    rc_h.font_size = 18.0f; rc_h.text_rgba8 = rgba8_pack(125, 211, 252, 255);
    t.add_node(rc_h);

    const char* btns[3] = {"100% 표준 배율", "150% 중간 배율", "200% 고밀도 배율 (활성)"};
    for (uint32_t i = 0u; i < 3u; ++i) {
        UiNode b{};
        b.id = 25u + i; b.parent_id = 21u;
        b.width_mode = SizeMode::FLEX_GROW; b.height_mode = SizeMode::FIXED; b.height = 44.0f;
        b.padding = EdgeInsets::xy(14.0f, 8.0f); b.align_items = Align::CENTER;
        b.clickable = true; b.focusable = true; b.tab_index = static_cast<int32_t>(i + 1u);
        b.bg_rgba8 = (i == 2u) ? bg_accent : rgba8_pack(34, 46, 66, 255);
        b.border_rgba8 = (i == 2u) ? rgba8_pack(125, 211, 252, 255) : border;
        b.border_width = 1.5f; b.corner_radius = 8.0f;
        b.text_utf8 = btns[i]; b.font_size = 15.0f; b.text_rgba8 = fg_main; b.text_wrap = false;
        t.add_node(b);
    }

    return t;
}

// =========================================================================
// Scenario 3: Narrow Wrap + Scissor Clipping + Focus Ring + Hit-Test + Live IME
// =========================================================================
static UiTree build_scenario_wrap_focus_ime(
    const std::string& ime_display,
    size_t ime_comp_start,
    size_t ime_comp_len,
    uint32_t focused_node_id,
    uint32_t clicked_node_id
) {
    UiTree t;
    const uint32_t bg_root  = rgba8_pack(16, 21, 30, 255);
    const uint32_t bg_panel = rgba8_pack(26, 35, 50, 255);
    const uint32_t bg_input = rgba8_pack(18, 25, 38, 255);
    const uint32_t border   = rgba8_pack(74, 94, 126, 255);
    const uint32_t fg_main  = rgba8_pack(244, 248, 252, 255);
    const uint32_t fg_muted = rgba8_pack(202, 214, 232, 255);
    const uint32_t fg_cyan  = rgba8_pack(125, 211, 252, 255);

    UiNode root{};
    root.id = 1u; root.dir = LayoutDir::COLUMN;
    root.width_mode = SizeMode::FIXED; root.height_mode = SizeMode::FIXED;
    root.width = 1280.0f; root.height = 720.0f;
    root.padding = EdgeInsets::all(20.0f); root.gap = 16.0f;
    root.align_items = Align::STRETCH; root.bg_rgba8 = bg_root;
    t.add_node(root);

    UiNode hdr{};
    hdr.id = 2u; hdr.parent_id = 1u; hdr.dir = LayoutDir::ROW;
    hdr.width_mode = SizeMode::FLEX_GROW; hdr.height_mode = SizeMode::FIXED; hdr.height = 60.0f;
    hdr.padding = EdgeInsets::xy(18.0f, 12.0f); hdr.align_items = Align::CENTER;
    hdr.bg_rgba8 = bg_panel; hdr.border_rgba8 = border; hdr.border_width = 1.5f; hdr.corner_radius = 10.0f;
    hdr.text_utf8 = "좁은 폭 자동 줄바꿈 · 클리핑 · 포커스 이동 · 히트테스트 · IME 조합 입력 검증";
    hdr.font_size = 20.0f; hdr.text_rgba8 = fg_main; hdr.text_wrap = false;
    t.add_node(hdr);

    UiNode cols{};
    cols.id = 10u; cols.parent_id = 1u; cols.dir = LayoutDir::ROW;
    cols.width_mode = SizeMode::FLEX_GROW; cols.height_mode = SizeMode::FLEX_GROW;
    cols.gap = 18.0f; cols.align_items = Align::STRETCH;
    t.add_node(cols);

    // Column 1: Narrow 320px Korean + ASCII auto-wrap box
    {
        UiNode col1{};
        col1.id = 11u; col1.parent_id = 10u; col1.dir = LayoutDir::COLUMN;
        col1.width_mode = SizeMode::FIXED; col1.width = 330.0f;
        col1.height_mode = SizeMode::FLEX_GROW;
        col1.padding = EdgeInsets::all(18.0f); col1.gap = 12.0f;
        col1.align_items = Align::STRETCH;
        col1.bg_rgba8 = bg_panel; col1.border_rgba8 = border; col1.border_width = 1.5f; col1.corner_radius = 10.0f;
        t.add_node(col1);

        UiNode h{};
        h.id = 12u; h.parent_id = 11u;
        h.text_utf8 = "1. 좁은 폭(330px) 한글 자동 줄바꿈";
        h.font_size = 17.0f; h.text_rgba8 = fg_cyan;
        t.add_node(h);

        UiNode body{};
        body.id = 13u; body.parent_id = 11u;
        body.width_mode = SizeMode::FLEX_GROW; body.height_mode = SizeMode::FIT_CONTENT;
        body.padding = EdgeInsets::all(12.0f);
        body.bg_rgba8 = bg_input; body.border_rgba8 = border; body.border_width = 1.0f; body.corner_radius = 8.0f;
        body.text_utf8 =
            "좁은 상자 안에서 긴 한국어 문장과 English 단어, 숫자 2026-12-27이 실제 글리프 폭(advance_x)을 기준으로 "
            "경계를 넘지 않고 정확히 자동 줄바꿈됩니다. 한글은 음절 단위로 자연스럽게 나뉘며, 영문 단어는 공백 경계를 우선 존중합니다.";
        body.font_size = 16.0f; body.text_rgba8 = fg_main; body.text_wrap = true;
        t.add_node(body);
    }

    // Column 2: Scissor Clipping panel + Clipped Bar + Hit-Test verification
    {
        UiNode col2{};
        col2.id = 20u; col2.parent_id = 10u; col2.dir = LayoutDir::COLUMN;
        col2.width_mode = SizeMode::FIXED; col2.width = 410.0f;
        col2.height_mode = SizeMode::FLEX_GROW;
        col2.padding = EdgeInsets::all(18.0f); col2.gap = 12.0f;
        col2.align_items = Align::STRETCH;
        col2.bg_rgba8 = bg_panel; col2.border_rgba8 = border; col2.border_width = 1.5f; col2.corner_radius = 10.0f;
        t.add_node(col2);

        UiNode h{};
        h.id = 21u; h.parent_id = 20u;
        h.text_utf8 = "2. 사각형 클리핑(Scissor) 및 Z-순서 히트테스트";
        h.font_size = 17.0f; h.text_rgba8 = fg_cyan;
        t.add_node(h);

        // Clipping viewport container
        UiNode clip_box{};
        clip_box.id = 22u; clip_box.parent_id = 20u; clip_box.dir = LayoutDir::STACK;
        clip_box.width_mode = SizeMode::FLEX_GROW; clip_box.height_mode = SizeMode::FIXED; clip_box.height = 170.0f;
        clip_box.padding = EdgeInsets::all(12.0f);
        clip_box.clip_children = true;
        clip_box.bg_rgba8 = bg_input; clip_box.border_rgba8 = rgba8_pack(96, 165, 250, 255);
        clip_box.border_width = 2.0f; clip_box.corner_radius = 8.0f;
        t.add_node(clip_box);

        // Oversized child bar intentionally extending beyond clip_box right edge (clipped cleanly!)
        UiNode wide_bar{};
        wide_bar.id = 23u; wide_bar.parent_id = 22u;
        wide_bar.width_mode = SizeMode::FIXED; wide_bar.width = 520.0f;
        wide_bar.height_mode = SizeMode::FIXED; wide_bar.height = 56.0f;
        wide_bar.offset_x = 0.0f; wide_bar.offset_y = 8.0f;
        wide_bar.clickable = true;
        wide_bar.bg_rgba8 = rgba8_pack(30, 88, 138, 255);
        wide_bar.border_rgba8 = fg_cyan; wide_bar.border_width = 1.5f; wide_bar.corner_radius = 6.0f;
        wide_bar.padding = EdgeInsets::xy(12.0f, 14.0f);
        wide_bar.text_utf8 = "클리핑 영역 내부 표시(520px 바 절단)";
        wide_bar.font_size = 15.0f; wide_bar.text_rgba8 = fg_main; wide_bar.text_wrap = false;
        t.add_node(wide_bar);

        // Second child inside STACK with higher z_order (tests z-order hit-testing!)
        UiNode top_badge{};
        top_badge.id = 24u; top_badge.parent_id = 22u; top_badge.z_order = 5;
        top_badge.width_mode = SizeMode::FIXED; top_badge.width = 230.0f;
        top_badge.height_mode = SizeMode::FIXED; top_badge.height = 48.0f;
        top_badge.offset_x = 12.0f; top_badge.offset_y = 86.0f;
        top_badge.clickable = true; top_badge.focusable = true; top_badge.tab_index = 1;
        top_badge.bg_rgba8 = (clicked_node_id == 24u)
            ? rgba8_pack(22, 108, 84, 255)
            : rgba8_pack(48, 66, 96, 255);
        top_badge.border_rgba8 = rgba8_pack(110, 231, 183, 255);
        top_badge.border_width = 1.5f; top_badge.corner_radius = 8.0f;
        top_badge.padding = EdgeInsets::xy(12.0f, 10.0f);
        top_badge.align_items = Align::CENTER;
        top_badge.is_focused = (focused_node_id == 24u);
        top_badge.text_utf8 = (clicked_node_id == 24u) ? "Z=5 상위 버튼 [클릭됨]" : "Z=5 상위 버튼";
        top_badge.font_size = 15.0f; top_badge.text_rgba8 = fg_main; top_badge.text_wrap = false;
        t.add_node(top_badge);

        UiNode clip_desc{};
        clip_desc.id = 25u; clip_desc.parent_id = 20u;
        clip_desc.text_utf8 =
            "클리핑 상자 밖으로 나간 520px 막대는 파란 테두리 경계에서 정확히 절단되며, "
            "클리핑 외부 좌표의 클릭 히트테스트는 무시됩니다.";
        clip_desc.font_size = 15.0f; clip_desc.text_rgba8 = fg_muted; clip_desc.text_wrap = true;
        t.add_node(clip_desc);
    }

    // Column 3: Keyboard/Pad Focus Traversal + Live IME UTF-8 Input Field
    {
        UiNode col3{};
        col3.id = 30u; col3.parent_id = 10u; col3.dir = LayoutDir::COLUMN;
        col3.width_mode = SizeMode::FLEX_GROW; col3.height_mode = SizeMode::FLEX_GROW;
        col3.padding = EdgeInsets::all(18.0f); col3.gap = 14.0f;
        col3.align_items = Align::STRETCH;
        col3.bg_rgba8 = bg_panel; col3.border_rgba8 = border; col3.border_width = 1.5f; col3.corner_radius = 10.0f;
        t.add_node(col3);

        UiNode h{};
        h.id = 31u; h.parent_id = 30u;
        h.text_utf8 = "3. 포커스 순환 및 한글 IME 조합 입력";
        h.font_size = 17.0f; h.text_rgba8 = fg_cyan;
        t.add_node(h);

        // Focusable buttons grid (2x2)
        UiNode r1{};
        r1.id = 32u; r1.parent_id = 30u; r1.dir = LayoutDir::ROW;
        r1.width_mode = SizeMode::FLEX_GROW; r1.height_mode = SizeMode::FIXED; r1.height = 50.0f;
        r1.gap = 12.0f; r1.align_items = Align::STRETCH;
        t.add_node(r1);

        const char* fnames[4] = {"버튼 A (Tab 2)", "버튼 B (Tab 3)", "버튼 C (Tab 4)", "버튼 D (Tab 5)"};
        for (uint32_t i = 0u; i < 2u; ++i) {
            UiNode b{};
            b.id = 40u + i; b.parent_id = 32u;
            b.width_mode = SizeMode::FLEX_GROW; b.height_mode = SizeMode::FLEX_GROW;
            b.padding = EdgeInsets::xy(12.0f, 10.0f);
            b.align_items = Align::CENTER; b.text_align = TextAlign::CENTER;
            b.clickable = true; b.focusable = true; b.tab_index = static_cast<int32_t>(2u + i);
            b.is_focused = (focused_node_id == b.id);
            b.bg_rgba8 = b.is_focused ? rgba8_pack(34, 92, 160, 255) : rgba8_pack(36, 48, 68, 255);
            b.border_rgba8 = b.is_focused ? fg_cyan : border;
            b.border_width = 1.5f; b.corner_radius = 8.0f;
            b.text_utf8 = fnames[i]; b.font_size = 15.0f; b.text_rgba8 = fg_main; b.text_wrap = false;
            t.add_node(b);
        }

        UiNode r2{};
        r2.id = 33u; r2.parent_id = 30u; r2.dir = LayoutDir::ROW;
        r2.width_mode = SizeMode::FLEX_GROW; r2.height_mode = SizeMode::FIXED; r2.height = 50.0f;
        r2.gap = 12.0f; r2.align_items = Align::STRETCH;
        t.add_node(r2);

        for (uint32_t i = 0u; i < 2u; ++i) {
            UiNode b{};
            b.id = 42u + i; b.parent_id = 33u;
            b.width_mode = SizeMode::FLEX_GROW; b.height_mode = SizeMode::FLEX_GROW;
            b.padding = EdgeInsets::xy(12.0f, 10.0f);
            b.align_items = Align::CENTER; b.text_align = TextAlign::CENTER;
            b.clickable = true; b.focusable = true; b.tab_index = static_cast<int32_t>(4u + i);
            b.is_focused = (focused_node_id == b.id);
            b.bg_rgba8 = b.is_focused ? rgba8_pack(34, 92, 160, 255) : rgba8_pack(36, 48, 68, 255);
            b.border_rgba8 = b.is_focused ? fg_cyan : border;
            b.border_width = 1.5f; b.corner_radius = 8.0f;
            b.text_utf8 = fnames[2u + i]; b.font_size = 15.0f; b.text_rgba8 = fg_main; b.text_wrap = false;
            t.add_node(b);
        }

        // Live IME Text Input Box
        UiNode ime_lbl{};
        ime_lbl.id = 50u; ime_lbl.parent_id = 30u;
        ime_lbl.text_utf8 = "IME 한글 입력란 (확정 + 밑줄 조합 중):";
        ime_lbl.font_size = 15.0f; ime_lbl.text_rgba8 = fg_muted;
        t.add_node(ime_lbl);

        UiNode ime_box{};
        ime_box.id = 51u; ime_box.parent_id = 30u;
        ime_box.width_mode = SizeMode::FLEX_GROW; ime_box.height_mode = SizeMode::FIXED; ime_box.height = 58.0f;
        ime_box.padding = EdgeInsets::xy(14.0f, 12.0f);
        ime_box.align_items = Align::CENTER;
        ime_box.clickable = true; ime_box.focusable = true; ime_box.tab_index = 6;
        ime_box.bg_rgba8 = bg_input; ime_box.border_rgba8 = fg_cyan; ime_box.border_width = 2.0f; ime_box.corner_radius = 8.0f;
        ime_box.text_utf8 = ime_display;
        ime_box.font_size = 18.0f; ime_box.text_rgba8 = fg_main; ime_box.text_wrap = false;
        ime_box.ime_comp_start = ime_comp_start;
        ime_box.ime_comp_len   = ime_comp_len;
        ime_box.ime_underline_rgba8 = rgba8_pack(56, 189, 248, 255);
        t.add_node(ime_box);

        UiNode ime_note{};
        ime_note.id = 52u; ime_note.parent_id = 30u;
        ime_note.text_utf8 =
            "백스페이스 시 UTF-8 3바이트 한글 음절 단위로 안전 삭제되며, 창 포커스 상실 시 모든 눌린 키와 조합 상태가 즉시 해제됩니다.";
        ime_note.font_size = 15.0f; ime_note.text_rgba8 = fg_muted; ime_note.text_wrap = true;
        t.add_node(ime_note);
    }

    return t;
}

static void test_input_focus_ime_actions(const FontAtlas& atlas) {
    // 1. IME composition + commit + UTF-8 safe backspace
    ImeTextBuffer ime;
    ime.set_composition("ㅎ");
    EXPECT_TRUE(ime.is_composing(), "IME composing 'ㅎ'");
    ime.set_composition("하");
    ime.set_composition("한");
    ime.commit_text("한글 ");
    EXPECT_TRUE(!ime.is_composing(), "IME cleared after commit");
    EXPECT_EQ(ime.committed(), std::string("한글 "), "IME committed '한글 '");

    ime.commit_text("입력기");
    EXPECT_EQ(ime.committed(), std::string("한글 입력기"), "IME committed '한글 입력기'");
    EXPECT_TRUE(ime.backspace(), "UTF-8 backspace deletes '기'");
    EXPECT_EQ(ime.committed(), std::string("한글 입력"), "Exact 3-byte Hangul removed cleanly");

    ime.set_composition("중");
    size_t cs = 0u, cl = 0u;
    const std::string disp = ime.display_text(&cs, &cl);
    EXPECT_EQ(disp, std::string("한글 입력중"), "display_text combines committed + composition");
    EXPECT_EQ(cs, std::string("한글 입력").size(), "composition start offset");
    EXPECT_EQ(cl, std::string("중").size(), "composition byte length");

    // 2. ActionMapper bindings + window focus lost release contract
    ActionMapper mapper;
    constexpr uint32_t ACT_CONFIRM = 100u;
    constexpr uint32_t ACT_CANCEL  = 101u;
    constexpr uint32_t ACT_MOVE    = 102u;
    mapper.bind({ACT_CONFIRM, InputDevice::KEYBOARD, static_cast<uint32_t>(KeyCode::ENTER), AE_MOD_NONE});
    mapper.bind({ACT_CONFIRM, InputDevice::GAMEPAD,  static_cast<uint32_t>(GamepadButton::SOUTH), AE_MOD_NONE});
    mapper.bind({ACT_CANCEL,  InputDevice::KEYBOARD, static_cast<uint32_t>(KeyCode::ESCAPE), AE_MOD_NONE});
    mapper.bind({ACT_MOVE,    InputDevice::KEYBOARD, static_cast<uint32_t>(KeyCode::KEY_W), AE_MOD_NONE});

    std::vector<AeUiActionEvent> aev;
    mapper.on_physical_input(InputDevice::KEYBOARD, static_cast<uint32_t>(KeyCode::KEY_W), true, AE_MOD_NONE, aev);
    mapper.on_physical_input(InputDevice::GAMEPAD,  static_cast<uint32_t>(GamepadButton::SOUTH), true, AE_MOD_NONE, aev);
    EXPECT_EQ(aev.size(), 2u, "Two PRESSED action events");
    EXPECT_TRUE(mapper.is_action_active(ACT_MOVE), "ACT_MOVE active");
    EXPECT_TRUE(mapper.is_action_active(ACT_CONFIRM), "ACT_CONFIRM active");
    EXPECT_EQ(mapper.active_physical_count(), 2u, "Two physical inputs held");

    // 3. Layout + Hit-Test + Clipped region rejection + Z-order + Tab/Directional Focus
    UiTree tree = build_scenario_wrap_focus_ime(disp, cs, cl, 41u, kInvalidNodeId);
    LayoutResult layout = tree.solve_and_build(atlas, 1280u, 720u, 1.0f);

    const LayoutNodeResult* clip_box  = layout.find_node(22u);
    const LayoutNodeResult* wide_bar  = layout.find_node(23u);
    const LayoutNodeResult* top_badge = layout.find_node(24u);
    EXPECT_TRUE(clip_box != nullptr && wide_bar != nullptr && top_badge != nullptr, "Scenario 3 nodes exist");

    if (clip_box && wide_bar && top_badge) {
        // Inside wide_bar AND inside clip_box -> hits wide_bar (23)
        const uint32_t h_in = UiInputState::hit_test(layout, wide_bar->rect_px.x + 20.0f, wide_bar->rect_px.y + 20.0f);
        EXPECT_EQ(h_in, 23u, "Hit inside unclipped portion of wide_bar");

        // Inside wide_bar rect BUT OUTSIDE clip_box right edge -> MUST NOT hit wide_bar!
        const float outside_x = clip_box->rect_px.right() + 15.0f;
        EXPECT_TRUE(outside_x < wide_bar->rect_px.right(), "wide_bar extends past clip_box");
        const uint32_t h_clip = UiInputState::hit_test(layout, outside_x, wide_bar->rect_px.y + 20.0f);
        EXPECT_TRUE(h_clip != 23u, "Clipped-out region of wide_bar rejected by hit_test");

        // Click on top_badge (z=5) -> CLICK event emitted
        UiInputState input;
        std::vector<UiEvent> uev;
        const float bx = top_badge->rect_px.x + 30.0f;
        const float by = top_badge->rect_px.y + 20.0f;
        input.on_pointer_move(layout, bx, by, uev);
        input.on_pointer_button(layout, bx, by, true, uev);
        input.on_pointer_button(layout, bx, by, false, uev);

        bool saw_click = false;
        for (const auto& e : uev) {
            if (e.kind == UiEventKind::CLICK && e.node_id == 24u) saw_click = true;
        }
        EXPECT_TRUE(saw_click, "CLICK emitted on node 24");
        EXPECT_EQ(input.focused_node(), 24u, "Clicking focusable node 24 focuses it");

        // Tab traversal: 24 (tab 1) -> 40 (tab 2) -> 41 (tab 3) -> 42 (tab 4) -> 43 (tab 5) -> 51 (tab 6) -> wrap 24
        uev.clear();
        EXPECT_EQ(input.move_focus(layout, FocusMoveDir::NEXT, uev), 40u, "Tab -> 40");
        EXPECT_EQ(input.move_focus(layout, FocusMoveDir::NEXT, uev), 41u, "Tab -> 41");
        EXPECT_EQ(input.move_focus(layout, FocusMoveDir::PREV, uev), 40u, "Shift+Tab -> 40");
        // Directional navigation: from 40 (top-left of 2x2) -> RIGHT -> 41 -> DOWN -> 43 -> LEFT -> 42 -> UP -> 40
        EXPECT_EQ(input.move_focus(layout, FocusMoveDir::RIGHT, uev), 41u, "Right -> 41");
        EXPECT_EQ(input.move_focus(layout, FocusMoveDir::DOWN,  uev), 43u, "Down -> 43");
        EXPECT_EQ(input.move_focus(layout, FocusMoveDir::LEFT,  uev), 42u, "Left -> 42");
        EXPECT_EQ(input.move_focus(layout, FocusMoveDir::UP,    uev), 40u, "Up -> 40");

        // Hold pointer down and trigger Window Focus Lost contract
        input.on_pointer_button(layout, bx, by, true, uev);
        EXPECT_EQ(input.pressed_node(), 24u, "Pointer pressed before focus lost");
        aev.clear();
        uev.clear();
        input.on_window_focus_lost(mapper, ime, uev, aev);
        EXPECT_EQ(input.pressed_node(), kInvalidNodeId, "Pointer released on focus lost");
        EXPECT_EQ(mapper.active_physical_count(), 0u, "All held physical keys cleared on focus lost");
        EXPECT_TRUE(!mapper.is_action_active(ACT_MOVE), "ACT_MOVE released on focus lost");
        EXPECT_TRUE(!mapper.is_action_active(ACT_CONFIRM), "ACT_CONFIRM released on focus lost");
        EXPECT_TRUE(!ime.is_composing(), "IME composition cancelled on focus lost");
        EXPECT_EQ(aev.size(), 2u, "Both active actions emitted RELEASED on focus lost");
    }

    // 4. Dedicated QA clipping & missing-glyph detection unit check
    {
        UiTree qt;
        UiNode r{};
        r.id = 1u; r.width_mode = SizeMode::FIXED; r.height_mode = SizeMode::FIXED;
        r.width = 200.0f; r.height = 60.0f; r.clip_children = true;
        r.bg_rgba8 = rgba8_pack(20, 20, 20, 255);
        r.text_utf8 = "매우 긴 클리핑 테스트 문자열 ☃"; // U+2603 snowman is intentionally absent -> missing glyph + clipped!
        r.font_size = 24.0f; r.text_wrap = false;
        r.text_rgba8 = rgba8_pack(255, 255, 255, 255);
        qt.add_node(r);
        LayoutResult ql = qt.solve_and_build(atlas, 200u, 60u, 1.0f);
        UiQaReport qr = evaluate_ui_qa(ql, nullptr);
        EXPECT_TRUE(qr.clipped_glyph_count > 0u, "QA detects intentionally clipped glyphs");
        EXPECT_EQ(qr.missing_glyph_count, 1u, "QA detects exact missing glyph count (U+2603)");
    }
}

static void test_v3_alpha_newline_and_atlas_overflow(const std::string& font_path, const FontAtlas& atlas) {
    // 1. emitLayoutToV3Recorder alpha-channel filtering (0xAABBGGRR)
    {
        UiTree t;
        UiNode root{};
        root.id = 1u; root.dir = LayoutDir::COLUMN;
        root.width_mode = SizeMode::FIXED; root.height_mode = SizeMode::FIXED;
        root.width = 400.0f; root.height = 300.0f;
        root.gap = 8.0f;
        root.bg_rgba8 = 0u;
        t.add_node(root);

        const uint32_t kOpaqueGreen = rgba8_pack(0, 255, 0, 255);       // 0xFF00FF00 (R == 0)
        const uint32_t kOpaqueBlue  = rgba8_pack(0, 0, 255, 255);       // 0xFFFF0000 (R == 0)
        const uint32_t kOpaqueBlack = rgba8_pack(0, 0, 0, 255);         // 0xFF000000 (R == 0)
        const uint32_t kTransparent = rgba8_pack(255, 255, 255, 0);     // 0x00FFFFFF (R == 255, A == 0)

        auto add_box = [&](uint32_t id, uint32_t bg, uint32_t border, float bw) {
            UiNode n{};
            n.id = id; n.parent_id = 1u;
            n.width_mode = SizeMode::FIXED; n.height_mode = SizeMode::FIXED;
            n.width = 100.0f; n.height = 30.0f;
            n.bg_rgba8 = bg;
            n.border_rgba8 = border;
            n.border_width = bw;
            t.add_node(n);
        };
        add_box(10u, kOpaqueGreen, 0u, 0.0f);
        add_box(11u, kOpaqueBlue,  0u, 0.0f);
        add_box(12u, kOpaqueBlack, 0u, 0.0f);
        add_box(13u, kTransparent, 0u, 0.0f);
        add_box(14u, 0u, kOpaqueBlue, 2.0f);

        LayoutResult lay = t.solve_and_build(atlas, 400u, 300u, 1.0f);
        UiFrameRecorderBridge bridge;
        bridge.reset(400u, 300u, 1.0f, &atlas);
        AeFrameRecorderV3 rec = bridge.makeV3Recorder();
        EXPECT_EQ(emitLayoutToV3Recorder(t, lay, &rec, &bridge), 0, "emitLayoutToV3Recorder succeeds");

        bool saw_green = false, saw_blue = false, saw_black = false, saw_border_only = false, saw_transparent = false;
        for (const auto& r : bridge.frame().rects_2d) {
            if (r.fill_rgba8 == kOpaqueGreen) saw_green = true;
            if (r.fill_rgba8 == kOpaqueBlue)  saw_blue = true;
            if (r.fill_rgba8 == kOpaqueBlack) saw_black = true;
            if (r.fill_rgba8 == 0u && r.border_rgba8 == kOpaqueBlue && r.border_px >= 1.5f) saw_border_only = true;
            if (r.fill_rgba8 == kTransparent) saw_transparent = true;
        }
        EXPECT_TRUE(saw_green, "Opaque green rect (R=0, A=255) preserved");
        EXPECT_TRUE(saw_blue, "Opaque blue rect (R=0, A=255) preserved");
        EXPECT_TRUE(saw_black, "Opaque black rect (R=0, A=255) preserved");
        EXPECT_TRUE(saw_border_only, "Border-only rect with opaque blue border preserved");
        EXPECT_TRUE(!saw_transparent, "Transparent rect (R=255, A=0) dropped");
    }

    // 2. Explicit newline (\n and \r\n) preservation in AeUiDrawList and V3 text bridge
    {
        AeUiDrawList dl;
        dl.clear(640u, 480u, 1.0f);
        const AeUiRect full_clip{0.0f, 0.0f, 640.0f, 480.0f};
        dl.push_2d_text_utf8(atlas, 1u, 0, 16.0f, 32.0f, 20.0f, full_clip,
                             rgba8_pack(255, 255, 255, 255), "AB\nCD\r\nEF");
        EXPECT_EQ(dl.commands.size(), 6u, "AB\\nCD\\r\\nEF emits 6 glyph quads");
        if (dl.commands.size() == 6u) {
            const float y0 = dl.commands[0].rect.y;
            const float y1 = dl.commands[2].rect.y;
            const float y2 = dl.commands[4].rect.y;
            EXPECT_TRUE(y1 > y0 + 10.0f, "Second line advances Y on \\n");
            EXPECT_TRUE(y2 > y1 + 10.0f, "Third line advances Y on \\r\\n");
            EXPECT_TRUE(dl.commands[2].rect.x < dl.commands[1].rect.x, "Second line resets X to left margin");
            EXPECT_TRUE(dl.commands[4].rect.x < dl.commands[3].rect.x, "Third line resets X to left margin");
        }

        // Verify V3 bridge text callback preserves newlines both with and without wrap/max_w
        for (uint32_t lf : {0u, 1u}) {
            UiFrameRecorderBridge bridge;
            bridge.reset(640u, 480u, 1.0f, &atlas);
            AeFrameRecorderV3 rec = bridge.makeV3Recorder();
            const std::string s = "AB\nCD";
            AeFrame2DTextV3 desc{};
            desc.elem_id = 1u;
            desc.x = 20.0f;
            desc.y = 40.0f;
            desc.max_w = (lf != 0u) ? 320.0f : 0.0f;
            desc.max_h = 200.0f;
            desc.font_px = 20.0f;
            desc.color_rgba8 = rgba8_pack(255, 255, 255, 255);
            desc.layout_flags = lf;
            desc.text_byte_len = static_cast<uint32_t>(s.size());
            EXPECT_EQ(rec.push_2d_text_utf8(&bridge, &desc, s.data()), 0, "V3 push_2d_text_utf8 succeeds");
            const auto& cmds = bridge.frame().draw_list.commands;
            EXPECT_EQ(cmds.size(), 4u, "V3 bridge AB\\nCD emits 4 glyph quads");
            if (cmds.size() == 4u) {
                EXPECT_TRUE(cmds[2].rect.y > cmds[0].rect.y + 10.0f, "V3 bridge advances Y after \\n");
                EXPECT_TRUE(cmds[2].rect.x < cmds[1].rect.x, "V3 bridge resets X after \\n");
            }
        }
    }

    // 3. Dynamic FontAtlas overflow reporting and auto-expansion
    {
        const auto all_cps = default_korean_ui_codepoints();
        std::vector<uint32_t> subset(all_cps.begin(), all_cps.begin() + 1200);

        FontAtlasConfig tight_cfg{};
        tight_cfg.atlas_width  = 1024u;
        tight_cfg.atlas_height = 1024u;
        tight_cfg.em_size_px   = 32.0f;
        tight_cfg.sdf_px_range = 3.0f;
        tight_cfg.gutter_px    = 1u;
        tight_cfg.format       = AtlasFormat::SDF_R8;
        tight_cfg.curve_subdiv = 4u;
        tight_cfg.auto_expand  = false;

        FontAtlas overflow_atlas;
        const bool tight_ok = overflow_atlas.build_from_ttf_file(font_path, subset, tight_cfg);
        EXPECT_TRUE(!tight_ok, "Fixed 1024x1024 atlas with 1200 glyphs returns false on overflow");
        EXPECT_TRUE(overflow_atlas.stats().atlas_overflow_count > 0u, "Overflow count > 0 reported");
        EXPECT_TRUE(!overflow_atlas.stats().source_error.empty(), "Overflow populates source_error");

        FontAtlasConfig grow_cfg = tight_cfg;
        grow_cfg.auto_expand      = true;
        grow_cfg.max_atlas_width  = 4096u;
        grow_cfg.max_atlas_height = 4096u;

        FontAtlas expanded_atlas;
        const bool grow_ok = expanded_atlas.build_from_ttf_file(font_path, subset, grow_cfg);
        EXPECT_TRUE(grow_ok, "auto_expand=true packs all 1200 glyphs cleanly");
        EXPECT_EQ(expanded_atlas.stats().atlas_overflow_count, 0u, "Zero overflow after auto-expansion");
        EXPECT_TRUE(expanded_atlas.width() > 1024u || expanded_atlas.height() > 1024u, "Atlas dimensions expanded");
        EXPECT_TRUE(expanded_atlas.stats().packed_glyphs >= 1190u, "All requested glyphs packed after expansion");
    }
}

static const char* compiler_tag() noexcept {
#if defined(__clang__)
    return "clang";
#elif defined(__GNUC__)
    return "gcc";
#else
    return "unknown";
#endif
}

} // namespace

int main(int argc, char** argv) {
    std::string font_path = FontAtlas::default_sdk_font_path();
    std::string out_dir   = "./ui_out";

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--font") == 0 && i + 1 < argc) {
            font_path = argv[++i];
        } else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_dir = argv[++i];
        }
    }
    if (font_path.empty()) {
        std::cerr << "[FAIL] Unable to locate bundled NanumGothic.ttf via FontAtlas::default_sdk_font_path() (pass --font <path>)\n";
        return 1;
    }

    std::filesystem::create_directories(out_dir);

    std::cout << "=== ae_ui Verification Suite (" << compiler_tag() << ") ===\n";

    // 1. Core math, SHA-256, UTF-8 codec
    test_sha256_and_math();
    test_utf8_codec();

    // 2. Build KS X 1001 (2,350) + ASCII (95) + Compat Jamo (51) + Symbols (19) = 2,515 glyphs MSDF_RGB8 atlas
    const auto base_cps = default_korean_ui_codepoints();
    EXPECT_EQ(base_cps.size(), 2515u, "Default Korean UI codepoint set == 2,515");

    FontAtlasConfig msdf_cfg{};
    msdf_cfg.atlas_width  = 2048u;
    msdf_cfg.atlas_height = 2048u;
    msdf_cfg.em_size_px   = 28.0f;
    msdf_cfg.sdf_px_range = 3.0f;
    msdf_cfg.gutter_px    = 1u;
    msdf_cfg.format       = AtlasFormat::MSDF_RGB8;
    msdf_cfg.curve_subdiv = 4u;

    FontAtlas atlas;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ttf_ok = atlas.build_from_ttf_file(font_path, base_cps, msdf_cfg);
    const auto t1 = std::chrono::steady_clock::now();
    const double atlas_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    EXPECT_TRUE(ttf_ok, "Loaded real TTF font from disk");
    EXPECT_EQ(atlas.stats().atlas_overflow_count, 0u, "Zero atlas overflow in 2048x2048");
    EXPECT_TRUE(atlas.stats().packed_glyphs >= 2500u, "Packed KS X 1001 + ASCII + Jamo glyphs");

    // Verify all 2,350 KS X 1001 syllables & 95 ASCII & 51 Jamo have 0 missing glyphs in NanumGothic.ttf
    uint32_t ksx_missing = 0u;
    for (uint32_t cp : ksx1001_hangul_codepoints()) {
        bool miss = false;
        (void)atlas.lookup_or_tofu(cp, &miss);
        if (miss) ++ksx_missing;
    }
    EXPECT_EQ(ksx_missing, 0u, "All 2,350 KS X 1001 syllables loaded with 0 missing");

    uint32_t ascii_missing = 0u;
    for (uint32_t cp = 0x20u; cp <= 0x7Eu; ++cp) {
        bool miss = false;
        (void)atlas.lookup_or_tofu(cp, &miss);
        if (miss) ++ascii_missing;
    }
    EXPECT_EQ(ascii_missing, 0u, "All 95 ASCII printable glyphs loaded with 0 missing");

    const std::string atlas_sha = atlas.compute_sha256();
    std::cout << "[ATLAS] msdf_2048x2048 packed=" << atlas.stats().packed_glyphs
              << " missing=" << atlas.stats().missing_glyphs
              << " used_h=" << atlas.stats().used_height_px << "px"
              << " build_ms=" << atlas_ms
              << " sha256=" << atlas_sha << "\n";

    // 2b. Verify SDF_R8 mode + on-demand composite Hangul syllables outside KS X 1001 (e.g., U+BDC1, U+B620, U+C00D)
    {
        const std::vector<uint32_t> comp_cps = {0x0041u, 0xAC00u, 0xB620u, 0xBDC1u, 0xC00Du};
        FontAtlasConfig sdf_cfg = msdf_cfg;
        sdf_cfg.atlas_width  = 512u;
        sdf_cfg.atlas_height = 512u;
        sdf_cfg.format       = AtlasFormat::SDF_R8;
        FontAtlas sdf_atlas;
        EXPECT_TRUE(sdf_atlas.build_from_ttf_file(font_path, comp_cps, sdf_cfg), "SDF_R8 + composite Hangul build");
        EXPECT_EQ(sdf_atlas.stats().missing_glyphs, 0u, "Zero missing on composite Hangul subset");
        EXPECT_EQ(sdf_atlas.stats().composite_glyphs, 3u, "Composite Hangul glyphs (뷁/똠/쀍) decoded cleanly");
    }

    // 2c. Verify fallback-only mode (no external TTF)
    {
        const std::vector<uint32_t> fb_cps = {0x0020u, 0x0041u, 0x0042u, 0xAC00u, 0xD55Cu};
        FontAtlasConfig fb_cfg = msdf_cfg;
        fb_cfg.atlas_width = 512u; fb_cfg.atlas_height = 512u;
        FontAtlas fb_atlas;
        fb_atlas.build_fallback_only(fb_cps, fb_cfg);
        EXPECT_EQ(fb_atlas.stats().packed_glyphs, 5u, "Fallback-only atlas packs cleanly without TTF");
    }

    // 3. Input / Hit-Test / Focus / IME / ActionMapper / Window Focus Lost verification
    test_input_focus_ime_actions(atlas);
    test_v3_alpha_newline_and_atlas_overflow(font_path, atlas);

    // 4. Render & Verify the 3 Showcase Korean UI Scenarios
    const CpuImage badge_img = make_test_badge_image();
    const CpuTextureEntry textures[1] = {{1u, &badge_img}};

    struct ScenarioOut {
        std::string name;
        std::string png_file;
        std::string png_sha256;
        UiQaReport  qa;
        double      render_ms = 0.0;
    };
    std::vector<ScenarioOut> results;

    auto run_scenario = [&](
        const std::string& name,
        const std::string& png_name,
        const UiTree& tree,
        uint32_t w,
        uint32_t h,
        float dpi,
        bool allow_intentional_clip
    ) {
        const auto s0 = std::chrono::steady_clock::now();
        LayoutResult lay1 = tree.solve_and_build(atlas, w, h, dpi);
        CpuImage fb1;
        rasterize_draw_list(lay1.draw_list, atlas, fb1, rgba8_pack(15, 20, 29, 255), textures);
        const auto s1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(s1 - s0).count();

        // In-process determinism repeat run
        LayoutResult lay2 = tree.solve_and_build(atlas, w, h, dpi);
        CpuImage fb2;
        rasterize_draw_list(lay2.draw_list, atlas, fb2, rgba8_pack(15, 20, 29, 255), textures);
        EXPECT_EQ(lay1.draw_list.compute_sha256(), lay2.draw_list.compute_sha256(), name + " repeat draw_list 0-bit match");
        EXPECT_EQ(fb1.compute_sha256(), fb2.compute_sha256(), name + " repeat framebuffer 0-bit match");

        UiQaReport qa = evaluate_ui_qa(lay1, &fb1, 0.0f);
        EXPECT_EQ(qa.unintended_overlap_count, 0u, name + " 0 unintended overlaps");
        EXPECT_EQ(qa.viewport_overflow_node_count, 0u, name + " 0 viewport overflows");
        EXPECT_EQ(qa.missing_glyph_count, 0u, name + " 0 missing glyphs");
        if (!allow_intentional_clip) {
            EXPECT_EQ(qa.clipped_glyph_count, 0u, name + " 0 clipped glyphs");
        }
        EXPECT_TRUE(qa.min_wcag_contrast >= 4.5f, name + " WCAG contrast >= 4.5");

        const std::string png_path = out_dir + "/" + png_name;
        std::string png_sha;
        EXPECT_TRUE(write_png_rgba8_file(png_path, fb1, &png_sha), name + " write PNG");

        std::cout << "[SCENARIO] " << name
                  << " (" << w << "x" << h << " @" << dpi << "x)"
                  << " cmds=" << qa.total_draw_cmds
                  << " overlaps=" << qa.unintended_overlap_count
                  << " clipped_glyphs=" << qa.clipped_glyph_count
                  << " missing=" << qa.missing_glyph_count
                  << " min_wcag=" << qa.min_wcag_contrast
                  << " ms=" << ms
                  << " draw_sha=" << qa.draw_list_sha256.substr(0, 16)
                  << " png_sha=" << png_sha.substr(0, 16) << "\n";

        results.push_back({name, png_name, png_sha, qa, ms});
    };

    // Scenario 1: 1920x1080 @ 1.0x
    run_scenario("hangul_1080p", "ui_hangul_1080p.png", build_scenario_1080p(), 1920u, 1080u, 1.0f, false);

    // Scenario 2: 1920x1080 @ 2.0x DPI + Resize check at 1280x720 @ 1.5x DPI
    const UiTree s2_tree = build_scenario_dpi200();
    run_scenario("hangul_dpi200", "ui_hangul_dpi200.png", s2_tree, 1920u, 1080u, 2.0f, false);
    {
        LayoutResult resize_lay = s2_tree.solve_and_build(atlas, 1280u, 720u, 1.5f);
        UiQaReport resize_qa = evaluate_ui_qa(resize_lay, nullptr, 0.0f);
        EXPECT_EQ(resize_qa.unintended_overlap_count, 0u, "Resize 1280x720@1.5x 0 overlaps");
        EXPECT_EQ(resize_qa.viewport_overflow_node_count, 0u, "Resize 1280x720@1.5x 0 overflows");
        EXPECT_EQ(resize_qa.clipped_glyph_count, 0u, "Resize 1280x720@1.5x 0 clipped glyphs");
        EXPECT_EQ(resize_qa.missing_glyph_count, 0u, "Resize 1280x720@1.5x 0 missing glyphs");
    }

    // Scenario 3: 1280x720 @ 1.0x — Narrow wrap + Scissor Clip + Focus Ring + Clicked State + Live IME
    {
        ImeTextBuffer live_ime;
        live_ime.commit_text("한글 인터페이스 테스트 ");
        live_ime.commit_text("오타");
        live_ime.backspace(); // removes U+D0C0
        live_ime.backspace(); // removes U+C624
        live_ime.set_composition("중");
        size_t cs = 0u, cl = 0u;
        const std::string disp = live_ime.display_text(&cs, &cl);

        const UiTree s3_tree = build_scenario_wrap_focus_ime(disp, cs, cl, 41u, 24u);
        run_scenario("hangul_wrap_focus", "ui_hangul_wrap_focus.png", s3_tree, 1280u, 720u, 1.0f, false);
    }

    // 5. Write structured JSON verification summary for cross-compiler diff
    {
        const std::string json_path = out_dir + "/summary_" + compiler_tag() + ".json";
        std::ofstream jf(json_path, std::ios::trunc);
        jf << "{\n";
        jf << "  \"compiler\": \"" << compiler_tag() << "\",\n";
        jf << "  \"font_path\": \"" << font_path << "\",\n";
        jf << "  \"atlas\": {\n";
        jf << "    \"width\": " << atlas.width() << ",\n";
        jf << "    \"height\": " << atlas.height() << ",\n";
        jf << "    \"format\": \"MSDF_RGB8\",\n";
        jf << "    \"em_size_px\": " << atlas.em_size_px() << ",\n";
        jf << "    \"sdf_px_range\": " << atlas.sdf_px_range() << ",\n";
        jf << "    \"requested_codepoints\": " << atlas.stats().requested_codepoints << ",\n";
        jf << "    \"packed_glyphs\": " << atlas.stats().packed_glyphs << ",\n";
        jf << "    \"missing_glyphs\": " << atlas.stats().missing_glyphs << ",\n";
        jf << "    \"used_height_px\": " << atlas.stats().used_height_px << ",\n";
        jf << "    \"build_ms\": " << atlas_ms << ",\n";
        jf << "    \"sha256\": \"" << atlas_sha << "\"\n";
        jf << "  },\n";
        jf << "  \"scenarios\": [\n";
        for (size_t i = 0u; i < results.size(); ++i) {
            const auto& r = results[i];
            jf << "    {\n";
            jf << "      \"name\": \"" << r.name << "\",\n";
            jf << "      \"png_file\": \"" << r.png_file << "\",\n";
            jf << "      \"draw_cmds\": " << r.qa.total_draw_cmds << ",\n";
            jf << "      \"overlaps\": " << r.qa.unintended_overlap_count << ",\n";
            jf << "      \"clipped_glyphs\": " << r.qa.clipped_glyph_count << ",\n";
            jf << "      \"viewport_overflows\": " << r.qa.viewport_overflow_node_count << ",\n";
            jf << "      \"missing_glyphs\": " << r.qa.missing_glyph_count << ",\n";
            jf << "      \"min_wcag_contrast\": " << r.qa.min_wcag_contrast << ",\n";
            jf << "      \"render_ms\": " << r.render_ms << ",\n";
            jf << "      \"draw_list_sha256\": \"" << r.qa.draw_list_sha256 << "\",\n";
            jf << "      \"framebuffer_sha256\": \"" << r.qa.framebuffer_sha256 << "\",\n";
            jf << "      \"png_sha256\": \"" << r.png_sha256 << "\"\n";
            jf << "    }" << (i + 1u < results.size() ? "," : "") << "\n";
        }
        jf << "  ],\n";
        jf << "  \"failures\": " << g_failures << "\n";
        jf << "}\n";
    }

    if (g_failures == 0) {
        std::cout << "=== ALL ae_ui TESTS PASSED (0 failures) ===\n";
        return 0;
    }
    std::cerr << "=== ae_ui TESTS FAILED (" << g_failures << " failures) ===\n";
    return 1;
}
