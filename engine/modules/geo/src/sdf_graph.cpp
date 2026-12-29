#include "ae/geo/sdf_graph.hpp"
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <variant>

namespace ae::geo {

namespace {

// Minimal deterministic JSON parser for declarative recipes
struct JVal;
using JObj = std::map<std::string, JVal>;
using JArr = std::vector<JVal>;
struct JVal {
    std::variant<std::nullptr_t, bool, double, std::string, JArr, JObj> v = nullptr;
    bool isObj() const { return std::holds_alternative<JObj>(v); }
    bool isArr() const { return std::holds_alternative<JArr>(v); }
    bool isStr() const { return std::holds_alternative<std::string>(v); }
    bool isNum() const { return std::holds_alternative<double>(v); }
    bool isBool() const { return std::holds_alternative<bool>(v); }
    const JObj& obj() const { return std::get<JObj>(v); }
    const JArr& arr() const { return std::get<JArr>(v); }
    std::string str(const std::string& def = "") const { return isStr() ? std::get<std::string>(v) : def; }
    double num(double def = 0.0) const { return isNum() ? std::get<double>(v) : def; }
    float flt(float def = 0.0f) const { return isNum() ? static_cast<float>(std::get<double>(v)) : def; }
    int integer(int def = 0) const { return isNum() ? static_cast<int>(std::llround(std::get<double>(v))) : def; }
    bool boolean(bool def = false) const { return isBool() ? std::get<bool>(v) : def; }
    bool has(const std::string& k) const { return isObj() && obj().count(k) > 0; }
    const JVal& at(const std::string& k) const { return obj().at(k); }
};

struct JParser {
    const std::string& s;
    size_t i = 0;
    bool failed = false;
    std::string error;

    void setError(const std::string& msg) {
        if (!failed) {
            failed = true;
            error = msg + " (at byte " + std::to_string(i) + ")";
        }
    }

    void ws() {
        while (i < s.size()) {
            if (std::isspace(static_cast<unsigned char>(s[i]))) { ++i; continue; }
            if (i + 1 < s.size() && s[i] == '/' && s[i+1] == '/') {
                while (i < s.size() && s[i] != '\n') ++i;
                continue;
            }
            break;
        }
    }

    JVal parse() {
        ws();
        if (failed) return {};
        if (i >= s.size()) { setError("Unexpected end of JSON input"); return {}; }
        char c = s[i];
        if (c == '{') return parseObj();
        if (c == '[') return parseArr();
        if (c == '"') return parseStr();
        if (c == 't' && s.compare(i, 4, "true") == 0) { i += 4; return {true}; }
        if (c == 'f' && s.compare(i, 5, "false") == 0) { i += 5; return {false}; }
        if (c == 'n' && s.compare(i, 4, "null") == 0) { i += 4; return {nullptr}; }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return parseNum();
        setError(std::string("Unexpected JSON token starting with '") + c + "'");
        return {};
    }

    JVal parseStr() {
        if (i >= s.size() || s[i] != '"') { setError("Expected '\"'"); return {}; }
        ++i;
        std::string out;
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) {
                ++i;
                char e = s[i++];
                if (e == 'n') out.push_back('\n');
                else if (e == 't') out.push_back('\t');
                else out.push_back(e);
            } else {
                out.push_back(s[i++]);
            }
        }
        if (i >= s.size() || s[i] != '"') { setError("Unterminated JSON string"); return {}; }
        ++i;
        return {out};
    }

    JVal parseNum() {
        size_t st = i;
        if (i < s.size() && s[i] == '-') ++i;
        while (i < s.size() && (std::isdigit(static_cast<unsigned char>(s[i])) ||
               s[i] == '.' || s[i] == 'e' || s[i] == 'E' || s[i] == '+' || s[i] == '-')) {
            ++i;
        }
        if (i == st) { setError("Empty JSON number"); return {}; }
        double val = 0.0;
#if defined(__cpp_lib_to_chars) && (__cpp_lib_to_chars >= 201611L)
        const char* first = s.data() + st;
        const char* last  = s.data() + i;
        auto fc = std::from_chars(first, last, val);
        if (fc.ec != std::errc{} || fc.ptr != last || !std::isfinite(val)) {
            setError("Malformed JSON number: '" + s.substr(st, i - st) + "'");
            return {};
        }
#else
        std::string tok = s.substr(st, i - st);
        errno = 0;
        char* endPtr = nullptr;
        val = std::strtod(tok.c_str(), &endPtr);
        if (errno != 0 || endPtr != tok.c_str() + tok.size() || !std::isfinite(val)) {
            setError("Malformed JSON number: '" + tok + "'");
            return {};
        }
#endif
        return {val};
    }

    JVal parseArr() {
        ++i;
        JArr a;
        ws();
        if (i < s.size() && s[i] == ']') { ++i; return {a}; }
        while (i < s.size() && !failed) {
            a.push_back(parse());
            ws();
            if (failed) return {};
            if (i < s.size() && s[i] == ',') { ++i; continue; }
            if (i < s.size() && s[i] == ']') { ++i; return {a}; }
            setError("Expected ',' or ']' in JSON array");
            return {};
        }
        setError("Unterminated JSON array");
        return {};
    }

    JVal parseObj() {
        ++i;
        JObj o;
        ws();
        if (i < s.size() && s[i] == '}') { ++i; return {o}; }
        while (i < s.size() && !failed) {
            ws();
            std::string k = parseStr().str();
            if (failed) return {};
            ws();
            if (i >= s.size() || s[i] != ':') { setError("Expected ':' after object key '" + k + "'"); return {}; }
            ++i;
            o[k] = parse();
            if (failed) return {};
            ws();
            if (i < s.size() && s[i] == ',') { ++i; continue; }
            if (i < s.size() && s[i] == '}') { ++i; return {o}; }
            setError("Expected ',' or '}' in JSON object");
            return {};
        }
        setError("Unterminated JSON object");
        return {};
    }
};

Vec3 parseVec3(const JVal& v, const Vec3& def = {0, 0, 0}) {
    if (!v.isArr() || v.arr().size() < 3) return def;
    return {v.arr()[0].flt(), v.arr()[1].flt(), v.arr()[2].flt()};
}

bool parsePrimType(const std::string& s, PrimType& out, std::string& err) {
    if (s == "capsule") { out = PrimType::Capsule; return true; }
    if (s == "ellipsoid") { out = PrimType::Ellipsoid; return true; }
    if (s == "bevel_box") { out = PrimType::BevelBox; return true; }
    if (s == "lathe") { out = PrimType::Lathe; return true; }
    if (s == "quad_sweep" || s == "bezier_sweep") { out = PrimType::QuadraticSweep; return true; }
    if (s == "lofted_rhombus" || s == "tapered_prism") { out = PrimType::LoftedRhombus; return true; }
    if (s == "torus") { out = PrimType::Torus; return true; }
    if (s == "hex_prism") { out = PrimType::HexPrism; return true; }
    if (s == "cone") { out = PrimType::Cone; return true; }
    err = "Unknown SDF primitive type: '" + s + "'";
    return false;
}

bool parseCsgOp(const std::string& s, CsgOp& out, std::string& err) {
    if (s == "union") { out = CsgOp::Union; return true; }
    if (s == "s_union" || s == "smooth_union") { out = CsgOp::SmoothUnion; return true; }
    if (s == "sub" || s == "subtract") { out = CsgOp::Subtract; return true; }
    if (s == "s_sub" || s == "smooth_subtract") { out = CsgOp::SmoothSubtract; return true; }
    if (s == "intersect") { out = CsgOp::Intersect; return true; }
    if (s == "s_intersect" || s == "smooth_intersect") { out = CsgOp::SmoothIntersect; return true; }
    err = "Unknown SDF CSG op: '" + s + "'";
    return false;
}

bool parseRigKind(const std::string& s, RigKind& out, std::string& err) {
    if (s == "standard" || s == "biped_standard" || s == "humanoid_standard") { out = RigKind::BipedStandard; return true; }
    if (s == "heavy" || s == "biped_heavy" || s == "humanoid_heavy") { out = RigKind::BipedHeavy; return true; }
    if (s == "quadruped") { out = RigKind::Quadruped; return true; }
    if (s == "prop" || s == "static" || s == "static_mesh" || s == "static_prop") { out = RigKind::StaticMesh; return true; }
    err = "Unknown recipe rig kind: '" + s + "'";
    return false;
}

bool parseNode(const JVal& j, SdfNode& out, std::string& err) {
    if (!j.isObj()) { err = "SDF node entry must be a JSON object"; return false; }
    SdfNode n;
    if (j.has("t")) {
        if (!j.at("t").isStr() || !parsePrimType(j.at("t").str(), n.type, err)) return false;
    } else if (j.has("type")) {
        if (!j.at("type").isStr() || !parsePrimType(j.at("type").str(), n.type, err)) return false;
    }
    if (j.has("op")) {
        if (!j.at("op").isStr() || !parseCsgOp(j.at("op").str(), n.op, err)) return false;
    }
    if (j.has("k")) n.smoothK = j.at("k").flt(0.02f);
    if (j.has("mx")) n.mirrorX = j.at("mx").boolean(false);
    if (j.has("mat")) n.materialId = static_cast<uint8_t>(j.at("mat").integer(0));
    if (j.has("reg")) n.regionTag = static_cast<uint8_t>(j.at("reg").integer(0));
    if (j.has("a")) n.a = parseVec3(j.at("a"));
    if (j.has("b")) n.b = parseVec3(j.at("b"));
    if (j.has("c")) n.c = parseVec3(j.at("c"));
    if (j.has("rot")) n.eulerDeg = parseVec3(j.at("rot"));
    if (j.has("r0")) n.r0 = j.at("r0").flt(0.05f);
    if (j.has("r1")) n.r1 = j.at("r1").flt(n.r0);
    if (j.has("r2")) n.r2 = j.at("r2").flt(0.0f);
    if (j.has("ring_freq")) n.ringFreq = j.at("ring_freq").flt(0.0f);
    if (j.has("prof") && j.at("prof").isArr()) {
        for (const auto& pt : j.at("prof").arr()) {
            if (pt.isArr() && pt.arr().size() >= 2) {
                n.latheProfile.push_back({pt.arr()[0].flt(), pt.arr()[1].flt()});
            }
        }
    }
    if (j.has("n_amp")) n.noiseAmp = j.at("n_amp").flt(0.0f);
    if (j.has("n_freq")) n.noiseFreq = j.at("n_freq").flt(8.0f);
    if (j.has("n_type")) n.noiseType = static_cast<uint8_t>(j.at("n_type").integer(0));
    if (j.has("n_seed")) n.noiseSeed = static_cast<uint32_t>(j.at("n_seed").integer(1337));
    out = std::move(n);
    return true;
}

// ---------------------------------------------------------------------------
// Exact Primitive SDF Evaluators
// ---------------------------------------------------------------------------
inline float sdCapsuleTapered(const Vec3& p, const Vec3& a, const Vec3& b, float r0, float r1) {
    Vec3 pa = p - a, ba = b - a;
    float baSq = dot(ba, ba);
    float h = (baSq > 1e-10f) ? clamp01(dot(pa, ba) / baSq) : 0.0f;
    float r = r0 + (r1 - r0) * h;
    return length(pa - ba * h) - r;
}

inline float sdEllipsoid(const Vec3& p, const Vec3& r) {
    Vec3 rad{std::max(r.x, 1e-4f), std::max(r.y, 1e-4f), std::max(r.z, 1e-4f)};
    Vec3 pr{p.x / rad.x, p.y / rad.y, p.z / rad.z};
    Vec3 pr2{p.x / (rad.x * rad.x), p.y / (rad.y * rad.y), p.z / (rad.z * rad.z)};
    float k0 = length(pr);
    float k1 = length(pr2);
    if (k1 < 1e-9f) return -std::min({rad.x, rad.y, rad.z});
    return k0 * (k0 - 1.0f) / k1;
}

inline float sdBevelBox(const Vec3& p, const Vec3& halfExt, float bevel) {
    Vec3 b{std::max(halfExt.x - bevel, 1e-4f), std::max(halfExt.y - bevel, 1e-4f), std::max(halfExt.z - bevel, 1e-4f)};
    Vec3 q = vabs(p) - b;
    Vec3 qpos{std::max(q.x, 0.0f), std::max(q.y, 0.0f), std::max(q.z, 0.0f)};
    return length(qpos) + std::min(std::max({q.x, q.y, q.z}), 0.0f) - bevel;
}

inline float sdTorus(const Vec3& p, float majorR, float minorR) {
    float qx = std::sqrt(p.x * p.x + p.z * p.z) - majorR;
    return std::sqrt(qx * qx + p.y * p.y) - minorR;
}

inline float sdHexPrism(const Vec3& p, float radius, float halfH, float bevel) {
    const float kx = -0.866025404f;
    const float ky =  0.5f;
    const float kz =  0.577350269f;
    float px = std::fabs(p.x);
    float pz = std::fabs(p.z);
    float py = std::fabs(p.y);
    float m = 2.0f * std::min(kx * px + ky * pz, 0.0f);
    px -= m * kx;
    pz -= m * ky;
    float rEff = std::max(radius - bevel, 1e-4f);
    float hEff = std::max(halfH - bevel, 1e-4f);
    float dx = px - clampf(px, -kz * rEff, kz * rEff);
    float dz = pz - rEff;
    float dHex = std::sqrt(dx * dx + dz * dz) * ((dz < 0.0f) ? -1.0f : 1.0f);
    float dY = py - hEff;
    float outD = std::sqrt(std::max(dHex, 0.0f) * std::max(dHex, 0.0f) + std::max(dY, 0.0f) * std::max(dY, 0.0f));
    return std::min(std::max(dHex, dY), 0.0f) + outD - bevel;
}

inline float sdCone(const Vec3& p, float rBottom, float rTop, float halfH) {
    float r = std::sqrt(p.x * p.x + p.z * p.z);
    float y = p.y;
    Vec2 k1{rTop, halfH};
    Vec2 k2{rTop - rBottom, 2.0f * halfH};
    Vec2 ca{r - std::min(r, (y < 0.0f) ? rBottom : rTop), std::fabs(y) - halfH};
    float k2Sq = k2.x * k2.x + k2.y * k2.y;
    float t = clamp01(((k1.x - r) * k2.x + (k1.y - y) * k2.y) / std::max(k2Sq, 1e-8f));
    Vec2 cb{r - k1.x + k2.x * t, y - k1.y + k2.y * t};
    float s = (cb.x < 0.0f && ca.y < 0.0f) ? -1.0f : 1.0f;
    float d2 = std::min(ca.x * ca.x + ca.y * ca.y, cb.x * cb.x + cb.y * cb.y);
    return s * std::sqrt(d2);
}

// Surface of revolution: exact piecewise linear frustum / lathe SDF
inline float sdLathe(const Vec3& p, const std::vector<Vec2>& prof, float bevel) {
    if (prof.size() < 2) return 1e6f;
    float rad = std::sqrt(p.x * p.x + p.z * p.z);
    float y = p.y;
    float minDist2 = 1e20f;
    bool inside = false;
    float yLo = prof.front().x, yHi = prof.back().x;

    for (size_t i = 0; i + 1 < prof.size(); ++i) {
        float y0 = prof[i].x, r0 = prof[i].y;
        float y1 = prof[i+1].x, r1 = prof[i+1].y;
        float dy = y1 - y0, dr = r1 - r0;
        float len2 = dy * dy + dr * dr;
        float t = (len2 > 1e-10f) ? clamp01(((y - y0) * dy + (rad - r0) * dr) / len2) : 0.0f;
        float cy = y0 + dy * t;
        float cr = r0 + dr * t;
        float d2 = (y - cy) * (y - cy) + (rad - cr) * (rad - cr);
        if (d2 < minDist2) minDist2 = d2;
        if (y >= std::min(y0, y1) && y <= std::max(y0, y1) && std::fabs(dy) > 1e-6f) {
            float u = (y - y0) / dy;
            float rAtY = r0 + dr * u;
            if (rad <= rAtY) inside = true;
        }
    }
    // Check end-cap disks at yLo and yHi
    if (rad <= prof.front().y) {
        float d2 = (y - yLo) * (y - yLo);
        if (d2 < minDist2) minDist2 = d2;
    }
    if (rad <= prof.back().y) {
        float d2 = (y - yHi) * (y - yHi);
        if (d2 < minDist2) minDist2 = d2;
    }
    float d = std::sqrt(minDist2);
    return (inside ? -d : d) - bevel;
}

// Quadratic Bezier tapered swept tube (piecewise 12-segment exact tapered capsule).
// Pure smooth sweep when ridgeAmp == 0 or ringFreq == 0; optional parameterized ring modulation otherwise.
inline float sdQuadraticSweep(const Vec3& p, const Vec3& p0, const Vec3& p1, const Vec3& p2,
                              float r0, float r1, float ridgeAmp, float ringFreq) {
    constexpr int kSegs = 12;
    float best = 1e6f;
    Vec3 prev = p0;
    float prevR = r0;
    for (int s = 1; s <= kSegs; ++s) {
        float t = static_cast<float>(s) / static_cast<float>(kSegs);
        float it = 1.0f - t;
        Vec3 cur = p0 * (it * it) + p1 * (2.0f * it * t) + p2 * (t * t);
        float curR = r0 * it + r1 * t;
        float d = sdCapsuleTapered(p, prev, cur, prevR, curR);
        if (d < best) best = d;
        prev = cur;
        prevR = curR;
    }
    if (ridgeAmp > 1e-5f && ringFreq > 1e-5f) {
        float ring = detSin(length(p - p0) * ringFreq) * ridgeAmp;
        best += ring;
    }
    return best;
}

// Pure geometric tapered double-symmetric rhombic prism along +Y in local space:
// Length = spanLen, base half-width = halfW, base half-depth = halfT, taper start fraction = tipFrac.
inline float sdLoftedRhombus(const Vec3& p, float spanLen, float halfW, float halfT, float tipFrac) {
    float y = p.y;
    float len = std::max(spanLen, 1e-4f);
    float u = clamp01(y / len);
    float tipStart = clampf(tipFrac > 0.0f ? tipFrac : 1.0f, 0.01f, 1.0f);
    float widthScale = 1.0f;
    if (tipStart < 1.0f && u > tipStart) {
        float tu = (u - tipStart) / std::max(1.0f - tipStart, 1e-4f);
        widthScale = std::max(0.02f, 1.0f - tu * tu * 0.98f);
    }
    float w = std::max(halfW * widthScale, 1e-4f);
    float t = std::max(halfT * widthScale, 1e-4f);

    // Pure rhombic cross-section: |x|/w + |z|/t <= 1
    float ax = std::fabs(p.x);
    float az = std::fabs(p.z);
    float invNorm = 1.0f / detSqrt(1.0f / (w * w) + 1.0f / (t * t));
    float dCross = (ax / w + az / t - 1.0f) * invNorm;

    float dY = std::max(-y, y - len);
    float outD = detSqrt(std::max(dCross, 0.0f) * std::max(dCross, 0.0f) + std::max(dY, 0.0f) * std::max(dY, 0.0f));
    return std::min(std::max(dCross, dY), 0.0f) + outD;
}

inline float evalPrimitive(const SdfNode& n, const Vec3& worldP) {
    Vec3 p = worldP;
    if (n.mirrorX) p.x = std::fabs(p.x);

    float d = 1e6f;
    switch (n.type) {
        case PrimType::Capsule:
            d = sdCapsuleTapered(p, n.a, n.b, n.r0, n.r1);
            break;
        case PrimType::Ellipsoid: {
            Vec3 lp = n.invRot.rotate(p - n.a);
            d = sdEllipsoid(lp, n.b);
            break;
        }
        case PrimType::BevelBox: {
            Vec3 lp = n.invRot.rotate(p - n.a);
            d = sdBevelBox(lp, n.b, n.r0);
            break;
        }
        case PrimType::Lathe: {
            Vec3 lp = n.invRot.rotate(p - n.a);
            d = sdLathe(lp, n.latheProfile, n.r0);
            break;
        }
        case PrimType::QuadraticSweep:
            d = sdQuadraticSweep(p, n.a, n.b, n.c, n.r0, n.r1, n.r2, n.ringFreq);
            break;
        case PrimType::LoftedRhombus: {
            Vec3 lp = n.invRot.rotate(p - n.a);
            d = sdLoftedRhombus(lp, n.b.y, n.r0, n.r1, n.r2);
            break;
        }
        case PrimType::Torus: {
            Vec3 lp = n.invRot.rotate(p - n.a);
            d = sdTorus(lp, n.r0, n.r1);
            break;
        }
        case PrimType::HexPrism: {
            Vec3 lp = n.invRot.rotate(p - n.a);
            d = sdHexPrism(lp, n.r0, n.r1, n.r2);
            break;
        }
        case PrimType::Cone: {
            Vec3 lp = n.invRot.rotate(p - n.a);
            d = sdCone(lp, n.r0, n.r1, n.b.y);
            break;
        }
    }

    if (n.noiseAmp > 1e-6f && std::fabs(d) < n.noiseAmp * 4.0f + 0.04f) {
        Vec3 np = p * n.noiseFreq;
        float disp = 0.0f;
        if (n.noiseType == 1) {
            disp = fbm3D(np, 3, n.noiseSeed);
        } else if (n.noiseType == 2) {
            WorleyResult w = worley3D(np, n.noiseSeed);
            disp = (w.f1 - 0.55f);
        } else if (n.noiseType == 3) {
            WorleyResult w = worley3D(np, n.noiseSeed);
            float crack = 1.0f - smoothstep(0.02f, 0.14f, w.edgeDist());
            disp = crack;
        }
        d += disp * n.noiseAmp;
    }
    return d;
}

inline void computeNodeBound(SdfNode& n) {
    Quat q = Quat::fromEulerXYZDeg(n.eulerDeg.x, n.eulerDeg.y, n.eulerDeg.z);
    n.invRot = q.conjugate();
    AABB b;
    float pad = n.noiseAmp * 2.0f + n.smoothK + 0.02f;
    switch (n.type) {
        case PrimType::Capsule: {
            float r = std::max(n.r0, n.r1) + pad;
            b.expand(n.a - Vec3{r, r, r}); b.expand(n.a + Vec3{r, r, r});
            b.expand(n.b - Vec3{r, r, r}); b.expand(n.b + Vec3{r, r, r});
            break;
        }
        case PrimType::Ellipsoid:
        case PrimType::BevelBox: {
            float ext = length(n.b) + n.r0 + pad;
            b.expand(n.a - Vec3{ext, ext, ext});
            b.expand(n.a + Vec3{ext, ext, ext});
            break;
        }
        case PrimType::Lathe: {
            float maxR = 0.01f, yMin = 1e9f, yMax = -1e9f;
            for (const auto& pt : n.latheProfile) {
                yMin = std::min(yMin, pt.x); yMax = std::max(yMax, pt.x);
                maxR = std::max(maxR, pt.y);
            }
            float ext = std::sqrt(maxR * maxR + std::max(std::fabs(yMin), std::fabs(yMax)) * std::max(std::fabs(yMin), std::fabs(yMax))) + n.r0 + pad;
            b.expand(n.a - Vec3{ext, ext, ext});
            b.expand(n.a + Vec3{ext, ext, ext});
            break;
        }
        case PrimType::QuadraticSweep: {
            float r = std::max(n.r0, n.r1) + n.r2 + pad;
            b.expand(n.a - Vec3{r, r, r}); b.expand(n.a + Vec3{r, r, r});
            b.expand(n.b - Vec3{r, r, r}); b.expand(n.b + Vec3{r, r, r});
            b.expand(n.c - Vec3{r, r, r}); b.expand(n.c + Vec3{r, r, r});
            break;
        }
        case PrimType::LoftedRhombus: {
            float ext = n.b.y + n.r0 + n.r1 + pad;
            b.expand(n.a - Vec3{ext, ext, ext});
            b.expand(n.a + Vec3{ext, ext, ext});
            break;
        }
        case PrimType::Torus: {
            float ext = n.r0 + n.r1 + pad;
            b.expand(n.a - Vec3{ext, ext, ext});
            b.expand(n.a + Vec3{ext, ext, ext});
            break;
        }
        case PrimType::HexPrism:
        case PrimType::Cone: {
            float ext = std::max({n.r0, n.r1, n.b.y}) * 1.5f + pad;
            b.expand(n.a - Vec3{ext, ext, ext});
            b.expand(n.a + Vec3{ext, ext, ext});
            break;
        }
    }
    if (n.mirrorX) {
        AABB mir = b;
        b.expand(Vec3{-mir.hi.x, mir.lo.y, mir.lo.z});
        b.expand(Vec3{-mir.lo.x, mir.hi.y, mir.hi.z});
    }
    n.bound = b;
}

} // namespace

void SdfRecipe::finalize() {
    for (auto& n : bodyNodes) computeNodeBound(n);
    for (auto& n : attachment.nodes) computeNodeBound(n);
}

AABB SdfRecipe::computeWorldBounds(const std::vector<SdfNode>& nodes, float pad) const {
    AABB box;
    for (const auto& n : nodes) {
        if (n.op == CsgOp::Subtract || n.op == CsgOp::SmoothSubtract) continue;
        box.expand(n.bound);
    }
    box.lo -= Vec3{pad, pad, pad};
    box.hi += Vec3{pad, pad, pad};
    return box;
}

bool loadRecipeJson(const std::string& path, SdfRecipe& outRecipe, std::string& outError) {
    std::ifstream in(path);
    if (!in) { outError = "Failed to open recipe: " + path; return false; }
    std::ostringstream ss;
    ss << in.rdbuf();
    std::string text = ss.str();

    outRecipe = SdfRecipe{};
    outRecipe.sourceJsonBytes = text.size();

    JParser parser{text};
    JVal root = parser.parse();
    if (parser.failed) { outError = parser.error; return false; }
    if (!root.isObj()) { outError = "Recipe JSON root is not an object"; return false; }

    if (root.has("name")) outRecipe.name = root.at("name").str("unnamed");
    if (root.has("kind")) {
        if (!root.at("kind").isStr() || !parseRigKind(root.at("kind").str(), outRecipe.kind, outError)) {
            if (outError.empty()) outError = "Recipe 'kind' field must be a string";
            return false;
        }
    }
    if (root.has("height")) outRecipe.heightM = root.at("height").flt(1.80f);
    if (root.has("grid")) outRecipe.gridRes = root.at("grid").integer(128);
    if (root.has("lod0")) outRecipe.targetTrisLod0 = static_cast<uint32_t>(root.at("lod0").integer(16000));
    if (root.has("lod1")) outRecipe.targetTrisLod1 = static_cast<uint32_t>(root.at("lod1").integer(7500));
    if (root.has("lod2")) outRecipe.targetTrisLod2 = static_cast<uint32_t>(root.at("lod2").integer(3400));
    if (root.has("pbr_res")) outRecipe.pbrResolution = root.at("pbr_res").integer(2048);
    if (root.has("arm_drop")) outRecipe.armDropDeg = root.at("arm_drop").flt(32.0f);
    if (root.has("seed")) outRecipe.recipeSeed = static_cast<uint32_t>(root.at("seed").integer(42));

    if (root.has("nodes") && root.at("nodes").isArr()) {
        for (const auto& jn : root.at("nodes").arr()) {
            SdfNode node;
            if (!parseNode(jn, node, outError)) return false;
            outRecipe.bodyNodes.push_back(std::move(node));
        }
    }
    if (root.has("attachment") && root.at("attachment").isObj()) {
        const auto& aj = root.at("attachment");
        outRecipe.attachment.enabled = true;
        if (aj.has("len")) outRecipe.attachment.lengthM = aj.at("len").flt(1.25f);
        if (aj.has("grip_y")) outRecipe.attachment.gripOffsetY = aj.at("grip_y").flt(0.14f);
        if (aj.has("sock_pos")) outRecipe.attachment.socketOffset = parseVec3(aj.at("sock_pos"));
        if (aj.has("sock_rot")) outRecipe.attachment.socketEulerDeg = parseVec3(aj.at("sock_rot"));
        if (aj.has("grid")) outRecipe.attachment.gridRes = aj.at("grid").integer(84);
        if (aj.has("tris")) outRecipe.attachment.targetTris = static_cast<uint32_t>(aj.at("tris").integer(2600));
        if (aj.has("nodes") && aj.at("nodes").isArr()) {
            for (const auto& an : aj.at("nodes").arr()) {
                SdfNode node;
                if (!parseNode(an, node, outError)) return false;
                outRecipe.attachment.nodes.push_back(std::move(node));
            }
        }
    }

    outRecipe.finalize();
    if (outRecipe.bodyNodes.empty()) {
        outError = "Recipe contains zero body nodes";
        return false;
    }
    return true;
}

SdfSample evalSdfGraph(const std::vector<SdfNode>& nodes, const Vec3& p) {
    SdfSample acc{1e6f, 0, 0};
    for (size_t i = 0; i < nodes.size(); ++i) {
        const SdfNode& n = nodes[i];
        float d = evalPrimitive(n, p);
        if (i == 0) {
            acc = {d, n.materialId, n.regionTag};
            continue;
        }
        switch (n.op) {
            case CsgOp::Union:
                if (d < acc.dist) {
                    acc.dist = d;
                    acc.materialId = n.materialId;
                    acc.regionTag = n.regionTag;
                }
                break;
            case CsgOp::SmoothUnion: {
                float k = std::max(n.smoothK, 1e-5f);
                float h = clamp01(0.5f + 0.5f * (d - acc.dist) / k);
                float nd = d * (1.0f - h) + acc.dist * h - k * h * (1.0f - h);
                if (d < acc.dist) {
                    acc.materialId = n.materialId;
                    acc.regionTag = n.regionTag;
                }
                acc.dist = nd;
                break;
            }
            case CsgOp::Subtract: {
                float nd = std::max(acc.dist, -d);
                if (-d > acc.dist && n.materialId != 255) {
                    acc.materialId = n.materialId;
                }
                acc.dist = nd;
                break;
            }
            case CsgOp::SmoothSubtract: {
                float k = std::max(n.smoothK, 1e-5f);
                float h = clamp01(0.5f - 0.5f * (acc.dist + d) / k);
                float nd = acc.dist * (1.0f - h) + (-d) * h + k * h * (1.0f - h);
                if (-d > acc.dist && n.materialId != 255) {
                    acc.materialId = n.materialId;
                }
                acc.dist = nd;
                break;
            }
            case CsgOp::Intersect: {
                float nd = std::max(acc.dist, d);
                if (d > acc.dist) {
                    acc.materialId = n.materialId;
                    acc.regionTag = n.regionTag;
                }
                acc.dist = nd;
                break;
            }
            case CsgOp::SmoothIntersect: {
                float k = std::max(n.smoothK, 1e-5f);
                float h = clamp01(0.5f - 0.5f * (d - acc.dist) / k);
                float nd = d * (1.0f - h) + acc.dist * h + k * h * (1.0f - h);
                if (d > acc.dist) {
                    acc.materialId = n.materialId;
                    acc.regionTag = n.regionTag;
                }
                acc.dist = nd;
                break;
            }
        }
    }
    return acc;
}

Vec3 evalSdfNormal(const std::vector<SdfNode>& nodes, const Vec3& p, float eps) {
    // Tetrahedron finite difference (4 evaluations instead of 6, symmetric and exact)
    float d0 = evalSdfGraph(nodes, {p.x + eps, p.y - eps, p.z - eps}).dist;
    float d1 = evalSdfGraph(nodes, {p.x - eps, p.y - eps, p.z + eps}).dist;
    float d2 = evalSdfGraph(nodes, {p.x - eps, p.y + eps, p.z - eps}).dist;
    float d3 = evalSdfGraph(nodes, {p.x + eps, p.y + eps, p.z + eps}).dist;
    return normalize({
        d0 - d1 - d2 + d3,
       -d0 - d1 + d2 + d3,
       -d0 + d1 - d2 + d3
    });
}

} // namespace ae::geo
