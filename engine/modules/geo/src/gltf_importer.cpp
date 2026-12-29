#include "ae/geo/gltf_importer.hpp"

#include "ae/core/det_math.hpp"
#include "ae/core/hash.hpp"
#include "ae/core/le_codec.hpp"

#include <meshoptimizer.h>

#ifdef AE_HAS_FASTGLTF
#include <fastgltf/core.hpp>
#include <fastgltf/math.hpp>
#include <fastgltf/tools.hpp>
#include <fastgltf/types.hpp>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <unordered_map>
#include <variant>

namespace ae::geo {

// ============================================================================
// Mat4 Implementation (Column-major 4x4, glTF 2.0 spec)
// ============================================================================

Mat4 Mat4::fromTRS(const Vec3& t, const Quat& rIn, const Vec3& s) noexcept {
    const Quat q = Quat::normalize(rIn);
    const float xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
    const float xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
    const float wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;

    Mat4 out{};
    // Column 0
    out.m[0]  = (1.0f - 2.0f * (yy + zz)) * s.x;
    out.m[1]  = (2.0f * (xy + wz)) * s.x;
    out.m[2]  = (2.0f * (xz - wy)) * s.x;
    out.m[3]  = 0.0f;
    // Column 1
    out.m[4]  = (2.0f * (xy - wz)) * s.y;
    out.m[5]  = (1.0f - 2.0f * (xx + zz)) * s.y;
    out.m[6]  = (2.0f * (yz + wx)) * s.y;
    out.m[7]  = 0.0f;
    // Column 2
    out.m[8]  = (2.0f * (xz + wy)) * s.z;
    out.m[9]  = (2.0f * (yz - wx)) * s.z;
    out.m[10] = (1.0f - 2.0f * (xx + yy)) * s.z;
    out.m[11] = 0.0f;
    // Column 3
    out.m[12] = t.x;
    out.m[13] = t.y;
    out.m[14] = t.z;
    out.m[15] = 1.0f;
    return out;
}

Mat4 Mat4::operator*(const Mat4& rhs) const noexcept {
    Mat4 out{};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            float sum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                sum += m[k * 4 + row] * rhs.m[col * 4 + k];
            }
            out.m[col * 4 + row] = sum;
        }
    }
    return out;
}

Vec3 Mat4::transformPoint(const Vec3& p) const noexcept {
    const float w = m[3] * p.x + m[7] * p.y + m[11] * p.z + m[15];
    const float x = m[0] * p.x + m[4] * p.y + m[8]  * p.z + m[12];
    const float y = m[1] * p.x + m[5] * p.y + m[9]  * p.z + m[13];
    const float z = m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14];
    if (std::fabs(w - 1.0f) > 1e-6f && std::fabs(w) > 1e-12f) {
        const float invW = 1.0f / w;
        return {x * invW, y * invW, z * invW};
    }
    return {x, y, z};
}

Vec3 Mat4::transformDir(const Vec3& d) const noexcept {
    return {
        m[0] * d.x + m[4] * d.y + m[8]  * d.z,
        m[1] * d.x + m[5] * d.y + m[9]  * d.z,
        m[2] * d.x + m[6] * d.y + m[10] * d.z
    };
}

Vec3 Mat4::transformNormal(const Vec3& n) const noexcept {
    // Cofactor of upper-left 3x3 (inverse-transpose scaled by det, normalized)
    const Vec3 c0{m[0], m[1], m[2]};
    const Vec3 c1{m[4], m[5], m[6]};
    const Vec3 c2{m[8], m[9], m[10]};
    const Vec3 cof0 = cross(c1, c2);
    const Vec3 cof1 = cross(c2, c0);
    const Vec3 cof2 = cross(c0, c1);
    const Vec3 res{
        cof0.x * n.x + cof1.x * n.y + cof2.x * n.z,
        cof0.y * n.x + cof1.y * n.y + cof2.y * n.z,
        cof0.z * n.x + cof1.z * n.y + cof2.z * n.z
    };
    return normalize(res);
}

bool Mat4::inverse(Mat4& outInv) const noexcept {
    // Exact 4x4 cofactor inversion in double precision for stability, returned as float
    double a[16];
    for (int i = 0; i < 16; ++i) a[i] = static_cast<double>(m[i]);

    double inv[16];
    inv[0] = a[5]*a[10]*a[15] - a[5]*a[11]*a[14] - a[9]*a[6]*a[15]
           + a[9]*a[7]*a[14]  + a[13]*a[6]*a[11] - a[13]*a[7]*a[10];
    inv[4] = -a[4]*a[10]*a[15] + a[4]*a[11]*a[14] + a[8]*a[6]*a[15]
           - a[8]*a[7]*a[14]  - a[12]*a[6]*a[11] + a[12]*a[7]*a[10];
    inv[8] = a[4]*a[9]*a[15]  - a[4]*a[11]*a[13] - a[8]*a[5]*a[15]
           + a[8]*a[7]*a[13]  + a[12]*a[5]*a[11] - a[12]*a[7]*a[9];
    inv[12] = -a[4]*a[9]*a[14] + a[4]*a[10]*a[13] + a[8]*a[5]*a[14]
            - a[8]*a[6]*a[13]  - a[12]*a[5]*a[10] + a[12]*a[6]*a[9];

    inv[1] = -a[1]*a[10]*a[15] + a[1]*a[11]*a[14] + a[9]*a[2]*a[15]
           - a[9]*a[3]*a[14]   - a[13]*a[2]*a[11] + a[13]*a[3]*a[10];
    inv[5] = a[0]*a[10]*a[15]  - a[0]*a[11]*a[14] - a[8]*a[2]*a[15]
           + a[8]*a[3]*a[14]   + a[12]*a[2]*a[11] - a[12]*a[3]*a[10];
    inv[9] = -a[0]*a[9]*a[15]  + a[0]*a[11]*a[13] + a[8]*a[1]*a[15]
           - a[8]*a[3]*a[13]   - a[12]*a[1]*a[11] + a[12]*a[3]*a[9];
    inv[13] = a[0]*a[9]*a[14]  - a[0]*a[10]*a[13] - a[8]*a[1]*a[14]
            + a[8]*a[2]*a[13]  + a[12]*a[1]*a[10] - a[12]*a[2]*a[9];

    inv[2] = a[1]*a[6]*a[15]  - a[1]*a[7]*a[14]  - a[5]*a[2]*a[15]
           + a[5]*a[3]*a[14]  + a[13]*a[2]*a[7]  - a[13]*a[3]*a[6];
    inv[6] = -a[0]*a[6]*a[15] + a[0]*a[7]*a[14]  + a[4]*a[2]*a[15]
           - a[4]*a[3]*a[14]  - a[12]*a[2]*a[7]  + a[12]*a[3]*a[6];
    inv[10] = a[0]*a[5]*a[15] - a[0]*a[7]*a[13]  - a[4]*a[1]*a[15]
            + a[4]*a[3]*a[13] + a[12]*a[1]*a[7]  - a[12]*a[3]*a[5];
    inv[14] = -a[0]*a[5]*a[14] + a[0]*a[6]*a[13] + a[4]*a[1]*a[14]
            - a[4]*a[2]*a[13]  - a[12]*a[1]*a[6] + a[12]*a[2]*a[5];

    inv[3] = -a[1]*a[6]*a[11] + a[1]*a[7]*a[10]  + a[5]*a[2]*a[11]
           - a[5]*a[3]*a[10]  - a[9]*a[2]*a[7]   + a[9]*a[3]*a[6];
    inv[7] = a[0]*a[6]*a[11]  - a[0]*a[7]*a[10]  - a[4]*a[2]*a[11]
           + a[4]*a[3]*a[10]  + a[8]*a[2]*a[7]   - a[8]*a[3]*a[6];
    inv[11] = -a[0]*a[5]*a[11] + a[0]*a[7]*a[9]  + a[4]*a[1]*a[11]
            - a[4]*a[3]*a[9]   - a[8]*a[1]*a[7]  + a[8]*a[3]*a[5];
    inv[15] = a[0]*a[5]*a[10] - a[0]*a[6]*a[9]   - a[4]*a[1]*a[10]
            + a[4]*a[2]*a[9]  + a[8]*a[1]*a[6]   - a[8]*a[2]*a[5];

    const double det = a[0] * inv[0] + a[1] * inv[4] + a[2] * inv[8] + a[3] * inv[12];
    if (!std::isfinite(det) || std::fabs(det) < 1e-18) {
        outInv = Mat4::identity();
        return false;
    }
    const double invDet = 1.0 / det;
    for (int i = 0; i < 16; ++i) {
        outInv.m[i] = static_cast<float>(inv[i] * invDet);
    }
    return true;
}

void Mat4::decomposeTRS(Vec3& outT, Quat& outR, Vec3& outS, bool& outHasShearOrNegDet) const noexcept {
    outHasShearOrNegDet = false;
    outT = {m[12], m[13], m[14]};

    Vec3 c0{m[0], m[1], m[2]};
    Vec3 c1{m[4], m[5], m[6]};
    Vec3 c2{m[8], m[9], m[10]};

    float sx = ae::core::det_sqrt(lengthSq(c0));
    float sy = ae::core::det_sqrt(lengthSq(c1));
    float sz = ae::core::det_sqrt(lengthSq(c2));

    const float det = dot(c0, cross(c1, c2));
    if (det < 0.0f) {
        outHasShearOrNegDet = true;
        sx = -sx;
        c0 = -c0;
    }

    outS = {sx, sy, sz};

    const Vec3 r0 = (std::fabs(sx) > 1e-12f) ? (c0 / std::fabs(sx)) : Vec3{1.0f, 0.0f, 0.0f};
    const Vec3 r1 = (std::fabs(sy) > 1e-12f) ? (c1 / std::fabs(sy)) : Vec3{0.0f, 1.0f, 0.0f};
    const Vec3 r2 = (std::fabs(sz) > 1e-12f) ? (c2 / std::fabs(sz)) : Vec3{0.0f, 0.0f, 1.0f};

    if (std::fabs(dot(r0, r1)) > 2e-3f ||
        std::fabs(dot(r1, r2)) > 2e-3f ||
        std::fabs(dot(r2, r0)) > 2e-3f) {
        outHasShearOrNegDet = true;
    }

    // Shepperd's method: orthogonal 3x3 (columns r0, r1, r2) -> unit quaternion
    const float m00 = r0.x, m01 = r1.x, m02 = r2.x;
    const float m10 = r0.y, m11 = r1.y, m12 = r2.y;
    const float m20 = r0.z, m21 = r1.z, m22 = r2.z;
    const float trace = m00 + m11 + m22;

    Quat q{};
    if (trace > 0.0f) {
        const float s = ae::core::det_sqrt(trace + 1.0f) * 2.0f;
        q.w = 0.25f * s;
        q.x = (m21 - m12) / s;
        q.y = (m02 - m20) / s;
        q.z = (m10 - m01) / s;
    } else if (m00 > m11 && m00 > m22) {
        const float s = ae::core::det_sqrt(1.0f + m00 - m11 - m22) * 2.0f;
        q.w = (m21 - m12) / s;
        q.x = 0.25f * s;
        q.y = (m01 + m10) / s;
        q.z = (m02 + m20) / s;
    } else if (m11 > m22) {
        const float s = ae::core::det_sqrt(1.0f + m11 - m00 - m22) * 2.0f;
        q.w = (m02 - m20) / s;
        q.x = (m01 + m10) / s;
        q.y = 0.25f * s;
        q.z = (m12 + m21) / s;
    } else {
        const float s = ae::core::det_sqrt(1.0f + m22 - m00 - m11) * 2.0f;
        q.w = (m10 - m01) / s;
        q.x = (m02 + m20) / s;
        q.y = (m12 + m21) / s;
        q.z = 0.25f * s;
    }
    outR = Quat::normalize(q);
}

std::string GltfError::format() const {
    std::ostringstream oss;
    oss << "[" << code << "] " << message << " (file=\"" << filePath << "\"";
    if (nodeIndex >= 0) {
        oss << ", node=" << nodeIndex;
        if (!nodeName.empty()) oss << " \"" << nodeName << "\"";
    }
    if (meshIndex >= 0) oss << ", mesh=" << meshIndex;
    if (primitiveIndex >= 0) oss << ", prim=" << primitiveIndex;
    if (skinIndex >= 0) oss << ", skin=" << skinIndex;
    if (accessorIndex >= 0) oss << ", accessor=" << accessorIndex;
    oss << ")";
    return oss.str();
}

namespace {

inline bool isFiniteFloat(float v) noexcept {
    return std::isfinite(v);
}

inline bool isScaleNonUniform(const Vec3& s) noexcept {
    const float ax = std::fabs(s.x);
    const float ay = std::fabs(s.y);
    const float az = std::fabs(s.z);
    const float maxA = std::max(ax, std::max(ay, az));
    if (maxA < 1e-6f) return true;
    const float tol = 1e-3f * std::max(1.0f, maxA);
    return (std::fabs(s.x - s.y) > tol) ||
           (std::fabs(s.y - s.z) > tol) ||
           (std::fabs(s.x - s.z) > tol);
}

inline uint32_t readBe32(const uint8_t* p) noexcept {
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) |
           (uint32_t(p[2]) << 8)  |  uint32_t(p[3]);
}

inline uint16_t readBe16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>((uint16_t(p[0]) << 8) | uint16_t(p[1]));
}

inline uint32_t readLe32(const uint8_t* p) noexcept {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) |
           (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

// Image decoding uses canonical ae::geo::decodePngRgba8 (ae/geo/png_loader.hpp) for full tRNS + error diagnostics.

void buildRgbaMipPyramid(const std::vector<uint8_t>& mip0, uint32_t w, uint32_t h,
                         std::vector<uint8_t>& outChain,
                         std::vector<MipLevelDesc>& outMips) {
    outChain.clear();
    outMips.clear();
    if (w == 0 || h == 0 || mip0.size() < static_cast<size_t>(w) * h * 4) return;

    uint32_t cw = w, ch = h;
    std::vector<uint8_t> cur = mip0;
    while (true) {
        const size_t off = outChain.size();
        const size_t sz  = static_cast<size_t>(cw) * static_cast<size_t>(ch) * 4;
        outChain.insert(outChain.end(), cur.begin(), cur.begin() + static_cast<std::ptrdiff_t>(sz));
        outMips.push_back(MipLevelDesc{cw, ch, off, sz});
        if (cw == 1 && ch == 1) break;

        const uint32_t nw = std::max(1u, cw >> 1);
        const uint32_t nh = std::max(1u, ch >> 1);
        std::vector<uint8_t> next(static_cast<size_t>(nw) * nh * 4, 0u);
        for (uint32_t y = 0; y < nh; ++y) {
            const uint32_t sy0 = std::min(ch - 1, y * 2);
            const uint32_t sy1 = std::min(ch - 1, y * 2 + 1);
            for (uint32_t x = 0; x < nw; ++x) {
                const uint32_t sx0 = std::min(cw - 1, x * 2);
                const uint32_t sx1 = std::min(cw - 1, x * 2 + 1);
                const size_t i00 = (static_cast<size_t>(sy0) * cw + sx0) * 4;
                const size_t i10 = (static_cast<size_t>(sy0) * cw + sx1) * 4;
                const size_t i01 = (static_cast<size_t>(sy1) * cw + sx0) * 4;
                const size_t i11 = (static_cast<size_t>(sy1) * cw + sx1) * 4;
                const size_t di  = (static_cast<size_t>(y) * nw + x) * 4;
                for (size_t c = 0; c < 4; ++c) {
                    const uint32_t sum = uint32_t(cur[i00 + c]) + uint32_t(cur[i10 + c]) +
                                         uint32_t(cur[i01 + c]) + uint32_t(cur[i11 + c]) + 2u;
                    next[di + c] = static_cast<uint8_t>(sum >> 2);
                }
            }
        }
        cur.swap(next);
        cw = nw;
        ch = nh;
    }
}

void buildPlannedMipDims(uint32_t w, uint32_t h, uint32_t countLimit, std::vector<MipLevelDesc>& outMips) {
    outMips.clear();
    if (w == 0 || h == 0) return;
    uint32_t cw = w, ch = h, lvl = 0;
    while (true) {
        outMips.push_back(MipLevelDesc{cw, ch, 0, 0});
        ++lvl;
        if ((countLimit > 0 && lvl >= countLimit) || (cw == 1 && ch == 1)) break;
        cw = std::max(1u, cw >> 1);
        ch = std::max(1u, ch >> 1);
    }
}

bool parseImageContainerAndDecode(ImportedImage& img, bool decodeAndMip, std::string& outErr) {
    const uint8_t* p = img.rawBytes.data();
    const size_t   n = img.rawBytes.size();
    if (n == 0) {
        outErr = "Empty image byte payload";
        return false;
    }

    static constexpr uint8_t kPngSig[8]  = {0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A};
    static constexpr uint8_t kKtx2Sig[12] = {0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A};

    const bool hasPngSig = (n >= 8 && std::memcmp(p, kPngSig, 8) == 0);
    const bool claimsPng = (img.mimeType == "image/png");

    // 1. PNG container (reuses canonical ae::geo::decodePngRgba8 with full Gray/RGB/Indexed tRNS support)
    if (hasPngSig || claimsPng) {
        img.format = ImageContainerFormat::Png;
        img.isCompressed = false;
        if (!hasPngSig || n < 33) {
            outErr = "Corrupt or truncated PNG header";
            return false;
        }
        img.width    = readBe32(p + 16);
        img.height   = readBe32(p + 20);
        img.bitDepth = p[24];
        const uint8_t ct = p[25];
        if (img.width == 0 || img.height == 0 || img.width > 16384 || img.height > 16384 ||
            (ct != 0 && ct != 2 && ct != 3 && ct != 4 && ct != 6)) {
            outErr = "Invalid PNG IHDR dimensions or color type";
            return false;
        }
        img.channels = (ct == 0) ? 1u : (ct == 2 ? 3u : (ct == 4 ? 2u : 4u));
        if (decodeAndMip) {
            Rgba8Image decoded = decodePngRgba8(p, n);
            if (!decoded.ok || decoded.pixels.empty()) {
                outErr = decoded.error.empty() ? "Corrupt PNG image data" : decoded.error;
                return false;
            }
            img.width    = decoded.width;
            img.height   = decoded.height;
            img.channels = 4;
            img.bitDepth = decoded.sourceBitDepth;
            img.decoded  = true;
            buildRgbaMipPyramid(decoded.pixels, decoded.width, decoded.height, img.mipChainRgba8, img.mipLevels);
        } else {
            buildPlannedMipDims(img.width, img.height, 0, img.mipLevels);
        }
        return true;
    }

    // 2. JPEG container (SOI = FF D8 FF, scan SOF0/SOF1/SOF2 for exact dimensions)
    if (n >= 4 && p[0] == 0xFFu && p[1] == 0xD8u && p[2] == 0xFFu) {
        img.format = ImageContainerFormat::Jpeg;
        img.isCompressed = false;
        size_t pos = 2;
        while (pos + 4 <= n) {
            if (p[pos] != 0xFFu) break;
            while (pos < n && p[pos] == 0xFFu) ++pos;
            if (pos >= n) break;
            const uint8_t marker = p[pos++];
            if (marker == 0xD9u || marker == 0xDAu) break; // EOI or SOS
            if (marker == 0xD8u || (marker >= 0xD0u && marker <= 0xD7u) || marker == 0x01u) continue;
            if (pos + 2 > n) break;
            const uint16_t segLen = readBe16(p + pos);
            if (segLen < 2 || pos + segLen > n) break;
            if ((marker >= 0xC0u && marker <= 0xC3u) || (marker >= 0xC5u && marker <= 0xC7u) ||
                (marker >= 0xC9u && marker <= 0xCBu) || (marker >= 0xCDu && marker <= 0xCFu)) {
                if (segLen >= 8) {
                    img.bitDepth = p[pos + 2];
                    img.height   = readBe16(p + pos + 3);
                    img.width    = readBe16(p + pos + 5);
                    img.channels = p[pos + 7];
                }
                break;
            }
            pos += segLen;
        }
        buildPlannedMipDims(img.width, img.height, 0, img.mipLevels);
        return true;
    }

    // 3. KTX2 container (80-byte header)
    if (n >= 48 && std::memcmp(p, kKtx2Sig, 12) == 0) {
        img.format       = ImageContainerFormat::Ktx2;
        img.vkOrDxgiFmt  = readLe32(p + 12);
        img.width        = readLe32(p + 20);
        img.height       = readLe32(p + 24);
        const uint32_t lvls = std::max(1u, readLe32(p + 40));
        img.channels     = 4;
        img.bitDepth     = 8;
        img.isCompressed = true;
        buildPlannedMipDims(img.width, img.height, lvls, img.mipLevels);
        return true;
    }

    // 4. DDS / BC7 container (128-byte DDS header + optional 20-byte DX10 header)
    if (n >= 128 && p[0] == 'D' && p[1] == 'D' && p[2] == 'S' && p[3] == ' ') {
        img.height = readLe32(p + 12);
        img.width  = readLe32(p + 16);
        const uint32_t mipCnt = std::max(1u, readLe32(p + 28));
        const uint32_t fourCc = readLe32(p + 84);
        img.isCompressed = true;
        img.channels = 4;
        img.bitDepth = 8;
        // "DX10" = 0x30315844
        if (fourCc == 0x30315844u && n >= 148) {
            const uint32_t dxgi = readLe32(p + 128);
            img.vkOrDxgiFmt = dxgi;
            // DXGI_FORMAT_BC7_TYPELESS=97, BC7_UNORM=98, BC7_UNORM_SRGB=99
            if (dxgi == 97u || dxgi == 98u || dxgi == 99u) {
                img.format = ImageContainerFormat::Bc7Dds;
            } else {
                img.format = ImageContainerFormat::Dds;
            }
        } else {
            img.format = ImageContainerFormat::Dds;
        }
        buildPlannedMipDims(img.width, img.height, mipCnt, img.mipLevels);
        return true;
    }
    return true;
}

// ============================================================================
// Geometry Helpers: Normals, Tangents, Topology Diagnostics, Meshoptimizer
// ============================================================================

void computeSmoothNormals(ImportedPrimitive& prim) {
    const size_t nV = prim.positions.size();
    prim.normals.assign(nV, Vec3{0.0f, 0.0f, 0.0f});
    for (size_t i = 0; i + 2 < prim.indices.size(); i += 3) {
        const uint32_t a = prim.indices[i + 0];
        const uint32_t b = prim.indices[i + 1];
        const uint32_t c = prim.indices[i + 2];
        const Vec3 fn = cross(prim.positions[b] - prim.positions[a],
                              prim.positions[c] - prim.positions[a]);
        prim.normals[a] += fn;
        prim.normals[b] += fn;
        prim.normals[c] += fn;
    }
    for (size_t i = 0; i < nV; ++i) {
        prim.normals[i] = normalize(prim.normals[i]);
    }
}

void computeTangents(ImportedPrimitive& prim) {
    const size_t nV = prim.positions.size();
    prim.tangents.assign(nV, Vec4{1.0f, 0.0f, 0.0f, 1.0f});
    std::vector<Vec3> tan1(nV, Vec3{0, 0, 0});
    std::vector<Vec3> tan2(nV, Vec3{0, 0, 0});

    if (prim.uv0.size() == nV) {
        for (size_t i = 0; i + 2 < prim.indices.size(); i += 3) {
            const uint32_t i0 = prim.indices[i + 0];
            const uint32_t i1 = prim.indices[i + 1];
            const uint32_t i2 = prim.indices[i + 2];
            const Vec3 e1 = prim.positions[i1] - prim.positions[i0];
            const Vec3 e2 = prim.positions[i2] - prim.positions[i0];
            const float du1 = prim.uv0[i1].x - prim.uv0[i0].x;
            const float dv1 = prim.uv0[i1].y - prim.uv0[i0].y;
            const float du2 = prim.uv0[i2].x - prim.uv0[i0].x;
            const float dv2 = prim.uv0[i2].y - prim.uv0[i0].y;
            const float det = du1 * dv2 - du2 * dv1;
            if (std::fabs(det) < 1e-12f) continue;
            const float r = 1.0f / det;
            const Vec3 sdir = (e1 * dv2 - e2 * dv1) * r;
            const Vec3 tdir = (e2 * du1 - e1 * du2) * r;
            tan1[i0] += sdir; tan1[i1] += sdir; tan1[i2] += sdir;
            tan2[i0] += tdir; tan2[i1] += tdir; tan2[i2] += tdir;
        }
    }

    for (size_t i = 0; i < nV; ++i) {
        const Vec3& n = prim.normals[i];
        Vec3 t = tan1[i] - n * dot(n, tan1[i]);
        if (lengthSq(t) < 1e-10f) {
            const Vec3 up = (std::fabs(n.y) < 0.99f) ? Vec3{0.0f, 1.0f, 0.0f} : Vec3{1.0f, 0.0f, 0.0f};
            t = normalize(cross(up, n));
            prim.tangents[i] = {t.x, t.y, t.z, 1.0f};
        } else {
            t = normalize(t);
            const float w = (dot(cross(n, t), tan2[i]) < 0.0f) ? -1.0f : 1.0f;
            prim.tangents[i] = {t.x, t.y, t.z, w};
        }
    }
}

void computeTopologyDiagnostics(ImportedPrimitive& prim) {
    TopologyDiagnostics td{};
    td.vertexCount   = static_cast<uint32_t>(prim.positions.size());
    td.triangleCount = static_cast<uint32_t>(prim.indices.size() / 3);
    for (const auto& p : prim.positions) td.aabb.expand(p);

    // Quantize position to detect welded edges even across UV seam splits
    struct PosKey {
        int32_t x, y, z;
        bool operator==(const PosKey& o) const noexcept { return x == o.x && y == o.y && z == o.z; }
    };
    struct PosKeyHash {
        size_t operator()(const PosKey& k) const noexcept {
            uint64_t h = (uint64_t(uint32_t(k.x)) * 73856093ULL) ^
                         (uint64_t(uint32_t(k.y)) * 19349663ULL) ^
                         (uint64_t(uint32_t(k.z)) * 83492791ULL);
            return static_cast<size_t>(h);
        }
    };
    std::unordered_map<PosKey, uint32_t, PosKeyHash> weldMap;
    weldMap.reserve(prim.positions.size());
    std::vector<uint32_t> weldId(prim.positions.size(), 0);
    uint32_t nextWeld = 0;
    for (size_t i = 0; i < prim.positions.size(); ++i) {
        const Vec3& p = prim.positions[i];
        const PosKey k{
            static_cast<int32_t>(std::lround(p.x * 100000.0f)),
            static_cast<int32_t>(std::lround(p.y * 100000.0f)),
            static_cast<int32_t>(std::lround(p.z * 100000.0f))
        };
        auto [it, inserted] = weldMap.emplace(k, nextWeld);
        if (inserted) ++nextWeld;
        weldId[i] = it->second;
    }

    std::unordered_map<uint64_t, uint32_t> edgeCounts;
    edgeCounts.reserve(prim.indices.size());
    for (size_t t = 0; t + 2 < prim.indices.size(); t += 3) {
        const uint32_t ia = prim.indices[t + 0];
        const uint32_t ib = prim.indices[t + 1];
        const uint32_t ic = prim.indices[t + 2];
        const uint32_t wa = weldId[ia];
        const uint32_t wb = weldId[ib];
        const uint32_t wc = weldId[ic];
        const float area2Sq = lengthSq(cross(prim.positions[ib] - prim.positions[ia],
                                             prim.positions[ic] - prim.positions[ia]));
        if (wa == wb || wb == wc || wc == wa || area2Sq < 1e-18f) {
            ++td.degenerateTriCount;
            continue;
        }
        auto addEdge = [&](uint32_t u, uint32_t v) {
            const uint32_t lo = std::min(u, v);
            const uint32_t hi = std::max(u, v);
            const uint64_t key = (uint64_t(lo) << 32) | uint64_t(hi);
            edgeCounts[key]++;
        };
        addEdge(wa, wb);
        addEdge(wb, wc);
        addEdge(wc, wa);
    }

    for (const auto& kv : edgeCounts) {
        if (kv.second == 1u) ++td.openEdgeCount;
        else if (kv.second > 2u) ++td.nonManifoldEdgeCount;
    }
    td.isManifold    = (td.nonManifoldEdgeCount == 0u && td.degenerateTriCount == 0u && td.triangleCount > 0u);
    td.isWatertight  = (td.isManifold && td.openEdgeCount == 0u && td.triangleCount >= 4u);
    td.isOpenSurface = (td.openEdgeCount > 0u);
    prim.topology = td;
}

void optimizePrimitiveWithMeshopt(ImportedPrimitive& prim) {
    const size_t nV = prim.positions.size();
    const size_t nI = prim.indices.size();
    if (nV == 0 || nI < 3) return;

    // 1. Vertex cache optimization
    std::vector<uint32_t> optIndices(nI);
    meshopt_optimizeVertexCache(optIndices.data(), prim.indices.data(), nI, nV);

    // 2. Vertex fetch remap (compact & cache-friendly across ALL attribute streams)
    std::vector<uint32_t> remap(nV);
    const size_t uniqueVerts = meshopt_optimizeVertexFetchRemap(remap.data(), optIndices.data(), nI, nV);
    if (uniqueVerts > 0 && uniqueVerts <= nV) {
        meshopt_remapIndexBuffer(prim.indices.data(), optIndices.data(), nI, remap.data());

        auto remapStream = [&]<typename T>(std::vector<T>& stream) {
            if (stream.size() != nV) return;
            std::vector<T> tmp(uniqueVerts);
            meshopt_remapVertexBuffer(tmp.data(), stream.data(), nV, sizeof(T), remap.data());
            stream.swap(tmp);
        };
        remapStream(prim.positions);
        remapStream(prim.normals);
        remapStream(prim.tangents);
        remapStream(prim.uv0);
        remapStream(prim.uv1);
        remapStream(prim.colors);
        remapStream(prim.joints);
        remapStream(prim.weights);
        remapStream(prim.joints1);
        remapStream(prim.weights1);
        for (auto& mt : prim.morphTargets) {
            remapStream(mt.deltaPositions);
            remapStream(mt.deltaNormals);
            remapStream(mt.deltaTangents);
        }
    } else {
        prim.indices.swap(optIndices);
    }

    // 3. Meshlet construction & bounds (ae_meshopt v1.3)
    static constexpr size_t kMaxVerts = 64;
    static constexpr size_t kMaxTris  = 124;
    static constexpr float  kConeWgt  = 0.25f;

    const size_t maxMeshlets = meshopt_buildMeshletsBound(prim.indices.size(), kMaxVerts, kMaxTris);
    std::vector<meshopt_Meshlet> rawMeshlets(maxMeshlets);
    prim.meshlets.meshletVertices.resize(maxMeshlets * kMaxVerts);
    prim.meshlets.meshletTriangles.resize(maxMeshlets * kMaxTris * 3);

    const size_t mlCount = meshopt_buildMeshlets(
        rawMeshlets.data(),
        prim.meshlets.meshletVertices.data(),
        prim.meshlets.meshletTriangles.data(),
        prim.indices.data(),
        prim.indices.size(),
        &prim.positions[0].x,
        prim.positions.size(),
        sizeof(Vec3),
        kMaxVerts,
        kMaxTris,
        kConeWgt
    );

    prim.meshlets.meshlets.clear();
    prim.meshlets.meshlets.reserve(mlCount);
    if (mlCount > 0) {
        const meshopt_Meshlet& last = rawMeshlets[mlCount - 1];
        prim.meshlets.meshletVertices.resize(last.vertex_offset + last.vertex_count);
        prim.meshlets.meshletTriangles.resize(last.triangle_offset + ((last.triangle_count * 3 + 3) & ~3u));
        for (size_t i = 0; i < mlCount; ++i) {
            const meshopt_Meshlet& ml = rawMeshlets[i];
            const meshopt_Bounds b = meshopt_computeMeshletBounds(
                prim.meshlets.meshletVertices.data() + ml.vertex_offset,
                prim.meshlets.meshletTriangles.data() + ml.triangle_offset,
                ml.triangle_count,
                &prim.positions[0].x,
                prim.positions.size(),
                sizeof(Vec3)
            );
            prim.meshlets.meshlets.push_back(MeshletDesc{
                ml.vertex_offset,
                ml.triangle_offset,
                ml.vertex_count,
                ml.triangle_count,
                Vec3{b.center[0], b.center[1], b.center[2]},
                b.radius
            });
        }
    } else {
        prim.meshlets.meshletVertices.clear();
        prim.meshlets.meshletTriangles.clear();
    }
}

#ifdef AE_HAS_FASTGLTF

bool loadImageBytesFromSource(const fastgltf::Asset& asset,
                              const fastgltf::DataSource& src,
                              const std::filesystem::path& baseDir,
                              std::vector<uint8_t>& outBytes,
                              std::string& outMime,
                              std::string& outUri,
                              std::string& outErr) {
    auto mimeToStr = [](fastgltf::MimeType mt) -> std::string {
        switch (mt) {
            case fastgltf::MimeType::PNG:  return "image/png";
            case fastgltf::MimeType::JPEG: return "image/jpeg";
            case fastgltf::MimeType::KTX2: return "image/ktx2";
            case fastgltf::MimeType::DDS:  return "image/vnd-ms.dds";
            case fastgltf::MimeType::WEBP: return "image/webp";
            default: return "";
        }
    };

    if (const auto* bvSrc = std::get_if<fastgltf::sources::BufferView>(&src)) {
        if (bvSrc->bufferViewIndex >= asset.bufferViews.size()) {
            outErr = "Image bufferView index out of range";
            return false;
        }
        const auto& bv = asset.bufferViews[bvSrc->bufferViewIndex];
        if (bv.bufferIndex >= asset.buffers.size()) {
            outErr = "Image buffer index out of range";
            return false;
        }
        const auto spanOpt = fastgltf::internal::getLoadedBufferBytes(asset.buffers[bv.bufferIndex].data);
        if (!spanOpt.has_value() || bv.byteOffset + bv.byteLength > spanOpt->size()) {
            outErr = "Image bufferView bytes unavailable or out of bounds";
            return false;
        }
        outMime = mimeToStr(bvSrc->mimeType);
        const auto* ptr = reinterpret_cast<const uint8_t*>(spanOpt->data() + bv.byteOffset);
        outBytes.assign(ptr, ptr + bv.byteLength);
        return true;
    }

    if (const auto* arr = std::get_if<fastgltf::sources::Array>(&src)) {
        outMime = mimeToStr(arr->mimeType);
        const auto* ptr = reinterpret_cast<const uint8_t*>(arr->bytes.data());
        outBytes.assign(ptr, ptr + arr->bytes.size());
        return true;
    }

    if (const auto* vec = std::get_if<fastgltf::sources::Vector>(&src)) {
        outMime = mimeToStr(vec->mimeType);
        const auto* ptr = reinterpret_cast<const uint8_t*>(vec->bytes.data());
        outBytes.assign(ptr, ptr + vec->bytes.size());
        return true;
    }

    if (const auto* bv = std::get_if<fastgltf::sources::ByteView>(&src)) {
        outMime = mimeToStr(bv->mimeType);
        const auto* ptr = reinterpret_cast<const uint8_t*>(bv->bytes.data());
        outBytes.assign(ptr, ptr + bv->bytes.size());
        return true;
    }

    if (const auto* uriSrc = std::get_if<fastgltf::sources::URI>(&src)) {
        outMime = mimeToStr(uriSrc->mimeType);
        outUri  = std::string(uriSrc->uri->string());
        if (!uriSrc->uri->isLocalPath()) {
            outErr = "External non-local image URI is unsupported: " + outUri;
            return false;
        }
        const std::filesystem::path fullPath = baseDir / uriSrc->uri->fspath();
        std::ifstream f(fullPath, std::ios::binary | std::ios::ate);
        if (!f) {
            outErr = "Failed to open external image file: " + fullPath.string();
            return false;
        }
        const std::streamsize sz = f.tellg();
        if (sz < 0) {
            outErr = "Failed to stat external image file: " + fullPath.string();
            return false;
        }
        f.seekg(0, std::ios::beg);
        outBytes.resize(static_cast<size_t>(sz));
        if (sz > 0 && !f.read(reinterpret_cast<char*>(outBytes.data()), sz)) {
            outErr = "Failed to read external image file: " + fullPath.string();
            return false;
        }
        return true;
    }

    outErr = "Image has empty or unsupported DataSource";
    return false;
}

ImportedGltfAsset processFastgltfAsset(const fastgltf::Asset& asset,
                                       const std::string& sourcePath,
                                       const std::filesystem::path& baseDir,
                                       const GltfImportOptions& options) {
    ImportedGltfAsset out{};
    out.sourcePath       = sourcePath;
    out.coordinateSystem = "RH_Y_UP_METERS";
    out.unitScale        = options.unitScale;
    out.generator = asset.assetInfo.generator;

    auto pushErr = [&](const std::string& code, const std::string& msg,
                       int nodeIdx = -1, const std::string& nodeName = "",
                       int meshIdx = -1, int primIdx = -1,
                       int skinIdx = -1, int accIdx = -1) {
        GltfError e{};
        e.code           = code;
        e.message        = msg;
        e.filePath       = sourcePath;
        e.nodeIndex      = nodeIdx;
        e.nodeName       = nodeName;
        e.meshIndex      = meshIdx;
        e.primitiveIndex = primIdx;
        e.skinIndex      = skinIdx;
        e.accessorIndex  = accIdx;
        out.errors.push_back(std::move(e));
    };

    if (!isFiniteFloat(options.unitScale) || options.unitScale <= 0.0f) {
        pushErr("INVALID_UNIT_SCALE", "unitScale must be finite and positive");
        return out;
    }

    // ------------------------------------------------------------------------
    // 1. Import Nodes & Build Complete 4x4 Transform Hierarchy
    // ------------------------------------------------------------------------
    out.nodes.resize(asset.nodes.size());
    for (size_t ni = 0; ni < asset.nodes.size(); ++ni) {
        const auto& srcNode = asset.nodes[ni];
        auto& dstNode = out.nodes[ni];
        dstNode.nodeIndex = static_cast<int>(ni);
        dstNode.name      = srcNode.name;
        dstNode.meshIndex = srcNode.meshIndex.has_value() ? static_cast<int>(*srcNode.meshIndex) : -1;
        dstNode.skinIndex = srcNode.skinIndex.has_value() ? static_cast<int>(*srcNode.skinIndex) : -1;

        for (size_t ci : srcNode.children) {
            if (ci >= asset.nodes.size()) {
                pushErr("INVALID_NODE_CHILD", "Child node index out of range",
                        static_cast<int>(ni), srcNode.name);
                return out;
            }
            dstNode.children.push_back(static_cast<int>(ci));
            out.nodes[ci].parentIndex = static_cast<int>(ni);
        }

        if (const auto* trs = std::get_if<fastgltf::TRS>(&srcNode.transform)) {
            dstNode.localTranslation = {
                static_cast<float>(trs->translation[0]),
                static_cast<float>(trs->translation[1]),
                static_cast<float>(trs->translation[2])
            };
            dstNode.localRotation = Quat::normalize(Quat{
                static_cast<float>(trs->rotation[0]),
                static_cast<float>(trs->rotation[1]),
                static_cast<float>(trs->rotation[2]),
                static_cast<float>(trs->rotation[3])
            });
            dstNode.localScale = {
                static_cast<float>(trs->scale[0]),
                static_cast<float>(trs->scale[1]),
                static_cast<float>(trs->scale[2])
            };
            dstNode.localMatrix = Mat4::fromTRS(dstNode.localTranslation,
                                                dstNode.localRotation,
                                                dstNode.localScale);
            dstNode.hasNonUniformScale = isScaleNonUniform(dstNode.localScale);
            dstNode.hasShearOrNegativeDet =
                (dstNode.localScale.x * dstNode.localScale.y * dstNode.localScale.z < 0.0f);
        } else if (const auto* mat = std::get_if<fastgltf::math::fmat4x4>(&srcNode.transform)) {
            for (int c = 0; c < 4; ++c) {
                for (int r = 0; r < 4; ++r) {
                    const float v = static_cast<float>((*mat)[static_cast<size_t>(c)][static_cast<size_t>(r)]);
                    if (!isFiniteFloat(v)) {
                        pushErr("NON_FINITE_NODE_MATRIX", "Node 4x4 matrix contains NaN/Inf",
                                static_cast<int>(ni), srcNode.name);
                        return out;
                    }
                    dstNode.localMatrix.m[c * 4 + r] = v;
                }
            }
            dstNode.localMatrix.decomposeTRS(dstNode.localTranslation,
                                             dstNode.localRotation,
                                             dstNode.localScale,
                                             dstNode.hasShearOrNegativeDet);
            dstNode.hasNonUniformScale = isScaleNonUniform(dstNode.localScale);
        }
    }

    // Scene root nodes
    if (!asset.scenes.empty()) {
        const size_t sceneIdx = asset.defaultScene.value_or(0);
        if (sceneIdx < asset.scenes.size()) {
            for (size_t ri : asset.scenes[sceneIdx].nodeIndices) {
                if (ri < out.nodes.size()) {
                    out.sceneRootNodes.push_back(static_cast<int>(ri));
                }
            }
        }
    }
    if (out.sceneRootNodes.empty()) {
        for (const auto& nd : out.nodes) {
            if (nd.parentIndex < 0) out.sceneRootNodes.push_back(nd.nodeIndex);
        }
    }

    // Recursive world matrix propagation with cycle detection
    std::vector<uint8_t> visitState(out.nodes.size(), 0); // 0=unvisited, 1=visiting, 2=done
    Mat4 rootUnitMat = Mat4::fromTRS({0, 0, 0}, Quat::identity(),
                                     {options.unitScale, options.unitScale, options.unitScale});
    bool cycleDetected = false;
    auto propagateWorld = [&](auto&& self, int idx, const Mat4& parentWorld) -> void {
        if (visitState[static_cast<size_t>(idx)] == 1) {
            cycleDetected = true;
            pushErr("NODE_HIERARCHY_CYCLE", "Cyclic parent-child node hierarchy detected",
                    idx, out.nodes[static_cast<size_t>(idx)].name);
            return;
        }
        if (visitState[static_cast<size_t>(idx)] == 2) return;
        visitState[static_cast<size_t>(idx)] = 1;
        auto& nd = out.nodes[static_cast<size_t>(idx)];
        nd.worldMatrix = parentWorld * nd.localMatrix;
        for (int ci : nd.children) {
            self(self, ci, nd.worldMatrix);
            if (cycleDetected) return;
        }
        visitState[static_cast<size_t>(idx)] = 2;
    };

    for (int rootIdx : out.sceneRootNodes) {
        propagateWorld(propagateWorld, rootIdx, rootUnitMat);
        if (cycleDetected) return out;
    }
    // Also propagate any orphan nodes not referenced by default scene
    for (size_t ni = 0; ni < out.nodes.size(); ++ni) {
        if (visitState[ni] == 0 && out.nodes[ni].parentIndex < 0) {
            propagateWorld(propagateWorld, static_cast<int>(ni), rootUnitMat);
            if (cycleDetected) return out;
        }
    }

    // ------------------------------------------------------------------------
    // 2. Import ALL Skins (Multiple Skins + Full 4x4 Inverse Bind Matrices)
    // ------------------------------------------------------------------------
    out.skins.reserve(asset.skins.size());
    for (size_t si = 0; si < asset.skins.size(); ++si) {
        const auto& srcSkin = asset.skins[si];
        ImportedSkin skin{};
        skin.skinIndex = static_cast<int>(si);
        skin.name = srcSkin.name;
        skin.skeletonRootNode = srcSkin.skeleton.has_value() ? static_cast<int>(*srcSkin.skeleton) : -1;

        const size_t nJoints = srcSkin.joints.size();
        skin.jointNodeIndices.reserve(nJoints);
        for (size_t j = 0; j < nJoints; ++j) {
            const size_t jNode = srcSkin.joints[j];
            if (jNode >= out.nodes.size()) {
                pushErr("INVALID_SKIN_JOINT", "Skin joint node index out of range",
                        -1, "", -1, -1, static_cast<int>(si), -1);
                return out;
            }
            skin.jointNodeIndices.push_back(static_cast<int>(jNode));

            // Check both local & world matrix of joint node for non-uniform scale / shear (DQS compatibility)
            const auto& jnd = out.nodes[jNode];
            Vec3 wT, wS;
            Quat wR;
            bool wShearNeg = false;
            jnd.worldMatrix.decomposeTRS(wT, wR, wS, wShearNeg);
            const bool badJointScale = jnd.hasNonUniformScale || jnd.hasShearOrNegativeDet ||
                                       isScaleNonUniform(wS) || wShearNeg;
            if (badJointScale) {
                skin.hasNonUniformJointScale = true;
                if (options.rejectNonUniformJointScale) {
                    std::ostringstream msg;
                    msg << "Skinned joint has non-uniform scale or shear incompatible with DQS skinning "
                        << "(localScale=[" << jnd.localScale.x << "," << jnd.localScale.y << "," << jnd.localScale.z
                        << "], worldScale=[" << wS.x << "," << wS.y << "," << wS.z << "])";
                    pushErr("NON_UNIFORM_SKIN_JOINT_SCALE", msg.str(),
                            static_cast<int>(jNode), jnd.name, -1, -1, static_cast<int>(si), -1);
                }
            }
        }

        // Read FULL 4x4 inverseBindMatrices (never translation-only!)
        skin.inverseBindMatrices.assign(nJoints, Mat4::identity());
        if (srcSkin.inverseBindMatrices.has_value()) {
            const size_t ibmAccIdx = *srcSkin.inverseBindMatrices;
            if (ibmAccIdx >= asset.accessors.size()) {
                pushErr("INVALID_IBM_ACCESSOR", "inverseBindMatrices accessor index out of range",
                        -1, "", -1, -1, static_cast<int>(si), static_cast<int>(ibmAccIdx));
                return out;
            }
            const auto& ibmAcc = asset.accessors[ibmAccIdx];
            if (ibmAcc.type != fastgltf::AccessorType::Mat4 || ibmAcc.count < nJoints) {
                pushErr("INVALID_IBM_ACCESSOR", "inverseBindMatrices accessor must be MAT4 with count >= joint count",
                        -1, "", -1, -1, static_cast<int>(si), static_cast<int>(ibmAccIdx));
                return out;
            }
            fastgltf::iterateAccessorWithIndex<fastgltf::math::fmat4x4>(
                asset, ibmAcc,
                [&](fastgltf::math::fmat4x4 m, std::size_t idx) {
                    if (idx >= nJoints) return;
                    Mat4 dst{};
                    for (int c = 0; c < 4; ++c) {
                        for (int r = 0; r < 4; ++r) {
                            dst.m[c * 4 + r] = static_cast<float>(m[static_cast<size_t>(c)][static_cast<size_t>(r)]);
                        }
                    }
                    // Preserve pure glTF inverseBindMatrix so skinMat = (S * G) * IBM scales bind vertices
                    // and joint translations uniformly by unitScale without shifting rotation pivots (B1-23).
                    skin.inverseBindMatrices[idx] = dst;
                }
            );
            for (size_t j = 0; j < nJoints; ++j) {
                for (int k = 0; k < 16; ++k) {
                    if (!isFiniteFloat(skin.inverseBindMatrices[j].m[k])) {
                        pushErr("NON_FINITE_IBM", "inverseBindMatrix contains NaN/Inf",
                                skin.jointNodeIndices[j], out.nodes[static_cast<size_t>(skin.jointNodeIndices[j])].name,
                                -1, -1, static_cast<int>(si), static_cast<int>(ibmAccIdx));
                        return out;
                    }
                }
            }
        }
        out.skins.push_back(std::move(skin));
    }

    if (!out.errors.empty()) return out;

    // ------------------------------------------------------------------------
    // 3. Import ALL Images, Textures, and Unified PbrMaterialDesc
    // ------------------------------------------------------------------------
    out.images.reserve(asset.images.size());
    for (size_t ii = 0; ii < asset.images.size(); ++ii) {
        const auto& srcImg = asset.images[ii];
        ImportedImage img{};
        img.imageIndex = static_cast<int>(ii);
        img.name       = srcImg.name;
        std::string loadErr;
        if (!loadImageBytesFromSource(asset, srcImg.data, baseDir,
                                      img.rawBytes, img.mimeType, img.uri, loadErr)) {
            pushErr("IMAGE_LOAD_FAILED", loadErr + " (image=" + std::to_string(ii) + ")");
            return out;
        }
        std::string decodeErr;
        if (!parseImageContainerAndDecode(img, options.decodeImagesAndBuildMips, decodeErr)) {
            pushErr("CORRUPT_PNG_IMAGE", decodeErr + " (image=" + std::to_string(ii) + ")");
            return out;
        }
        out.images.push_back(std::move(img));
    }

    out.textures.reserve(asset.textures.size());
    for (size_t ti = 0; ti < asset.textures.size(); ++ti) {
        const auto& srcTex = asset.textures[ti];
        ImportedTexture tex{};
        tex.textureIndex = static_cast<int>(ti);
        tex.name         = srcTex.name;
        tex.imageIndex   = srcTex.imageIndex.has_value() ? static_cast<int>(*srcTex.imageIndex) : -1;
        tex.samplerIndex = srcTex.samplerIndex.has_value() ? static_cast<int>(*srcTex.samplerIndex) : -1;
        out.textures.push_back(std::move(tex));
    }

    out.materials.reserve(asset.materials.size());
    out.materialTexCoords.reserve(asset.materials.size());
    for (size_t mi = 0; mi < asset.materials.size(); ++mi) {
        const auto& sm = asset.materials[mi];
        PbrMaterialDesc m{};
        MaterialTexCoordSet tc{};
        m.name = sm.name;
        m.baseColorFactor = {
            static_cast<float>(sm.pbrData.baseColorFactor[0]),
            static_cast<float>(sm.pbrData.baseColorFactor[1]),
            static_cast<float>(sm.pbrData.baseColorFactor[2]),
            static_cast<float>(sm.pbrData.baseColorFactor[3])
        };
        m.metallicFactor  = static_cast<float>(sm.pbrData.metallicFactor);
        m.roughnessFactor = static_cast<float>(sm.pbrData.roughnessFactor);
        m.emissiveFactor  = {
            static_cast<float>(sm.emissiveFactor[0]),
            static_cast<float>(sm.emissiveFactor[1]),
            static_cast<float>(sm.emissiveFactor[2])
        };
        switch (sm.alphaMode) {
            case fastgltf::AlphaMode::Opaque: m.alphaMode = AlphaMode::Opaque; break;
            case fastgltf::AlphaMode::Mask:   m.alphaMode = AlphaMode::Mask;   break;
            case fastgltf::AlphaMode::Blend:  m.alphaMode = AlphaMode::Blend;  break;
        }
        m.alphaCutoff = static_cast<float>(sm.alphaCutoff);
        m.doubleSided = sm.doubleSided;

        auto warnHighTexCoord = [&](const char* slotName, uint32_t uvSet) {
            if (uvSet > 1u) {
                out.warnings.push_back("Material " + std::to_string(mi) + " " + slotName +
                                       " references TEXCOORD_" + std::to_string(uvSet) +
                                       " (only TEXCOORD_0 and TEXCOORD_1 are imported)");
            }
        };

        if (sm.pbrData.baseColorTexture.has_value()) {
            m.baseColorTexture   = static_cast<int>(sm.pbrData.baseColorTexture->textureIndex);
            tc.baseColorTexCoord = static_cast<uint32_t>(sm.pbrData.baseColorTexture->texCoordIndex);
            warnHighTexCoord("baseColorTexture", tc.baseColorTexCoord);
        }
        if (sm.pbrData.metallicRoughnessTexture.has_value()) {
            m.metallicRoughnessTexture   = static_cast<int>(sm.pbrData.metallicRoughnessTexture->textureIndex);
            tc.metallicRoughnessTexCoord = static_cast<uint32_t>(sm.pbrData.metallicRoughnessTexture->texCoordIndex);
            warnHighTexCoord("metallicRoughnessTexture", tc.metallicRoughnessTexCoord);
        }
        if (sm.normalTexture.has_value()) {
            m.normalTexture   = static_cast<int>(sm.normalTexture->textureIndex);
            m.normalScale     = static_cast<float>(sm.normalTexture->scale);
            tc.normalTexCoord = static_cast<uint32_t>(sm.normalTexture->texCoordIndex);
            warnHighTexCoord("normalTexture", tc.normalTexCoord);
        }
        if (sm.occlusionTexture.has_value()) {
            m.occlusionTexture   = static_cast<int>(sm.occlusionTexture->textureIndex);
            m.occlusionStrength  = static_cast<float>(sm.occlusionTexture->strength);
            tc.occlusionTexCoord = static_cast<uint32_t>(sm.occlusionTexture->texCoordIndex);
            warnHighTexCoord("occlusionTexture", tc.occlusionTexCoord);
        }
        if (sm.emissiveTexture.has_value()) {
            m.emissiveTexture   = static_cast<int>(sm.emissiveTexture->textureIndex);
            tc.emissiveTexCoord = static_cast<uint32_t>(sm.emissiveTexture->texCoordIndex);
            warnHighTexCoord("emissiveTexture", tc.emissiveTexCoord);
        }
        out.materials.push_back(std::move(m));
        out.materialTexCoords.push_back(tc);
    }

    // ------------------------------------------------------------------------
    // 4. Import ALL Meshes & ALL Primitives (Zero truncation, Zero watertight rejection)
    // ------------------------------------------------------------------------
    out.meshes.reserve(asset.meshes.size());
    for (size_t mi = 0; mi < asset.meshes.size(); ++mi) {
        const auto& srcMesh = asset.meshes[mi];
        ImportedMesh dstMesh{};
        dstMesh.meshIndex = static_cast<int>(mi);
        dstMesh.name      = srcMesh.name;
        dstMesh.primitives.reserve(srcMesh.primitives.size());

        for (size_t pi = 0; pi < srcMesh.primitives.size(); ++pi) {
            const auto& sp = srcMesh.primitives[pi];

            // Validate primitive mode (support TRIANGLES, TRIANGLE_STRIP, TRIANGLE_FAN)
            const bool isTri = (sp.type == fastgltf::PrimitiveType::Triangles ||
                                sp.type == fastgltf::PrimitiveType::TriangleStrip ||
                                sp.type == fastgltf::PrimitiveType::TriangleFan);
            if (!isTri) {
                if (options.rejectNonTrianglePrimitives) {
                    pushErr("UNSUPPORTED_PRIMITIVE_MODE",
                            "Primitive topology mode is not triangle-based (POINTS/LINES unsupported)",
                            -1, "", static_cast<int>(mi), static_cast<int>(pi));
                    return out;
                }
                continue;
            }

            // Required POSITION attribute
            const auto posAttr = sp.findAttribute("POSITION");
            if (posAttr == sp.attributes.end()) {
                pushErr("MISSING_POSITION", "Primitive is missing required POSITION attribute",
                        -1, "", static_cast<int>(mi), static_cast<int>(pi));
                return out;
            }
            if (posAttr->accessorIndex >= asset.accessors.size()) {
                pushErr("INVALID_ACCESSOR", "POSITION accessor index out of range",
                        -1, "", static_cast<int>(mi), static_cast<int>(pi), -1,
                        static_cast<int>(posAttr->accessorIndex));
                return out;
            }

            const auto& posAcc = asset.accessors[posAttr->accessorIndex];
            const size_t nV = posAcc.count;
            if (nV == 0) {
                pushErr("EMPTY_PRIMITIVE", "POSITION accessor has 0 vertices",
                        -1, "", static_cast<int>(mi), static_cast<int>(pi), -1,
                        static_cast<int>(posAttr->accessorIndex));
                return out;
            }

            ImportedPrimitive dp{};
            dp.meshIndex      = static_cast<int>(mi);
            dp.primitiveIndex = static_cast<int>(pi);
            dp.name           = srcMesh.name + "_prim" + std::to_string(pi);
            dp.materialIndex  = sp.materialIndex.has_value() ? static_cast<int>(*sp.materialIndex) : -1;

            // Decode POSITION via fastgltf (handles byteStride, interleaved buffers, sparse, all types)
            dp.positions.resize(nV);
            bool badPos = false;
            fastgltf::iterateAccessorWithIndex<fastgltf::math::fvec3>(
                asset, posAcc,
                [&](fastgltf::math::fvec3 v, std::size_t idx) {
                    const Vec3 p{v.x(), v.y(), v.z()};
                    if (!isFiniteFloat(p.x) || !isFiniteFloat(p.y) || !isFiniteFloat(p.z)) {
                        badPos = true;
                        return;
                    }
                    dp.positions[idx] = p;
                }
            );
            if (badPos) {
                pushErr("NON_FINITE_POSITION", "POSITION accessor contains NaN/Inf",
                        -1, "", static_cast<int>(mi), static_cast<int>(pi), -1,
                        static_cast<int>(posAttr->accessorIndex));
                return out;
            }

            // Decode Indices (U8 / U16 / U32) + triangulate strips/fans
            std::vector<uint32_t> rawIdx;
            if (sp.indicesAccessor.has_value()) {
                const size_t iAccIdx = *sp.indicesAccessor;
                if (iAccIdx >= asset.accessors.size()) {
                    pushErr("INVALID_ACCESSOR", "Indices accessor index out of range",
                            -1, "", static_cast<int>(mi), static_cast<int>(pi), -1,
                            static_cast<int>(iAccIdx));
                    return out;
                }
                const auto& iAcc = asset.accessors[iAccIdx];
                rawIdx.resize(iAcc.count);
                bool oob = false;
                fastgltf::iterateAccessorWithIndex<uint32_t>(
                    asset, iAcc,
                    [&](uint32_t val, std::size_t idx) {
                        if (val >= nV) oob = true;
                        rawIdx[idx] = val;
                    }
                );
                if (oob) {
                    pushErr("INDEX_OUT_OF_RANGE", "Primitive index exceeds vertex count",
                            -1, "", static_cast<int>(mi), static_cast<int>(pi), -1,
                            static_cast<int>(iAccIdx));
                    return out;
                }
            } else {
                rawIdx.resize(nV);
                for (size_t i = 0; i < nV; ++i) rawIdx[i] = static_cast<uint32_t>(i);
            }

            if (sp.type == fastgltf::PrimitiveType::Triangles) {
                if (rawIdx.size() < 3 || (rawIdx.size() % 3) != 0) {
                    pushErr("INVALID_INDEX_COUNT", "TRIANGLES primitive index count is not a non-zero multiple of 3",
                            -1, "", static_cast<int>(mi), static_cast<int>(pi));
                    return out;
                }
                dp.indices = std::move(rawIdx);
            } else if (sp.type == fastgltf::PrimitiveType::TriangleStrip) {
                if (rawIdx.size() < 3) {
                    pushErr("INVALID_INDEX_COUNT", "TRIANGLE_STRIP primitive has fewer than 3 indices",
                            -1, "", static_cast<int>(mi), static_cast<int>(pi));
                    return out;
                }
                dp.indices.reserve((rawIdx.size() - 2) * 3);
                for (size_t i = 0; i + 2 < rawIdx.size(); ++i) {
                    if ((i & 1u) == 0u) {
                        dp.indices.push_back(rawIdx[i]);
                        dp.indices.push_back(rawIdx[i + 1]);
                        dp.indices.push_back(rawIdx[i + 2]);
                    } else {
                        dp.indices.push_back(rawIdx[i + 1]);
                        dp.indices.push_back(rawIdx[i]);
                        dp.indices.push_back(rawIdx[i + 2]);
                    }
                }
            } else if (sp.type == fastgltf::PrimitiveType::TriangleFan) {
                if (rawIdx.size() < 3) {
                    pushErr("INVALID_INDEX_COUNT", "TRIANGLE_FAN primitive has fewer than 3 indices",
                            -1, "", static_cast<int>(mi), static_cast<int>(pi));
                    return out;
                }
                dp.indices.reserve((rawIdx.size() - 2) * 3);
                for (size_t i = 1; i + 1 < rawIdx.size(); ++i) {
                    dp.indices.push_back(rawIdx[0]);
                    dp.indices.push_back(rawIdx[i]);
                    dp.indices.push_back(rawIdx[i + 1]);
                }
            }

            // Optional NORMAL (fail closed on out-of-range or mismatched accessor)
            bool hasNormals = false;
            if (const auto attr = sp.findAttribute("NORMAL"); attr != sp.attributes.end()) {
                if (attr->accessorIndex >= asset.accessors.size() ||
                    asset.accessors[attr->accessorIndex].count != nV ||
                    asset.accessors[attr->accessorIndex].type != fastgltf::AccessorType::Vec3) {
                    pushErr("INVALID_ATTRIBUTE_ACCESSOR",
                            "NORMAL accessor is out of range, wrong type, or count != POSITION count",
                            -1, "", static_cast<int>(mi), static_cast<int>(pi), -1,
                            static_cast<int>(attr->accessorIndex));
                    return out;
                }
                dp.normals.resize(nV);
                fastgltf::iterateAccessorWithIndex<fastgltf::math::fvec3>(
                    asset, asset.accessors[attr->accessorIndex],
                    [&](fastgltf::math::fvec3 v, std::size_t idx) {
                        dp.normals[idx] = normalize(Vec3{v.x(), v.y(), v.z()});
                    }
                );
                hasNormals = true;
            }
            if (!hasNormals) {
                computeSmoothNormals(dp);
            }

            // Optional TEXCOORD_0 & TEXCOORD_1 (fail closed on invalid accessor)
            if (const auto attr = sp.findAttribute("TEXCOORD_0"); attr != sp.attributes.end()) {
                if (attr->accessorIndex >= asset.accessors.size() ||
                    asset.accessors[attr->accessorIndex].count != nV ||
                    asset.accessors[attr->accessorIndex].type != fastgltf::AccessorType::Vec2) {
                    pushErr("INVALID_ATTRIBUTE_ACCESSOR",
                            "TEXCOORD_0 accessor is out of range, wrong type, or count != POSITION count",
                            -1, "", static_cast<int>(mi), static_cast<int>(pi), -1,
                            static_cast<int>(attr->accessorIndex));
                    return out;
                }
                dp.uv0.resize(nV);
                fastgltf::iterateAccessorWithIndex<fastgltf::math::fvec2>(
                    asset, asset.accessors[attr->accessorIndex],
                    [&](fastgltf::math::fvec2 v, std::size_t idx) {
                        dp.uv0[idx] = {v.x(), v.y()};
                    }
                );
            }
            if (dp.uv0.empty()) {
                dp.uv0.assign(nV, Vec2{0.0f, 0.0f});
            }

            if (const auto attr = sp.findAttribute("TEXCOORD_1"); attr != sp.attributes.end()) {
                if (attr->accessorIndex >= asset.accessors.size() ||
                    asset.accessors[attr->accessorIndex].count != nV ||
                    asset.accessors[attr->accessorIndex].type != fastgltf::AccessorType::Vec2) {
                    pushErr("INVALID_ATTRIBUTE_ACCESSOR",
                            "TEXCOORD_1 accessor is out of range, wrong type, or count != POSITION count",
                            -1, "", static_cast<int>(mi), static_cast<int>(pi), -1,
                            static_cast<int>(attr->accessorIndex));
                    return out;
                }
                dp.uv1.resize(nV);
                fastgltf::iterateAccessorWithIndex<fastgltf::math::fvec2>(
                    asset, asset.accessors[attr->accessorIndex],
                    [&](fastgltf::math::fvec2 v, std::size_t idx) {
                        dp.uv1[idx] = {v.x(), v.y()};
                    }
                );
            }

            // Optional TANGENT (fail closed on invalid accessor)
            bool hasTangents = false;
            if (const auto attr = sp.findAttribute("TANGENT"); attr != sp.attributes.end()) {
                if (attr->accessorIndex >= asset.accessors.size() ||
                    asset.accessors[attr->accessorIndex].count != nV ||
                    asset.accessors[attr->accessorIndex].type != fastgltf::AccessorType::Vec4) {
                    pushErr("INVALID_ATTRIBUTE_ACCESSOR",
                            "TANGENT accessor is out of range, wrong type, or count != POSITION count",
                            -1, "", static_cast<int>(mi), static_cast<int>(pi), -1,
                            static_cast<int>(attr->accessorIndex));
                    return out;
                }
                dp.tangents.resize(nV);
                fastgltf::iterateAccessorWithIndex<fastgltf::math::fvec4>(
                    asset, asset.accessors[attr->accessorIndex],
                    [&](fastgltf::math::fvec4 v, std::size_t idx) {
                        const Vec3 t = normalize(Vec3{v.x(), v.y(), v.z()});
                        const float w = (v.w() < 0.0f) ? -1.0f : 1.0f;
                        dp.tangents[idx] = {t.x, t.y, t.z, w};
                    }
                );
                hasTangents = true;
            }
            if (!hasTangents) {
                computeTangents(dp);
            }

            // Optional COLOR_0 (VEC3 or VEC4, float or normalized U8/U16; fail closed on invalid accessor)
            if (const auto attr = sp.findAttribute("COLOR_0"); attr != sp.attributes.end()) {
                if (attr->accessorIndex >= asset.accessors.size() ||
                    asset.accessors[attr->accessorIndex].count != nV ||
                    (asset.accessors[attr->accessorIndex].type != fastgltf::AccessorType::Vec3 &&
                     asset.accessors[attr->accessorIndex].type != fastgltf::AccessorType::Vec4)) {
                    pushErr("INVALID_ATTRIBUTE_ACCESSOR",
                            "COLOR_0 accessor is out of range, wrong type, or count != POSITION count",
                            -1, "", static_cast<int>(mi), static_cast<int>(pi), -1,
                            static_cast<int>(attr->accessorIndex));
                    return out;
                }
                const auto& cAcc = asset.accessors[attr->accessorIndex];
                dp.colors.resize(nV);
                if (cAcc.type == fastgltf::AccessorType::Vec3) {
                    fastgltf::iterateAccessorWithIndex<fastgltf::math::fvec3>(
                        asset, cAcc,
                        [&](fastgltf::math::fvec3 v, std::size_t idx) {
                            dp.colors[idx] = {v.x(), v.y(), v.z(), 1.0f};
                        }
                    );
                } else {
                    fastgltf::iterateAccessorWithIndex<fastgltf::math::fvec4>(
                        asset, cAcc,
                        [&](fastgltf::math::fvec4 v, std::size_t idx) {
                            dp.colors[idx] = {v.x(), v.y(), v.z(), v.w()};
                        }
                    );
                }
            }

            // Optional JOINTS_0/WEIGHTS_0 + JOINTS_1/WEIGHTS_1 (4-bone or 8-bone) with deterministic sum==1.0 normalization
            const auto jntAttr  = sp.findAttribute("JOINTS_0");
            const auto wgtAttr  = sp.findAttribute("WEIGHTS_0");
            const auto jnt1Attr = sp.findAttribute("JOINTS_1");
            const auto wgt1Attr = sp.findAttribute("WEIGHTS_1");
            if ((jntAttr != sp.attributes.end()) != (wgtAttr != sp.attributes.end())) {
                pushErr("INCOMPLETE_SKIN_ATTRIBUTES",
                        "Primitive specifies only one of JOINTS_0 / WEIGHTS_0",
                        -1, "", static_cast<int>(mi), static_cast<int>(pi));
                return out;
            }
            if ((jnt1Attr != sp.attributes.end()) != (wgt1Attr != sp.attributes.end())) {
                pushErr("INCOMPLETE_SKIN_ATTRIBUTES",
                        "Primitive specifies only one of JOINTS_1 / WEIGHTS_1",
                        -1, "", static_cast<int>(mi), static_cast<int>(pi));
                return out;
            }
            if (jntAttr != sp.attributes.end() && wgtAttr != sp.attributes.end()) {
                if (jntAttr->accessorIndex >= asset.accessors.size() ||
                    wgtAttr->accessorIndex >= asset.accessors.size()) {
                    pushErr("INVALID_ACCESSOR", "JOINTS_0 or WEIGHTS_0 accessor index out of range",
                            -1, "", static_cast<int>(mi), static_cast<int>(pi));
                    return out;
                }
                const auto& jAcc = asset.accessors[jntAttr->accessorIndex];
                const auto& wAcc = asset.accessors[wgtAttr->accessorIndex];
                if (jAcc.count != nV || wAcc.count != nV) {
                    pushErr("SKIN_ATTRIBUTE_COUNT_MISMATCH",
                            "JOINTS_0/WEIGHTS_0 count does not match POSITION count",
                            -1, "", static_cast<int>(mi), static_cast<int>(pi), -1,
                            static_cast<int>(jntAttr->accessorIndex));
                    return out;
                }
                dp.hasSkin = true;
                dp.joints.resize(nV, {0, 0, 0, 0});
                dp.weights.resize(nV, {1.0f, 0.0f, 0.0f, 0.0f});

                fastgltf::iterateAccessorWithIndex<fastgltf::math::u16vec4>(
                    asset, jAcc,
                    [&](fastgltf::math::u16vec4 v, std::size_t idx) {
                        dp.joints[idx] = {v.x(), v.y(), v.z(), v.w()};
                    }
                );

                bool has_set1 = (jnt1Attr != sp.attributes.end() && wgt1Attr != sp.attributes.end());
                if (has_set1) {
                    if (jnt1Attr->accessorIndex >= asset.accessors.size() ||
                        wgt1Attr->accessorIndex >= asset.accessors.size()) {
                        pushErr("INVALID_ACCESSOR", "JOINTS_1 or WEIGHTS_1 accessor index out of range",
                                -1, "", static_cast<int>(mi), static_cast<int>(pi));
                        return out;
                    }
                    const auto& j1Acc = asset.accessors[jnt1Attr->accessorIndex];
                    const auto& w1Acc = asset.accessors[wgt1Attr->accessorIndex];
                    if (j1Acc.count != nV || w1Acc.count != nV) {
                        pushErr("SKIN_ATTRIBUTE_COUNT_MISMATCH",
                                "JOINTS_1/WEIGHTS_1 count does not match POSITION count",
                                -1, "", static_cast<int>(mi), static_cast<int>(pi), -1,
                                static_cast<int>(jnt1Attr->accessorIndex));
                        return out;
                    }
                    dp.hasSkin8 = true;
                    dp.joints1.resize(nV, {0, 0, 0, 0});
                    dp.weights1.resize(nV, {0.0f, 0.0f, 0.0f, 0.0f});
                    fastgltf::iterateAccessorWithIndex<fastgltf::math::u16vec4>(
                        asset, j1Acc,
                        [&](fastgltf::math::u16vec4 v, std::size_t idx) {
                            dp.joints1[idx] = {v.x(), v.y(), v.z(), v.w()};
                        }
                    );
                }

                bool badWeight = false;
                fastgltf::iterateAccessorWithIndex<fastgltf::math::fvec4>(
                    asset, wAcc,
                    [&](fastgltf::math::fvec4 v, std::size_t idx) {
                        float w[4] = {v.x(), v.y(), v.z(), v.w()};
                        for (int k = 0; k < 4; ++k) {
                            if (!isFiniteFloat(w[k])) { badWeight = true; return; }
                            if (w[k] < 0.0f) w[k] = 0.0f;
                        }
                        dp.weights[idx] = {w[0], w[1], w[2], w[3]};
                    }
                );
                if (badWeight) {
                    pushErr("NON_FINITE_WEIGHT", "WEIGHTS_0 accessor contains NaN/Inf",
                            -1, "", static_cast<int>(mi), static_cast<int>(pi), -1,
                            static_cast<int>(wgtAttr->accessorIndex));
                    return out;
                }
                if (has_set1) {
                    const auto& w1Acc = asset.accessors[wgt1Attr->accessorIndex];
                    fastgltf::iterateAccessorWithIndex<fastgltf::math::fvec4>(
                        asset, w1Acc,
                        [&](fastgltf::math::fvec4 v, std::size_t idx) {
                            float w[4] = {v.x(), v.y(), v.z(), v.w()};
                            for (int k = 0; k < 4; ++k) {
                                if (!isFiniteFloat(w[k])) { badWeight = true; return; }
                                if (w[k] < 0.0f) w[k] = 0.0f;
                            }
                            dp.weights1[idx] = {w[0], w[1], w[2], w[3]};
                        }
                    );
                    if (badWeight) {
                        pushErr("NON_FINITE_WEIGHT", "WEIGHTS_1 accessor contains NaN/Inf",
                                -1, "", static_cast<int>(mi), static_cast<int>(pi), -1,
                                static_cast<int>(wgt1Attr->accessorIndex));
                        return out;
                    }
                }

                // Deterministic normalization across all active influences (4-bone or 8-bone)
                for (size_t idx = 0; idx < nV; ++idx) {
                    float w8[8] = {
                        dp.weights[idx][0], dp.weights[idx][1], dp.weights[idx][2], dp.weights[idx][3],
                        has_set1 ? dp.weights1[idx][0] : 0.0f,
                        has_set1 ? dp.weights1[idx][1] : 0.0f,
                        has_set1 ? dp.weights1[idx][2] : 0.0f,
                        has_set1 ? dp.weights1[idx][3] : 0.0f
                    };
                    const int nInf = has_set1 ? 8 : 4;
                    const float sum = ((w8[0] + w8[1]) + (w8[2] + w8[3])) +
                                      ((w8[4] + w8[5]) + (w8[6] + w8[7]));
                    if (sum <= 1e-6f) {
                        dp.weights[idx] = {1.0f, 0.0f, 0.0f, 0.0f};
                        if (has_set1) dp.weights1[idx] = {0.0f, 0.0f, 0.0f, 0.0f};
                        ++dp.weightsNormalizedCount;
                    } else if (std::fabs(sum - 1.0f) > 1e-5f) {
                        const float invSum = 1.0f / sum;
                        int maxK = 0;
                        for (int k = 0; k < nInf; ++k) {
                            w8[k] *= invSum;
                            if (w8[k] > w8[maxK]) maxK = k;
                        }
                        float others = 0.0f;
                        for (int k = 0; k < nInf; ++k) {
                            if (k != maxK) others += w8[k];
                        }
                        w8[maxK] = std::max(0.0f, 1.0f - others);
                        dp.weights[idx] = {w8[0], w8[1], w8[2], w8[3]};
                        if (has_set1) dp.weights1[idx] = {w8[4], w8[5], w8[6], w8[7]};
                        ++dp.weightsNormalizedCount;
                    }
                }
            }

            // Optional primitive morph targets (POSITION, NORMAL, TANGENT deltas) + mesh default weights
            if (!sp.targets.empty()) {
                dp.morphTargets.reserve(sp.targets.size());
                for (size_t ti = 0; ti < sp.targets.size(); ++ti) {
                    ImportedMorphTarget mt{};
                    mt.name = "morph_" + std::to_string(ti);
                    mt.deltaPositions.assign(nV, Vec3{0.0f, 0.0f, 0.0f});
                    mt.deltaNormals.assign(nV, Vec3{0.0f, 0.0f, 0.0f});
                    mt.deltaTangents.assign(nV, Vec3{0.0f, 0.0f, 0.0f});

                    if (const auto tPos = sp.findTargetAttribute(ti, "POSITION");
                        tPos != sp.targets[ti].end()) {
                        if (tPos->accessorIndex >= asset.accessors.size() ||
                            asset.accessors[tPos->accessorIndex].count != nV) {
                            pushErr("INVALID_MORPH_ACCESSOR",
                                    "Morph target POSITION accessor invalid or count mismatch",
                                    -1, "", static_cast<int>(mi), static_cast<int>(pi), -1,
                                    static_cast<int>(tPos->accessorIndex));
                            return out;
                        }
                        bool badMorph = false;
                        fastgltf::iterateAccessorWithIndex<fastgltf::math::fvec3>(
                            asset, asset.accessors[tPos->accessorIndex],
                            [&](fastgltf::math::fvec3 v, std::size_t idx) {
                                // Keep morph deltas in unscaled mesh-local coordinates matching dp.positions
                                // (worldMatrix / skinMat apply options.unitScale uniformly).
                                const float px = v.x();
                                const float py = v.y();
                                const float pz = v.z();
                                if (!isFiniteFloat(px) || !isFiniteFloat(py) || !isFiniteFloat(pz)) {
                                    badMorph = true;
                                    return;
                                }
                                mt.deltaPositions[idx] = {px, py, pz};
                            }
                        );
                        if (badMorph) {
                            pushErr("NON_FINITE_MORPH_DELTA",
                                    "Morph target POSITION delta contains NaN/Inf",
                                    -1, "", static_cast<int>(mi), static_cast<int>(pi), -1,
                                    static_cast<int>(tPos->accessorIndex));
                            return out;
                        }
                    }

                    if (const auto tNrm = sp.findTargetAttribute(ti, "NORMAL");
                        tNrm != sp.targets[ti].end()) {
                        if (tNrm->accessorIndex >= asset.accessors.size() ||
                            asset.accessors[tNrm->accessorIndex].count != nV) {
                            pushErr("INVALID_MORPH_ACCESSOR",
                                    "Morph target NORMAL accessor invalid or count mismatch",
                                    -1, "", static_cast<int>(mi), static_cast<int>(pi), -1,
                                    static_cast<int>(tNrm->accessorIndex));
                            return out;
                        }
                        fastgltf::iterateAccessorWithIndex<fastgltf::math::fvec3>(
                            asset, asset.accessors[tNrm->accessorIndex],
                            [&](fastgltf::math::fvec3 v, std::size_t idx) {
                                if (isFiniteFloat(v.x()) && isFiniteFloat(v.y()) && isFiniteFloat(v.z())) {
                                    mt.deltaNormals[idx] = {v.x(), v.y(), v.z()};
                                }
                            }
                        );
                    }

                    if (const auto tTan = sp.findTargetAttribute(ti, "TANGENT");
                        tTan != sp.targets[ti].end()) {
                        if (tTan->accessorIndex >= asset.accessors.size() ||
                            asset.accessors[tTan->accessorIndex].count != nV) {
                            pushErr("INVALID_MORPH_ACCESSOR",
                                    "Morph target TANGENT accessor invalid or count mismatch",
                                    -1, "", static_cast<int>(mi), static_cast<int>(pi), -1,
                                    static_cast<int>(tTan->accessorIndex));
                            return out;
                        }
                        fastgltf::iterateAccessorWithIndex<fastgltf::math::fvec3>(
                            asset, asset.accessors[tTan->accessorIndex],
                            [&](fastgltf::math::fvec3 v, std::size_t idx) {
                                if (isFiniteFloat(v.x()) && isFiniteFloat(v.y()) && isFiniteFloat(v.z())) {
                                    mt.deltaTangents[idx] = {v.x(), v.y(), v.z()};
                                }
                            }
                        );
                    }

                    dp.morphTargets.push_back(std::move(mt));
                }
                dp.defaultMorphWeights.assign(dp.morphTargets.size(), 0.0f);
                for (size_t ti = 0; ti < std::min(dp.defaultMorphWeights.size(), srcMesh.weights.size()); ++ti) {
                    const float w = static_cast<float>(srcMesh.weights[ti]);
                    dp.defaultMorphWeights[ti] = isFiniteFloat(w) ? w : 0.0f;
                }
            }

            // Diagnostic topology audit (NEVER rejects low-poly or open/non-watertight surfaces!)
            computeTopologyDiagnostics(dp);

            // Optimize with meshoptimizer (vertex cache + fetch remap + meshlets)
            if (options.optimizeWithMeshopt) {
                optimizePrimitiveWithMeshopt(dp);
                computeTopologyDiagnostics(dp); // Refresh vertex count if unused verts were compacted
            }

            out.totalPrimitives += 1;
            out.totalVertices   += static_cast<uint32_t>(dp.positions.size());
            out.totalTriangles  += static_cast<uint32_t>(dp.indices.size() / 3);
            out.totalMeshlets   += static_cast<uint32_t>(dp.meshlets.meshlets.size());

            dstMesh.primitives.push_back(std::move(dp));
        }
        dstMesh.defaultMorphWeights.reserve(srcMesh.weights.size());
        for (const auto w : srcMesh.weights) {
            const float fw = static_cast<float>(w);
            dstMesh.defaultMorphWeights.push_back(isFiniteFloat(fw) ? fw : 0.0f);
        }

        out.meshes.push_back(std::move(dstMesh));
    }

    // ------------------------------------------------------------------------
    // 5. Build Draw Instances & Validate Joint Bounds Against Attached Skins
    // ------------------------------------------------------------------------
    for (const auto& nd : out.nodes) {
        if (nd.meshIndex < 0) continue;
        if (static_cast<size_t>(nd.meshIndex) >= out.meshes.size()) {
            pushErr("INVALID_NODE_MESH", "Node mesh index out of range",
                    nd.nodeIndex, nd.name, nd.meshIndex);
            return out;
        }
        if (nd.skinIndex >= 0 && static_cast<size_t>(nd.skinIndex) >= out.skins.size()) {
            pushErr("INVALID_NODE_SKIN", "Node skin index out of range",
                    nd.nodeIndex, nd.name, nd.meshIndex, -1, nd.skinIndex);
            return out;
        }

        out.drawInstances.push_back(DrawInstance{nd.nodeIndex, nd.meshIndex, nd.skinIndex, nd.worldMatrix});

        const auto& mesh = out.meshes[static_cast<size_t>(nd.meshIndex)];
        for (const auto& prim : mesh.primitives) {
            // Update scene AABB with world-transformed primitive AABB corners
            const Vec3& lo = prim.topology.aabb.lo;
            const Vec3& hi = prim.topology.aabb.hi;
            if (lo.x <= hi.x) {
                for (int cx = 0; cx < 2; ++cx) {
                    for (int cy = 0; cy < 2; ++cy) {
                        for (int cz = 0; cz < 2; ++cz) {
                            const Vec3 corner{cx ? hi.x : lo.x, cy ? hi.y : lo.y, cz ? hi.z : lo.z};
                            out.sceneBounds.expand(nd.worldMatrix.transformPoint(corner));
                        }
                    }
                }
            }

            if (nd.skinIndex >= 0 && prim.hasSkin) {
                const size_t nJoints = out.skins[static_cast<size_t>(nd.skinIndex)].jointNodeIndices.size();
                for (size_t v = 0; v < prim.joints.size(); ++v) {
                    for (int k = 0; k < 4; ++k) {
                        if (prim.weights[v][static_cast<size_t>(k)] > 0.0f &&
                            prim.joints[v][static_cast<size_t>(k)] >= nJoints) {
                            pushErr("JOINT_INDEX_OUT_OF_RANGE",
                                    "Vertex JOINTS_0 references joint index >= skin joint count",
                                    nd.nodeIndex, nd.name, nd.meshIndex, prim.primitiveIndex, nd.skinIndex);
                            return out;
                        }
                    }
                    if (prim.hasSkin8 && v < prim.joints1.size() && v < prim.weights1.size()) {
                        for (int k = 0; k < 4; ++k) {
                            if (prim.weights1[v][static_cast<size_t>(k)] > 0.0f &&
                                prim.joints1[v][static_cast<size_t>(k)] >= nJoints) {
                                pushErr("JOINT_INDEX_OUT_OF_RANGE",
                                        "Vertex JOINTS_1 references joint index >= skin joint count",
                                        nd.nodeIndex, nd.name, nd.meshIndex, prim.primitiveIndex, nd.skinIndex);
                                return out;
                            }
                        }
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // 6. Import ALL Animation Clips (STEP / LINEAR / CUBICSPLINE)
    // ------------------------------------------------------------------------
    out.animations.reserve(asset.animations.size());
    for (size_t ai = 0; ai < asset.animations.size(); ++ai) {
        const auto& sa = asset.animations[ai];
        ImportedAnimClip clip{};
        clip.clipIndex = static_cast<int>(ai);
        clip.name      = sa.name.empty() ? ("clip_" + std::to_string(ai)) : sa.name;

        for (size_t ci = 0; ci < sa.channels.size(); ++ci) {
            const auto& sc = sa.channels[ci];
            if (!sc.nodeIndex.has_value()) continue;
            if (*sc.nodeIndex >= out.nodes.size()) {
                pushErr("INVALID_ANIM_TARGET_NODE", "Animation channel target node out of range",
                        static_cast<int>(*sc.nodeIndex));
                return out;
            }
            if (sc.samplerIndex >= sa.samplers.size()) {
                pushErr("INVALID_ANIM_SAMPLER", "Animation channel sampler index out of range",
                        static_cast<int>(*sc.nodeIndex));
                return out;
            }
            const auto& ss = sa.samplers[sc.samplerIndex];
            if (ss.inputAccessor >= asset.accessors.size() || ss.outputAccessor >= asset.accessors.size()) {
                pushErr("INVALID_ANIM_ACCESSOR", "Animation sampler accessor index out of range",
                        static_cast<int>(*sc.nodeIndex), "", -1, -1, -1, static_cast<int>(ss.inputAccessor));
                return out;
            }

            ImportedAnimChannel ch{};
            ch.targetNode = static_cast<int>(*sc.nodeIndex);
            switch (sc.path) {
                case fastgltf::AnimationPath::Translation: ch.path = AnimPath::Translation; ch.components = 3; break;
                case fastgltf::AnimationPath::Rotation:    ch.path = AnimPath::Rotation;    ch.components = 4; break;
                case fastgltf::AnimationPath::Scale:       ch.path = AnimPath::Scale;       ch.components = 3; break;
                case fastgltf::AnimationPath::Weights:     ch.path = AnimPath::Weights;     ch.components = 1; break;
            }
            switch (ss.interpolation) {
                case fastgltf::AnimationInterpolation::Step:        ch.interpolation = AnimInterpolation::Step;        break;
                case fastgltf::AnimationInterpolation::Linear:      ch.interpolation = AnimInterpolation::Linear;      break;
                case fastgltf::AnimationInterpolation::CubicSpline: ch.interpolation = AnimInterpolation::CubicSpline; break;
            }

            const auto& inAcc  = asset.accessors[ss.inputAccessor];
            const auto& outAcc = asset.accessors[ss.outputAccessor];
            ch.times.resize(inAcc.count);
            fastgltf::iterateAccessorWithIndex<float>(
                asset, inAcc,
                [&](float t, std::size_t idx) {
                    ch.times[idx] = t;
                    if (t > clip.durationSec) clip.durationSec = t;
                }
            );

            if (ch.path == AnimPath::Translation || ch.path == AnimPath::Scale) {
                ch.values.resize(outAcc.count * 3);
                fastgltf::iterateAccessorWithIndex<fastgltf::math::fvec3>(
                    asset, outAcc,
                    [&](fastgltf::math::fvec3 v, std::size_t idx) {
                        ch.values[idx * 3 + 0] = v.x();
                        ch.values[idx * 3 + 1] = v.y();
                        ch.values[idx * 3 + 2] = v.z();
                    }
                );
            } else if (ch.path == AnimPath::Rotation) {
                ch.values.resize(outAcc.count * 4);
                fastgltf::iterateAccessorWithIndex<fastgltf::math::fvec4>(
                    asset, outAcc,
                    [&](fastgltf::math::fvec4 v, std::size_t idx) {
                        ch.values[idx * 4 + 0] = v.x();
                        ch.values[idx * 4 + 1] = v.y();
                        ch.values[idx * 4 + 2] = v.z();
                        ch.values[idx * 4 + 3] = v.w();
                    }
                );
            } else {
                // Morph target weights (SCALAR stream)
                const size_t nK = std::max<size_t>(1, ch.times.size());
                const size_t mult = (ch.interpolation == AnimInterpolation::CubicSpline) ? 3u : 1u;
                ch.components = static_cast<uint32_t>(std::max<size_t>(1, outAcc.count / (nK * mult)));
                ch.values.resize(outAcc.count);
                fastgltf::iterateAccessorWithIndex<float>(
                    asset, outAcc,
                    [&](float v, std::size_t idx) { ch.values[idx] = v; }
                );
            }

            const size_t mult = (ch.interpolation == AnimInterpolation::CubicSpline) ? 3u : 1u;
            const size_t expectedFloats = ch.times.size() * mult * ch.components;
            if (ch.times.empty() || ch.values.size() < expectedFloats) {
                pushErr("INVALID_ANIM_KEYFRAMES",
                        "Animation output keyframe count does not match input times and interpolation mode",
                        ch.targetNode, out.nodes[static_cast<size_t>(ch.targetNode)].name,
                        -1, -1, -1, static_cast<int>(ss.outputAccessor));
                return out;
            }

            clip.channels.push_back(std::move(ch));
        }
        out.animations.push_back(std::move(clip));
    }

    out.ok = out.errors.empty();
    if (out.ok) {
        out.contentHashXxh3 = computeImportedAssetHash(out);
    }
    return out;
}

std::string mapFastgltfErrorCode(fastgltf::Error err) {
    switch (err) {
        case fastgltf::Error::MissingExtensions:
        case fastgltf::Error::UnknownRequiredExtension:
            return "UNSUPPORTED_REQUIRED_EXTENSION";
        case fastgltf::Error::InvalidGLB:
        case fastgltf::Error::InvalidJson:
        case fastgltf::Error::InvalidGltf:
            return "INVALID_GLTF_FORMAT";
        case fastgltf::Error::InvalidPath:
        case fastgltf::Error::InvalidFileData:
            return "FILE_IO_ERROR";
        case fastgltf::Error::MissingExternalFile:
            return "MISSING_EXTERNAL_BUFFER";
        default:
            return "GLTF_PARSE_ERROR";
    }
}

#endif // AE_HAS_FASTGLTF

} // namespace

// ============================================================================
// Public Entry Points
// ============================================================================

ImportedGltfAsset importGltfFile(const std::string& path, const GltfImportOptions& options) {
    ImportedGltfAsset out{};
    out.sourcePath = path;
#ifndef AE_HAS_FASTGLTF
    GltfError e{};
    e.code = "FASTGLTF_DISABLED";
    e.message = "ae_geo was compiled without AE_HAS_FASTGLTF";
    e.filePath = path;
    out.errors.push_back(std::move(e));
    return out;
#else
    const std::filesystem::path fsPath(path);
    std::filesystem::path baseDir = fsPath.parent_path();
    if (baseDir.empty()) {
        baseDir = ".";
    }
    auto dataRes = fastgltf::GltfDataBuffer::FromPath(fsPath);
    if (dataRes.error() != fastgltf::Error::None) {
        GltfError e{};
        e.code     = mapFastgltfErrorCode(dataRes.error());
        e.message  = std::string("Failed to read glTF/GLB file: ") + std::string(fastgltf::getErrorMessage(dataRes.error()));
        e.filePath = path;
        out.errors.push_back(std::move(e));
        return out;
    }

    fastgltf::Parser parser(fastgltf::Extensions::None);
    constexpr auto loadOpts = fastgltf::Options::LoadExternalBuffers;
    auto assetRes = parser.loadGltf(dataRes.get(), baseDir, loadOpts);
    if (assetRes.error() != fastgltf::Error::None) {
        GltfError e{};
        e.code     = mapFastgltfErrorCode(assetRes.error());
        e.message  = std::string("fastgltf parse failed: ") + std::string(fastgltf::getErrorMessage(assetRes.error()));
        e.filePath = path;
        out.errors.push_back(std::move(e));
        return out;
    }

    return processFastgltfAsset(assetRes.get(), path, baseDir, options);
#endif
}

ImportedGltfAsset importGlbMemory(const uint8_t* data, size_t size,
                                  const std::string& virtualPath,
                                  const GltfImportOptions& options) {
    ImportedGltfAsset out{};
    out.sourcePath = virtualPath;
    if (data == nullptr || size < 12) {
        GltfError e{};
        e.code     = "INVALID_GLTF_FORMAT";
        e.message  = "GLB memory buffer is null or smaller than 12-byte header";
        e.filePath = virtualPath;
        out.errors.push_back(std::move(e));
        return out;
    }
#ifndef AE_HAS_FASTGLTF
    GltfError e{};
    e.code = "FASTGLTF_DISABLED";
    e.message = "ae_geo was compiled without AE_HAS_FASTGLTF";
    e.filePath = virtualPath;
    out.errors.push_back(std::move(e));
    return out;
#else
    auto dataRes = fastgltf::GltfDataBuffer::FromBytes(reinterpret_cast<const std::byte*>(data), size);
    if (dataRes.error() != fastgltf::Error::None) {
        GltfError e{};
        e.code     = mapFastgltfErrorCode(dataRes.error());
        e.message  = std::string("Failed to wrap GLB bytes: ") + std::string(fastgltf::getErrorMessage(dataRes.error()));
        e.filePath = virtualPath;
        out.errors.push_back(std::move(e));
        return out;
    }

    fastgltf::Parser parser(fastgltf::Extensions::None);
    auto assetRes = parser.loadGltfBinary(dataRes.get(), std::filesystem::path{}, fastgltf::Options::None);
    if (assetRes.error() != fastgltf::Error::None) {
        GltfError e{};
        e.code     = mapFastgltfErrorCode(assetRes.error());
        e.message  = std::string("fastgltf binary parse failed: ") + std::string(fastgltf::getErrorMessage(assetRes.error()));
        e.filePath = virtualPath;
        out.errors.push_back(std::move(e));
        return out;
    }

    return processFastgltfAsset(assetRes.get(), virtualPath, std::filesystem::path{}, options);
#endif
}

bool sampleAnimClipForNode(const ImportedAnimClip& clip, int nodeIndex, float timeSec,
                           Vec3& ioT, Quat& ioR, Vec3& ioS) noexcept {
    bool touched = false;
    for (const auto& ch : clip.channels) {
        if (ch.targetNode != nodeIndex || ch.times.empty()) continue;
        if (ch.path == AnimPath::Weights) continue;

        const size_t nK = ch.times.size();
        size_t i0 = 0, i1 = 0;
        float alpha = 0.0f;
        float dt = 0.0f;

        if (nK == 1 || timeSec <= ch.times.front()) {
            i0 = i1 = 0;
            alpha = 0.0f;
        } else if (timeSec >= ch.times.back()) {
            i0 = i1 = nK - 1;
            alpha = 0.0f;
        } else {
            auto it = std::upper_bound(ch.times.begin(), ch.times.end(), timeSec);
            i1 = static_cast<size_t>(std::distance(ch.times.begin(), it));
            i0 = (i1 > 0) ? (i1 - 1) : 0;
            dt = ch.times[i1] - ch.times[i0];
            alpha = (dt > 1e-8f) ? clamp01((timeSec - ch.times[i0]) / dt) : 0.0f;
        }

        const uint32_t C = ch.components;
        float res[4] = {0.0f, 0.0f, 0.0f, 1.0f};

        if (ch.interpolation == AnimInterpolation::Step || i0 == i1) {
            const size_t stride = (ch.interpolation == AnimInterpolation::CubicSpline) ? (3u * C) : C;
            const size_t valOff = (ch.interpolation == AnimInterpolation::CubicSpline) ? C : 0u;
            const size_t base = i0 * stride + valOff;
            for (uint32_t k = 0; k < C; ++k) res[k] = ch.values[base + k];
        } else if (ch.interpolation == AnimInterpolation::Linear) {
            const float* v0 = &ch.values[i0 * C];
            const float* v1 = &ch.values[i1 * C];
            if (ch.path == AnimPath::Rotation) {
                Quat q0{v0[0], v0[1], v0[2], v0[3]};
                Quat q1{v1[0], v1[1], v1[2], v1[3]};
                if (dot(q0, q1) < 0.0f) q1 = q1 * -1.0f;
                const Quat q = Quat::normalize(q0 * (1.0f - alpha) + q1 * alpha);
                res[0] = q.x; res[1] = q.y; res[2] = q.z; res[3] = q.w;
            } else {
                for (uint32_t k = 0; k < C; ++k) {
                    res[k] = v0[k] + (v1[k] - v0[k]) * alpha;
                }
            }
        } else {
            // glTF 2.0 CubicSpline Hermite basis:
            // p(t) = (2t^3 - 3t^2 + 1) v0 + dt (t^3 - 2t^2 + t) b0 + (-2t^3 + 3t^2) v1 + dt (t^3 - t^2) a1
            const float t  = alpha;
            const float t2 = t * t;
            const float t3 = t2 * t;
            const float h00 = 2.0f * t3 - 3.0f * t2 + 1.0f;
            const float h10 = (t3 - 2.0f * t2 + t) * dt;
            const float h01 = -2.0f * t3 + 3.0f * t2;
            const float h11 = (t3 - t2) * dt;

            const size_t stride = 3u * C;
            const float* v0 = &ch.values[i0 * stride + C];
            const float* b0 = &ch.values[i0 * stride + 2u * C];
            const float* a1 = &ch.values[i1 * stride + 0u];
            const float* v1 = &ch.values[i1 * stride + C];

            for (uint32_t k = 0; k < C; ++k) {
                res[k] = h00 * v0[k] + h10 * b0[k] + h01 * v1[k] + h11 * a1[k];
            }
            if (ch.path == AnimPath::Rotation) {
                const Quat q = Quat::normalize(Quat{res[0], res[1], res[2], res[3]});
                res[0] = q.x; res[1] = q.y; res[2] = q.z; res[3] = q.w;
            }
        }

        if (ch.path == AnimPath::Translation) {
            ioT = {res[0], res[1], res[2]};
            touched = true;
        } else if (ch.path == AnimPath::Rotation) {
            ioR = Quat::normalize(Quat{res[0], res[1], res[2], res[3]});
            touched = true;
        } else if (ch.path == AnimPath::Scale) {
            ioS = {res[0], res[1], res[2]};
            touched = true;
        }
    }
    return touched;
}

void extractWorldCollisionMesh(const ImportedGltfAsset& asset,
                               std::vector<Vec3>& outPositions,
                               std::vector<uint32_t>& outIndices) {
    outPositions.clear();
    outIndices.clear();
    for (const auto& inst : asset.drawInstances) {
        if (inst.meshIndex < 0 || static_cast<size_t>(inst.meshIndex) >= asset.meshes.size()) continue;
        const auto& mesh = asset.meshes[static_cast<size_t>(inst.meshIndex)];

        // Detect negative determinant (mirrored transform) so triangle winding remains outward
        const Vec3 c0{inst.worldMatrix.m[0], inst.worldMatrix.m[1], inst.worldMatrix.m[2]};
        const Vec3 c1{inst.worldMatrix.m[4], inst.worldMatrix.m[5], inst.worldMatrix.m[6]};
        const Vec3 c2{inst.worldMatrix.m[8], inst.worldMatrix.m[9], inst.worldMatrix.m[10]};
        const bool flipWinding = (dot(c0, cross(c1, c2)) < 0.0f);

        for (const auto& prim : mesh.primitives) {
            const uint32_t baseV = static_cast<uint32_t>(outPositions.size());
            outPositions.reserve(outPositions.size() + prim.positions.size());
            for (const auto& p : prim.positions) {
                outPositions.push_back(inst.worldMatrix.transformPoint(p));
            }
            outIndices.reserve(outIndices.size() + prim.indices.size());
            for (size_t t = 0; t + 2 < prim.indices.size(); t += 3) {
                const uint32_t i0 = baseV + prim.indices[t + 0];
                const uint32_t i1 = baseV + prim.indices[t + 1];
                const uint32_t i2 = baseV + prim.indices[t + 2];
                if (flipWinding) {
                    outIndices.push_back(i0);
                    outIndices.push_back(i2);
                    outIndices.push_back(i1);
                } else {
                    outIndices.push_back(i0);
                    outIndices.push_back(i1);
                    outIndices.push_back(i2);
                }
            }
        }
    }
}

uint64_t computeImportedAssetHash(const ImportedGltfAsset& asset) {
    std::vector<uint8_t> buf;
    buf.reserve(65536);
    ae::core::LeWriter w(buf);

    auto writeStr = [&](const std::string& s) {
        w.write_u32(static_cast<uint32_t>(s.size()));
        w.write_bytes(s.data(), s.size());
    };
    auto writeVec3 = [&](const Vec3& v) {
        w.write_f32(v.x); w.write_f32(v.y); w.write_f32(v.z);
    };
    auto writeVec4 = [&](const Vec4& v) {
        w.write_f32(v.x); w.write_f32(v.y); w.write_f32(v.z); w.write_f32(v.w);
    };
    auto writeMat4 = [&](const Mat4& m) {
        for (int i = 0; i < 16; ++i) w.write_f32(m.m[i]);
    };

    writeStr(asset.coordinateSystem);
    w.write_f32(asset.unitScale);

    // Nodes
    w.write_u32(static_cast<uint32_t>(asset.nodes.size()));
    for (const auto& nd : asset.nodes) {
        w.write_i32(nd.nodeIndex);
        writeStr(nd.name);
        w.write_i32(nd.parentIndex);
        w.write_i32(nd.meshIndex);
        w.write_i32(nd.skinIndex);
        writeMat4(nd.localMatrix);
        writeMat4(nd.worldMatrix);
    }

    // Skins
    w.write_u32(static_cast<uint32_t>(asset.skins.size()));
    for (const auto& sk : asset.skins) {
        w.write_i32(sk.skinIndex);
        writeStr(sk.name);
        w.write_i32(sk.skeletonRootNode);
        w.write_u32(static_cast<uint32_t>(sk.jointNodeIndices.size()));
        for (int j : sk.jointNodeIndices) w.write_i32(j);
        for (const auto& ibm : sk.inverseBindMatrices) writeMat4(ibm);
    }

    // Meshes & Primitives
    w.write_u32(static_cast<uint32_t>(asset.meshes.size()));
    for (const auto& ms : asset.meshes) {
        w.write_i32(ms.meshIndex);
        writeStr(ms.name);
        w.write_u32(static_cast<uint32_t>(ms.primitives.size()));
        for (const auto& pr : ms.primitives) {
            w.write_i32(pr.primitiveIndex);
            w.write_i32(pr.materialIndex);
            w.write_u32(static_cast<uint32_t>(pr.positions.size()));
            for (const auto& p : pr.positions) writeVec3(p);
            for (const auto& n : pr.normals)   writeVec3(n);
            for (const auto& t : pr.tangents)  writeVec4(t);
            for (const auto& u : pr.uv0)       { w.write_f32(u.x); w.write_f32(u.y); }
            w.write_u32(static_cast<uint32_t>(pr.uv1.size()));
            for (const auto& u : pr.uv1)       { w.write_f32(u.x); w.write_f32(u.y); }
            w.write_u8(pr.hasSkin ? 1u : 0u);
            if (pr.hasSkin) {
                for (const auto& j : pr.joints) {
                    for (int k = 0; k < 4; ++k) w.write_u16(j[static_cast<size_t>(k)]);
                }
                for (const auto& wt : pr.weights) {
                    for (int k = 0; k < 4; ++k) w.write_f32(wt[static_cast<size_t>(k)]);
                }
                if (pr.hasSkin8) {
                    w.write_u8(1u);
                    for (const auto& j : pr.joints1) {
                        for (int k = 0; k < 4; ++k) w.write_u16(j[static_cast<size_t>(k)]);
                    }
                    for (const auto& wt : pr.weights1) {
                        for (int k = 0; k < 4; ++k) w.write_f32(wt[static_cast<size_t>(k)]);
                    }
                }
            }
            if (!pr.morphTargets.empty()) {
                w.write_u32(static_cast<uint32_t>(pr.morphTargets.size()));
                for (const auto& mt : pr.morphTargets) {
                    for (const auto& dp : mt.deltaPositions) writeVec3(dp);
                    for (const auto& dn : mt.deltaNormals)   writeVec3(dn);
                    for (const auto& dt : mt.deltaTangents)  writeVec3(dt);
                }
            }
            w.write_u32(static_cast<uint32_t>(pr.indices.size()));
            for (uint32_t idx : pr.indices) w.write_u32(idx);
            w.write_u32(static_cast<uint32_t>(pr.meshlets.meshlets.size()));
            w.write_u32(pr.topology.openEdgeCount);
            w.write_u32(pr.topology.nonManifoldEdgeCount);
            w.write_u8(pr.topology.isWatertight ? 1u : 0u);
        }
    }

    // Materials
    w.write_u32(static_cast<uint32_t>(asset.materials.size()));
    for (const auto& mt : asset.materials) {
        writeStr(mt.name);
        writeVec4(mt.baseColorFactor);
        w.write_f32(mt.metallicFactor);
        w.write_f32(mt.roughnessFactor);
        writeVec3(mt.emissiveFactor);
        w.write_u8(static_cast<uint8_t>(mt.alphaMode));
        w.write_f32(mt.alphaCutoff);
        w.write_u8(mt.doubleSided ? 1u : 0u);
        w.write_i32(mt.baseColorTexture);
        w.write_i32(mt.normalTexture);
        w.write_f32(mt.normalScale);
        w.write_i32(mt.metallicRoughnessTexture);
        w.write_i32(mt.occlusionTexture);
        w.write_f32(mt.occlusionStrength);
        w.write_i32(mt.emissiveTexture);
    }
    w.write_u32(static_cast<uint32_t>(asset.materialTexCoords.size()));
    for (const auto& tc : asset.materialTexCoords) {
        w.write_u32(tc.baseColorTexCoord);
        w.write_u32(tc.normalTexCoord);
        w.write_u32(tc.metallicRoughnessTexCoord);
        w.write_u32(tc.occlusionTexCoord);
        w.write_u32(tc.emissiveTexCoord);
    }

    // Images
    w.write_u32(static_cast<uint32_t>(asset.images.size()));
    for (const auto& im : asset.images) {
        w.write_u8(static_cast<uint8_t>(im.format));
        w.write_u32(im.width);
        w.write_u32(im.height);
        w.write_u32(im.channels);
        w.write_u32(im.bitDepth);
        w.write_u32(im.vkOrDxgiFmt);
        w.write_u8(im.decoded ? 1u : 0u);
        w.write_u32(static_cast<uint32_t>(im.mipLevels.size()));
        if (im.decoded) {
            w.write_u64(ae::core::xxh3_64(im.mipChainRgba8.data(), im.mipChainRgba8.size(), 0x494D4730ULL));
        } else {
            w.write_u64(ae::core::xxh3_64(im.rawBytes.data(), im.rawBytes.size(), 0x494D4731ULL));
        }
    }

    // Animations
    w.write_u32(static_cast<uint32_t>(asset.animations.size()));
    for (const auto& an : asset.animations) {
        writeStr(an.name);
        w.write_f32(an.durationSec);
        w.write_u32(static_cast<uint32_t>(an.channels.size()));
        for (const auto& ch : an.channels) {
            w.write_i32(ch.targetNode);
            w.write_u8(static_cast<uint8_t>(ch.path));
            w.write_u8(static_cast<uint8_t>(ch.interpolation));
            w.write_u32(ch.components);
            w.write_u32(static_cast<uint32_t>(ch.times.size()));
            for (float t : ch.times) w.write_f32(t);
            w.write_u32(static_cast<uint32_t>(ch.values.size()));
            for (float v : ch.values) w.write_f32(v);
        }
    }

    return ae::core::xxh3_64(buf.data(), buf.size(), 0x474C5446523143ULL);
}

} // namespace ae::geo
