#include "ae/audio/dsp_sfx.hpp"

#include <cmath>

namespace ae::audio {

const char* sfxKindName(SfxKind k) {
    switch (k) {
        case SfxKind::SwordClash:  return "sword_clash";
        case SfxKind::ArmorImpact: return "armor_impact";
        case SfxKind::Footstep:    return "footstep";
        case SfxKind::Fire:        return "fire";
        case SfxKind::Wind:        return "wind";
        case SfxKind::Rain:        return "rain";
        case SfxKind::MonsterRoar: return "monster_roar";
    }
    return "unknown";
}

const char* surfaceMaterialName(SurfaceMaterial m) {
    switch (m) {
        case SurfaceMaterial::Stone: return "stone";
        case SurfaceMaterial::Water: return "water";
        case SurfaceMaterial::Dirt:  return "dirt";
        case SurfaceMaterial::Wood:  return "wood";
    }
    return "unknown";
}

namespace {

inline void normalizePeak(std::vector<float>& buf, float targetPeak) {
    float peak = 0.0f;
    for (float x : buf) peak = std::max(peak, std::abs(x));
    if (peak > 1e-6f) {
        float s = targetPeak / peak;
        for (float& x : buf) x *= s;
    }
}

inline void removeDc(std::vector<float>& buf) {
    if (buf.empty()) return;
    double mean = 0.0;
    for (float x : buf) mean += x;
    mean /= static_cast<double>(buf.size());
    float m = static_cast<float>(mean);
    for (float& x : buf) x -= m;
}

inline void applyShortEdgeFades(std::vector<float>& buf, int fadeIn, int fadeOut) {
    const int n = static_cast<int>(buf.size());
    fadeIn = std::min(fadeIn, n / 4);
    fadeOut = std::min(fadeOut, n / 4);
    for (int i = 0; i < fadeIn; ++i) {
        float u = static_cast<float>(i) / static_cast<float>(std::max(1, fadeIn));
        buf[i] *= 0.5f - 0.5f * detCosF(kPiF * u);
    }
    for (int i = 0; i < fadeOut; ++i) {
        float u = static_cast<float>(i) / static_cast<float>(std::max(1, fadeOut));
        buf[n - 1 - i] *= 0.5f - 0.5f * detCosF(kPiF * u);
    }
}

// 1. Metal Sword Clash (P1-08 Remaster):
//    - Aggressive 5-35 ms 2.5-9 kHz nonlinear stick-slip blade scrape burst (breaks chime character!)
//    - Mid-range tempered-steel impact body (480-1550 Hz)
//    - Tighter, shorter-decay inharmonic 12-mode blade resonances
std::vector<float> synthSwordClash(const SfxParams& p, SplitMix64& rng) {
    const float dur = (p.durationSec > 0.0f) ? p.durationSec : 0.65f;
    const int n = std::max(512, static_cast<int>(dur * kSampleRate));
    std::vector<float> out(n, 0.0f);

    static constexpr double kSteelModes[12] = {
        534.0, 823.0, 1291.0, 1785.0, 2368.0, 3045.0,
        3890.0, 4760.0, 5880.0, 7120.0, 8590.0, 10240.0
    };
    const double scale = 1.0 / clampd(p.sizeScale, 0.55, 1.8);
    const float vel = clampf(p.velocity, 0.1f, 1.0f);

    double c[12], s[12], cs[12], sn[12], dec[12], amp[12];
    for (int m = 0; m < 12; ++m) {
        double jitter = 1.0 + static_cast<double>(rng.range(-0.075f, 0.075f));
        double freq = clampd(kSteelModes[m] * scale * jitter, 140.0, 16500.0);
        double w = kTwoPi * freq / kSampleRate;
        double ph = rng.nextDouble01() * kTwoPi;
        c[m] = detCosD(ph);
        s[m] = detSinD(ph);
        cs[m] = detCosD(w);
        sn[m] = detSinD(w);
        // Tighter blade damping (removes wind-chime sustain, keeps crisp forged-steel ring)
        double tau = (0.16 / (1.0 + 0.28 * m)) * rng.range(0.72f, 1.25f);
        dec[m] = detExpD(-1.0 / (tau * kSampleRate));
        amp[m] = (0.19 / (1.0 + 0.18 * m)) * rng.range(0.45f, 1.55f);
    }

    // Dual-band 2.5-9 kHz nonlinear contact scrape + mid-range forged steel body
    const float scrapeBp1Freq = rng.range(2800.0f, 4500.0f);
    const float scrapeBp1Q    = rng.range(1.6f, 2.8f);
    Biquad scrapeBp1 = Biquad::bandpass(kSampleRate, scrapeBp1Freq, scrapeBp1Q);
    const float scrapeBp2Freq = rng.range(5600.0f, 8600.0f);
    const float scrapeBp2Q    = rng.range(1.5f, 2.6f);
    Biquad scrapeBp2 = Biquad::bandpass(kSampleRate, scrapeBp2Freq, scrapeBp2Q);
    const float bodyBpFreq    = rng.range(680.0f, 1280.0f);
    const float bodyBpQ       = rng.range(1.4f, 2.2f);
    Biquad bodyBp    = Biquad::bandpass(kSampleRate, bodyBpFreq, bodyBpQ);
    Biquad clickHp   = Biquad::highpass(kSampleRate, 2200.0, 0.85);
    const double slipFreq = rng.range(65.0f, 145.0f);
    const double slipPhase0 = rng.nextDouble01() * kTwoPi;
    const int impactDelay = static_cast<int>(rng.range(0.0f, 28.0f));
    const double scrapeTailTau = rng.range(0.032f, 0.068f);
    const double bodyTau = rng.range(0.038f, 0.072f);

    for (int i = 0; i < n; ++i) {
        double t = static_cast<double>(i) / kSampleRate;

        // Sharp Hertzian metal-on-metal initial impact click (0..2.5 ms)
        double imp = 0.0;
        if (i >= impactDelay && i < impactDelay + 120) {
            double u = static_cast<double>(i - impactDelay) / 120.0;
            imp = detSinD(kPi * u) * detExpD(-u * 5.2) * rng.nextSigned();
        }
        double click = clickHp.process(imp) * 1.9;

        // P1-08: Prominent 5-35 ms 2.5-9 kHz nonlinear blade-edge scrape burst!
        double burstAttack = clampd((t - 0.002) / 0.004, 0.0, 1.0);
        double burstDecay = (t < 0.035) ? 1.0 : detExpD(-(t - 0.035) / scrapeTailTau);
        double slipMod = 0.55 + 0.45 * std::abs(detSinD(kTwoPi * slipFreq * t + slipPhase0));
        double scrapeEnv = burstAttack * burstDecay * slipMod;

        double wn = rng.nextSigned();
        double rawScrape = scrapeBp1.process(wn) * 1.35 + scrapeBp2.process(wn) * 1.25;
        // Asymmetric nonlinear metal-grind saturation
        double shaped = detTanhD(rawScrape * 5.2 * vel + 0.18 * rawScrape * rawScrape);
        double nlScrape = shaped * scrapeEnv * 0.92;

        // Mid-range steel clash body (500-1500 Hz heavy impact weight)
        double bodyExc = (wn * detExpD(-t / bodyTau) + imp * 1.5);
        double steelBody = detTanhD(bodyBp.process(bodyExc) * 2.4) * 0.58;

        // 12 damped modal blade resonances (coupled with scrape excitation)
        double modal = 0.0;
        for (int m = 0; m < 12; ++m) {
            double nc = (c[m] * cs[m] - s[m] * sn[m]) * dec[m];
            double ns = (s[m] * cs[m] + c[m] * sn[m]) * dec[m];
            c[m] = nc + nlScrape * 0.012;
            s[m] = ns;
            modal += c[m] * amp[m];
        }

        double atk = std::min(1.0, t / 0.00035);
        out[i] = static_cast<float>(detTanhD((modal * atk * 0.72 + click + nlScrape + steelBody) * vel * 1.15));
    }

    removeDc(out);
    normalizePeak(out, 0.88f * vel + 0.08f);
    applyShortEdgeFades(out, 16, 480);
    return out;
}

// 2. Heavy Armor Impact (P1-08 Remaster):
//    - Reinforced 45-75 Hz sub-bass cuirass cavity punch + iron plate modes + chainmail rattle
std::vector<float> synthArmorImpact(const SfxParams& p, SplitMix64& rng) {
    const float dur = (p.durationSec > 0.0f) ? p.durationSec : 0.62f;
    const int n = std::max(512, static_cast<int>(dur * kSampleRate));
    std::vector<float> out(n, 0.0f);

    static constexpr double kIronModes[12] = {
        185.0, 305.0, 462.0, 675.0, 920.0, 1280.0,
        1690.0, 2180.0, 2790.0, 3520.0, 4380.0, 5600.0
    };
    const double scale = 1.0 / clampd(p.sizeScale, 0.6, 1.7);
    const float vel = clampf(p.velocity, 0.1f, 1.0f);

    double c[12], s[12], cs[12], sn[12], dec[12], amp[12];
    for (int m = 0; m < 12; ++m) {
        double jitter = 1.0 + static_cast<double>(rng.range(-0.065f, 0.065f));
        double freq = clampd(kIronModes[m] * scale * jitter, 80.0, 14000.0);
        double w = kTwoPi * freq / kSampleRate;
        double ph = rng.nextDouble01() * kTwoPi;
        c[m] = detCosD(ph);
        s[m] = detSinD(ph);
        cs[m] = detCosD(w);
        sn[m] = detSinD(w);
        double tau = (0.14 / (1.0 + 0.25 * m)) * rng.range(0.75f, 1.25f);
        dec[m] = detExpD(-1.0 / (tau * kSampleRate));
        amp[m] = (0.20 / (1.0 + 0.16 * m)) * rng.range(0.5f, 1.5f);
    }

    // P1-08: Heavy 45-75 Hz sub-bass chest punch (dual cavity modes + sweep, decorrelated across 16 hits)
    double subPhase1 = rng.nextDouble01() * kTwoPi;
    double subPhase2 = rng.nextDouble01() * kTwoPi;
    const double polarity1 = (rng.nextFloat01() < 0.5f) ? 1.0 : -1.0;
    const double polarity2 = (rng.nextFloat01() < 0.5f) ? 1.0 : -1.0;
    const double fStart1 = rng.range(105.0f, 185.0f) * scale;
    const double fEnd1 = rng.range(45.0f, 70.0f) * scale;
    const double fEnd2 = rng.range(62.0f, 98.0f) * scale;
    const double subSweepTau = rng.range(0.010f, 0.044f);
    const double subDecayTau1 = rng.range(0.042f, 0.088f);
    const double subDecayTau2 = rng.range(0.028f, 0.068f);
    const int onsetDelay = static_cast<int>(rng.range(0.0f, 520.0f)); // 0..10.8 ms strike jitter (< 0.5 corr)
    const float chainHpFreq = rng.range(3800.0f, 7200.0f);
    const float chainHpQ    = rng.range(1.6f, 2.8f);
    Biquad chainHp = Biquad::bandpass(kSampleRate, chainHpFreq, chainHpQ);
    Biquad thudLp = Biquad::lowpass(kSampleRate, rng.range(115.0f, 220.0f), 1.15);

    for (int i = 0; i < n; ++i) {
        if (i < onsetDelay) {
            out[i] = 0.0f;
            continue;
        }
        double t = static_cast<double>(i - onsetDelay) / kSampleRate;
        double fNow1 = fEnd1 + (fStart1 - fEnd1) * detExpD(-t / subSweepTau);
        subPhase1 += kTwoPi * fNow1 / kSampleRate;
        subPhase2 += kTwoPi * fEnd2 / kSampleRate;
        double subPunch = polarity1 * detSinD(subPhase1) * detExpD(-t / subDecayTau1) * 0.44 +
                          polarity2 * detSinD(subPhase2) * detExpD(-t / subDecayTau2) * 0.24;

        // Leather/blunt impact transient concentrated in 45-180 Hz sub-low
        double thud = thudLp.process(rng.nextSigned() * detExpD(-t / 0.028)) * 2.15;

        // Chainmail micro-rattle cluster (10ms .. 180ms)
        double rattle = 0.0;
        if (t > 0.010 && t < 0.18 && rng.nextFloat01() < 0.028f) {
            rattle = rng.nextSigned() * detExpD(-(t - 0.010) / 0.055) * 2.8;
        }
        double chain = chainHp.process(rattle) * 0.78;

        double modal = 0.0;
        for (int m = 0; m < 12; ++m) {
            double nc = (c[m] * cs[m] - s[m] * sn[m]) * dec[m];
            double ns = (s[m] * cs[m] + c[m] * sn[m]) * dec[m];
            c[m] = nc;
            s[m] = ns;
            modal += c[m] * amp[m];
        }

        double atk = std::min(1.0, t / 0.0007);
        out[i] = static_cast<float>(detTanhD((subPunch + thud + modal * 1.45 + chain) * atk * (0.95 + 0.35 * vel)));
    }

    removeDc(out);
    normalizePeak(out, 0.90f * vel + 0.06f);
    applyShortEdgeFades(out, 16, 480);
    return out;
}

// 3. Footsteps parameterized by surface material: Stone, Water, Dirt, Wood
std::vector<float> synthFootstep(const SfxParams& p, SplitMix64& rng) {
    const float dur = (p.durationSec > 0.0f) ? p.durationSec : 0.32f;
    const int n = std::max(512, static_cast<int>(dur * kSampleRate));
    std::vector<float> out(n, 0.0f);
    const float vel = clampf(p.velocity, 0.1f, 1.0f);

    if (p.material == SurfaceMaterial::Stone) {
        Biquad bp1 = Biquad::bandpass(kSampleRate, rng.range(520.0f, 680.0f), 3.0);
        Biquad bp2 = Biquad::bandpass(kSampleRate, rng.range(1300.0f, 1650.0f), 3.5);
        Biquad bp3 = Biquad::bandpass(kSampleRate, rng.range(2800.0f, 4200.0f), 2.2);
        Biquad lp = Biquad::lowpass(kSampleRate, 180.0, 0.8);
        int toeOffset = static_cast<int>(rng.range(0.022f, 0.038f) * kSampleRate);
        for (int i = 0; i < n; ++i) {
            double t = static_cast<double>(i) / kSampleRate;
            double heel = detExpD(-t / 0.011);
            double toe = (i >= toeOffset) ? 0.65 * detExpD(-(t - double(toeOffset) / kSampleRate) / 0.014) : 0.0;
            double grit = detExpD(-t / 0.045) * 0.25;
            double w = rng.nextSigned();
            double exc = w * (heel + toe + grit);
            double y = lp.process(exc) * 0.65 + bp1.process(exc) * 0.55 + bp2.process(exc) * 0.55 + bp3.process(exc) * 0.55;
            out[i] = static_cast<float>(y * vel);
        }
    } else if (p.material == SurfaceMaterial::Water) {
        Biquad sprayBp = Biquad::bandpass(kSampleRate, rng.range(2200.0f, 4200.0f), 1.1);
        Biquad splashLp = Biquad::lowpass(kSampleRate, 380.0, 0.8);
        struct Bubble { int start; double f0; double chirp; double tau; double amp; double ph; };
        std::vector<Bubble> bubbles;
        int nb = 10 + static_cast<int>(rng.nextU64() % 6);
        for (int b = 0; b < nb; ++b) {
            bubbles.push_back({
                static_cast<int>(rng.range(0.008f, 0.14f) * kSampleRate),
                rng.range(420.0f, 1650.0f),
                rng.range(4.5f, 12.0f),
                rng.range(0.010f, 0.028f),
                rng.range(0.08f, 0.22f),
                0.0
            });
        }
        for (int i = 0; i < n; ++i) {
            double t = static_cast<double>(i) / kSampleRate;
            double w = rng.nextSigned();
            double splash = splashLp.process(w * detExpD(-t / 0.035)) * 0.85 +
                            sprayBp.process(w * detExpD(-t / 0.085) * (1.0 - detExpD(-t / 0.008))) * 0.85;
            double bub = 0.0;
            for (auto& b : bubbles) {
                if (i >= b.start && i < b.start + static_cast<int>(b.tau * 5.0 * kSampleRate)) {
                    double bt = static_cast<double>(i - b.start) / kSampleRate;
                    double f = b.f0 * (1.0 + b.chirp * bt);
                    b.ph += kTwoPi * f / kSampleRate;
                    bub += detSinD(b.ph) * detExpD(-bt / b.tau) * b.amp;
                }
            }
            out[i] = static_cast<float>((splash + bub) * vel);
        }
    } else if (p.material == SurfaceMaterial::Dirt) {
        Biquad earthLp = Biquad::lowpass(kSampleRate, rng.range(140.0f, 200.0f), 0.9);
        Biquad gravelBp = Biquad::bandpass(kSampleRate, rng.range(2400.0f, 4600.0f), 1.5);
        PinkNoise pink;
        for (int i = 0; i < n; ++i) {
            double t = static_cast<double>(i) / kSampleRate;
            double thud = earthLp.process(pink.next(rng) * detExpD(-t / 0.024)) * 2.2;
            double grain = (rng.nextFloat01() < (0.045f * detExpF(-static_cast<float>(t) / 0.075f)))
                               ? rng.nextSigned() * 1.4
                               : rng.nextSigned() * 0.18 * detExpD(-t / 0.065);
            double crunch = gravelBp.process(grain) * 0.85;
            out[i] = static_cast<float>((thud + crunch) * vel);
        }
    } else {
        static constexpr double kWoodModes[4] = {132.0, 268.0, 495.0, 845.0};
        double c[4], s[4], cs[4], sn[4], dec[4], amp[4];
        for (int m = 0; m < 4; ++m) {
            double f = kWoodModes[m] * rng.range(0.92f, 1.08f);
            double w = kTwoPi * f / kSampleRate;
            double ph = rng.nextDouble01() * kTwoPi;
            c[m] = detCosD(ph); s[m] = detSinD(ph);
            cs[m] = detCosD(w); sn[m] = detSinD(w);
            dec[m] = detExpD(-1.0 / ((0.055 / (1.0 + 0.35 * m)) * kSampleRate));
            amp[m] = (0.35 / (1.0 + 0.28 * m)) * rng.range(0.7f, 1.3f);
        }
        Biquad tapBp = Biquad::bandpass(kSampleRate, rng.range(1600.0f, 3200.0f), 1.8);
        for (int i = 0; i < n; ++i) {
            double t = static_cast<double>(i) / kSampleRate;
            double modal = 0.0;
            for (int m = 0; m < 4; ++m) {
                double nc = (c[m] * cs[m] - s[m] * sn[m]) * dec[m];
                double ns = (s[m] * cs[m] + c[m] * sn[m]) * dec[m];
                c[m] = nc; s[m] = ns;
                modal += c[m] * amp[m];
            }
            double tap = tapBp.process(rng.nextSigned() * detExpD(-t / 0.008)) * 0.72;
            out[i] = static_cast<float>((modal + tap) * vel);
        }
    }

    removeDc(out);
    normalizePeak(out, 0.72f * vel + 0.08f);
    applyShortEdgeFades(out, 16, 320);
    return out;
}

// 4. Fire: turbulent low-mid roar + Poisson crackle/pop particles
std::vector<float> synthFire(const SfxParams& p, SplitMix64& rng) {
    const float dur = (p.durationSec > 0.0f) ? p.durationSec : 2.0f;
    const int n = std::max(1024, static_cast<int>(dur * kSampleRate));
    std::vector<float> out(n, 0.0f);
    const float vel = clampf(p.velocity, 0.1f, 1.0f);

    PinkNoise pink;
    Biquad roarLp = Biquad::lowpass(kSampleRate, 140.0, 0.85);
    Biquad midBp = Biquad::bandpass(kSampleRate, 720.0, 0.9);
    Biquad popHp = Biquad::highpass(kSampleRate, 2600.0, 0.9);
    Biquad popBp = Biquad::bandpass(kSampleRate, 5200.0, 2.0);

    double lfoPh1 = rng.nextDouble01() * kTwoPi;
    double lfoPh2 = rng.nextDouble01() * kTwoPi;
    double popEnv = 0.0;

    for (int i = 0; i < n; ++i) {
        double t = static_cast<double>(i) / kSampleRate;
        double draft = 0.65 + 0.25 * detSinD(kTwoPi * 1.7 * t + lfoPh1)
                            + 0.15 * detSinD(kTwoPi * 4.3 * t + lfoPh2);
        double pn = pink.next(rng);
        double roar = roarLp.process(pn) * 2.2 * draft + midBp.process(pn) * 0.6 * draft;

        if (rng.nextFloat01() < (20.0f / kSampleRate)) {
            popEnv = rng.range(0.55f, 1.35f);
        }
        double popSig = 0.0;
        if (popEnv > 1e-4) {
            double imp = rng.nextSigned() * popEnv;
            popSig = (popHp.process(imp) * 0.65 + popBp.process(imp) * 0.95);
            popEnv *= 0.978;
        }
        out[i] = static_cast<float>((roar + popSig) * vel);
    }

    removeDc(out);
    normalizePeak(out, 0.75f * vel + 0.05f);
    applyShortEdgeFades(out, 480, 960);
    return out;
}

// 5. Wind: dual slowly-sweeping resonant bandpass filters over pink noise
std::vector<float> synthWind(const SfxParams& p, SplitMix64& rng) {
    const float dur = (p.durationSec > 0.0f) ? p.durationSec : 2.5f;
    const int n = std::max(1024, static_cast<int>(dur * kSampleRate));
    std::vector<float> out(n, 0.0f);
    const float vel = clampf(p.velocity, 0.1f, 1.0f);

    PinkNoise pink;
    Biquad bp1 = Biquad::bandpass(kSampleRate, 460.0, 4.2);
    Biquad bp2 = Biquad::bandpass(kSampleRate, 1180.0, 3.6);
    Biquad airHp = Biquad::highpass(kSampleRate, 2600.0, 0.7);
    double ph1 = rng.nextDouble01() * kTwoPi;
    double ph2 = rng.nextDouble01() * kTwoPi;

    for (int i = 0; i < n; ++i) {
        if ((i & 63) == 0) {
            double t = static_cast<double>(i) / kSampleRate;
            double f1 = 440.0 + 185.0 * detSinD(kTwoPi * 0.37 * t + ph1);
            double f2 = 1120.0 + 420.0 * detSinD(kTwoPi * 0.23 * t + ph2);
            Biquad n1 = Biquad::bandpass(kSampleRate, f1, 4.2);
            Biquad n2 = Biquad::bandpass(kSampleRate, f2, 3.6);
            bp1.b0 = n1.b0; bp1.b1 = n1.b1; bp1.b2 = n1.b2; bp1.a1 = n1.a1; bp1.a2 = n1.a2;
            bp2.b0 = n2.b0; bp2.b1 = n2.b1; bp2.b2 = n2.b2; bp2.a1 = n2.a1; bp2.a2 = n2.a2;
        }
        double t = static_cast<double>(i) / kSampleRate;
        double gust = 0.60 + 0.40 * detSinD(kTwoPi * 0.31 * t + ph1 * 0.5);
        double pn = pink.next(rng);
        double y = (bp1.process(pn) * 1.25 + bp2.process(pn) * 0.90 + airHp.process(pn) * 0.36) * gust;
        out[i] = static_cast<float>(y * vel);
    }

    removeDc(out);
    normalizePeak(out, 0.68f * vel + 0.05f);
    applyShortEdgeFades(out, 960, 1440);
    return out;
}

// 6. Rain: filtered rain sheet + deterministic Poisson droplet impacts
std::vector<float> synthRain(const SfxParams& p, SplitMix64& rng) {
    const float dur = (p.durationSec > 0.0f) ? p.durationSec : 2.5f;
    const int n = std::max(1024, static_cast<int>(dur * kSampleRate));
    std::vector<float> out(n, 0.0f);
    const float vel = clampf(p.velocity, 0.1f, 1.0f);

    PinkNoise pink;
    Biquad sheetHp = Biquad::highpass(kSampleRate, 1200.0, 0.7);
    Biquad sheetLp = Biquad::lowpass(kSampleRate, 8800.0, 0.7);

    struct Drop { double c = 0, s = 0, cs = 1, sn = 0, dec = 0.99, amp = 0; };
    Drop drops[4]{};
    int nextDrop = 0;

    for (int i = 0; i < n; ++i) {
        double pn = pink.next(rng);
        double sheet = sheetLp.process(sheetHp.process(pn)) * 1.35;

        if (rng.nextFloat01() < (48.0f / kSampleRate)) {
            double f = rng.range(1800.0f, 6400.0f);
            double w = kTwoPi * f / kSampleRate;
            Drop& d = drops[nextDrop & 3];
            nextDrop++;
            d.c = 1.0; d.s = 0.0;
            d.cs = detCosD(w); d.sn = detSinD(w);
            d.dec = detExpD(-1.0 / (rng.range(0.0025f, 0.0075f) * kSampleRate));
            d.amp = rng.range(0.18f, 0.55f);
        }
        double dropSum = 0.0;
        for (int k = 0; k < 4; ++k) {
            if (drops[k].amp > 1e-4) {
                double nc = (drops[k].c * drops[k].cs - drops[k].s * drops[k].sn) * drops[k].dec;
                double ns = (drops[k].s * drops[k].cs + drops[k].c * drops[k].sn) * drops[k].dec;
                drops[k].c = nc; drops[k].s = ns;
                dropSum += nc * drops[k].amp;
                drops[k].amp *= drops[k].dec;
            }
        }
        out[i] = static_cast<float>((sheet + dropSum) * vel);
    }

    removeDc(out);
    normalizePeak(out, 0.65f * vel + 0.05f);
    applyShortEdgeFades(out, 960, 1440);
    return out;
}

// 7. Monster Roar: Band-limited glottal pulse train (0% sawtooth buzz!) + 3-formant vocal tract filter
std::vector<float> synthMonsterRoar(const SfxParams& p, SplitMix64& rng) {
    const float dur = (p.durationSec > 0.0f) ? p.durationSec : 1.55f;
    const int n = std::max(1024, static_cast<int>(dur * kSampleRate));
    std::vector<float> out(n, 0.0f);
    const float vel = clampf(p.velocity, 0.1f, 1.0f);
    const double size = clampd(p.sizeScale, 0.6, 1.7);

    Biquad f1 = Biquad::bandpass(kSampleRate, 460.0, 4.5);
    Biquad f2 = Biquad::bandpass(kSampleRate, 1080.0, 5.5);
    Biquad f3 = Biquad::bandpass(kSampleRate, 2650.0, 6.0);
    Biquad chestLp = Biquad::lowpass(kSampleRate, 130.0, 1.1);
    Biquad breathBp = Biquad::bandpass(kSampleRate, 2400.0, 1.2);
    PinkNoise pink;

    const double baseF0 = rng.range(72.0f, 92.0f) / size;
    double phase = rng.nextDouble01() * kTwoPi;
    double subPhase = rng.nextDouble01() * kTwoPi;
    double fryPhase = rng.nextDouble01() * kTwoPi;

    static constexpr int kHarmonics = 28;
    double harmWeight[kHarmonics];
    for (int h = 1; h <= kHarmonics; ++h) {
        double taper = 0.5 * (1.0 + detCosD(kPi * static_cast<double>(h - 1) / static_cast<double>(kHarmonics)));
        harmWeight[h - 1] = taper / detPowD(static_cast<double>(h), 1.45);
    }

    for (int i = 0; i < n; ++i) {
        double u = static_cast<double>(i) / static_cast<double>(n);

        double env = 0.0;
        if (u < 0.10) {
            double a = u / 0.10;
            env = 0.5 - 0.5 * detCosD(kPi * a);
        } else if (u < 0.62) {
            env = 1.0 - 0.12 * detSinD(kPi * (u - 0.10) / 0.52);
        } else {
            double r = (u - 0.62) / 0.38;
            env = 0.5 * (1.0 + detCosD(kPi * r));
        }

        double f0 = baseF0 * (1.18 - 0.42 * u + 0.08 * detSinD(kTwoPi * 5.2 * u));
        double fry = 0.72 + 0.28 * detSinD(fryPhase);
        fryPhase += kTwoPi * (23.0 + 9.0 * u) / kSampleRate;

        if ((i & 63) == 0) {
            const double invSqrtSize = 1.0 / detSqrtD(size);
            double fc1 = (430.0 + 180.0 * detSinD(kPi * u)) * invSqrtSize;
            double fc2 = (1220.0 - 320.0 * u) * invSqrtSize;
            double fc3 = (2750.0 - 280.0 * u);
            auto copyCoeff = [](Biquad& dst, const Biquad& src) {
                dst.b0 = src.b0; dst.b1 = src.b1; dst.b2 = src.b2; dst.a1 = src.a1; dst.a2 = src.a2;
            };
            copyCoeff(f1, Biquad::bandpass(kSampleRate, fc1, 4.8));
            copyCoeff(f2, Biquad::bandpass(kSampleRate, fc2, 5.8));
            copyCoeff(f3, Biquad::bandpass(kSampleRate, fc3, 6.2));
        }

        phase += kTwoPi * f0 / kSampleRate;
        if (phase >= kTwoPi) phase -= kTwoPi;
        subPhase += kTwoPi * (0.5 * f0) / kSampleRate;
        if (subPhase >= kTwoPi) subPhase -= kTwoPi;

        double glottal = 0.0;
        double s1 = 0.0, c1 = 1.0;
        detSinCosD(phase, s1, c1);
        double ch = c1, sh = s1;
        for (int h = 0; h < kHarmonics; ++h) {
            if ((h + 1) * f0 > 0.35 * kSampleRate) break;
            glottal += sh * harmWeight[h];
            double nch = ch * c1 - sh * s1;
            double nsh = sh * c1 + ch * s1;
            ch = nch; sh = nsh;
        }
        glottal *= fry;

        double sub = detSinD(subPhase) * 0.55;
        double breath = breathBp.process(pink.next(rng)) * (0.75 + 0.45 * u);
        double source = glottal + 0.42 * breath;

        double vocalTract = f1.process(source) * 1.45 +
                            f2.process(source) * 1.15 +
                            f3.process(source) * 0.72;
        double chest = chestLp.process(sub + glottal * 0.45) * 1.25;

        out[i] = static_cast<float>(detTanhD((vocalTract + chest) * env * 1.25) * vel);
    }

    removeDc(out);
    normalizePeak(out, 0.88f * vel + 0.08f);
    applyShortEdgeFades(out, 96, 960);
    return out;
}

} // namespace

std::vector<float> synthesizeSfxMono(const SfxParams& p) {
    if (!validateSfxParams(p)) {
        return {};
    }
    uint64_t seed = (p.eventId * 0x9E3779B97F4A7C15ULL) ^
                    (static_cast<uint64_t>(p.kind) * 0xBF58476D1CE4E5B9ULL) ^
                    (static_cast<uint64_t>(p.material) * 0x94D049BB133111EBULL) ^
                    0x20261227CAFEBABEULL;
    SplitMix64 rng(seed);
    switch (p.kind) {
        case SfxKind::SwordClash:  return synthSwordClash(p, rng);
        case SfxKind::ArmorImpact: return synthArmorImpact(p, rng);
        case SfxKind::Footstep:    return synthFootstep(p, rng);
        case SfxKind::Fire:        return synthFire(p, rng);
        case SfxKind::Wind:        return synthWind(p, rng);
        case SfxKind::Rain:        return synthRain(p, rng);
        case SfxKind::MonsterRoar: return synthMonsterRoar(p, rng);
    }
    return {};
}

// --- Zero-allocation Real-time 12-Mode Physical Voice + 3D Spherical-Head HRTF ---

void RealtimeModalVoice::trigger(const SfxParams& p, const Vec3& pos,
                                 const Vec3& listenerPos, const Vec3& listenerFwd, const Vec3& listenerRight) {
    if (!validateSfxParams(p)) {
        active = false;
        remainingFrames = 0;
        return;
    }
    uint64_t seed = (p.eventId * 0x9E3779B97F4A7C15ULL) ^
                    (static_cast<uint64_t>(p.kind) * 0xBF58476D1CE4E5B9ULL) ^
                    (static_cast<uint64_t>(p.material) * 0x94D049BB133111EBULL) ^
                    0x517CC1B727220A95ULL;
    rng = SplitMix64(seed);

    static constexpr float kSteel[kModes] = {
        534.0f, 823.0f, 1291.0f, 1785.0f, 2368.0f, 3045.0f,
        3890.0f, 4760.0f, 5880.0f, 7120.0f, 8590.0f, 10240.0f
    };
    static constexpr float kArmor[kModes] = {
        185.0f, 305.0f, 462.0f, 675.0f, 920.0f, 1280.0f,
        1690.0f, 2180.0f, 2790.0f, 3520.0f, 4380.0f, 5600.0f
    };
    static constexpr float kStoneStep[kModes] = {
        195.0f, 480.0f, 620.0f, 980.0f, 1380.0f, 1650.0f,
        2280.0f, 2940.0f, 3620.0f, 4350.0f, 5400.0f, 6900.0f
    };
    static constexpr float kWaterStep[kModes] = {
        360.0f, 520.0f, 740.0f, 960.0f, 1240.0f, 1580.0f,
        1940.0f, 2380.0f, 2960.0f, 3680.0f, 4450.0f, 5320.0f
    };
    static constexpr float kDirtStep[kModes] = {
        125.0f, 175.0f, 260.0f, 420.0f, 690.0f, 1120.0f,
        1750.0f, 2480.0f, 3150.0f, 3890.0f, 4650.0f, 5800.0f
    };
    static constexpr float kWoodStep[kModes] = {
        132.0f, 268.0f, 495.0f, 845.0f, 1180.0f, 1590.0f,
        2040.0f, 2610.0f, 3250.0f, 3980.0f, 4820.0f, 5760.0f
    };
    static constexpr float kAmbientRoar[kModes] = {
        115.0f, 182.0f, 275.0f, 410.0f, 580.0f, 820.0f,
        1140.0f, 1520.0f, 2050.0f, 2780.0f, 3650.0f, 4850.0f
    };

    const float* baseFreqs = kSteel;
    float baseTau = 0.18f;
    float scrapeBase = 0.14f;
    float scrapeFreqMin = 3200.0f;
    float scrapeFreqMax = 6800.0f;
    float subFreqHz = 140.0f;
    float subBase = 0.10f;
    float defaultDur = 0.65f;

    switch (p.kind) {
        case SfxKind::SwordClash:
            baseFreqs = kSteel;
            baseTau = 0.18f;
            scrapeBase = 0.65f;
            subFreqHz = 140.0f;
            subBase = 0.10f;
            defaultDur = 0.65f;
            break;
        case SfxKind::ArmorImpact:
            baseFreqs = kArmor;
            baseTau = 0.14f;
            scrapeBase = 0.18f;
            subFreqHz = 58.0f;
            subBase = 0.85f;
            defaultDur = 0.65f;
            break;
        case SfxKind::Footstep:
            defaultDur = 0.28f;
            switch (p.material) {
                case SurfaceMaterial::Stone:
                    baseFreqs = kStoneStep;
                    baseTau = 0.032f;
                    scrapeBase = 0.34f;
                    scrapeFreqMin = 2600.0f;
                    scrapeFreqMax = 4400.0f;
                    subFreqHz = 130.0f;
                    subBase = 0.35f;
                    break;
                case SurfaceMaterial::Water:
                    baseFreqs = kWaterStep;
                    baseTau = 0.055f;
                    scrapeBase = 0.58f;
                    scrapeFreqMin = 2000.0f;
                    scrapeFreqMax = 4200.0f;
                    subFreqHz = 190.0f;
                    subBase = 0.18f;
                    break;
                case SurfaceMaterial::Dirt:
                    baseFreqs = kDirtStep;
                    baseTau = 0.024f;
                    scrapeBase = 0.44f;
                    scrapeFreqMin = 2200.0f;
                    scrapeFreqMax = 4600.0f;
                    subFreqHz = 95.0f;
                    subBase = 0.52f;
                    break;
                case SurfaceMaterial::Wood:
                    baseFreqs = kWoodStep;
                    baseTau = 0.060f;
                    scrapeBase = 0.22f;
                    scrapeFreqMin = 1600.0f;
                    scrapeFreqMax = 3200.0f;
                    subFreqHz = 115.0f;
                    subBase = 0.42f;
                    break;
            }
            break;
        case SfxKind::Fire:
            baseFreqs = kDirtStep;
            baseTau = 0.085f;
            scrapeBase = 0.62f;
            scrapeFreqMin = 2400.0f;
            scrapeFreqMax = 5600.0f;
            subFreqHz = 85.0f;
            subBase = 0.30f;
            defaultDur = 0.85f;
            break;
        case SfxKind::Wind:
            baseFreqs = kAmbientRoar;
            baseTau = 0.24f;
            scrapeBase = 0.48f;
            scrapeFreqMin = 420.0f;
            scrapeFreqMax = 1400.0f;
            subFreqHz = 68.0f;
            subBase = 0.22f;
            defaultDur = 1.10f;
            break;
        case SfxKind::Rain:
            baseFreqs = kWaterStep;
            baseTau = 0.045f;
            scrapeBase = 0.72f;
            scrapeFreqMin = 2800.0f;
            scrapeFreqMax = 6400.0f;
            subFreqHz = 160.0f;
            subBase = 0.08f;
            defaultDur = 0.90f;
            break;
        case SfxKind::MonsterRoar:
            baseFreqs = kAmbientRoar;
            baseTau = 0.28f;
            scrapeBase = 0.38f;
            scrapeFreqMin = 700.0f;
            scrapeFreqMax = 2100.0f;
            subFreqHz = 54.0f;
            subBase = 0.90f;
            defaultDur = 1.25f;
            break;
    }

    const float scale = 1.0f / clampf(p.sizeScale, 0.55f, 1.8f);
    requestedGain = p.velocity;
    const float vel = (p.velocity <= 0.0f) ? 0.0f : clampf(p.velocity, 0.1f, 1.0f);

    float dur = (p.durationSec > 0.0f) ? p.durationSec : defaultDur;
    totalFrames = std::max(256, static_cast<int>(dur * kSampleRate));
    remainingFrames = totalFrames;
    framePos = 0;
    gain = 0.28f * vel;
    scrapeGain = scrapeBase * vel;
    scrapeDecay = detExpF(-1.0f / (0.045f * kSampleRate));

    subPhase = 0.0f;
    subInc = kTwoPiF * subFreqHz / kSampleRate;
    subEnv = subBase * vel;
    subDecay = detExpF(-1.0f / (0.115f * kSampleRate));

    for (int m = 0; m < kModes; ++m) {
        float f = clampf(baseFreqs[m] * scale * rng.range(0.94f, 1.06f), 110.0f, 15500.0f);
        float w = kTwoPiF * f / kSampleRate;
        modeBaseOmega[m] = w;
        float ph = rng.nextFloat01() * kTwoPiF;
        c[m] = detCosF(ph);
        s[m] = detSinF(ph);
        cosStep[m] = detCosF(w);
        sinStep[m] = detSinF(w);
        float tau = (baseTau / (1.0f + 0.22f * m)) * rng.range(0.8f, 1.25f);
        decay[m] = detExpF(-1.0f / (tau * kSampleRate));
        amp[m] = (0.22f / (1.0f + 0.16f * m)) * rng.range(0.55f, 1.45f);
    }

    scrapeBp.fromDouble(Biquad::bandpass(kSampleRate, rng.range(scrapeFreqMin, scrapeFreqMax), 2.2));
    scrapeBp.reset();

    curUserGain = 1.0f;
    targetUserGain = 1.0f;
    smUserGain.snap(1.0f);
    pitchRatio = 1.0f;
    smPitch.snap(1.0f);
    explicitReverbSend = false;
    lpf.reset();
    smLpfG.snap(computeLpfTanG(CytomicLpf::kBypassCutoffHz));
    smLpfMix.snap(0.0f);
    stopping = false;
    fadeOutRemaining = 0;
    fadeOutTotal = 0;
    fadeStartEnv = 1.0f;
    fadeEnv = 1.0f;
    liveControlled = false;
    traceEmittedAudible = false;
    traceEmittedSilence = false;
    maxObservedPostGainPeak = 0.0f;
    maxObservedRawPeak = 0.0f;

    updateSpatial(pos, listenerPos, listenerFwd, listenerRight, 0.0f, /*snap=*/true);
    shadowStateL = 0.0f;
    shadowStateR = 0.0f;

    for (int i = 0; i < kItdBuf; ++i) itdRing[i] = 0.0f;
    itdWrite = 0;
    active = true;
}

void RealtimeModalVoice::updateSpatial(const Vec3& pos,
                                       const Vec3& listenerPos, const Vec3& listenerFwd, const Vec3& listenerRight,
                                       float cullRadius, bool snap) noexcept {
    worldPos = pos;
    Vec3 rel = pos - listenerPos;
    rawDistance = length3(rel);
    float dist = std::max(0.75f, rawDistance);
    distanceAtten = evalDistanceLaw(spatialParams.distanceLaw, rawDistance,
                                    spatialParams.refDistance, spatialParams.maxDistance,
                                    spatialParams.rolloff);
    float invD = 1.0f / dist;
    float xRight = clampf(dot3(rel, listenerRight) * invD, -1.0f, 1.0f);
    float zFwd = clampf(dot3(rel, listenerFwd) * invD, -1.0f, 1.0f);
    float az = detAsinF(xRight);

    float itdSec = (0.0875f / 343.0f) * (std::abs(az) + std::abs(detSinF(az)));
    int itdSamps = static_cast<int>(clampf(static_cast<float>(detRoundI64(itdSec * kSampleRate)), 0.0f, 30.0f));
    int nextDelayL = 1;
    int nextDelayR = 1;
    if (az >= 0.0f) {
        nextDelayR = 1;
        nextDelayL = 1 + itdSamps;
    } else {
        nextDelayL = 1;
        nextDelayR = 1 + itdSamps;
    }

    float panL = 0.70710678f;
    float panR = 0.70710678f;
    evalPanLaw(spatialParams.panLaw, xRight, panL, panR);
    float rearTint = (zFwd < 0.0f) ? (1.0f + 0.18f * zFwd) : 1.0f;
    const bool culled = (cullRadius > 0.0f && rawDistance > cullRadius);
    float nextGainL = culled ? 0.0f : (panL * distanceAtten * rearTint);
    float nextGainR = culled ? 0.0f : (panR * distanceAtten * rearTint);

    float shadowAmt = std::abs(xRight);
    float nextAlphaL = (xRight > 0.0f) ? (0.48f * shadowAmt) : (0.08f * (1.0f - std::max(0.0f, zFwd)));
    float nextAlphaR = (xRight < 0.0f) ? (0.48f * shadowAmt) : (0.08f * (1.0f - std::max(0.0f, zFwd)));
    float nextRevSend = explicitReverbSend
        ? targetReverbSend
        : clampf(0.18f + 0.03f * dist, 0.15f, 0.55f);

    targetGainL = nextGainL;
    targetGainR = nextGainR;
    targetShadowAlphaL = nextAlphaL;
    targetShadowAlphaR = nextAlphaR;
    targetReverbSend = nextRevSend;
    targetItdDelayL = static_cast<float>(nextDelayL);
    targetItdDelayR = static_cast<float>(nextDelayR);
    itdDelayL = nextDelayL;
    itdDelayR = nextDelayR;

    if (snap) {
        gainL = nextGainL;
        gainR = nextGainR;
        shadowAlphaL = nextAlphaL;
        shadowAlphaR = nextAlphaR;
        reverbSend = nextRevSend;
        curItdDelayL = targetItdDelayL;
        curItdDelayR = targetItdDelayR;
        smGainL.snap(nextGainL);
        smGainR.snap(nextGainR);
        smShadowAlphaL.snap(nextAlphaL);
        smShadowAlphaR.snap(nextAlphaR);
        smReverbSend.snap(nextRevSend);
        smItdDelayL.snap(targetItdDelayL);
        smItdDelayR.snap(targetItdDelayR);
    } else {
        smGainL.setTarget(nextGainL);
        smGainR.setTarget(nextGainR);
        smShadowAlphaL.setTarget(nextAlphaL);
        smShadowAlphaR.setTarget(nextAlphaR);
        smReverbSend.setTarget(nextRevSend);
        smItdDelayL.setTarget(targetItdDelayL);
        smItdDelayR.setTarget(targetItdDelayR);
        liveControlled = true;
    }
}

void RealtimeModalVoice::setUserGain(float userGain, bool snap) noexcept {
    float g = clampf(userGain, 0.0f, 8.0f);
    targetUserGain = g;
    if (snap) {
        curUserGain = g;
        smUserGain.snap(g);
    } else {
        smUserGain.setTarget(g);
        liveControlled = true;
    }
}

void RealtimeModalVoice::setLpf(float cutoffHz, bool snap) noexcept {
    const float fc = clampf(cutoffHz, 40.0f, 20000.0f);
    const bool bypass = (fc >= CytomicLpf::kBypassCutoffHz);
    const float g = computeLpfTanG(bypass ? CytomicLpf::kBypassCutoffHz : fc);
    const float mix = bypass ? 0.0f : 1.0f;
    if (snap) {
        smLpfG.snap(g);
        smLpfMix.snap(mix);
        if (bypass) lpf.reset();
    } else {
        smLpfG.setTarget(g);
        smLpfMix.setTarget(mix);
        liveControlled = true;
    }
}

void RealtimeModalVoice::setReverbSend(float send, bool snap) noexcept {
    const float clamped = clampf(send, 0.0f, 2.0f);
    explicitReverbSend = true;
    targetReverbSend = clamped;
    if (snap) {
        reverbSend = clamped;
        smReverbSend.snap(clamped);
    } else {
        smReverbSend.setTarget(clamped);
        liveControlled = true;
    }
}

void RealtimeModalVoice::setSpatialParams(const VoiceSpatialParams& sp,
                                          const Vec3& listenerPos, const Vec3& listenerFwd,
                                          const Vec3& listenerRight, float cullRadius, bool snap) noexcept {
    spatialParams = sp;
    updateSpatial(worldPos, listenerPos, listenerFwd, listenerRight, cullRadius, snap);
}

void RealtimeModalVoice::setSmoothingTimeMs(float ms) noexcept {
    smoothAlpha = computeSmoothAlpha(ms);
}

void RealtimeModalVoice::setPitch(float pitch, bool snap) noexcept {
    const float clamped = clampf(pitch, 0.25f, 4.0f);
    constexpr float kMaxOmega = kTwoPiF * 18000.0f / static_cast<float>(kSampleRate);
    if (snap) {
        pitchRatio = clamped;
        smPitch.snap(clamped);
        for (int m = 0; m < kModes; ++m) {
            float w = clampf(modeBaseOmega[m] * pitchRatio, 0.001f, kMaxOmega);
            cosStep[m] = detCosF(w);
            sinStep[m] = detSinF(w);
        }
    } else {
        smPitch.setTarget(clamped);
        liveControlled = true;
    }
}

void RealtimeModalVoice::requestStop(float fadeOutSec) noexcept {
    float sec = clampf(fadeOutSec, 0.0f, 10.0f);
    int samples = static_cast<int>(detRoundI64(static_cast<double>(sec) * static_cast<double>(kSampleRate)));
    if (samples <= 0) {
        active = false;
        stopping = false;
        fadeEnv = 0.0f;
        remainingFrames = 0;
        return;
    }
    stopping = true;
    fadeOutTotal = samples;
    fadeOutRemaining = samples;
    fadeStartEnv = fadeEnv;
    liveControlled = true;
}

void RealtimeModalVoice::renderBlockAdd(float* dryL, float* dryR, float* sendL, float* sendR, int frames,
                                        float* outPeakAbs) {
    if (!active) return;
    const int n = std::min(frames, remainingFrames);
    constexpr int kMask = kItdBuf - 1;
    float peakAbs = 0.0f;

    const bool simpleFast = !liveControlled && !stopping &&
                            smGainL.settled() && smGainR.settled() &&
                            smUserGain.settled() && smUserGain.target == 1.0f &&
                            smPitch.settled() && smPitch.target == 1.0f &&
                            smShadowAlphaL.settled() && smShadowAlphaR.settled() &&
                            smReverbSend.settled() &&
                            smItdDelayL.settled() && smItdDelayR.settled() &&
                            smLpfMix.settled() && smLpfMix.target == 0.0f;

    if (simpleFast) {
        for (int i = 0; i < n; ++i) {
            float modal = 0.0f;
            for (int m = 0; m < kModes; ++m) {
                float nc = (c[m] * cosStep[m] - s[m] * sinStep[m]) * decay[m];
                float ns = (s[m] * cosStep[m] + c[m] * sinStep[m]) * decay[m];
                c[m] = nc;
                s[m] = ns;
                modal += nc * amp[m];
            }

            // Fast scrape + 45-75 Hz sub-punch (zero libm calls in sample loop!)
            float scrape = detTanhF(scrapeBp.process(rng.nextSigned()) * 2.5f) * scrapeGain;
            scrapeGain *= scrapeDecay;
            float sub = detSinF(subPhase) * subEnv;
            subPhase += subInc;
            if (subPhase > kTwoPiF) subPhase -= kTwoPiF;
            subEnv *= subDecay;

            float fadeOut = (remainingFrames - i < 128) ? (static_cast<float>(remainingFrames - i) / 128.0f) : 1.0f;
            float mono = (modal + scrape + sub) * gain * fadeOut;

            itdRing[itdWrite] = mono;
            float xL = itdRing[(itdWrite - itdDelayL) & kMask];
            float xR = itdRing[(itdWrite - itdDelayR) & kMask];
            itdWrite = (itdWrite + 1) & kMask;

            shadowStateL += (1.0f - shadowAlphaL) * (xL - shadowStateL);
            shadowStateR += (1.0f - shadowAlphaR) * (xR - shadowStateR);

            float outL = shadowStateL * gainL;
            float outR = shadowStateR * gainR;

            if (outPeakAbs) {
                const float al = (outL < 0.0f) ? -outL : outL;
                const float ar = (outR < 0.0f) ? -outR : outR;
                if (al > peakAbs) peakAbs = al;
                if (ar > peakAbs) peakAbs = ar;
            }

            dryL[i] += outL;
            dryR[i] += outR;
            sendL[i] += outL * reverbSend;
            sendR[i] += outR * reverbSend;
        }
    } else {
        const float alpha = smoothAlpha;
        const bool rampGainL   = !smGainL.settled();
        const bool rampGainR   = !smGainR.settled();
        const bool rampUserG   = !smUserGain.settled();
        const bool rampPitch   = !smPitch.settled();
        const bool rampAlphaL  = !smShadowAlphaL.settled();
        const bool rampAlphaR  = !smShadowAlphaR.settled();
        const bool rampRevSend = !smReverbSend.settled();
        const bool rampDelayL  = !smItdDelayL.settled();
        const bool rampDelayR  = !smItdDelayR.settled();
        const bool rampLpfG    = !smLpfG.settled();
        const bool rampLpfMix  = !smLpfMix.settled();
        const bool useLpf      = (smLpfMix.target > 0.0f) || rampLpfMix;
        constexpr float kMaxOmega = kTwoPiF * 18000.0f / static_cast<float>(kSampleRate);

        for (int i = 0; i < n; ++i) {
            if (stopping && fadeOutRemaining <= 0) {
                active = false;
                break;
            }
            gainL        = rampGainL   ? smGainL.step(alpha)        : smGainL.target;
            gainR        = rampGainR   ? smGainR.step(alpha)        : smGainR.target;
            curUserGain  = rampUserG   ? smUserGain.step(alpha)     : smUserGain.target;
            if (rampPitch) {
                pitchRatio = smPitch.step(alpha);
                for (int m = 0; m < kModes; ++m) {
                    const float w = clampf(modeBaseOmega[m] * pitchRatio, 0.001f, kMaxOmega);
                    cosStep[m] = detCosF(w);
                    sinStep[m] = detSinF(w);
                }
            }
            shadowAlphaL = rampAlphaL  ? smShadowAlphaL.step(alpha) : smShadowAlphaL.target;
            shadowAlphaR = rampAlphaR  ? smShadowAlphaR.step(alpha) : smShadowAlphaR.target;
            reverbSend   = rampRevSend ? smReverbSend.step(alpha)   : smReverbSend.target;
            curItdDelayL = rampDelayL  ? smItdDelayL.step(alpha)    : smItdDelayL.target;
            curItdDelayR = rampDelayR  ? smItdDelayR.step(alpha)    : smItdDelayR.target;

            float modal = 0.0f;
            for (int m = 0; m < kModes; ++m) {
                float nc = (c[m] * cosStep[m] - s[m] * sinStep[m]) * decay[m];
                float ns = (s[m] * cosStep[m] + c[m] * sinStep[m]) * decay[m];
                c[m] = nc;
                s[m] = ns;
                modal += nc * amp[m];
            }

            float scrape = detTanhF(scrapeBp.process(rng.nextSigned()) * 2.5f) * scrapeGain;
            scrapeGain *= scrapeDecay;
            float sub = detSinF(subPhase) * subEnv;
            subPhase += subInc;
            if (subPhase > kTwoPiF) subPhase -= kTwoPiF;
            subEnv *= subDecay;

            float fadeOut = (remainingFrames - i < 128) ? (static_cast<float>(remainingFrames - i) / 128.0f) : 1.0f;
            if (stopping) {
                fadeEnv = fadeStartEnv * (static_cast<float>(fadeOutRemaining) / static_cast<float>(fadeOutTotal));
                --fadeOutRemaining;
            }
            float mono = (modal + scrape + sub) * gain * curUserGain * fadeOut * fadeEnv;
            if (useLpf) {
                const float g   = rampLpfG   ? smLpfG.step(alpha)   : smLpfG.target;
                const float mix = rampLpfMix ? smLpfMix.step(alpha) : smLpfMix.target;
                const float lp  = lpf.process(mono, g);
                mono = mono + mix * (lp - mono);
            }

            itdRing[itdWrite] = mono;
            const int dL0 = static_cast<int>(detFloorF(curItdDelayL));
            const float fL = curItdDelayL - static_cast<float>(dL0);
            const float xL = itdRing[(itdWrite - dL0) & kMask] * (1.0f - fL) +
                             itdRing[(itdWrite - dL0 - 1) & kMask] * fL;
            const int dR0 = static_cast<int>(detFloorF(curItdDelayR));
            const float fR = curItdDelayR - static_cast<float>(dR0);
            const float xR = itdRing[(itdWrite - dR0) & kMask] * (1.0f - fR) +
                             itdRing[(itdWrite - dR0 - 1) & kMask] * fR;
            itdWrite = (itdWrite + 1) & kMask;

            shadowStateL += (1.0f - shadowAlphaL) * (xL - shadowStateL);
            shadowStateR += (1.0f - shadowAlphaR) * (xR - shadowStateR);

            float outL = shadowStateL * gainL;
            float outR = shadowStateR * gainR;

            if (outPeakAbs) {
                const float al = (outL < 0.0f) ? -outL : outL;
                const float ar = (outR < 0.0f) ? -outR : outR;
                if (al > peakAbs) peakAbs = al;
                if (ar > peakAbs) peakAbs = ar;
            }

            dryL[i] += outL;
            dryR[i] += outR;
            sendL[i] += outL * reverbSend;
            sendR[i] += outR * reverbSend;

            if (stopping && fadeOutRemaining <= 0) {
                active = false;
                break;
            }
        }
        if (rampGainL)   smGainL.snapIfSettled();
        if (rampGainR)   smGainR.snapIfSettled();
        if (rampUserG)   smUserGain.snapIfSettled();
        if (rampPitch) {
            smPitch.snapIfSettled();
            pitchRatio = smPitch.s4;
            for (int m = 0; m < kModes; ++m) {
                const float w = clampf(modeBaseOmega[m] * pitchRatio, 0.001f, kMaxOmega);
                cosStep[m] = detCosF(w);
                sinStep[m] = detSinF(w);
            }
        }
        if (rampAlphaL)  smShadowAlphaL.snapIfSettled();
        if (rampAlphaR)  smShadowAlphaR.snapIfSettled();
        if (rampRevSend) smReverbSend.snapIfSettled();
        if (rampDelayL)  smItdDelayL.snapIfSettled();
        if (rampDelayR)  smItdDelayR.snapIfSettled();
        if (rampLpfG)    smLpfG.snapIfSettled();
        if (rampLpfMix)  smLpfMix.snapIfSettled();
        if (useLpf) {
            if (smLpfMix.settled() && smLpfMix.target == 0.0f) {
                lpf.reset();
            } else {
                lpf.flushDenormals();
            }
        }
        gainL = smGainL.s4;
        gainR = smGainR.s4;
        curUserGain = smUserGain.s4;
        shadowAlphaL = smShadowAlphaL.s4;
        shadowAlphaR = smShadowAlphaR.s4;
        reverbSend = smReverbSend.s4;
        curItdDelayL = smItdDelayL.s4;
        curItdDelayR = smItdDelayR.s4;
    }

    if (outPeakAbs) *outPeakAbs = peakAbs;

    framePos += n;
    remainingFrames -= n;
    if (remainingFrames <= 0) {
        active = false;
    }
}

} // namespace ae::audio
