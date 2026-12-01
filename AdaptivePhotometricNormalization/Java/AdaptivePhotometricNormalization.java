package zermind.apn;

/*
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 */

import java.awt.image.BufferedImage;
import java.util.Arrays;

/**
 * Adaptive Photometric Normalization (APN) v1.0.0.
 *
 * <p>Conservative, physics-aware photometric normalization with channel-aware shadow gating,
 * highlight-only glare reduction, wide guided gain smoothing, extended OKLab chromatic
 * mid-point blending, and box-smoothed CGA rollback:
 * <ul>
 *   <li>Shadow/Dark regions: Texture-aware, SNR-gated shadow lift with headroom protection
 *       and extended channel-aware mid-tone fade ({@code max(smoothIllum, 0.65 * maxC)} in 0.01 -> 0.40).</li>
 *   <li>Mid-tone regions: Naturally preserved dead-zone without unnecessary gain or polarization.</li>
 *   <li>Glare/Bright regions: Highlight-only Virtual Polarizer (0.60 -> 0.90, Dark Channel +
 *       Wide Guided Filter r=40) paired with smooth illumination-gated highlight roll-off
 *       (0.55 -> 0.85), wide core fade, and subtle local detail clarity.</li>
 *   <li>Transition zones: C1-continuous shadow-to-highlight blending, wide guided gain smoothing
 *       (r=72), glare-gated OKLab chroma damping, extended bell-curve OKLab (a, b) chromatic
 *       mid-point blending (0.01 -> 0.50, r=72), and box-smoothed rollback alpha (r=6) to
 *       eliminate single-pixel transition speckle.</li>
 * </ul>
 * </p>
 */
public final class AdaptivePhotometricNormalization {

    // Physical status bitmask flags
    public static final int BIT_R_CLIPPED     = 1 << 0;
    public static final int BIT_G_CLIPPED     = 1 << 1;
    public static final int BIT_B_CLIPPED     = 1 << 2;
    public static final int BIT_UNDEREXPOSED  = 1 << 3;
    public static final int BIT_RECONSTRUCTED = 1 << 4;
    public static final int BIT_LOW_CONF      = 1 << 5;
    public static final int BIT_ROLLBACK      = 1 << 6;
    public static final int BIT_INVALID       = 1 << 7;

    // Information Validity classes V0..V5
    public static final byte V0_VALID_MEASURED = 0;
    public static final byte V2_CORRECTED      = 2;
    public static final byte V3_RECONSTRUCTED  = 3;
    public static final byte V4_UNCERTAIN      = 4;
    public static final byte V5_INVALID        = 5;

    private static final float EPS_NUM = 1e-6f;
    private static final float NORM_LAP = 0.67449f * 4.472135955f; // 0.67449 * sqrt(20)

    /**
     * Only unavoidable physical safety bounds are exposed here.
     * All scene-dependent thresholds are computed automatically per image.
     */
    public static final class ApnConfig {
        /** Upper physical limit for shadow lift gain. */
        public float maxShadowGain = 4.0f;
        /** Limited virtual polarizer strength [0..0.60] to gently reduce veiling glare without artifacts. */
        public float maxPolarizerStrength = 0.22f;
        /** Conservative minimum transmission floor to prevent noise/color blow-up. */
        public float minTransmission = 0.65f;
        /** Minimum linear target illumination floor for dark-dominant scenes. */
        public float minTargetLinearLuminance = 0.14f;
        /** Gentle highlight attenuation strength in bright areas [0..0.5]. */
        public float brightAttenuationStrength = 0.14f;
        /** Subtle local detail boost in bright non-clipped areas to improve object separability. */
        public float brightDetailBoost = 0.12f;
        /** Hue-invariant OKLab chroma damping in active glare transition zones [0..0.5]. */
        public float transitionChromaDamping = 0.25f;
        /** Maximum allowed OKLab hue drift (degrees) before CGA rollback triggers. */
        public float maxHueDriftDeg = 12.0f;
        /** Number of RIBD-FGS separable tridiagonal iterations. */
        public int fgsIterations = 3;
    }

    /** Diagnostic container for physical and validity maps. */
    public static final class ApnResult {
        public final BufferedImage normalizedImage;
        public final float[] illuminationMap;
        public final float[] transmissionMap;
        public final float[] gainMap;
        public final float[] rollbackAlphaMap;
        public final byte[] statusBitmask;
        public final byte[] validityClass;
        public final float estimatedSigma;
        public final float[] estimatedIlluminant;
        public final float[] estimatedAirlight;
        public final float appliedPolarizerStrength;

        ApnResult(BufferedImage normalizedImage, float[] illuminationMap, float[] transmissionMap,
                  float[] gainMap, float[] rollbackAlphaMap, byte[] statusBitmask,
                  byte[] validityClass, float estimatedSigma, float[] estimatedIlluminant,
                  float[] estimatedAirlight, float appliedPolarizerStrength) {
            this.normalizedImage = normalizedImage;
            this.illuminationMap = illuminationMap;
            this.transmissionMap = transmissionMap;
            this.gainMap = gainMap;
            this.rollbackAlphaMap = rollbackAlphaMap;
            this.statusBitmask = statusBitmask;
            this.validityClass = validityClass;
            this.estimatedSigma = estimatedSigma;
            this.estimatedIlluminant = estimatedIlluminant;
            this.estimatedAirlight = estimatedAirlight;
            this.appliedPolarizerStrength = appliedPolarizerStrength;
        }
    }

    private final ApnConfig config;

    public AdaptivePhotometricNormalization() {
        this(new ApnConfig());
    }

    public AdaptivePhotometricNormalization(ApnConfig config) {
        this.config = (config != null) ? config : new ApnConfig();
    }

    /**
     * Automatically normalizes illumination, glare, and color of the input image.
     */
    public BufferedImage normalize(BufferedImage input) {
        return normalizeWithDiagnostics(input).normalizedImage;
    }

    /**
     * Runs the full APN v1.0.0 pipeline and returns both the normalized image and physical maps.
     */
    public ApnResult normalizeWithDiagnostics(BufferedImage input) {
        if (input == null) {
            throw new IllegalArgumentException("Input BufferedImage must not be null.");
        }
        final int w = input.getWidth();
        final int h = input.getHeight();
        final int n = w * h;
        final boolean hasAlpha = input.getColorModel().hasAlpha();

        // --------------------------------------------------------------------
        // 1. Radiometric Input Normalization (sRGB -> Linear FP32 + Clipping)
        // --------------------------------------------------------------------
        float[] linR = new float[n];
        float[] linG = new float[n];
        float[] linB = new float[n];
        int[] alphaCh = hasAlpha ? new int[n] : null;
        byte[] bitmask = new byte[n];
        byte[] validity = new byte[n];

        int[] argb = input.getRGB(0, 0, w, h, null, 0, w);
        for (int i = 0; i < n; i++) {
            int px = argb[i];
            if (hasAlpha) alphaCh[i] = (px >>> 24) & 0xFF;
            int ir = (px >>> 16) & 0xFF;
            int ig = (px >>> 8) & 0xFF;
            int ib = px & 0xFF;

            int mask = 0;
            if (ir >= 254) mask |= BIT_R_CLIPPED;
            if (ig >= 254) mask |= BIT_G_CLIPPED;
            if (ib >= 254) mask |= BIT_B_CLIPPED;
            if (ir <= 2 && ig <= 2 && ib <= 2) mask |= BIT_UNDEREXPOSED;
            if ((mask & (BIT_R_CLIPPED | BIT_G_CLIPPED | BIT_B_CLIPPED)) ==
                    (BIT_R_CLIPPED | BIT_G_CLIPPED | BIT_B_CLIPPED)) {
                mask |= BIT_INVALID;
                validity[i] = V5_INVALID;
            } else {
                validity[i] = V0_VALID_MEASURED;
            }
            bitmask[i] = (byte) mask;

            linR[i] = srgbToLinear(ir / 255.0f);
            linG[i] = srgbToLinear(ig / 255.0f);
            linB[i] = srgbToLinear(ib / 255.0f);
        }

        float[] lumY = new float[n];
        for (int i = 0; i < n; i++) {
            lumY[i] = 0.2126f * linR[i] + 0.7152f * linG[i] + 0.0722f * linB[i];
        }

        // --------------------------------------------------------------------
        // 2. Homogeneous-Block Noise Estimation & Local Statistics
        // --------------------------------------------------------------------
        float globalSigma = estimateHomogeneousBlockNoise(lumY, bitmask, w, h);
        float noiseFloor = Math.max(1e-4f, globalSigma);

        float[] localMeanY = new float[n];
        float[] localVarY = new float[n];
        float[] scratch = new float[n];
        float[] accRow = new float[w];
        computeLocalMeanVar(lumY, localMeanY, localVarY, scratch, accRow, w, h, 2);

        // --------------------------------------------------------------------
        // 3. Consensus-Weighted BISR White Balance (with Highlight-Core Fade)
        // --------------------------------------------------------------------
        float[] illuminant = estimateIlluminantBISR(linR, linG, linB, lumY, bitmask, w, h);
        float wbGainR = 1.0f / Math.max(0.25f, illuminant[0]);
        float wbGainG = 1.0f / Math.max(0.25f, illuminant[1]);
        float wbGainB = 1.0f / Math.max(0.25f, illuminant[2]);
        float wbNorm = 0.2126f * wbGainR + 0.7152f * wbGainG + 0.0722f * wbGainB;
        wbGainR = clampf(wbGainR / wbNorm, 0.65f, 1.55f);
        wbGainG = clampf(wbGainG / wbNorm, 0.65f, 1.55f);
        wbGainB = clampf(wbGainB / wbNorm, 0.65f, 1.55f);

        float[] wbR = new float[n];
        float[] wbG = new float[n];
        float[] wbB = new float[n];
        float[] wbY = new float[n];
        for (int i = 0; i < n; i++) {
            float minC = Math.min(linR[i], Math.min(linG[i], linB[i]));
            float wbFade = 1.0f - smoothstep(0.85f, 0.99f, minC);
            float effR = 1.0f + wbFade * (wbGainR - 1.0f);
            float effG = 1.0f + wbFade * (wbGainG - 1.0f);
            float effB = 1.0f + wbFade * (wbGainB - 1.0f);

            wbR[i] = linR[i] * effR;
            wbG[i] = linG[i] * effG;
            wbB[i] = linB[i] * effB;
            wbY[i] = 0.2126f * wbR[i] + 0.7152f * wbG[i] + 0.0722f * wbB[i];
        }

        float wbNoiseScale = Math.max(wbGainR, Math.max(wbGainG, wbGainB));
        float residualSigma = globalSigma * wbNoiseScale;

        // --------------------------------------------------------------------
        // 4. Smooth Conditional Partial Highlight Reconstruction
        // --------------------------------------------------------------------
        reconstructPartialHighlights(wbR, wbG, wbB, bitmask, validity, w, h);

        // --------------------------------------------------------------------
        // 5. Highlight-Only Limited Virtual Polarizer (0.60 -> 0.90)
        // --------------------------------------------------------------------
        float[] airlight = new float[]{1.0f, 1.0f, 1.0f};
        float[] transmission = new float[n];
        float[] polR = new float[n];
        float[] polG = new float[n];
        float[] polB = new float[n];
        float[] polY = new float[n];

        float appliedOmega = applyLimitedVirtualPolarizer(
                wbR, wbG, wbB, wbY, bitmask,
                polR, polG, polB, polY,
                transmission, airlight,
                scratch, accRow, w, h,
                config.maxPolarizerStrength, config.minTransmission);

        // --------------------------------------------------------------------
        // 6. RIBD-FGS Illumination Solver (FP64 Tridiagonal Thomas Passes)
        // --------------------------------------------------------------------
        float[] logLum = new float[n];
        float[] logU = new float[n];
        float[] logV = new float[n];
        float logEps = Math.max(1e-4f, 0.5f * noiseFloor);
        for (int i = 0; i < n; i++) {
            logLum[i] = (float) Math.log(polY[i] + logEps);
            logU[i] = (float) Math.log((polR[i] + logEps) / (polG[i] + logEps));
            logV[i] = (float) Math.log((polB[i] + logEps) / (polG[i] + logEps));
        }

        float[] reflectanceEdge = new float[n];
        float[] illuminationLog = solveRibdFgsIllumination(
                logLum, logU, logV, reflectanceEdge, w, h, noiseFloor, config.fgsIterations);

        float targetLogIllum = estimateAdaptiveTargetLogIllumination(
                illuminationLog, bitmask, config.minTargetLinearLuminance);

        // --------------------------------------------------------------------
        // 7. C1-Continuous Shadow-to-Highlight Blending + Wide Guided Gain
        //    Smoothing + Extended OKLab Chromatic Mid-Point Blending
        // --------------------------------------------------------------------
        float[] rawGain = new float[n];
        float[] gainMap = new float[n];
        float[] candR = new float[n];
        float[] candG = new float[n];
        float[] candB = new float[n];

        float sigmaAllowed = Math.max(0.025f, 3.0f * residualSigma);

        // Pass 7a: Compute per-pixel base gain (without high-frequency detail boost)
        for (int i = 0; i < n; i++) {
            float t = transmission[i];
            float localSigma = residualSigma / (t + EPS_NUM);
            float localVarFloor = localSigma * localSigma;
            float blackStart = 2.0f * localSigma;
            float blackSpan = Math.max(0.004f, 8.0f * localSigma);

            float deltaIllum = targetLogIllum - illuminationLog[i];
            float smoothIllum = (float) Math.exp(illuminationLog[i]);

            // 1. Shadow lift gain with extended, channel-aware mid-tone fade (0.01 -> 0.40)
            float gShadow = 1.0f;
            if (deltaIllum > -0.25f) {
                float gTarget = (float) Math.exp(Math.max(0.0f, deltaIllum));
                float snrTerm = localSigma / (polY[i] + logEps);
                float gSnr = 1.0f + (gTarget - 1.0f) / (1.0f + 1.2f * snrTerm);
                float gNoise = sigmaAllowed / (localSigma + EPS_NUM);
                float gRaw = Math.max(1.0f, Math.min(Math.min(gSnr, gNoise), config.maxShadowGain));

                float lumWeight = clampf((polY[i] - blackStart) / blackSpan, 0.0f, 1.0f);
                float textureSignal = Math.max(0.0f, localVarY[i] - 2.0f * localVarFloor);
                float textureWeight = clampf(textureSignal / (6.0f * localVarFloor + 1e-6f), 0.0f, 1.0f);
                float blackWeight = Math.max(lumWeight, textureWeight);

                gShadow = 1.0f + blackWeight * (gRaw - 1.0f);
                float maxC = Math.max(polR[i], Math.max(polG[i], polB[i]));
                float gHeadroom = 0.98f / (maxC + EPS_NUM);
                gShadow = Math.min(gShadow, Math.max(1.0f, gHeadroom));

                float shadowSignal = Math.max(smoothIllum, 0.65f * maxC);
                float shadowEnv = 1.0f - smoothstep(0.01f, 0.40f, shadowSignal);
                gShadow = 1.0f + shadowEnv * (gShadow - 1.0f);
            }

            // 2. Highlight-only base attenuation (0.55 -> 0.85 on smoothIllum)
            float gBright = 1.0f;
            if (deltaIllum < 0.25f) {
                float excessLog = Math.max(0.0f, -deltaIllum);
                float minC = Math.min(linR[i], Math.min(linG[i], linB[i]));
                float coreFade = smoothstep(0.70f, 0.98f, minC);

                float glareAtten = (float) Math.exp(-config.brightAttenuationStrength * clampf(excessLog, 0.0f, 1.4f));
                gBright = clampf(glareAtten, 0.80f, 1.0f);
                gBright = gBright + coreFade * (1.0f - gBright);

                float brightEnv = smoothstep(0.55f, 0.85f, smoothIllum);
                gBright = 1.0f + brightEnv * (gBright - 1.0f);
            }

            float brightMix = smoothstep(-0.25f, 0.25f, -deltaIllum);
            rawGain[i] = gShadow + brightMix * (gBright - gShadow);
        }

        // Pass 7b: Wide-radius (72) edge-aware Guided Filter gain smoothing
        guidedFilterGray(polY, rawGain, gainMap, scratch, accRow, w, h, 72, 4e-2f);

        // Pass 7c: Apply smoothed gain, bright-area detail clarity, and collect OKLab channels
        float[] candL = new float[n];
        float[] candA = new float[n];
        float[] candB_ok = new float[n];
        float[] labBuf = new float[3];
        float[] rgbBuf = new float[3];

        for (int i = 0; i < n; i++) {
            float t = transmission[i];
            float smoothIllum = (float) Math.exp(illuminationLog[i]);
            float gEff = clampf(gainMap[i], 0.78f, config.maxShadowGain);

            // Re-apply subtle high-frequency detail clarity only in bright non-clipped regions
            if (smoothIllum > 0.55f) {
                float minC = Math.min(linR[i], Math.min(linG[i], linB[i]));
                float coreFade = smoothstep(0.70f, 0.98f, minC);
                float brightEnv = smoothstep(0.55f, 0.85f, smoothIllum);
                float detailLog = logLum[i] - illuminationLog[i];
                float detailClarity = (float) Math.exp(
                        config.brightDetailBoost * brightEnv * (1.0f - coreFade) * clampf(detailLog, -0.5f, 0.5f));
                gEff *= detailClarity;
            }

            // Final per-pixel headroom safety after smoothing
            if (gEff > 1.0f) {
                float maxC = Math.max(polR[i], Math.max(polG[i], polB[i]));
                float gHeadroom = 0.98f / (maxC + EPS_NUM);
                gEff = Math.min(gEff, Math.max(1.0f, gHeadroom));
            }

            float nr = polR[i] * gEff;
            float ng = polG[i] * gEff;
            float nb = polB[i] * gEff;

            // Convert to OKLab for glare chroma damping and chromatic mid-point blending
            linearRgbToOklab(Math.max(0.0f, nr), Math.max(0.0f, ng), Math.max(0.0f, nb), labBuf);

            float glareActive = smoothstep(0.01f, 0.12f, 1.0f - t);
            float totalGain = gEff / (t + EPS_NUM);
            if (glareActive > 0.001f && totalGain > 1.15f && config.transitionChromaDamping > 0.0f) {
                float chroma = (float) Math.sqrt(labBuf[1] * labBuf[1] + labBuf[2] * labBuf[2]);
                float chromaWeight = smoothstep(0.08f, 0.22f, chroma);
                if (chromaWeight > 0.001f) {
                    float gainExcess = clampf(totalGain - 1.15f, 0.0f, 2.5f);
                    float chromaScale = 1.0f / (1.0f + config.transitionChromaDamping * glareActive * gainExcess * chromaWeight);
                    labBuf[1] *= chromaScale;
                    labBuf[2] *= chromaScale;
                }
            }

            candL[i] = labBuf[0];
            candA[i] = labBuf[1];
            candB_ok[i] = labBuf[2];
            gainMap[i] = gEff;

            if ((Math.abs(gEff - 1.0f) > 0.05f || t < 0.94f) && validity[i] == V0_VALID_MEASURED) {
                validity[i] = V2_CORRECTED;
            }
        }

        // Pass 7d: Extended OKLab (a, b) Chromatic Mid-Point Blending (0.01 -> 0.50, r=72)
        // Luminance (L) is untouched to preserve full texture sharpness.
        float[] smoothA = new float[n];
        float[] smoothB = new float[n];
        guidedFilterGray(candL, candA, smoothA, scratch, accRow, w, h, 72, 4e-2f);
        guidedFilterGray(candL, candB_ok, smoothB, scratch, accRow, w, h, 72, 4e-2f);

        for (int i = 0; i < n; i++) {
            float smoothIllum = (float) Math.exp(illuminationLog[i]);
            // Extended bell curve between dark (0.01) and bright (0.50): 0 at both ends, 1 at midpoint
            float u = smoothstep(0.01f, 0.50f, smoothIllum);
            float transWeight = 4.0f * u * (1.0f - u);
            float chromaBlend = 0.85f * transWeight;

            float finalA = candA[i] + chromaBlend * (smoothA[i] - candA[i]);
            float finalB = candB_ok[i] + chromaBlend * (smoothB[i] - candB_ok[i]);

            oklabToLinearRgb(candL[i], finalA, finalB, rgbBuf);
            float nr = rgbBuf[0], ng = rgbBuf[1], nb = rgbBuf[2];

            if (nr > 1.0f || ng > 1.0f || nb > 1.0f || nr < 0.0f || ng < 0.0f || nb < 0.0f) {
                float[] mapped = mapToSrgbGamutOklab(nr, ng, nb);
                nr = mapped[0];
                ng = mapped[1];
                nb = mapped[2];
            }

            candR[i] = nr;
            candG[i] = ng;
            candB[i] = nb;
        }

        // --------------------------------------------------------------------
        // 8. Constraint-Gated Acceptance (CGA) & Box-Smoothed Photometric Rollback
        // --------------------------------------------------------------------
        float[] outR = new float[n];
        float[] outG = new float[n];
        float[] outB = new float[n];
        float[] alphaMap = applyConstraintGatedRollback(
                polR, polG, polB, candR, candG, candB,
                reflectanceEdge, localVarY, residualSigma, sigmaAllowed,
                (float) Math.toRadians(config.maxHueDriftDeg),
                bitmask, outR, outG, outB, w, h);

        // --------------------------------------------------------------------
        // 9. Linear FP32 -> sRGB BufferedImage Output
        // --------------------------------------------------------------------
        int outType = hasAlpha ? BufferedImage.TYPE_INT_ARGB : BufferedImage.TYPE_INT_RGB;
        BufferedImage output = new BufferedImage(w, h, outType);
        int[] outArgb = new int[n];
        for (int i = 0; i < n; i++) {
            int r8 = clampi(Math.round(linearToSrgb(clampf(outR[i], 0.0f, 1.0f)) * 255.0f), 0, 255);
            int g8 = clampi(Math.round(linearToSrgb(clampf(outG[i], 0.0f, 1.0f)) * 255.0f), 0, 255);
            int b8 = clampi(Math.round(linearToSrgb(clampf(outB[i], 0.0f, 1.0f)) * 255.0f), 0, 255);
            int a8 = hasAlpha ? alphaCh[i] : 255;
            outArgb[i] = (a8 << 24) | (r8 << 16) | (g8 << 8) | b8;
        }
        output.setRGB(0, 0, w, h, outArgb, 0, w);

        float[] illumLinear = new float[n];
        for (int i = 0; i < n; i++) {
            illumLinear[i] = (float) Math.exp(illuminationLog[i]);
        }

        return new ApnResult(output, illumLinear, transmission, gainMap, alphaMap,
                bitmask, validity, globalSigma, illuminant, airlight, appliedOmega);
    }

    // ========================================================================
    // Diagnostics Printer
    // ========================================================================

    public static void printDiagnostics(ApnResult res) {
        if (res == null || res.statusBitmask == null) {
            System.out.println("ApnResult is null or empty.");
            return;
        }
        final int n = res.statusBitmask.length;
        int v0 = 0, v2 = 0, v3 = 0, v4 = 0, v5 = 0;
        int rollbackCnt = 0, underexpCnt = 0, clippedAnyCnt = 0, invalidCnt = 0;

        double gainSum = 0.0, alphaSum = 0.0, transSum = 0.0;
        float gainMin = Float.MAX_VALUE, gainMax = -Float.MAX_VALUE;
        int liftedCnt = 0;
        final int clipAnyMask = BIT_R_CLIPPED | BIT_G_CLIPPED | BIT_B_CLIPPED;

        for (int i = 0; i < n; i++) {
        	switch (res.validityClass[i]) {
            case V0_VALID_MEASURED:
            	v0++;
            	break;
            case V2_CORRECTED:
            	v2++;
            	break;
            case V3_RECONSTRUCTED:
            	v3++;
            	break;
            case V4_UNCERTAIN:
            	v4++;
            	break;
            case V5_INVALID:
            	v5++;
            	break;
        	}
        	int m = res.statusBitmask[i] & 0xFF;
            if ((m & BIT_ROLLBACK) != 0)     rollbackCnt++;
            if ((m & BIT_UNDEREXPOSED) != 0) underexpCnt++;
            if ((m & clipAnyMask) != 0)      clippedAnyCnt++;
            if ((m & BIT_INVALID) != 0)      invalidCnt++;

            float g = res.gainMap[i];
            gainSum += g;
            if (g < gainMin) gainMin = g;
            if (g > gainMax) gainMax = g;
            if (g > 1.05f) liftedCnt++;

            alphaSum += res.rollbackAlphaMap[i];
            transSum += res.transmissionMap[i];
        }

        double pct = 100.0 / n;
        System.out.println("================ APN v1.0.0 DIAGNOSTICS ================");
        System.out.printf("Resolution          : %d x %d (%d px)%n",
                res.normalizedImage.getWidth(), res.normalizedImage.getHeight(), n);
        System.out.printf("Estimated Sigma     : %.5f%n", res.estimatedSigma);
        System.out.printf("Estimated Illuminant: [%.4f, %.4f, %.4f]%n",
                res.estimatedIlluminant[0], res.estimatedIlluminant[1], res.estimatedIlluminant[2]);
        System.out.printf("Virtual Polarizer   : omega=%.3f, meanT=%.3f, Airlight=[%.3f, %.3f, %.3f]%n",
                res.appliedPolarizerStrength, transSum / n,
                res.estimatedAirlight[0], res.estimatedAirlight[1], res.estimatedAirlight[2]);
        System.out.println("------------------------------------------------------");
        System.out.printf("V0 Valid Measured   : %6.2f%%%n", v0 * pct);
        System.out.printf("V2 Corrected        : %6.2f%%%n", v2 * pct);
        System.out.printf("V3 Reconstructed    : %6.2f%%%n", v3 * pct);
        System.out.printf("V4 Uncertain        : %6.2f%%%n", v4 * pct);
        System.out.printf("V5 Invalid (Clipped): %6.2f%%%n", v5 * pct);
        System.out.println("------------------------------------------------------");
        System.out.printf("BIT_UNDEREXPOSED    : %6.2f%%%n", underexpCnt * pct);
        System.out.printf("BIT_CLIPPED (any)   : %6.2f%%%n", clippedAnyCnt * pct);
        System.out.printf("BIT_INVALID (all 3) : %6.2f%%%n", invalidCnt * pct);
        System.out.printf("BIT_ROLLBACK        : %6.2f%% (Mean alpha: %.3f)%n",
                rollbackCnt * pct, alphaSum / n);
        System.out.println("------------------------------------------------------");
        System.out.printf("Gain (min/avg/max)  : %.3fx / %.3fx / %.3fx%n",
                gainMin, gainSum / n, gainMax);
        System.out.printf("Shadow Lifted (>1.05): %6.2f%%%n", liftedCnt * pct);
        System.out.println("======================================================");
    }

    // ========================================================================
    // Highlight-Only Limited Virtual Polarizer (Dark Channel + Guided Filter)
    // ========================================================================

    private static float applyLimitedVirtualPolarizer(
            float[] r, float[] g, float[] b, float[] y, byte[] bitmask,
            float[] outR, float[] outG, float[] outB, float[] outY,
            float[] transOut, float[] airlightOut,
            float[] scratch, float[] accRow, int w, int h,
            float maxOmega, float tMin) {
        final int n = w * h;

        int step = Math.max(1, n / 8192);
        float[] brightSamples = new float[(n + step - 1) / step];
        int cnt = 0;
        for (int i = 0; i < n; i += step) {
            if ((bitmask[i] & BIT_INVALID) == 0) {
                brightSamples[cnt++] = y[i];
            }
        }
        float threshY = 0.70f;
        if (cnt > 16) {
            Arrays.sort(brightSamples, 0, cnt);
            threshY = Math.max(0.50f, brightSamples[(int) (cnt * 0.96)]);
        }

        double aR = 0.0, aG = 0.0, aB = 0.0;
        int aCnt = 0;
        for (int i = 0; i < n; i++) {
            if ((bitmask[i] & BIT_INVALID) == 0 && y[i] >= threshY) {
                aR += r[i]; aG += g[i]; aB += b[i];
                aCnt++;
            }
        }
        if (aCnt < 32) {
            System.arraycopy(r, 0, outR, 0, n);
            System.arraycopy(g, 0, outG, 0, n);
            System.arraycopy(b, 0, outB, 0, n);
            System.arraycopy(y, 0, outY, 0, n);
            Arrays.fill(transOut, 1.0f);
            return 0.0f;
        }

        float airR = clampf((float) (aR / aCnt), 0.35f, 1.0f);
        float airG = clampf((float) (aG / aCnt), 0.35f, 1.0f);
        float airB = clampf((float) (aB / aCnt), 0.35f, 1.0f);
        airlightOut[0] = airR;
        airlightOut[1] = airG;
        airlightOut[2] = airB;

        float[] minNorm = new float[n];
        for (int i = 0; i < n; i++) {
            float nr = r[i] / (airR + EPS_NUM);
            float ng = g[i] / (airG + EPS_NUM);
            float nb = b[i] / (airB + EPS_NUM);
            minNorm[i] = Math.min(nr, Math.min(ng, nb));
        }

        float[] darkChannel = new float[n];
        minFilter2D(minNorm, scratch, darkChannel, w, h, 5);

        float[] dcSamples = new float[(n + step - 1) / step];
        int dcCnt = 0;
        for (int i = 0; i < n; i += step) {
            dcSamples[dcCnt++] = darkChannel[i];
        }
        Arrays.sort(dcSamples, 0, dcCnt);
        float dcP90 = dcSamples[(int) (dcCnt * 0.90)];
        float glarePresence = smoothstep(0.18f, 0.55f, dcP90);
        float omega = maxOmega * glarePresence;

        if (omega < 0.02f) {
            System.arraycopy(r, 0, outR, 0, n);
            System.arraycopy(g, 0, outG, 0, n);
            System.arraycopy(b, 0, outB, 0, n);
            System.arraycopy(y, 0, outY, 0, n);
            Arrays.fill(transOut, 1.0f);
            return 0.0f;
        }

        float[] tRaw = new float[n];
        for (int i = 0; i < n; i++) {
            // Strictly confine polarizer to excessive glare/blown highlight zones (0.60 -> 0.90)
            float brightMask = smoothstep(0.60f, 0.90f, y[i]);
            tRaw[i] = clampf(1.0f - omega * brightMask * darkChannel[i], tMin, 1.0f);
        }
        // Wide radius (40) and soft eps (1e-2f) for seamless, ring-free highlight transitions
        guidedFilterGray(y, tRaw, transOut, scratch, accRow, w, h, 40, 1e-2f);

        for (int i = 0; i < n; i++) {
            float t = clampf(transOut[i], tMin, 1.0f);
            transOut[i] = t;
            float invT = 1.0f / t;
            float minC = Math.min(r[i], Math.min(g[i], b[i]));
            float coreFade = smoothstep(0.70f, 0.98f, minC);

            float jr = Math.max(0.0f, (r[i] - airR) * invT + airR);
            float jg = Math.max(0.0f, (g[i] - airG) * invT + airG);
            float jb = Math.max(0.0f, (b[i] - airB) * invT + airB);

            outR[i] = jr + coreFade * (r[i] - jr);
            outG[i] = jg + coreFade * (g[i] - jg);
            outB[i] = jb + coreFade * (b[i] - jb);
            outY[i] = 0.2126f * outR[i] + 0.7152f * outG[i] + 0.0722f * outB[i];
        }
        return omega;
    }

    private static void minFilter2D(float[] src, float[] tmp, float[] dst, int w, int h, int radius) {
        for (int y = 0; y < h; y++) {
            int row = y * w;
            for (int x = 0; x < w; x++) {
                float m = Float.MAX_VALUE;
                int x0 = Math.max(0, x - radius), x1 = Math.min(w - 1, x + radius);
                for (int k = x0; k <= x1; k++) {
                    float v = src[row + k];
                    if (v < m) m = v;
                }
                tmp[row + x] = m;
            }
        }
        for (int y = 0; y < h; y++) {
            int y0 = Math.max(0, y - radius), y1 = Math.min(h - 1, y + radius);
            int outRow = y * w;
            for (int x = 0; x < w; x++) {
                float m = Float.MAX_VALUE;
                for (int k = y0; k <= y1; k++) {
                    float v = tmp[k * w + x];
                    if (v < m) m = v;
                }
                dst[outRow + x] = m;
            }
        }
    }

    private static void guidedFilterGray(float[] guide, float[] src, float[] dst,
                                         float[] scratch, float[] accRow,
                                         int w, int h, int radius, float eps) {
        int n = w * h;
        float invN = 1.0f / ((2 * radius + 1) * (2 * radius + 1));

        float[] meanI = new float[n];
        float[] meanP = new float[n];
        float[] corrII = new float[n];
        float[] corrIP = new float[n];

        boxSum2D(guide, scratch, accRow, meanI, w, h, radius);
        boxSum2D(src, scratch, accRow, meanP, w, h, radius);

        float[] ii = new float[n];
        float[] ip = new float[n];
        for (int i = 0; i < n; i++) {
            meanI[i] *= invN;
            meanP[i] *= invN;
            ii[i] = guide[i] * guide[i];
            ip[i] = guide[i] * src[i];
        }
        boxSum2D(ii, scratch, accRow, corrII, w, h, radius);
        boxSum2D(ip, scratch, accRow, corrIP, w, h, radius);

        float[] a = new float[n];
        float[] b = new float[n];
        for (int i = 0; i < n; i++) {
            float varI = Math.max(0.0f, corrII[i] * invN - meanI[i] * meanI[i]);
            float covIP = corrIP[i] * invN - meanI[i] * meanP[i];
            a[i] = covIP / (varI + eps);
            b[i] = meanP[i] - a[i] * meanI[i];
        }

        float[] meanA = new float[n];
        float[] meanB = new float[n];
        boxSum2D(a, scratch, accRow, meanA, w, h, radius);
        boxSum2D(b, scratch, accRow, meanB, w, h, radius);

        for (int i = 0; i < n; i++) {
            dst[i] = (meanA[i] * invN) * guide[i] + (meanB[i] * invN);
        }
    }

    // ========================================================================
    // 1. Homogeneous-Block Noise Estimation (Texture-Immune)
    // ========================================================================

    private static float estimateHomogeneousBlockNoise(float[] y, byte[] bitmask, int w, int h) {
        final int block = 16;
        if (w < block * 2 || h < block * 2) return 0.004f;

        int maxBlocks = (w / block) * (h / block);
        float[] blockVar = new float[maxBlocks];
        float[] blockSigma = new float[maxBlocks];
        int validBlocks = 0;
        float[] lapBuf = new float[(block - 2) * (block - 2)];

        for (int by = 0; by + block <= h; by += block) {
            for (int bx = 0; bx + block <= w; bx += block) {
                double sum = 0.0, sum2 = 0.0;
                int validPx = 0;
                for (int r = by; r < by + block; r++) {
                    int row = r * w;
                    for (int c = bx; c < bx + block; c++) {
                        int idx = row + c;
                        if ((bitmask[idx] & (BIT_INVALID | BIT_UNDEREXPOSED)) != 0) continue;
                        double v = y[idx];
                        sum += v;
                        sum2 += v * v;
                        validPx++;
                    }
                }
                if (validPx < (block * block) / 2) continue;
                double mean = sum / validPx;
                double var = Math.max(0.0, (sum2 / validPx) - mean * mean);

                int lCnt = 0;
                for (int r = by + 1; r < by + block - 1; r++) {
                    int ru = (r - 1) * w, rc = r * w, rd = (r + 1) * w;
                    for (int c = bx + 1; c < bx + block - 1; c++) {
                        float lap = y[ru + c] + y[rd + c] + y[rc + c - 1] + y[rc + c + 1] - 4.0f * y[rc + c];
                        lapBuf[lCnt++] = Math.abs(lap);
                    }
                }
                Arrays.sort(lapBuf, 0, lCnt);
                blockVar[validBlocks] = (float) var;
                blockSigma[validBlocks] = lapBuf[lCnt / 2] / NORM_LAP;
                validBlocks++;
            }
        }

        if (validBlocks < 4) return 0.004f;

        Integer[] order = new Integer[validBlocks];
        for (int i = 0; i < validBlocks; i++) order[i] = i;
        Arrays.sort(order, (a, b) -> Float.compare(blockVar[a], blockVar[b]));

        int keep = Math.max(3, validBlocks / 5);
        float[] homSigmas = new float[keep];
        for (int i = 0; i < keep; i++) {
            homSigmas[i] = blockSigma[order[i]];
        }
        Arrays.sort(homSigmas);
        return clampf(homSigmas[keep / 2], 1e-4f, 0.05f);
    }

    // ========================================================================
    // 2. Consensus-Weighted BISR White Balance
    // ========================================================================

    private static float[] estimateIlluminantBISR(float[] r, float[] g, float[] b,
                                                  float[] y, byte[] bitmask, int w, int h) {
        int n = w * h;
        double gwR = 0, gwG = 0, gwB = 0;
        double sgR = 0, sgG = 0, sgB = 0;
        int validCnt = 0;

        for (int i = 0; i < n; i++) {
            if ((bitmask[i] & (BIT_R_CLIPPED | BIT_G_CLIPPED | BIT_B_CLIPPED | BIT_UNDEREXPOSED)) != 0) {
                continue;
            }
            double rv = r[i], gv = g[i], bv = b[i];
            gwR += rv; gwG += gv; gwB += bv;
            double r2 = rv * rv, g2 = gv * gv, b2 = bv * bv;
            sgR += r2 * r2; sgG += g2 * g2; sgB += b2 * b2;
            validCnt++;
        }
        if (validCnt < 16) return new float[]{1.0f, 1.0f, 1.0f};

        float[] eGW = normalizeVec3((float) (gwR / validCnt), (float) (gwG / validCnt), (float) (gwB / validCnt));
        float[] eSG = normalizeVec3((float) Math.pow(sgR / validCnt, 0.25),
                                    (float) Math.pow(sgG / validCnt, 0.25),
                                    (float) Math.pow(sgB / validCnt, 0.25));

        double geR = 0, geG = 0, geB = 0;
        int geCnt = 0;
        for (int row = 1; row < h - 1; row += 2) {
            int off = row * w;
            for (int col = 1; col < w - 1; col += 2) {
                int i = off + col;
                if ((bitmask[i] & BIT_INVALID) != 0) continue;
                geR += Math.abs(r[i + 1] - r[i - 1]) + Math.abs(r[i + w] - r[i - w]);
                geG += Math.abs(g[i + 1] - g[i - 1]) + Math.abs(g[i + w] - g[i - w]);
                geB += Math.abs(b[i + 1] - b[i - 1]) + Math.abs(b[i + w] - b[i - w]);
                geCnt++;
            }
        }
        float[] eGE = (geCnt > 16) ? normalizeVec3((float) geR, (float) geG, (float) geB) : eGW;

        float[] e1 = normalizeVec3(
                0.20f * eGW[0] + 0.35f * eSG[0] + 0.45f * eGE[0],
                0.20f * eGW[1] + 0.35f * eSG[1] + 0.45f * eGE[1],
                0.20f * eGW[2] + 0.35f * eSG[2] + 0.45f * eGE[2]);

        double spreadDeg = Math.max(angularErrorDeg(eGW, eGE), angularErrorDeg(eSG, eGE));
        float consensusConf = clampf((float) (1.0 - (spreadDeg - 3.0) / 12.0), 0.20f, 1.0f);

        float[] neutral = normalizeVec3(1.0f, 1.0f, 1.0f);
        float[] eDamped = normalizeVec3(
                neutral[0] + consensusConf * (e1[0] - neutral[0]),
                neutral[1] + consensusConf * (e1[1] - neutral[1]),
                neutral[2] + consensusConf * (e1[2] - neutral[2]));

        double spR = 0, spG = 0, spB = 0;
        int spCnt = 0;
        for (int i = 0; i < n; i++) {
            if ((bitmask[i] & (BIT_R_CLIPPED | BIT_G_CLIPPED | BIT_B_CLIPPED)) != 0) continue;
            if (y[i] > 0.72f) {
                spR += r[i]; spG += g[i]; spB += b[i];
                spCnt++;
            }
        }
        if (spCnt >= 32) {
            float[] eSpec = normalizeVec3((float) spR, (float) spG, (float) spB);
            if (angularErrorDeg(eDamped, eSpec) <= 8.0) {
                return normalizeVec3(
                        0.75f * eDamped[0] + 0.25f * eSpec[0],
                        0.75f * eDamped[1] + 0.25f * eSpec[1],
                        0.75f * eDamped[2] + 0.25f * eSpec[2]);
            }
        }
        return eDamped;
    }

    private static double angularErrorDeg(float[] a, float[] b) {
        float dot = clampf(a[0] * b[0] + a[1] * b[1] + a[2] * b[2], -1.0f, 1.0f);
        return Math.toDegrees(Math.acos(dot));
    }

    // ========================================================================
    // 3. Adaptive Target Illumination
    // ========================================================================

    private static float estimateAdaptiveTargetLogIllumination(
            float[] illumLog, byte[] bitmask, float minTargetLinear) {
        int n = illumLog.length;
        int step = Math.max(1, n / 4096);
        float[] samples = new float[(n + step - 1) / step];
        int cnt = 0;
        for (int i = 0; i < n; i += step) {
            if ((bitmask[i] & (BIT_INVALID | BIT_UNDEREXPOSED)) == 0) {
                samples[cnt++] = illumLog[i];
            }
        }
        float floorLog = (float) Math.log(Math.max(0.05f, minTargetLinear));
        if (cnt == 0) return floorLog;
        Arrays.sort(samples, 0, cnt);
        float p75 = samples[(int) (cnt * 0.75)];
        return Math.max(p75, floorLog);
    }

    // ========================================================================
    // 4. Radiometric, Smooth Reconstruction, RIBD-FGS, OKLab & CGA Rollback
    // ========================================================================

    private static float srgbToLinear(float s) {
        return (s <= 0.04045f) ? (s / 12.92f) : (float) Math.pow((s + 0.055) / 1.055, 2.4);
    }

    private static float linearToSrgb(float l) {
        return (l <= 0.0031308f) ? (l * 12.92f) : (float) (1.055 * Math.pow(l, 1.0 / 2.4) - 0.055);
    }

    private static void reconstructPartialHighlights(float[] r, float[] g, float[] b,
                                                     byte[] bitmask, byte[] validity, int w, int h) {
        final int clipAll = BIT_R_CLIPPED | BIT_G_CLIPPED | BIT_B_CLIPPED;
        for (int y = 1; y < h - 1; y++) {
            int off = y * w;
            for (int x = 1; x < w - 1; x++) {
                int i = off + x;
                int m = bitmask[i] & 0xFF;
                int clipBits = m & clipAll;
                if (clipBits == 0 || clipBits == clipAll) continue;

                float rhoR = 0, rhoG = 0, rhoB = 0;
                int support = 0;
                for (int dy = -1; dy <= 1; dy++) {
                    int nOff = (y + dy) * w;
                    for (int dx = -1; dx <= 1; dx++) {
                        int ni = nOff + x + dx;
                        if ((bitmask[ni] & clipAll) == 0) {
                            float sum = r[ni] + g[ni] + b[ni] + EPS_NUM;
                            rhoR += r[ni] / sum;
                            rhoG += g[ni] / sum;
                            rhoB += b[ni] / sum;
                            support++;
                        }
                    }
                }
                if (support < 3) {
                    bitmask[i] = (byte) (m | BIT_LOW_CONF);
                    validity[i] = V4_UNCERTAIN;
                    continue;
                }
                rhoR /= support; rhoG /= support; rhoB /= support;
                float num = 0, den = EPS_NUM;
                if ((clipBits & BIT_R_CLIPPED) == 0) { num += rhoR * r[i]; den += rhoR * rhoR; }
                if ((clipBits & BIT_G_CLIPPED) == 0) { num += rhoG * g[i]; den += rhoG * rhoG; }
                if ((clipBits & BIT_B_CLIPPED) == 0) { num += rhoB * b[i]; den += rhoB * rhoB; }
                float kHat = num / den;

                float blend = clampf(0.5f + 0.5f * ((support - 3) / 5.0f), 0.5f, 1.0f);
                if ((clipBits & BIT_R_CLIPPED) != 0) {
                    float est = Math.max(r[i], kHat * rhoR);
                    r[i] = r[i] + blend * (est - r[i]);
                }
                if ((clipBits & BIT_G_CLIPPED) != 0) {
                    float est = Math.max(g[i], kHat * rhoG);
                    g[i] = g[i] + blend * (est - g[i]);
                }
                if ((clipBits & BIT_B_CLIPPED) != 0) {
                    float est = Math.max(b[i], kHat * rhoB);
                    b[i] = b[i] + blend * (est - b[i]);
                }

                bitmask[i] = (byte) (m | BIT_RECONSTRUCTED);
                validity[i] = V3_RECONSTRUCTED;
            }
        }
    }

    private static float[] solveRibdFgsIllumination(float[] logLum, float[] logU, float[] logV,
                                                    float[] reflectanceEdgeOut, int w, int h,
                                                    float noiseFloor, int iterations) {
        int n = w * h;
        double[] ell = new double[n];
        for (int i = 0; i < n; i++) ell[i] = logLum[i];

        for (int y = 1; y < h - 1; y++) {
            int off = y * w;
            for (int x = 1; x < w - 1; x++) {
                int i = off + x;
                float dux = logU[i + 1] - logU[i - 1], duy = logU[i + w] - logU[i - w];
                float dvx = logV[i + 1] - logV[i - 1], dvy = logV[i + w] - logV[i - w];
                float chromaGrad = (float) Math.sqrt(dux * dux + duy * duy + dvx * dvx + dvy * dvy);
                reflectanceEdgeOut[i] = clampf(chromaGrad / (0.18f + noiseFloor), 0.0f, 1.0f);
            }
        }

        final double lambdaBase = 45.0;
        final double sigmaChroma = 0.12;
        int iters = Math.max(1, iterations);
        int maxDim = Math.max(w, h);
        double[] cPrime = new double[maxDim];
        double[] dPrime = new double[maxDim];
        double[] wEdge = new double[maxDim];

        for (int it = 0; it < iters; it++) {
            double lambda = 1.5 * lambdaBase * Math.pow(4.0, iters - 1 - it)
                    / (Math.pow(4.0, iters) - 1.0);

            for (int y = 0; y < h; y++) {
                int off = y * w;
                for (int x = 0; x < w - 1; x++) {
                    int i = off + x;
                    double dChroma = Math.abs(logU[i + 1] - logU[i]) + Math.abs(logV[i + 1] - logV[i]);
                    double dLum = Math.abs(logLum[i + 1] - logLum[i]);
                    double shadowProb = Math.exp(-dChroma / sigmaChroma) * (1.0 - Math.exp(-dLum / 0.25));
                    wEdge[x] = lambda * (1.0 - 0.85 * shadowProb);
                }
                for (int x = 0; x < w; x++) {
                    double a = (x > 0) ? -wEdge[x - 1] : 0.0;
                    double c = (x < w - 1) ? -wEdge[x] : 0.0;
                    double bDiag = 1.0 - a - c;
                    double rhs = ell[off + x];
                    if (x == 0) {
                        cPrime[0] = c / bDiag;
                        dPrime[0] = rhs / bDiag;
                    } else {
                        double denom = bDiag - a * cPrime[x - 1];
                        cPrime[x] = c / denom;
                        dPrime[x] = (rhs - a * dPrime[x - 1]) / denom;
                    }
                }
                ell[off + w - 1] = dPrime[w - 1];
                for (int x = w - 2; x >= 0; x--) ell[off + x] = dPrime[x] - cPrime[x] * ell[off + x + 1];
            }

            for (int x = 0; x < w; x++) {
                for (int y = 0; y < h - 1; y++) {
                    int i = y * w + x;
                    double dChroma = Math.abs(logU[i + w] - logU[i]) + Math.abs(logV[i + w] - logV[i]);
                    double dLum = Math.abs(logLum[i + w] - logLum[i]);
                    double shadowProb = Math.exp(-dChroma / sigmaChroma) * (1.0 - Math.exp(-dLum / 0.25));
                    wEdge[y] = lambda * (1.0 - 0.85 * shadowProb);
                }
                for (int y = 0; y < h; y++) {
                    double a = (y > 0) ? -wEdge[y - 1] : 0.0;
                    double c = (y < h - 1) ? -wEdge[y] : 0.0;
                    double bDiag = 1.0 - a - c;
                    double rhs = ell[y * w + x];
                    if (y == 0) {
                        cPrime[0] = c / bDiag;
                        dPrime[0] = rhs / bDiag;
                    } else {
                        double denom = bDiag - a * cPrime[y - 1];
                        cPrime[y] = c / denom;
                        dPrime[y] = (rhs - a * dPrime[y - 1]) / denom;
                    }
                }
                ell[(h - 1) * w + x] = dPrime[h - 1];
                for (int y = h - 2; y >= 0; y--) ell[y * w + x] = dPrime[y] - cPrime[y] * ell[(y + 1) * w + x];
            }
        }

        float[] out = new float[n];
        for (int i = 0; i < n; i++) out[i] = (float) ell[i];
        return out;
    }

    private static void linearRgbToOklab(float r, float g, float b, float[] outLab) {
        float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
        float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
        float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;
        float l_ = (float) Math.cbrt(Math.max(0.0f, l));
        float m_ = (float) Math.cbrt(Math.max(0.0f, m));
        float s_ = (float) Math.cbrt(Math.max(0.0f, s));
        outLab[0] = 0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_;
        outLab[1] = 1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_;
        outLab[2] = 0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_;
    }

    private static void oklabToLinearRgb(float L, float a, float b, float[] outRgb) {
        float l_ = L + 0.3963377774f * a + 0.2158037573f * b;
        float m_ = L - 0.1055613458f * a - 0.0638541728f * b;
        float s_ = L - 0.0894841775f * a - 1.2914855480f * b;
        float l = l_ * l_ * l_, m = m_ * m_ * m_, s = s_ * s_ * s_;
        outRgb[0] = +4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s;
        outRgb[1] = -1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s;
        outRgb[2] = -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s;
    }

    private static float[] mapToSrgbGamutOklab(float r, float g, float b) {
        float[] lab = new float[3], rgb = new float[3];
        linearRgbToOklab(Math.max(0.0f, r), Math.max(0.0f, g), Math.max(0.0f, b), lab);
        float L = clampf(lab[0], 0.0f, 1.0f);
        float lo = 0.0f, hi = 1.0f;
        for (int it = 0; it < 6; it++) {
            float mid = 0.5f * (lo + hi);
            oklabToLinearRgb(L, lab[1] * mid, lab[2] * mid, rgb);
            if (rgb[0] >= 0.0f && rgb[0] <= 1.0f && rgb[1] >= 0.0f && rgb[1] <= 1.0f &&
                rgb[2] >= 0.0f && rgb[2] <= 1.0f) lo = mid;
            else hi = mid;
        }
        oklabToLinearRgb(L, lab[1] * lo, lab[2] * lo, rgb);
        rgb[0] = clampf(rgb[0], 0.0f, 1.0f);
        rgb[1] = clampf(rgb[1], 0.0f, 1.0f);
        rgb[2] = clampf(rgb[2], 0.0f, 1.0f);
        return rgb;
    }

    private static float[] applyConstraintGatedRollback(
            float[] safeR, float[] safeG, float[] safeB,
            float[] candR, float[] candG, float[] candB,
            float[] reflectanceEdge, float[] localVarY,
            float residualSigma, float sigmaAllowed, float maxHueDriftRad,
            byte[] bitmask, float[] outR, float[] outG, float[] outB, int w, int h) {

        int n = w * h;
        float[] safeY = new float[n], candY = new float[n];
        for (int i = 0; i < n; i++) {
            safeY[i] = 0.2126f * safeR[i] + 0.7152f * safeG[i] + 0.0722f * safeB[i];
            candY[i] = 0.2126f * candR[i] + 0.7152f * candG[i] + 0.0722f * candB[i];
        }

        final float[] alphaLevels = {1.0f, 0.5f, 0.25f, 0.125f, 0.0f};
        float[] alphaRaw = new float[n];
        float[] labSafe = new float[3], labTest = new float[3];

        for (int y = 0; y < h; y++) {
            int off = y * w;
            for (int x = 0; x < w; x++) {
                int i = off + x;
                linearRgbToOklab(safeR[i], safeG[i], safeB[i], labSafe);
                float chromaSafe = (float) Math.sqrt(labSafe[1] * labSafe[1] + labSafe[2] * labSafe[2]);
                float hueSafe = (float) Math.atan2(labSafe[2], labSafe[1]);

                boolean checkGrad = (x > 0 && x < w - 1 && y > 0 && y < h - 1 && reflectanceEdge[i] > 0.35f);
                float gsx = checkGrad ? (safeY[i + 1] - safeY[i - 1]) : 0.0f;
                float gsy = checkGrad ? (safeY[i + w] - safeY[i - w]) : 0.0f;
                float gsNorm = (float) Math.sqrt(gsx * gsx + gsy * gsy);

                float chosenAlpha = 0.0f;
                for (float a : alphaLevels) {
                    float tr = safeR[i] + a * (candR[i] - safeR[i]);
                    float tg = safeG[i] + a * (candG[i] - safeG[i]);
                    float tb = safeB[i] + a * (candB[i] - safeB[i]);
                    boolean passed = true;

                    if (chromaSafe > 0.03f) {
                        linearRgbToOklab(tr, tg, tb, labTest);
                        float hueTest = (float) Math.atan2(labTest[2], labTest[1]);
                        float dh = Math.abs((float) Math.atan2(Math.sin(hueTest - hueSafe), Math.cos(hueTest - hueSafe)));
                        if (dh > maxHueDriftRad) passed = false;
                    }
                    if (passed && checkGrad && gsNorm > 2.0f * residualSigma) {
                        float gtx = (safeY[i + 1] + a * (candY[i + 1] - safeY[i + 1]))
                                  - (safeY[i - 1] + a * (candY[i - 1] - safeY[i - 1]));
                        float gty = (safeY[i + w] + a * (candY[i + w] - safeY[i + w]))
                                  - (safeY[i - w] + a * (candY[i - w] - safeY[i - w]));
                        if (gsx * gtx + gsy * gty < 0.0f) passed = false;
                    }
                    if (passed && localVarY[i] < 4.0f * residualSigma * residualSigma) {
                        float effGain = (0.2126f * tr + 0.7152f * tg + 0.0722f * tb) / (safeY[i] + EPS_NUM);
                        if (effGain * residualSigma > sigmaAllowed * 1.05f) passed = false;
                    }
                    if (passed) {
                        chosenAlpha = a;
                        break;
                    }
                }
                alphaRaw[i] = chosenAlpha;
            }
        }

        // Smooth 2D box filter (radius = 6) eliminates isolated single-pixel rollback speckle
        float[] alphaSmooth = new float[n];
        float[] alphaTmp = new float[n];
        float[] alphaAcc = new float[w];
        final int aRad = 6;
        final float invArea = 1.0f / ((2 * aRad + 1) * (2 * aRad + 1));
        boxSum2D(alphaRaw, alphaTmp, alphaAcc, alphaSmooth, w, h, aRad);

        for (int i = 0; i < n; i++) {
            float aFinal = clampf(alphaSmooth[i] * invArea, 0.0f, 1.0f);
            alphaSmooth[i] = aFinal;
            outR[i] = safeR[i] + aFinal * (candR[i] - safeR[i]);
            outG[i] = safeG[i] + aFinal * (candG[i] - safeG[i]);
            outB[i] = safeB[i] + aFinal * (candB[i] - safeB[i]);
            if (aFinal < 0.99f && (bitmask[i] & BIT_INVALID) == 0) {
                bitmask[i] = (byte) ((bitmask[i] & 0xFF) | BIT_ROLLBACK);
            }
        }
        return alphaSmooth;
    }

    private static void computeLocalMeanVar(float[] src, float[] meanOut, float[] varOut,
                                            float[] scratch, float[] accRow, int w, int h, int radius) {
        int n = w * h;
        float invN = 1.0f / ((2 * radius + 1) * (2 * radius + 1));
        boxSum2D(src, scratch, accRow, meanOut, w, h, radius);
        float[] sq = new float[n];
        for (int i = 0; i < n; i++) {
            meanOut[i] *= invN;
            sq[i] = src[i] * src[i];
        }
        boxSum2D(sq, scratch, accRow, varOut, w, h, radius);
        for (int i = 0; i < n; i++) {
            float m = meanOut[i];
            varOut[i] = Math.max(0.0f, varOut[i] * invN - m * m);
        }
    }

    private static void boxSum2D(float[] src, float[] tmp, float[] accRow, float[] dst,
                                 int w, int h, int radius) {
        for (int y = 0; y < h; y++) {
            int row = y * w;
            double acc = 0.0;
            for (int k = -radius; k <= radius; k++) acc += src[row + clampi(k, 0, w - 1)];
            tmp[row] = (float) acc;
            for (int x = 1; x < w; x++) {
                acc += src[row + Math.min(x + radius, w - 1)] - src[row + Math.max(x - radius - 1, 0)];
                tmp[row + x] = (float) acc;
            }
        }
        Arrays.fill(accRow, 0.0f);
        for (int k = -radius; k <= radius; k++) {
            int inRow = clampi(k, 0, h - 1) * w;
            for (int x = 0; x < w; x++) accRow[x] += tmp[inRow + x];
        }
        System.arraycopy(accRow, 0, dst, 0, w);
        for (int y = 1; y < h; y++) {
            int addRow = Math.min(y + radius, h - 1) * w;
            int subRow = Math.max(y - radius - 1, 0) * w;
            int outRow = y * w;
            for (int x = 0; x < w; x++) {
                accRow[x] += tmp[addRow + x] - tmp[subRow + x];
                dst[outRow + x] = accRow[x];
            }
        }
    }

    private static float smoothstep(float edge0, float edge1, float x) {
        float t = clampf((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
        return t * t * (3.0f - 2.0f * t);
    }

    private static float[] normalizeVec3(float x, float y, float z) {
        float norm = (float) Math.sqrt(x * x + y * y + z * z) + EPS_NUM;
        return new float[]{x / norm, y / norm, z / norm};
    }

    private static float clampf(float v, float lo, float hi) {
        return (v < lo) ? lo : ((v > hi) ? hi : v);
    }

    private static int clampi(int v, int lo, int hi) {
        return (v < lo) ? lo : ((v > hi) ? hi : v);
    }
}