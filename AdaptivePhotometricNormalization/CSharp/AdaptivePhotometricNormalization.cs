/*
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 */
using System;
using System.Runtime.CompilerServices;

namespace Zermind.Apn
{
    /// <summary>
    /// Physical safety bounds for APN v1.0.0.
    /// All scene-dependent thresholds are computed automatically per image.
    /// </summary>
    public sealed class ApnConfig
    {
        /// <summary>Upper physical limit for shadow lift gain.</summary>
        public float MaxShadowGain { get; set; } = 4.0f;
        /// <summary>Limited virtual polarizer strength [0..0.60] to gently reduce veiling glare.</summary>
        public float MaxPolarizerStrength { get; set; } = 0.22f;
        /// <summary>Conservative minimum transmission floor to prevent noise/color blow-up.</summary>
        public float MinTransmission { get; set; } = 0.65f;
        /// <summary>Minimum linear target illumination floor for dark-dominant scenes.</summary>
        public float MinTargetLinearLuminance { get; set; } = 0.14f;
        /// <summary>Gentle highlight attenuation strength in bright areas [0..0.5].</summary>
        public float BrightAttenuationStrength { get; set; } = 0.14f;
        /// <summary>Subtle local detail boost in bright non-clipped areas.</summary>
        public float BrightDetailBoost { get; set; } = 0.12f;
        /// <summary>Hue-invariant OKLab chroma damping in active glare transition zones [0..0.5].</summary>
        public float TransitionChromaDamping { get; set; } = 0.25f;
        /// <summary>Maximum allowed OKLab hue drift (degrees) before CGA rollback triggers.</summary>
        public float MaxHueDriftDeg { get; set; } = 12.0f;
        /// <summary>Number of RIBD-FGS separable tridiagonal iterations.</summary>
        public int FgsIterations { get; set; } = 3;
    }

    /// <summary>
    /// Diagnostic container holding the normalized image buffer and physical maps.
    /// Pixel layout is interleaved RGB (Channels == 3) or RGBA (Channels == 4), row-major.
    /// </summary>
    public sealed class ApnResult
    {
        public int Width { get; init; }
        public int Height { get; init; }
        public int Channels { get; init; }

        public byte[] NormalizedImage { get; init; } = Array.Empty<byte>();
        public float[] IlluminationMap { get; init; } = Array.Empty<float>();
        public float[] TransmissionMap { get; init; } = Array.Empty<float>();
        public float[] GainMap { get; init; } = Array.Empty<float>();
        public float[] RollbackAlphaMap { get; init; } = Array.Empty<float>();
        public byte[] StatusBitmask { get; init; } = Array.Empty<byte>();
        public byte[] ValidityClass { get; init; } = Array.Empty<byte>();

        public float EstimatedSigma { get; init; }
        public float[] EstimatedIlluminant { get; init; } = new[] { 1.0f, 1.0f, 1.0f };
        public float[] EstimatedAirlight { get; init; } = new[] { 1.0f, 1.0f, 1.0f };
        public float AppliedPolarizerStrength { get; init; }
    }

    /// <summary>
    /// Adaptive Photometric Normalization (APN) v1.0.0.
    /// </summary>
    public sealed class AdaptivePhotometricNormalization
    {
        // Physical status bitmask flags
        public const byte BIT_R_CLIPPED     = 1 << 0;
        public const byte BIT_G_CLIPPED     = 1 << 1;
        public const byte BIT_B_CLIPPED     = 1 << 2;
        public const byte BIT_UNDEREXPOSED  = 1 << 3;
        public const byte BIT_RECONSTRUCTED = 1 << 4;
        public const byte BIT_LOW_CONF      = 1 << 5;
        public const byte BIT_ROLLBACK      = 1 << 6;
        public const byte BIT_INVALID       = 1 << 7;

        // Information Validity classes V0..V5
        public const byte V0_VALID_MEASURED = 0;
        public const byte V2_CORRECTED      = 2;
        public const byte V3_RECONSTRUCTED  = 3;
        public const byte V4_UNCERTAIN      = 4;
        public const byte V5_INVALID        = 5;

        private const float EPS_NUM = 1e-6f;
        private const float NORM_LAP = 0.67449f * 4.472135955f; // 0.67449 * sqrt(20)

        private readonly ApnConfig _config;

        public AdaptivePhotometricNormalization() : this(new ApnConfig()) { }

        public AdaptivePhotometricNormalization(ApnConfig? config)
        {
            _config = config ?? new ApnConfig();
        }

        public ApnConfig Config => _config;

        /// <summary>
        /// Normalizes an interleaved 8-bit RGB or RGBA image buffer and returns the output buffer.
        /// </summary>
        public byte[] Normalize(ReadOnlySpan<byte> input, int width, int height, int channels)
        {
            return NormalizeWithDiagnostics(input, width, height, channels).NormalizedImage;
        }

        /// <summary>
        /// Runs the full APN v1.0.0 pipeline and returns both the normalized image and physical maps.
        /// </summary>
        public ApnResult NormalizeWithDiagnostics(ReadOnlySpan<byte> input, int width, int height, int channels)
        {
            if (width <= 0 || height <= 0 || (channels != 3 && channels != 4))
                throw new ArgumentException("Invalid image dimensions or channel count (expected 3 or 4).");

            int n = width * height;
            if (input.Length < n * channels)
                throw new ArgumentException("Input buffer is smaller than width * height * channels.");

            bool hasAlpha = channels == 4;

            // --------------------------------------------------------------------
            // 1. Radiometric Input Normalization (sRGB -> Linear FP32 + Clipping)
            // --------------------------------------------------------------------
            float[] srgbLut = new float[256];
            for (int i = 0; i < 256; i++)
                srgbLut[i] = SrgbToLinear(i / 255.0f);

            float[] linR = new float[n];
            float[] linG = new float[n];
            float[] linB = new float[n];
            byte[]? alphaCh = hasAlpha ? new byte[n] : null;
            byte[] bitmask = new byte[n];
            byte[] validity = new byte[n];

            for (int i = 0; i < n; i++)
            {
                int idx = i * channels;
                byte ir = input[idx];
                byte ig = input[idx + 1];
                byte ib = input[idx + 2];
                if (hasAlpha) alphaCh![i] = input[idx + 3];

                byte mask = 0;
                if (ir >= 254) mask |= BIT_R_CLIPPED;
                if (ig >= 254) mask |= BIT_G_CLIPPED;
                if (ib >= 254) mask |= BIT_B_CLIPPED;
                if (ir <= 2 && ig <= 2 && ib <= 2) mask |= BIT_UNDEREXPOSED;
                if ((mask & (BIT_R_CLIPPED | BIT_G_CLIPPED | BIT_B_CLIPPED)) ==
                    (BIT_R_CLIPPED | BIT_G_CLIPPED | BIT_B_CLIPPED))
                {
                    mask |= BIT_INVALID;
                    validity[i] = V5_INVALID;
                }
                else
                {
                    validity[i] = V0_VALID_MEASURED;
                }
                bitmask[i] = mask;

                linR[i] = srgbLut[ir];
                linG[i] = srgbLut[ig];
                linB[i] = srgbLut[ib];
            }

            float[] lumY = new float[n];
            for (int i = 0; i < n; i++)
                lumY[i] = 0.2126f * linR[i] + 0.7152f * linG[i] + 0.0722f * linB[i];

            // --------------------------------------------------------------------
            // 2. Homogeneous-Block Noise Estimation & Local Statistics
            // --------------------------------------------------------------------
            float globalSigma = EstimateHomogeneousBlockNoise(lumY, bitmask, width, height);
            float noiseFloor = MathF.Max(1e-4f, globalSigma);

            float[] localMeanY = new float[n];
            float[] localVarY = new float[n];
            float[] scratch = new float[n];
            float[] accRow = new float[width];
            ComputeLocalMeanVar(lumY, localMeanY, localVarY, scratch, accRow, width, height, 2);

            // --------------------------------------------------------------------
            // 3. Consensus-Weighted BISR White Balance (with Highlight-Core Fade)
            // --------------------------------------------------------------------
            float[] illuminant = EstimateIlluminantBISR(linR, linG, linB, lumY, bitmask, width, height);
            float wbGainR = 1.0f / MathF.Max(0.25f, illuminant[0]);
            float wbGainG = 1.0f / MathF.Max(0.25f, illuminant[1]);
            float wbGainB = 1.0f / MathF.Max(0.25f, illuminant[2]);
            float wbNorm = 0.2126f * wbGainR + 0.7152f * wbGainG + 0.0722f * wbGainB;
            wbGainR = Clampf(wbGainR / wbNorm, 0.65f, 1.55f);
            wbGainG = Clampf(wbGainG / wbNorm, 0.65f, 1.55f);
            wbGainB = Clampf(wbGainB / wbNorm, 0.65f, 1.55f);

            float[] wbR = new float[n];
            float[] wbG = new float[n];
            float[] wbB = new float[n];
            float[] wbY = new float[n];
            for (int i = 0; i < n; i++)
            {
                float minC = MathF.Min(linR[i], MathF.Min(linG[i], linB[i]));
                float wbFade = 1.0f - Smoothstep(0.85f, 0.99f, minC);
                float effR = 1.0f + wbFade * (wbGainR - 1.0f);
                float effG = 1.0f + wbFade * (wbGainG - 1.0f);
                float effB = 1.0f + wbFade * (wbGainB - 1.0f);

                wbR[i] = linR[i] * effR;
                wbG[i] = linG[i] * effG;
                wbB[i] = linB[i] * effB;
                wbY[i] = 0.2126f * wbR[i] + 0.7152f * wbG[i] + 0.0722f * wbB[i];
            }

            float wbNoiseScale = MathF.Max(wbGainR, MathF.Max(wbGainG, wbGainB));
            float residualSigma = globalSigma * wbNoiseScale;

            // --------------------------------------------------------------------
            // 4. Smooth Conditional Partial Highlight Reconstruction
            // --------------------------------------------------------------------
            ReconstructPartialHighlights(wbR, wbG, wbB, bitmask, validity, width, height);

            // --------------------------------------------------------------------
            // 5. Highlight-Only Limited Virtual Polarizer (0.60 -> 0.90)
            // --------------------------------------------------------------------
            float[] airlight = { 1.0f, 1.0f, 1.0f };
            float[] transmission = new float[n];
            float[] polR = new float[n];
            float[] polG = new float[n];
            float[] polB = new float[n];
            float[] polY = new float[n];

            float appliedOmega = ApplyLimitedVirtualPolarizer(
                wbR, wbG, wbB, wbY, bitmask,
                polR, polG, polB, polY,
                transmission, airlight,
                scratch, accRow, width, height,
                _config.MaxPolarizerStrength, _config.MinTransmission);

            // --------------------------------------------------------------------
            // 6. RIBD-FGS Illumination Solver (FP64 Tridiagonal Thomas Passes)
            // --------------------------------------------------------------------
            float[] logLum = new float[n];
            float[] logU = new float[n];
            float[] logV = new float[n];
            float logEps = MathF.Max(1e-4f, 0.5f * noiseFloor);
            for (int i = 0; i < n; i++)
            {
                logLum[i] = MathF.Log(polY[i] + logEps);
                logU[i] = MathF.Log((polR[i] + logEps) / (polG[i] + logEps));
                logV[i] = MathF.Log((polB[i] + logEps) / (polG[i] + logEps));
            }

            float[] reflectanceEdge = new float[n];
            float[] illuminationLog = SolveRibdFgsIllumination(
                logLum, logU, logV, reflectanceEdge, width, height, noiseFloor, _config.FgsIterations);

            float targetLogIllum = EstimateAdaptiveTargetLogIllumination(
                illuminationLog, bitmask, _config.MinTargetLinearLuminance);

            // --------------------------------------------------------------------
            // 7. C1-Continuous Shadow-to-Highlight Blending + Wide Guided Gain
            //    Smoothing + Extended OKLab Chromatic Mid-Point Blending
            // --------------------------------------------------------------------
            float[] rawGain = new float[n];
            float[] gainMap = new float[n];
            float[] candR = new float[n];
            float[] candG = new float[n];
            float[] candB = new float[n];

            float sigmaAllowed = MathF.Max(0.025f, 3.0f * residualSigma);

            // Pass 7a: Compute per-pixel base gain
            for (int i = 0; i < n; i++)
            {
                float t = transmission[i];
                float localSigma = residualSigma / (t + EPS_NUM);
                float localVarFloor = localSigma * localSigma;
                float blackStart = 2.0f * localSigma;
                float blackSpan = MathF.Max(0.004f, 8.0f * localSigma);

                float deltaIllum = targetLogIllum - illuminationLog[i];
                float smoothIllum = MathF.Exp(illuminationLog[i]);

                float gShadow = 1.0f;
                if (deltaIllum > -0.25f)
                {
                    float gTarget = MathF.Exp(MathF.Max(0.0f, deltaIllum));
                    float snrTerm = localSigma / (polY[i] + logEps);
                    float gSnr = 1.0f + (gTarget - 1.0f) / (1.0f + 1.2f * snrTerm);
                    float gNoise = sigmaAllowed / (localSigma + EPS_NUM);
                    float gRaw = MathF.Max(1.0f, MathF.Min(MathF.Min(gSnr, gNoise), _config.MaxShadowGain));

                    float lumWeight = Clampf((polY[i] - blackStart) / blackSpan, 0.0f, 1.0f);
                    float textureSignal = MathF.Max(0.0f, localVarY[i] - 2.0f * localVarFloor);
                    float textureWeight = Clampf(textureSignal / (6.0f * localVarFloor + 1e-6f), 0.0f, 1.0f);
                    float blackWeight = MathF.Max(lumWeight, textureWeight);

                    gShadow = 1.0f + blackWeight * (gRaw - 1.0f);
                    float maxC = MathF.Max(polR[i], MathF.Max(polG[i], polB[i]));
                    float gHeadroom = 0.98f / (maxC + EPS_NUM);
                    gShadow = MathF.Min(gShadow, MathF.Max(1.0f, gHeadroom));

                    float shadowSignal = MathF.Max(smoothIllum, 0.65f * maxC);
                    float shadowEnv = 1.0f - Smoothstep(0.01f, 0.40f, shadowSignal);
                    gShadow = 1.0f + shadowEnv * (gShadow - 1.0f);
                }

                float gBright = 1.0f;
                if (deltaIllum < 0.25f)
                {
                    float excessLog = MathF.Max(0.0f, -deltaIllum);
                    float minC = MathF.Min(linR[i], MathF.Min(linG[i], linB[i]));
                    float coreFade = Smoothstep(0.70f, 0.98f, minC);

                    float glareAtten = MathF.Exp(-_config.BrightAttenuationStrength * Clampf(excessLog, 0.0f, 1.4f));
                    gBright = Clampf(glareAtten, 0.80f, 1.0f);
                    gBright = gBright + coreFade * (1.0f - gBright);

                    float brightEnv = Smoothstep(0.55f, 0.85f, smoothIllum);
                    gBright = 1.0f + brightEnv * (gBright - 1.0f);
                }

                float brightMix = Smoothstep(-0.25f, 0.25f, -deltaIllum);
                rawGain[i] = gShadow + brightMix * (gBright - gShadow);
            }

            // Pass 7b: Wide-radius (72) edge-aware Guided Filter gain smoothing
            GuidedFilterGray(polY, rawGain, gainMap, scratch, accRow, width, height, 72, 4e-2f);

            // Pass 7c: Apply smoothed gain, bright-area detail clarity, and collect OKLab channels
            float[] candL = new float[n];
            float[] candA = new float[n];
            float[] candBOk = new float[n];

            for (int i = 0; i < n; i++)
            {
                float t = transmission[i];
                float smoothIllum = MathF.Exp(illuminationLog[i]);
                float gEff = Clampf(gainMap[i], 0.78f, _config.MaxShadowGain);

                if (smoothIllum > 0.55f)
                {
                    float minC = MathF.Min(linR[i], MathF.Min(linG[i], linB[i]));
                    float coreFade = Smoothstep(0.70f, 0.98f, minC);
                    float brightEnv = Smoothstep(0.55f, 0.85f, smoothIllum);
                    float detailLog = logLum[i] - illuminationLog[i];
                    float detailClarity = MathF.Exp(
                        _config.BrightDetailBoost * brightEnv * (1.0f - coreFade) * Clampf(detailLog, -0.5f, 0.5f));
                    gEff *= detailClarity;
                }

                if (gEff > 1.0f)
                {
                    float maxC = MathF.Max(polR[i], MathF.Max(polG[i], polB[i]));
                    float gHeadroom = 0.98f / (maxC + EPS_NUM);
                    gEff = MathF.Min(gEff, MathF.Max(1.0f, gHeadroom));
                }

                float nr = polR[i] * gEff;
                float ng = polG[i] * gEff;
                float nb = polB[i] * gEff;

                LinearRgbToOklab(MathF.Max(0.0f, nr), MathF.Max(0.0f, ng), MathF.Max(0.0f, nb),
                    out float labL, out float labA, out float labB);

                float glareActive = Smoothstep(0.01f, 0.12f, 1.0f - t);
                float totalGain = gEff / (t + EPS_NUM);
                if (glareActive > 0.001f && totalGain > 1.15f && _config.TransitionChromaDamping > 0.0f)
                {
                    float chroma = MathF.Sqrt(labA * labA + labB * labB);
                    float chromaWeight = Smoothstep(0.08f, 0.22f, chroma);
                    if (chromaWeight > 0.001f)
                    {
                        float gainExcess = Clampf(totalGain - 1.15f, 0.0f, 2.5f);
                        float chromaScale = 1.0f / (1.0f + _config.TransitionChromaDamping * glareActive * gainExcess * chromaWeight);
                        labA *= chromaScale;
                        labB *= chromaScale;
                    }
                }

                candL[i] = labL;
                candA[i] = labA;
                candBOk[i] = labB;
                gainMap[i] = gEff;

                if ((MathF.Abs(gEff - 1.0f) > 0.05f || t < 0.94f) && validity[i] == V0_VALID_MEASURED)
                    validity[i] = V2_CORRECTED;
            }

            // Pass 7d: Extended OKLab (a, b) Chromatic Mid-Point Blending (0.01 -> 0.50, r=72)
            float[] smoothA = new float[n];
            float[] smoothB = new float[n];
            GuidedFilterGray(candL, candA, smoothA, scratch, accRow, width, height, 72, 4e-2f);
            GuidedFilterGray(candL, candBOk, smoothB, scratch, accRow, width, height, 72, 4e-2f);

            for (int i = 0; i < n; i++)
            {
                float smoothIllum = MathF.Exp(illuminationLog[i]);
                float u = Smoothstep(0.01f, 0.50f, smoothIllum);
                float transWeight = 4.0f * u * (1.0f - u);
                float chromaBlend = 0.85f * transWeight;

                float finalA = candA[i] + chromaBlend * (smoothA[i] - candA[i]);
                float finalB = candBOk[i] + chromaBlend * (smoothB[i] - candBOk[i]);

                OklabToLinearRgb(candL[i], finalA, finalB, out float nr, out float ng, out float nb);

                if (nr > 1.0f || ng > 1.0f || nb > 1.0f || nr < 0.0f || ng < 0.0f || nb < 0.0f)
                {
                    MapToSrgbGamutOklab(nr, ng, nb, out nr, out ng, out nb);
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
            float[] alphaMap = ApplyConstraintGatedRollback(
                polR, polG, polB, candR, candG, candB,
                reflectanceEdge, localVarY, residualSigma, sigmaAllowed,
                _config.MaxHueDriftDeg * (MathF.PI / 180.0f),
                bitmask, outR, outG, outB, width, height);

            // --------------------------------------------------------------------
            // 9. Linear FP32 -> sRGB Interleaved Buffer Output
            // --------------------------------------------------------------------
            byte[] normalizedImage = new byte[n * channels];
            for (int i = 0; i < n; i++)
            {
                int idx = i * channels;
                normalizedImage[idx]     = (byte)Clampi((int)MathF.Round(LinearToSrgb(Clampf(outR[i], 0.0f, 1.0f)) * 255.0f), 0, 255);
                normalizedImage[idx + 1] = (byte)Clampi((int)MathF.Round(LinearToSrgb(Clampf(outG[i], 0.0f, 1.0f)) * 255.0f), 0, 255);
                normalizedImage[idx + 2] = (byte)Clampi((int)MathF.Round(LinearToSrgb(Clampf(outB[i], 0.0f, 1.0f)) * 255.0f), 0, 255);
                if (hasAlpha) normalizedImage[idx + 3] = alphaCh![i];
            }

            float[] illumLinear = new float[n];
            for (int i = 0; i < n; i++)
                illumLinear[i] = MathF.Exp(illuminationLog[i]);

            return new ApnResult
            {
                Width = width,
                Height = height,
                Channels = channels,
                NormalizedImage = normalizedImage,
                IlluminationMap = illumLinear,
                TransmissionMap = transmission,
                GainMap = gainMap,
                RollbackAlphaMap = alphaMap,
                StatusBitmask = bitmask,
                ValidityClass = validity,
                EstimatedSigma = globalSigma,
                EstimatedIlluminant = illuminant,
                EstimatedAirlight = airlight,
                AppliedPolarizerStrength = appliedOmega
            };
        }

        public static void PrintDiagnostics(ApnResult res)
        {
            if (res == null || res.StatusBitmask.Length == 0)
            {
                Console.WriteLine("ApnResult is empty.");
                return;
            }
            int n = res.StatusBitmask.Length;
            int v0 = 0, v2 = 0, v3 = 0, v4 = 0, v5 = 0;
            int rollbackCnt = 0, underexpCnt = 0, clippedAnyCnt = 0, invalidCnt = 0, liftedCnt = 0;
            double gainSum = 0.0, alphaSum = 0.0, transSum = 0.0;
            float gainMin = float.MaxValue, gainMax = float.MinValue;
            const byte clipAny = BIT_R_CLIPPED | BIT_G_CLIPPED | BIT_B_CLIPPED;

            for (int i = 0; i < n; i++)
            {
                switch (res.ValidityClass[i])
                {
                    case V0_VALID_MEASURED: v0++; break;
                    case V2_CORRECTED:      v2++; break;
                    case V3_RECONSTRUCTED:  v3++; break;
                    case V4_UNCERTAIN:      v4++; break;
                    case V5_INVALID:        v5++; break;
                }
                byte m = res.StatusBitmask[i];
                if ((m & BIT_ROLLBACK) != 0)     rollbackCnt++;
                if ((m & BIT_UNDEREXPOSED) != 0) underexpCnt++;
                if ((m & clipAny) != 0)          clippedAnyCnt++;
                if ((m & BIT_INVALID) != 0)      invalidCnt++;

                float g = res.GainMap[i];
                gainSum += g;
                if (g < gainMin) gainMin = g;
                if (g > gainMax) gainMax = g;
                if (g > 1.05f) liftedCnt++;

                alphaSum += res.RollbackAlphaMap[i];
                transSum += res.TransmissionMap[i];
            }

            double pct = 100.0 / n;
            Console.WriteLine("================ APN v1.0.0 DIAGNOSTICS ================");
            Console.WriteLine($"Resolution          : {res.Width} x {res.Height} ({n} px)");
            Console.WriteLine($"Estimated Sigma     : {res.EstimatedSigma:F5}");
            Console.WriteLine($"Estimated Illuminant: [{res.EstimatedIlluminant[0]:F4}, {res.EstimatedIlluminant[1]:F4}, {res.EstimatedIlluminant[2]:F4}]");
            Console.WriteLine($"Virtual Polarizer   : omega={res.AppliedPolarizerStrength:F3}, meanT={transSum / n:F3}, Airlight=[{res.EstimatedAirlight[0]:F3}, {res.EstimatedAirlight[1]:F3}, {res.EstimatedAirlight[2]:F3}]");
            Console.WriteLine("------------------------------------------------------");
            Console.WriteLine($"V0 Valid Measured   : {v0 * pct,6:F2}%");
            Console.WriteLine($"V2 Corrected        : {v2 * pct,6:F2}%");
            Console.WriteLine($"V3 Reconstructed    : {v3 * pct,6:F2}%");
            Console.WriteLine($"V4 Uncertain        : {v4 * pct,6:F2}%");
            Console.WriteLine($"V5 Invalid (Clipped): {v5 * pct,6:F2}%");
            Console.WriteLine("------------------------------------------------------");
            Console.WriteLine($"BIT_UNDEREXPOSED    : {underexpCnt * pct,6:F2}%");
            Console.WriteLine($"BIT_CLIPPED (any)   : {clippedAnyCnt * pct,6:F2}%");
            Console.WriteLine($"BIT_INVALID (all 3) : {invalidCnt * pct,6:F2}%");
            Console.WriteLine($"BIT_ROLLBACK        : {rollbackCnt * pct,6:F2}% (Mean alpha: {alphaSum / n:F3})");
            Console.WriteLine("------------------------------------------------------");
            Console.WriteLine($"Gain (min/avg/max)  : {gainMin:F3}x / {gainSum / n:F3}x / {gainMax:F3}x");
            Console.WriteLine($"Shadow Lifted (>1.05): {liftedCnt * pct,6:F2}%");
            Console.WriteLine("======================================================");
        }

        // ====================================================================
        // Internal Pipeline Helpers
        // ====================================================================

        private static float EstimateHomogeneousBlockNoise(float[] y, byte[] bitmask, int w, int h)
        {
            const int block = 16;
            if (w < block * 2 || h < block * 2) return 0.004f;

            int maxBlocks = (w / block) * (h / block);
            float[] blockVar = new float[maxBlocks];
            float[] blockSigma = new float[maxBlocks];
            int validBlocks = 0;
            float[] lapBuf = new float[(block - 2) * (block - 2)];

            for (int by = 0; by + block <= h; by += block)
            {
                for (int bx = 0; bx + block <= w; bx += block)
                {
                    double sum = 0.0, sum2 = 0.0;
                    int validPx = 0;
                    for (int r = by; r < by + block; r++)
                    {
                        int row = r * w;
                        for (int c = bx; c < bx + block; c++)
                        {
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
                    double var = Math.Max(0.0, (sum2 / validPx) - mean * mean);

                    int lCnt = 0;
                    for (int r = by + 1; r < by + block - 1; r++)
                    {
                        int ru = (r - 1) * w, rc = r * w, rd = (r + 1) * w;
                        for (int c = bx + 1; c < bx + block - 1; c++)
                        {
                            float lap = y[ru + c] + y[rd + c] + y[rc + c - 1] + y[rc + c + 1] - 4.0f * y[rc + c];
                            lapBuf[lCnt++] = MathF.Abs(lap);
                        }
                    }
                    Array.Sort(lapBuf, 0, lCnt);
                    blockVar[validBlocks] = (float)var;
                    blockSigma[validBlocks] = lapBuf[lCnt / 2] / NORM_LAP;
                    validBlocks++;
                }
            }

            if (validBlocks < 4) return 0.004f;

            int[] order = new int[validBlocks];
            for (int i = 0; i < validBlocks; i++) order[i] = i;
            Array.Sort(order, (a, b) => blockVar[a].CompareTo(blockVar[b]));

            int keep = Math.Max(3, validBlocks / 5);
            float[] homSigmas = new float[keep];
            for (int i = 0; i < keep; i++) homSigmas[i] = blockSigma[order[i]];
            Array.Sort(homSigmas);
            return Clampf(homSigmas[keep / 2], 1e-4f, 0.05f);
        }

        private static float[] EstimateIlluminantBISR(float[] r, float[] g, float[] b, float[] y, byte[] bitmask, int w, int h)
        {
            int n = w * h;
            double gwR = 0, gwG = 0, gwB = 0;
            double sgR = 0, sgG = 0, sgB = 0;
            int validCnt = 0;

            for (int i = 0; i < n; i++)
            {
                if ((bitmask[i] & (BIT_R_CLIPPED | BIT_G_CLIPPED | BIT_B_CLIPPED | BIT_UNDEREXPOSED)) != 0) continue;
                double rv = r[i], gv = g[i], bv = b[i];
                gwR += rv; gwG += gv; gwB += bv;
                double r2 = rv * rv, g2 = gv * gv, b2 = bv * bv;
                sgR += r2 * r2; sgG += g2 * g2; sgB += b2 * b2;
                validCnt++;
            }
            if (validCnt < 16) return new[] { 1.0f, 1.0f, 1.0f };

            float[] eGW = NormalizeVec3((float)(gwR / validCnt), (float)(gwG / validCnt), (float)(gwB / validCnt));
            float[] eSG = NormalizeVec3(
                (float)Math.Pow(sgR / validCnt, 0.25),
                (float)Math.Pow(sgG / validCnt, 0.25),
                (float)Math.Pow(sgB / validCnt, 0.25));

            double geR = 0, geG = 0, geB = 0;
            int geCnt = 0;
            for (int row = 1; row < h - 1; row += 2)
            {
                int off = row * w;
                for (int col = 1; col < w - 1; col += 2)
                {
                    int i = off + col;
                    if ((bitmask[i] & BIT_INVALID) != 0) continue;
                    geR += MathF.Abs(r[i + 1] - r[i - 1]) + MathF.Abs(r[i + w] - r[i - w]);
                    geG += MathF.Abs(g[i + 1] - g[i - 1]) + MathF.Abs(g[i + w] - g[i - w]);
                    geB += MathF.Abs(b[i + 1] - b[i - 1]) + MathF.Abs(b[i + w] - b[i - w]);
                    geCnt++;
                }
            }
            float[] eGE = geCnt > 16 ? NormalizeVec3((float)geR, (float)geG, (float)geB) : eGW;

            float[] e1 = NormalizeVec3(
                0.20f * eGW[0] + 0.35f * eSG[0] + 0.45f * eGE[0],
                0.20f * eGW[1] + 0.35f * eSG[1] + 0.45f * eGE[1],
                0.20f * eGW[2] + 0.35f * eSG[2] + 0.45f * eGE[2]);

            double spreadDeg = Math.Max(AngularErrorDeg(eGW, eGE), AngularErrorDeg(eSG, eGE));
            float consensusConf = Clampf((float)(1.0 - (spreadDeg - 3.0) / 12.0), 0.20f, 1.0f);

            float[] neutral = NormalizeVec3(1.0f, 1.0f, 1.0f);
            float[] eDamped = NormalizeVec3(
                neutral[0] + consensusConf * (e1[0] - neutral[0]),
                neutral[1] + consensusConf * (e1[1] - neutral[1]),
                neutral[2] + consensusConf * (e1[2] - neutral[2]));

            double spR = 0, spG = 0, spB = 0;
            int spCnt = 0;
            for (int i = 0; i < n; i++)
            {
                if ((bitmask[i] & (BIT_R_CLIPPED | BIT_G_CLIPPED | BIT_B_CLIPPED)) != 0) continue;
                if (y[i] > 0.72f)
                {
                    spR += r[i]; spG += g[i]; spB += b[i];
                    spCnt++;
                }
            }
            if (spCnt >= 32)
            {
                float[] eSpec = NormalizeVec3((float)spR, (float)spG, (float)spB);
                if (AngularErrorDeg(eDamped, eSpec) <= 8.0)
                {
                    return NormalizeVec3(
                        0.75f * eDamped[0] + 0.25f * eSpec[0],
                        0.75f * eDamped[1] + 0.25f * eSpec[1],
                        0.75f * eDamped[2] + 0.25f * eSpec[2]);
                }
            }
            return eDamped;
        }

        private static void ReconstructPartialHighlights(float[] r, float[] g, float[] b, byte[] bitmask, byte[] validity, int w, int h)
        {
            const byte clipAll = BIT_R_CLIPPED | BIT_G_CLIPPED | BIT_B_CLIPPED;
            for (int y = 1; y < h - 1; y++)
            {
                int off = y * w;
                for (int x = 1; x < w - 1; x++)
                {
                    int i = off + x;
                    byte m = bitmask[i];
                    byte clipBits = (byte)(m & clipAll);
                    if (clipBits == 0 || clipBits == clipAll) continue;

                    float rhoR = 0, rhoG = 0, rhoB = 0;
                    int support = 0;
                    for (int dy = -1; dy <= 1; dy++)
                    {
                        int nOff = (y + dy) * w;
                        for (int dx = -1; dx <= 1; dx++)
                        {
                            int ni = nOff + x + dx;
                            if ((bitmask[ni] & clipAll) == 0)
                            {
                                float sum = r[ni] + g[ni] + b[ni] + EPS_NUM;
                                rhoR += r[ni] / sum;
                                rhoG += g[ni] / sum;
                                rhoB += b[ni] / sum;
                                support++;
                            }
                        }
                    }
                    if (support < 3)
                    {
                        bitmask[i] = (byte)(m | BIT_LOW_CONF);
                        validity[i] = V4_UNCERTAIN;
                        continue;
                    }
                    rhoR /= support; rhoG /= support; rhoB /= support;
                    float num = 0, den = EPS_NUM;
                    if ((clipBits & BIT_R_CLIPPED) == 0) { num += rhoR * r[i]; den += rhoR * rhoR; }
                    if ((clipBits & BIT_G_CLIPPED) == 0) { num += rhoG * g[i]; den += rhoG * rhoG; }
                    if ((clipBits & BIT_B_CLIPPED) == 0) { num += rhoB * b[i]; den += rhoB * rhoB; }
                    float kHat = num / den;

                    float blend = Clampf(0.5f + 0.5f * ((support - 3) / 5.0f), 0.5f, 1.0f);
                    if ((clipBits & BIT_R_CLIPPED) != 0) r[i] += blend * (MathF.Max(r[i], kHat * rhoR) - r[i]);
                    if ((clipBits & BIT_G_CLIPPED) != 0) g[i] += blend * (MathF.Max(g[i], kHat * rhoG) - g[i]);
                    if ((clipBits & BIT_B_CLIPPED) != 0) b[i] += blend * (MathF.Max(b[i], kHat * rhoB) - b[i]);

                    bitmask[i] = (byte)(m | BIT_RECONSTRUCTED);
                    validity[i] = V3_RECONSTRUCTED;
                }
            }
        }

        private static float ApplyLimitedVirtualPolarizer(
            float[] r, float[] g, float[] b, float[] y, byte[] bitmask,
            float[] outR, float[] outG, float[] outB, float[] outY,
            float[] transOut, float[] airlightOut,
            float[] scratch, float[] accRow, int w, int h,
            float maxOmega, float tMin)
        {
            int n = w * h;
            int step = Math.Max(1, n / 8192);
            float[] brightSamples = new float[(n + step - 1) / step];
            int cnt = 0;
            for (int i = 0; i < n; i += step)
            {
                if ((bitmask[i] & BIT_INVALID) == 0)
                    brightSamples[cnt++] = y[i];
            }

            float threshY = 0.70f;
            if (cnt > 16)
            {
                Array.Sort(brightSamples, 0, cnt);
                threshY = MathF.Max(0.50f, brightSamples[(int)(cnt * 0.96)]);
            }

            double aR = 0, aG = 0, aB = 0;
            int aCnt = 0;
            for (int i = 0; i < n; i++)
            {
                if ((bitmask[i] & BIT_INVALID) == 0 && y[i] >= threshY)
                {
                    aR += r[i]; aG += g[i]; aB += b[i];
                    aCnt++;
                }
            }
            if (aCnt < 32)
            {
                Array.Copy(r, outR, n);
                Array.Copy(g, outG, n);
                Array.Copy(b, outB, n);
                Array.Copy(y, outY, n);
                Array.Fill(transOut, 1.0f);
                return 0.0f;
            }

            float airR = Clampf((float)(aR / aCnt), 0.35f, 1.0f);
            float airG = Clampf((float)(aG / aCnt), 0.35f, 1.0f);
            float airB = Clampf((float)(aB / aCnt), 0.35f, 1.0f);
            airlightOut[0] = airR; airlightOut[1] = airG; airlightOut[2] = airB;

            float[] minNorm = new float[n];
            for (int i = 0; i < n; i++)
            {
                float nr = r[i] / (airR + EPS_NUM);
                float ng = g[i] / (airG + EPS_NUM);
                float nb = b[i] / (airB + EPS_NUM);
                minNorm[i] = MathF.Min(nr, MathF.Min(ng, nb));
            }

            float[] darkChannel = new float[n];
            MinFilter2D(minNorm, scratch, darkChannel, w, h, 5);

            float[] dcSamples = new float[(n + step - 1) / step];
            int dcCnt = 0;
            for (int i = 0; i < n; i += step) dcSamples[dcCnt++] = darkChannel[i];
            Array.Sort(dcSamples, 0, dcCnt);
            float dcP90 = dcSamples[(int)(dcCnt * 0.90)];
            float glarePresence = Smoothstep(0.18f, 0.55f, dcP90);
            float omega = maxOmega * glarePresence;

            if (omega < 0.02f)
            {
                Array.Copy(r, outR, n);
                Array.Copy(g, outG, n);
                Array.Copy(b, outB, n);
                Array.Copy(y, outY, n);
                Array.Fill(transOut, 1.0f);
                return 0.0f;
            }

            float[] tRaw = new float[n];
            for (int i = 0; i < n; i++)
            {
                float brightMask = Smoothstep(0.60f, 0.90f, y[i]);
                tRaw[i] = Clampf(1.0f - omega * brightMask * darkChannel[i], tMin, 1.0f);
            }
            GuidedFilterGray(y, tRaw, transOut, scratch, accRow, w, h, 40, 1e-2f);

            for (int i = 0; i < n; i++)
            {
                float t = Clampf(transOut[i], tMin, 1.0f);
                transOut[i] = t;
                float invT = 1.0f / t;
                float minC = MathF.Min(r[i], MathF.Min(g[i], b[i]));
                float coreFade = Smoothstep(0.70f, 0.98f, minC);

                float jr = MathF.Max(0.0f, (r[i] - airR) * invT + airR);
                float jg = MathF.Max(0.0f, (g[i] - airG) * invT + airG);
                float jb = MathF.Max(0.0f, (b[i] - airB) * invT + airB);

                outR[i] = jr + coreFade * (r[i] - jr);
                outG[i] = jg + coreFade * (g[i] - jg);
                outB[i] = jb + coreFade * (b[i] - jb);
                outY[i] = 0.2126f * outR[i] + 0.7152f * outG[i] + 0.0722f * outB[i];
            }
            return omega;
        }

        private static float[] SolveRibdFgsIllumination(
            float[] logLum, float[] logU, float[] logV,
            float[] reflectanceEdgeOut, int w, int h, float noiseFloor, int iterations)
        {
            int n = w * h;
            double[] ell = new double[n];
            for (int i = 0; i < n; i++) ell[i] = logLum[i];

            for (int y = 1; y < h - 1; y++)
            {
                int off = y * w;
                for (int x = 1; x < w - 1; x++)
                {
                    int i = off + x;
                    float dux = logU[i + 1] - logU[i - 1], duy = logU[i + w] - logU[i - w];
                    float dvx = logV[i + 1] - logV[i - 1], dvy = logV[i + w] - logV[i - w];
                    float chromaGrad = MathF.Sqrt(dux * dux + duy * duy + dvx * dvx + dvy * dvy);
                    reflectanceEdgeOut[i] = Clampf(chromaGrad / (0.18f + noiseFloor), 0.0f, 1.0f);
                }
            }

            const double lambdaBase = 45.0;
            const double sigmaChroma = 0.12;
            int iters = Math.Max(1, iterations);
            int maxDim = Math.Max(w, h);
            double[] cPrime = new double[maxDim];
            double[] dPrime = new double[maxDim];
            double[] wEdge = new double[maxDim];

            for (int it = 0; it < iters; it++)
            {
                double lambda = 1.5 * lambdaBase * Math.Pow(4.0, iters - 1 - it) / (Math.Pow(4.0, iters) - 1.0);

                for (int y = 0; y < h; y++)
                {
                    int off = y * w;
                    for (int x = 0; x < w - 1; x++)
                    {
                        int i = off + x;
                        double dChroma = Math.Abs(logU[i + 1] - logU[i]) + Math.Abs(logV[i + 1] - logV[i]);
                        double dLum = Math.Abs(logLum[i + 1] - logLum[i]);
                        double shadowProb = Math.Exp(-dChroma / sigmaChroma) * (1.0 - Math.Exp(-dLum / 0.25));
                        wEdge[x] = lambda * (1.0 - 0.85 * shadowProb);
                    }
                    for (int x = 0; x < w; x++)
                    {
                        double a = x > 0 ? -wEdge[x - 1] : 0.0;
                        double c = x < w - 1 ? -wEdge[x] : 0.0;
                        double bDiag = 1.0 - a - c;
                        double rhs = ell[off + x];
                        if (x == 0) { cPrime[0] = c / bDiag; dPrime[0] = rhs / bDiag; }
                        else
                        {
                            double denom = bDiag - a * cPrime[x - 1];
                            cPrime[x] = c / denom;
                            dPrime[x] = (rhs - a * dPrime[x - 1]) / denom;
                        }
                    }
                    ell[off + w - 1] = dPrime[w - 1];
                    for (int x = w - 2; x >= 0; x--) ell[off + x] = dPrime[x] - cPrime[x] * ell[off + x + 1];
                }

                for (int x = 0; x < w; x++)
                {
                    for (int y = 0; y < h - 1; y++)
                    {
                        int i = y * w + x;
                        double dChroma = Math.Abs(logU[i + w] - logU[i]) + Math.Abs(logV[i + w] - logV[i]);
                        double dLum = Math.Abs(logLum[i + w] - logLum[i]);
                        double shadowProb = Math.Exp(-dChroma / sigmaChroma) * (1.0 - Math.Exp(-dLum / 0.25));
                        wEdge[y] = lambda * (1.0 - 0.85 * shadowProb);
                    }
                    for (int y = 0; y < h; y++)
                    {
                        double a = y > 0 ? -wEdge[y - 1] : 0.0;
                        double c = y < h - 1 ? -wEdge[y] : 0.0;
                        double bDiag = 1.0 - a - c;
                        double rhs = ell[y * w + x];
                        if (y == 0) { cPrime[0] = c / bDiag; dPrime[0] = rhs / bDiag; }
                        else
                        {
                            double denom = bDiag - a * cPrime[y - 1];
                            cPrime[y] = c / denom;
                            dPrime[y] = (rhs - a * dPrime[y - 1]) / denom;
                        }
                    }
                    ell[(h - 1) * w + x] = dPrime[h - 1];
                    for (int y = h - 2; y >= 0; y--) ell[y * w + x] = dPrime[y] - cPrime[y] * ell[(y + 1) * w + x];
                }
            }

            float[] outArr = new float[n];
            for (int i = 0; i < n; i++) outArr[i] = (float)ell[i];
            return outArr;
        }

        private static float EstimateAdaptiveTargetLogIllumination(float[] illumLog, byte[] bitmask, float minTargetLinear)
        {
            int n = illumLog.Length;
            int step = Math.Max(1, n / 4096);
            float[] samples = new float[(n + step - 1) / step];
            int cnt = 0;
            for (int i = 0; i < n; i += step)
            {
                if ((bitmask[i] & (BIT_INVALID | BIT_UNDEREXPOSED)) == 0)
                    samples[cnt++] = illumLog[i];
            }
            float floorLog = MathF.Log(MathF.Max(0.05f, minTargetLinear));
            if (cnt == 0) return floorLog;
            Array.Sort(samples, 0, cnt);
            return MathF.Max(samples[(int)(cnt * 0.75)], floorLog);
        }

        private static float[] ApplyConstraintGatedRollback(
            float[] safeR, float[] safeG, float[] safeB,
            float[] candR, float[] candG, float[] candB,
            float[] reflectanceEdge, float[] localVarY,
            float residualSigma, float sigmaAllowed, float maxHueDriftRad,
            byte[] bitmask, float[] outR, float[] outG, float[] outB, int w, int h)
        {
            int n = w * h;
            float[] safeY = new float[n], candY = new float[n];
            for (int i = 0; i < n; i++)
            {
                safeY[i] = 0.2126f * safeR[i] + 0.7152f * safeG[i] + 0.0722f * safeB[i];
                candY[i] = 0.2126f * candR[i] + 0.7152f * candG[i] + 0.0722f * candB[i];
            }

            ReadOnlySpan<float> alphaLevels = stackalloc float[] { 1.0f, 0.5f, 0.25f, 0.125f, 0.0f };
            float[] alphaRaw = new float[n];

            for (int y = 0; y < h; y++)
            {
                int off = y * w;
                for (int x = 0; x < w; x++)
                {
                    int i = off + x;
                    LinearRgbToOklab(safeR[i], safeG[i], safeB[i], out _, out float sa, out float sb);
                    float chromaSafe = MathF.Sqrt(sa * sa + sb * sb);
                    float hueSafe = MathF.Atan2(sb, sa);

                    bool checkGrad = x > 0 && x < w - 1 && y > 0 && y < h - 1 && reflectanceEdge[i] > 0.35f;
                    float gsx = checkGrad ? (safeY[i + 1] - safeY[i - 1]) : 0.0f;
                    float gsy = checkGrad ? (safeY[i + w] - safeY[i - w]) : 0.0f;
                    float gsNorm = MathF.Sqrt(gsx * gsx + gsy * gsy);

                    float chosenAlpha = 0.0f;
                    foreach (float a in alphaLevels)
                    {
                        float tr = safeR[i] + a * (candR[i] - safeR[i]);
                        float tg = safeG[i] + a * (candG[i] - safeG[i]);
                        float tb = safeB[i] + a * (candB[i] - safeB[i]);
                        bool passed = true;

                        if (chromaSafe > 0.03f)
                        {
                            LinearRgbToOklab(tr, tg, tb, out _, out float ta, out float tbOk);
                            float hueTest = MathF.Atan2(tbOk, ta);
                            float dh = MathF.Abs(MathF.Atan2(MathF.Sin(hueTest - hueSafe), MathF.Cos(hueTest - hueSafe)));
                            if (dh > maxHueDriftRad) passed = false;
                        }
                        if (passed && checkGrad && gsNorm > 2.0f * residualSigma)
                        {
                            float gtx = (safeY[i + 1] + a * (candY[i + 1] - safeY[i + 1]))
                                      - (safeY[i - 1] + a * (candY[i - 1] - safeY[i - 1]));
                            float gty = (safeY[i + w] + a * (candY[i + w] - safeY[i + w]))
                                      - (safeY[i - w] + a * (candY[i - w] - safeY[i - w]));
                            if (gsx * gtx + gsy * gty < 0.0f) passed = false;
                        }
                        if (passed && localVarY[i] < 4.0f * residualSigma * residualSigma)
                        {
                            float effGain = (0.2126f * tr + 0.7152f * tg + 0.0722f * tb) / (safeY[i] + EPS_NUM);
                            if (effGain * residualSigma > sigmaAllowed * 1.05f) passed = false;
                        }
                        if (passed)
                        {
                            chosenAlpha = a;
                            break;
                        }
                    }
                    alphaRaw[i] = chosenAlpha;
                }
            }

            const int aRad = 6;
            const float invArea = 1.0f / ((2 * aRad + 1) * (2 * aRad + 1));
            float[] alphaSmooth = new float[n];
            float[] alphaTmp = new float[n];
            float[] alphaAcc = new float[w];
            BoxSum2D(alphaRaw, alphaTmp, alphaAcc, alphaSmooth, w, h, aRad);

            for (int i = 0; i < n; i++)
            {
                float aFinal = Clampf(alphaSmooth[i] * invArea, 0.0f, 1.0f);
                alphaSmooth[i] = aFinal;
                outR[i] = safeR[i] + aFinal * (candR[i] - safeR[i]);
                outG[i] = safeG[i] + aFinal * (candG[i] - safeG[i]);
                outB[i] = safeB[i] + aFinal * (candB[i] - safeB[i]);
                if (aFinal < 0.99f && (bitmask[i] & BIT_INVALID) == 0)
                    bitmask[i] |= BIT_ROLLBACK;
            }
            return alphaSmooth;
        }

        // ====================================================================
        // Spatial & Color-Space Utilities
        // ====================================================================

        private static void ComputeLocalMeanVar(float[] src, float[] meanOut, float[] varOut,
                                                float[] scratch, float[] accRow, int w, int h, int radius)
        {
            int n = w * h;
            float invN = 1.0f / ((2 * radius + 1) * (2 * radius + 1));
            BoxSum2D(src, scratch, accRow, meanOut, w, h, radius);
            float[] sq = new float[n];
            for (int i = 0; i < n; i++)
            {
                meanOut[i] *= invN;
                sq[i] = src[i] * src[i];
            }
            BoxSum2D(sq, scratch, accRow, varOut, w, h, radius);
            for (int i = 0; i < n; i++)
            {
                float m = meanOut[i];
                varOut[i] = MathF.Max(0.0f, varOut[i] * invN - m * m);
            }
        }

        private static void BoxSum2D(float[] src, float[] tmp, float[] accRow, float[] dst, int w, int h, int radius)
        {
            for (int y = 0; y < h; y++)
            {
                int row = y * w;
                double acc = 0.0;
                for (int k = -radius; k <= radius; k++) acc += src[row + Clampi(k, 0, w - 1)];
                tmp[row] = (float)acc;
                for (int x = 1; x < w; x++)
                {
                    acc += src[row + Math.Min(x + radius, w - 1)] - src[row + Math.Max(x - radius - 1, 0)];
                    tmp[row + x] = (float)acc;
                }
            }
            Array.Clear(accRow, 0, w);
            for (int k = -radius; k <= radius; k++)
            {
                int inRow = Clampi(k, 0, h - 1) * w;
                for (int x = 0; x < w; x++) accRow[x] += tmp[inRow + x];
            }
            Array.Copy(accRow, dst, w);
            for (int y = 1; y < h; y++)
            {
                int addRow = Math.Min(y + radius, h - 1) * w;
                int subRow = Math.Max(y - radius - 1, 0) * w;
                int outRow = y * w;
                for (int x = 0; x < w; x++)
                {
                    accRow[x] += tmp[addRow + x] - tmp[subRow + x];
                    dst[outRow + x] = accRow[x];
                }
            }
        }

        private static void MinFilter2D(float[] src, float[] tmp, float[] dst, int w, int h, int radius)
        {
            for (int y = 0; y < h; y++)
            {
                int row = y * w;
                for (int x = 0; x < w; x++)
                {
                    float m = float.MaxValue;
                    int x0 = Math.Max(0, x - radius), x1 = Math.Min(w - 1, x + radius);
                    for (int k = x0; k <= x1; k++)
                    {
                        float v = src[row + k];
                        if (v < m) m = v;
                    }
                    tmp[row + x] = m;
                }
            }
            for (int y = 0; y < h; y++)
            {
                int y0 = Math.Max(0, y - radius), y1 = Math.Min(h - 1, y + radius);
                int outRow = y * w;
                for (int x = 0; x < w; x++)
                {
                    float m = float.MaxValue;
                    for (int k = y0; k <= y1; k++)
                    {
                        float v = tmp[k * w + x];
                        if (v < m) m = v;
                    }
                    dst[outRow + x] = m;
                }
            }
        }

        private static void GuidedFilterGray(float[] guide, float[] src, float[] dst,
                                             float[] scratch, float[] accRow, int w, int h, int radius, float eps)
        {
            int n = w * h;
            float invN = 1.0f / ((2 * radius + 1) * (2 * radius + 1));

            float[] meanI = new float[n], meanP = new float[n];
            float[] corrII = new float[n], corrIP = new float[n];

            BoxSum2D(guide, scratch, accRow, meanI, w, h, radius);
            BoxSum2D(src, scratch, accRow, meanP, w, h, radius);

            float[] ii = new float[n], ip = new float[n];
            for (int i = 0; i < n; i++)
            {
                meanI[i] *= invN;
                meanP[i] *= invN;
                ii[i] = guide[i] * guide[i];
                ip[i] = guide[i] * src[i];
            }
            BoxSum2D(ii, scratch, accRow, corrII, w, h, radius);
            BoxSum2D(ip, scratch, accRow, corrIP, w, h, radius);

            float[] a = new float[n], b = new float[n];
            for (int i = 0; i < n; i++)
            {
                float varI = MathF.Max(0.0f, corrII[i] * invN - meanI[i] * meanI[i]);
                float covIP = corrIP[i] * invN - meanI[i] * meanP[i];
                a[i] = covIP / (varI + eps);
                b[i] = meanP[i] - a[i] * meanI[i];
            }

            float[] meanA = new float[n], meanB = new float[n];
            BoxSum2D(a, scratch, accRow, meanA, w, h, radius);
            BoxSum2D(b, scratch, accRow, meanB, w, h, radius);

            for (int i = 0; i < n; i++)
                dst[i] = (meanA[i] * invN) * guide[i] + (meanB[i] * invN);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void LinearRgbToOklab(float r, float g, float b, out float L, out float a, out float bOk)
        {
            float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
            float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
            float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;
            float l_ = MathF.Cbrt(MathF.Max(0.0f, l));
            float m_ = MathF.Cbrt(MathF.Max(0.0f, m));
            float s_ = MathF.Cbrt(MathF.Max(0.0f, s));
            L   = 0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_;
            a   = 1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_;
            bOk = 0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void OklabToLinearRgb(float L, float a, float b, out float r, out float g, out float bOut)
        {
            float l_ = L + 0.3963377774f * a + 0.2158037573f * b;
            float m_ = L - 0.1055613458f * a - 0.0638541728f * b;
            float s_ = L - 0.0894841775f * a - 1.2914855480f * b;
            float l = l_ * l_ * l_, m = m_ * m_ * m_, s = s_ * s_ * s_;
            r    = +4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s;
            g    = -1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s;
            bOut = -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s;
        }

        private static void MapToSrgbGamutOklab(float r, float g, float b, out float outR, out float outG, out float outB)
        {
            LinearRgbToOklab(MathF.Max(0.0f, r), MathF.Max(0.0f, g), MathF.Max(0.0f, b), out float L, out float a, out float bOk);
            L = Clampf(L, 0.0f, 1.0f);
            float lo = 0.0f, hi = 1.0f;
            for (int it = 0; it < 6; it++)
            {
                float mid = 0.5f * (lo + hi);
                OklabToLinearRgb(L, a * mid, bOk * mid, out float tr, out float tg, out float tb);
                if (tr >= 0.0f && tr <= 1.0f && tg >= 0.0f && tg <= 1.0f && tb >= 0.0f && tb <= 1.0f) lo = mid;
                else hi = mid;
            }
            OklabToLinearRgb(L, a * lo, bOk * lo, out outR, out outG, out outB);
            outR = Clampf(outR, 0.0f, 1.0f);
            outG = Clampf(outG, 0.0f, 1.0f);
            outB = Clampf(outB, 0.0f, 1.0f);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static float SrgbToLinear(float s) =>
            s <= 0.04045f ? s / 12.92f : MathF.Pow((s + 0.055f) / 1.055f, 2.4f);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static float LinearToSrgb(float l) =>
            l <= 0.0031308f ? l * 12.92f : 1.055f * MathF.Pow(l, 1.0f / 2.4f) - 0.055f;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static float Smoothstep(float edge0, float edge1, float x)
        {
            float t = Clampf((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
            return t * t * (3.0f - 2.0f * t);
        }

        private static float[] NormalizeVec3(float x, float y, float z)
        {
            float norm = MathF.Sqrt(x * x + y * y + z * z) + EPS_NUM;
            return new[] { x / norm, y / norm, z / norm };
        }

        private static double AngularErrorDeg(float[] a, float[] b)
        {
            float dot = Clampf(a[0] * b[0] + a[1] * b[1] + a[2] * b[2], -1.0f, 1.0f);
            return Math.Acos(dot) * (180.0 / Math.PI);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static float Clampf(float v, float lo, float hi) => v < lo ? lo : (v > hi ? hi : v);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static int Clampi(int v, int lo, int hi) => v < lo ? lo : (v > hi ? hi : v);
    }
}