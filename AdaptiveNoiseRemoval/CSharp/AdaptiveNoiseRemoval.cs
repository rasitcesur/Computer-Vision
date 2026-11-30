using System;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Anr
{
    // ========================================================================
    // 1. Data Structures (SoA / Planar Layout)
    // ========================================================================

    /// <summary>Internal [0.0, 1.0] normalized planar (SoA) image representation.</summary>
    public sealed class PlanarImage
    {
        public int Width { get; private set; }
        public int Height { get; private set; }
        public int Channels { get; private set; }
        public float[][] Planes { get; private set; } = Array.Empty<float[]>();

        public void Allocate(int w, int h, int c)
        {
            Width = w;
            Height = h;
            Channels = c;
            int n = w * h;
            if (Planes.Length != c)
            {
                Planes = new float[c][];
            }
            for (int i = 0; i < c; i++)
            {
                if (Planes[i] == null || Planes[i].Length != n)
                {
                    Planes[i] = new float[n];
                }
            }
        }
    }

    public sealed class NoiseEstimationConfig
    {
        public bool EnableMultiscaleCorrelation { get; set; } = true;
        public bool EnablePoissonGaussian { get; set; } = true;
        public int LocalWindowRadius { get; set; } = 2;
    }

    public sealed class StructuralConfig
    {
        public bool UseProxyPreclean { get; set; } = true;
        public float WeightEdge { get; set; } = 1.0f;
        public float WeightTexture { get; set; } = 0.85f;
        public float WeightRidge { get; set; } = 1.0f;
    }

    public sealed class RollbackConfig
    {
        public bool Enabled { get; set; } = true;
        public int WindowRadius { get; set; } = 2;
        public float TauGrad { get; set; } = 0.30f;
        public float TauAuto { get; set; } = 0.25f;
        public float CGrad { get; set; } = 0.5f;
        public float CAuto { get; set; } = 0.5f;
        public float MaxRollbackGamma { get; set; } = 0.85f;
        public float SharpnessExpP { get; set; } = 1.5f;
        public int MaxIterations { get; set; } = 2;
        public float StopLeakageRatio { get; set; } = 0.01f;
    }

    public sealed class EnhancementConfig
    {
        public bool EnableNoiseAwareClahe { get; set; } = false;
        public float ClaheMaxClipLimit { get; set; } = 3.0f;
        public float ClaheNoiseSensitivityK { get; set; } = 4.0f;
        public bool EnableAdaptiveSharpening { get; set; } = false;
        public float SharpeningMaxGain { get; set; } = 0.60f;
        public bool ClampLocalExtrema { get; set; } = true;
    }

    public sealed class AnrConfig
    {
        public bool ProcessInYcbcr { get; set; } = true;
        public float ChromaSmoothingBoost { get; set; } = 1.25f;
        public bool ExportDiagnosticMaps { get; set; } = false;
        public NoiseEstimationConfig Noise { get; } = new();
        public StructuralConfig Structure { get; } = new();
        public RollbackConfig Rollback { get; } = new();
        public EnhancementConfig Enhancement { get; } = new();
    }

    public sealed class ConfidenceMaps
    {
        public float[] Noise { get; set; } = Array.Empty<float>();
        public float[] Edge { get; set; } = Array.Empty<float>();
        public float[] Texture { get; set; } = Array.Empty<float>();
        public float[] Ridge { get; set; } = Array.Empty<float>();
        public float[] ImpulseMask { get; set; } = Array.Empty<float>();

        internal void Allocate(int n)
        {
            if (Noise.Length != n)
            {
                Noise = new float[n];
                Edge = new float[n];
                Texture = new float[n];
                Ridge = new float[n];
                ImpulseMask = new float[n];
            }
        }
    }

    public sealed class StructureTensorMaps
    {
        public float[] GradX { get; set; } = Array.Empty<float>();
        public float[] GradY { get; set; } = Array.Empty<float>();
        public float[] Orientation { get; set; } = Array.Empty<float>();
        public float[] TangentX { get; set; } = Array.Empty<float>();
        public float[] TangentY { get; set; } = Array.Empty<float>();
        public float[] Coherence { get; set; } = Array.Empty<float>();

        internal void Allocate(int n)
        {
            if (GradX.Length != n)
            {
                GradX = new float[n];
                GradY = new float[n];
                Orientation = new float[n];
                TangentX = new float[n];
                TangentY = new float[n];
                Coherence = new float[n];
            }
        }
    }

    /// <summary>Shared intermediate analysis core reusable between AED and ANR.</summary>
    public sealed class ImageAnalysisCore
    {
        public int Width { get; private set; }
        public int Height { get; private set; }
        public bool IsPopulated { get; set; }

        public float[] LocalMean { get; private set; } = Array.Empty<float>();
        public float[] LocalVar { get; private set; } = Array.Empty<float>();
        public float[] LocalSigmaN2 { get; private set; } = Array.Empty<float>();

        public StructureTensorMaps Tensor { get; } = new();
        public ConfidenceMaps Confidence { get; } = new();

        public float GlobalSigmaN { get; set; }
        public float PoissonA { get; set; }
        public float GaussianB { get; set; }
        public float BaselineAutocorrRho0 { get; set; }

        public void Allocate(int w, int h)
        {
            Width = w;
            Height = h;
            int n = w * h;
            if (LocalMean.Length != n)
            {
                LocalMean = new float[n];
                LocalVar = new float[n];
                LocalSigmaN2 = new float[n];
            }
            Tensor.Allocate(n);
            Confidence.Allocate(n);
        }
    }

    public sealed class Diagnostics
    {
        public float EstimatedGlobalSigma { get; set; }
        public float PoissonA { get; set; }
        public float GaussianB { get; set; }
        public float BaselineAutocorrRho0 { get; set; }
        public float ImpulsePixelRatio { get; set; }
        public float RollbackPixelRatio { get; set; }
        public int IterationsExecuted { get; set; }
        public double ElapsedMs { get; set; }
    }

    public sealed class AnrResult
    {
        public PlanarImage Denoised { get; } = new();
        public Diagnostics Diagnostics { get; } = new();
        public float[]? NoiseMap { get; set; }
        public float[]? RollbackBetaMap { get; set; }
        public ConfidenceMaps? ConfidenceMaps { get; set; }
    }

    // ========================================================================
    // 2. Main Class: AdaptiveNoiseRemoval
    // ========================================================================

    /// <summary>
    /// Structure-Gated Adaptive Noise Removal (ANR) motoru.
    /// Includes multiscale Laplacian-MAD + Poisson-Gaussian noise estimation,
    /// AVX2+FMA directional Wiener filtering, and O(1) residual rollback.
    /// </summary>
    public sealed class AdaptiveNoiseRemoval
    {
        private const float Eps = 1e-12f;
        private const float NormLap = 0.67449f * 4.472135955f; // 0.67449 * sqrt(20)

        private sealed class Workspace
        {
            public int Width;
            public int Height;

            public float[] ProxyY = Array.Empty<float>();
            public float[] OrigCopy = Array.Empty<float>();
            public float[] ImpulseOut = Array.Empty<float>();
            public float[] WienerOut = Array.Empty<float>();
            public float[] DenoisedTmp = Array.Empty<float>();
            public float[] LambdaMap = Array.Empty<float>();
            public float[] BetaMap = Array.Empty<float>();

            public float[] Scratch = Array.Empty<float>();
            public float[] AccRow = Array.Empty<float>();
            public float[] RBuf = Array.Empty<float>();
            public float[] SumR = Array.Empty<float>();
            public float[] RTilde = Array.Empty<float>();
            public float[] DotRD = Array.Empty<float>();
            public float[] NrmR2 = Array.Empty<float>();
            public float[] NrmD2 = Array.Empty<float>();
            public float[] SumDot = Array.Empty<float>();
            public float[] SumNR2 = Array.Empty<float>();
            public float[] SumND2 = Array.Empty<float>();
            public float[] R2 = Array.Empty<float>();
            public float[] SumR2 = Array.Empty<float>();
            public float[] ProdShift = Array.Empty<float>();
            public float[] SumCov = Array.Empty<float>();
            public float[] MaxAbsCov = Array.Empty<float>();

            public float[] Jxx = Array.Empty<float>();
            public float[] Jxy = Array.Empty<float>();
            public float[] Jyy = Array.Empty<float>();
            public float[] SJxx = Array.Empty<float>();
            public float[] SJxy = Array.Empty<float>();
            public float[] SJyy = Array.Empty<float>();

            public float[] ConvertBuf = Array.Empty<float>();
            public readonly ImageAnalysisCore InternalCore = new();

            public void Ensure(int w, int h)
            {
                if (Width == w && Height == h) return;
                Width = w;
                Height = h;
                int n = w * h;

                ProxyY = new float[n];
                OrigCopy = new float[n];
                ImpulseOut = new float[n];
                WienerOut = new float[n];
                DenoisedTmp = new float[n];
                LambdaMap = new float[n];
                BetaMap = new float[n];

                Scratch = new float[n];
                AccRow = new float[w];
                RBuf = new float[n];
                SumR = new float[n];
                RTilde = new float[n];
                DotRD = new float[n];
                NrmR2 = new float[n];
                NrmD2 = new float[n];
                SumDot = new float[n];
                SumNR2 = new float[n];
                SumND2 = new float[n];
                R2 = new float[n];
                SumR2 = new float[n];
                ProdShift = new float[n];
                SumCov = new float[n];
                MaxAbsCov = new float[n];

                Jxx = new float[n];
                Jxy = new float[n];
                Jyy = new float[n];
                SJxx = new float[n];
                SJxy = new float[n];
                SJyy = new float[n];
            }
        }

        private AnrConfig _config;
        private readonly Workspace _ws = new();

        public AdaptiveNoiseRemoval(AnrConfig? config = null)
        {
            _config = config ?? new AnrConfig();
        }

        public AnrConfig Config
        {
            get => _config;
            set => _config = value ?? throw new ArgumentNullException(nameof(value));
        }

        // ====================================================================
        // 3. General Processing API (8-bit, 16-bit, float32)
        // ====================================================================

        public AnrResult Process(ReadOnlySpan<byte> input, int width, int height, int channels, int strideElems = 0)
        {
            int stride = (strideElems > 0) ? strideElems : (width * channels);
            int rowElems = width * channels;
            int total = rowElems * height;
            if (_ws.ConvertBuf.Length < total)
            {
                _ws.ConvertBuf = new float[total];
            }

            const float inv255 = 1.0f / 255.0f;
            for (int y = 0; y < height; y++)
            {
                int srcOff = y * stride;
                int dstOff = y * rowElems;
                for (int i = 0; i < rowElems; i++)
                {
                    _ws.ConvertBuf[dstOff + i] = input[srcOff + i] * inv255;
                }
            }
            return Process(_ws.ConvertBuf.AsSpan(0, total), width, height, channels, 0);
        }

        public AnrResult Process(ReadOnlySpan<ushort> input, int width, int height, int channels,
                                 int strideElems = 0, ushort maxValue = 65535)
        {
            int stride = (strideElems > 0) ? strideElems : (width * channels);
            int rowElems = width * channels;
            int total = rowElems * height;
            if (_ws.ConvertBuf.Length < total)
            {
                _ws.ConvertBuf = new float[total];
            }

            float invMax = (maxValue > 0) ? (1.0f / maxValue) : (1.0f / 65535.0f);
            for (int y = 0; y < height; y++)
            {
                int srcOff = y * stride;
                int dstOff = y * rowElems;
                for (int i = 0; i < rowElems; i++)
                {
                    _ws.ConvertBuf[dstOff + i] = ClampF(input[srcOff + i] * invMax, 0.0f, 1.0f);
                }
            }
            return Process(_ws.ConvertBuf.AsSpan(0, total), width, height, channels, 0);
        }

        public AnrResult Process(ReadOnlySpan<float> input, int width, int height, int channels, int strideElems = 0)
        {
            _ws.InternalCore.IsPopulated = false;
            return ProcessWithCore(input, width, height, channels, strideElems, _ws.InternalCore);
        }

        public void AnalyzeOnly(ReadOnlySpan<float> input, int width, int height, int channels,
                                int strideElems, ImageAnalysisCore core)
        {
            if (width <= 0 || height <= 0 || input.IsEmpty) return;

            _ws.Ensure(width, height);
            core.Allocate(width, height);

            var planar = new PlanarImage();
            NormalizeToPlanar(input, width, height, channels, strideElems, planar);
            if (channels == 3 && _config.ProcessInYcbcr)
            {
                ConvertRgbToYcbcr(planar);
            }

            float[] yPlane = planar.Planes[0];
            if (_config.Structure.UseProxyPreclean)
            {
                BuildAnalysisProxy(yPlane, _ws.ProxyY, width, height);
            }
            else
            {
                Array.Copy(yPlane, _ws.ProxyY, yPlane.Length);
            }

            EstimateNoiseStatistics(yPlane, core);
            if (_config.Noise.EnablePoissonGaussian)
            {
                EstimatePoissonGaussianParams(yPlane, core);
            }
            ComputeStructuralConfidence(_ws.ProxyY, core);
            core.IsPopulated = true;
        }

        public AnrResult ProcessWithCore(ReadOnlySpan<float> input, int width, int height, int channels,
                                         int strideElems, ImageAnalysisCore sharedCore)
        {
            long tStart = Stopwatch.GetTimestamp();
            var res = new AnrResult();
            if (width <= 0 || height <= 0 || input.IsEmpty) return res;

            _ws.Ensure(width, height);
            res.Denoised.Allocate(width, height, channels);
            NormalizeToPlanar(input, width, height, channels, strideElems, res.Denoised);

            bool useYcbcr = (channels == 3 && _config.ProcessInYcbcr);
            if (useYcbcr)
            {
                ConvertRgbToYcbcr(res.Denoised);
            }

            if (!sharedCore.IsPopulated || sharedCore.Width != width || sharedCore.Height != height)
            {
                sharedCore.Allocate(width, height);
                float[] yPlane = res.Denoised.Planes[0];
                if (_config.Structure.UseProxyPreclean)
                {
                    BuildAnalysisProxy(yPlane, _ws.ProxyY, width, height);
                }
                else
                {
                    Array.Copy(yPlane, _ws.ProxyY, yPlane.Length);
                }
                EstimateNoiseStatistics(yPlane, sharedCore);
                if (_config.Noise.EnablePoissonGaussian)
                {
                    EstimatePoissonGaussianParams(yPlane, sharedCore);
                }
                ComputeStructuralConfidence(_ws.ProxyY, sharedCore);
                sharedCore.IsPopulated = true;
            }

            int n = width * height;
            float finalRollbackRatio = 0.0f;
            int executedIters = 0;

            for (int ch = 0; ch < channels; ch++)
            {
                float[] plane = res.Denoised.Planes[ch];
                float strengthScale = (useYcbcr && ch > 0) ? _config.ChromaSmoothingBoost : 1.0f;

                Array.Copy(plane, _ws.OrigCopy, n);
                DetectAndFilterImpulse(_ws.OrigCopy, _ws.ImpulseOut, sharedCore);
                ApplyDirectionalWiener(_ws.ImpulseOut, sharedCore, _ws.WienerOut, strengthScale);

                int maxIt = _config.Rollback.Enabled ? Math.Max(1, _config.Rollback.MaxIterations) : 1;
                for (int it = 0; it < maxIt; it++)
                {
                    if (it == 0)
                    {
                        ApplyStructureGatedFusion(_ws.ImpulseOut, _ws.WienerOut, sharedCore,
                                                  _ws.LambdaMap, _ws.DenoisedTmp, strengthScale);
                    }
                    else
                    {
                        for (int i = 0; i < n; i++)
                        {
                            _ws.DenoisedTmp[i] = _ws.ImpulseOut[i] +
                                _ws.LambdaMap[i] * (_ws.WienerOut[i] - _ws.ImpulseOut[i]);
                        }
                    }

                    if (_config.Rollback.Enabled && ch == 0)
                    {
                        finalRollbackRatio = VerifyAndRollback(_ws.OrigCopy, _ws.DenoisedTmp, sharedCore,
                                                               _ws.LambdaMap, _ws.BetaMap, plane);
                        executedIters = it + 1;
                        if (finalRollbackRatio <= _config.Rollback.StopLeakageRatio)
                        {
                            break;
                        }
                    }
                    else
                    {
                        Array.Copy(_ws.DenoisedTmp, plane, n);
                        if (ch == 0) executedIters = 1;
                        break;
                    }
                }
            }

            if (_config.Enhancement.EnableNoiseAwareClahe)
            {
                ApplyNoiseAwareClahe(res.Denoised.Planes[0], sharedCore);
            }
            if (_config.Enhancement.EnableAdaptiveSharpening)
            {
                ApplyAdaptiveSharpening(res.Denoised.Planes[0], sharedCore);
            }
            if (useYcbcr)
            {
                ConvertYcbcrToRgb(res.Denoised);
            }

            int impulseCnt = 0;
            float[] impMask = sharedCore.Confidence.ImpulseMask;
            for (int i = 0; i < n; i++)
            {
                if (impMask[i] > 0.5f) impulseCnt++;
            }

            double elapsedMs = (Stopwatch.GetTimestamp() - tStart) * 1000.0 / Stopwatch.Frequency;
            res.Diagnostics.EstimatedGlobalSigma = sharedCore.GlobalSigmaN;
            res.Diagnostics.PoissonA = sharedCore.PoissonA;
            res.Diagnostics.GaussianB = sharedCore.GaussianB;
            res.Diagnostics.BaselineAutocorrRho0 = sharedCore.BaselineAutocorrRho0;
            res.Diagnostics.ImpulsePixelRatio = (float)impulseCnt / n;
            res.Diagnostics.RollbackPixelRatio = finalRollbackRatio;
            res.Diagnostics.IterationsExecuted = executedIters;
            res.Diagnostics.ElapsedMs = elapsedMs;

            if (_config.ExportDiagnosticMaps)
            {
                res.NoiseMap = (float[])sharedCore.LocalSigmaN2.Clone();
                res.RollbackBetaMap = (float[])_ws.BetaMap.Clone();
                res.ConfidenceMaps = new ConfidenceMaps
                {
                    Noise = (float[])sharedCore.Confidence.Noise.Clone(),
                    Edge = (float[])sharedCore.Confidence.Edge.Clone(),
                    Texture = (float[])sharedCore.Confidence.Texture.Clone(),
                    Ridge = (float[])sharedCore.Confidence.Ridge.Clone(),
                    ImpulseMask = (float[])sharedCore.Confidence.ImpulseMask.Clone()
                };
            }

            return res;
        }

        // ====================================================================
        // 4. Color Space and Input Preparation
        // ====================================================================

        private static void NormalizeToPlanar(ReadOnlySpan<float> input, int w, int h, int c,
                                              int strideElems, PlanarImage outImg)
        {
            int stride = (strideElems > 0) ? strideElems : (w * c);
            outImg.Allocate(w, h, c);
            if (c == 1)
            {
                float[] p0 = outImg.Planes[0];
                for (int y = 0; y < h; y++)
                {
                    int sOff = y * stride, dOff = y * w;
                    for (int x = 0; x < w; x++)
                    {
                        p0[dOff + x] = ClampF(input[sOff + x], 0.0f, 1.0f);
                    }
                }
            }
            else if (c == 3)
            {
                float[] p0 = outImg.Planes[0], p1 = outImg.Planes[1], p2 = outImg.Planes[2];
                for (int y = 0; y < h; y++)
                {
                    int sOff = y * stride, dOff = y * w;
                    for (int x = 0; x < w; x++)
                    {
                        p0[dOff + x] = ClampF(input[sOff + 3 * x], 0.0f, 1.0f);
                        p1[dOff + x] = ClampF(input[sOff + 3 * x + 1], 0.0f, 1.0f);
                        p2[dOff + x] = ClampF(input[sOff + 3 * x + 2], 0.0f, 1.0f);
                    }
                }
            }
        }

        private static void ConvertRgbToYcbcr(PlanarImage img)
        {
            float[] r = img.Planes[0], g = img.Planes[1], b = img.Planes[2];
            int n = img.Width * img.Height;
            for (int i = 0; i < n; i++)
            {
                float rv = r[i], gv = g[i], bv = b[i];
                r[i] = 0.299f * rv + 0.587f * gv + 0.114f * bv;
                g[i] = -0.168736f * rv - 0.331264f * gv + 0.5f * bv + 0.5f;
                b[i] = 0.5f * rv - 0.418688f * gv - 0.081312f * bv + 0.5f;
            }
        }

        private static void ConvertYcbcrToRgb(PlanarImage img)
        {
            float[] yp = img.Planes[0], cbp = img.Planes[1], crp = img.Planes[2];
            int n = img.Width * img.Height;
            for (int i = 0; i < n; i++)
            {
                float y = yp[i], cb = cbp[i] - 0.5f, cr = crp[i] - 0.5f;
                yp[i] = ClampF(y + 1.402f * cr, 0.0f, 1.0f);
                cbp[i] = ClampF(y - 0.344136f * cb - 0.714136f * cr, 0.0f, 1.0f);
                crp[i] = ClampF(y + 1.772f * cb, 0.0f, 1.0f);
            }
        }

        // ====================================================================
        // 5. Proxy Pre-Cleaning, Noise Estimation, and Structural Confidence Maps
        // ====================================================================

        private static void BuildAnalysisProxy(float[] srcY, float[] proxyY, int w, int h)
        {
            Span<float> win = stackalloc float[9];
            for (int y = 0; y < h; y++)
            {
                int y0 = ClampI(y - 1, 0, h - 1) * w;
                int y1 = y * w;
                int y2 = ClampI(y + 1, 0, h - 1) * w;
                for (int x = 0; x < w; x++)
                {
                    int x0 = ClampI(x - 1, 0, w - 1);
                    int x2 = ClampI(x + 1, 0, w - 1);
                    win[0] = srcY[y0 + x0]; win[1] = srcY[y0 + x]; win[2] = srcY[y0 + x2];
                    win[3] = srcY[y1 + x0]; win[4] = srcY[y1 + x]; win[5] = srcY[y1 + x2];
                    win[6] = srcY[y2 + x0]; win[7] = srcY[y2 + x]; win[8] = srcY[y2 + x2];
                    proxyY[y1 + x] = Median9(win);
                }
            }
        }

        private void EstimateNoiseStatistics(float[] srcY, ImageAnalysisCore core)
        {
            int w = core.Width, h = core.Height, n = w * h;
            int r = _config.Noise.LocalWindowRadius;
            float invN = 1.0f / ((2 * r + 1) * (2 * r + 1));

            BoxSum2D(srcY, _ws.Scratch, core.LocalMean, w, h, r);
            for (int i = 0; i < n; i++)
            {
                core.LocalMean[i] *= invN;
                _ws.R2[i] = srcY[i] * srcY[i];
            }
            BoxSum2D(_ws.R2, _ws.Scratch, core.LocalVar, w, h, r);
            for (int i = 0; i < n; i++)
            {
                float m = core.LocalMean[i];
                core.LocalVar[i] = MathF.Max(0.0f, core.LocalVar[i] * invN - m * m);
            }

            float[] absLap = new float[Math.Max(1, (h / 2) * (w / 2))];
            int cnt1 = 0;
            for (int y = 1; y < h - 1; y += 2)
            {
                int ru = (y - 1) * w, rc = y * w, rd = (y + 1) * w;
                for (int x = 1; x < w - 1; x += 2)
                {
                    float lap = srcY[ru + x] + srcY[rd + x] + srcY[rc + x - 1] + srcY[rc + x + 1] - 4.0f * srcY[rc + x];
                    absLap[cnt1++] = MathF.Abs(lap);
                }
            }
            float sigmaS1 = MedianSlice(absLap, cnt1) / NormLap;

            float corrFactor = 1.0f;
            if (_config.Noise.EnableMultiscaleCorrelation && w >= 16 && h >= 16)
            {
                float[] absLap2 = new float[Math.Max(1, (h / 4) * (w / 4))];
                int cnt2 = 0;
                for (int y = 2; y < h - 2; y += 4)
                {
                    int ru = (y - 2) * w, rc = y * w, rd = (y + 2) * w;
                    for (int x = 2; x < w - 2; x += 4)
                    {
                        float lap = srcY[ru + x] + srcY[rd + x] + srcY[rc + x - 2] + srcY[rc + x + 2] - 4.0f * srcY[rc + x];
                        absLap2[cnt2++] = MathF.Abs(lap);
                    }
                }
                float sigmaS2 = MedianSlice(absLap2, cnt2) / NormLap;
                if (sigmaS1 > 1e-6f && sigmaS2 > sigmaS1)
                {
                    corrFactor = ClampF(sigmaS2 / sigmaS1, 1.0f, 2.0f);
                    core.BaselineAutocorrRho0 = ClampF(1.0f - (sigmaS1 / sigmaS2), 0.0f, 0.4f);
                }
                else
                {
                    core.BaselineAutocorrRho0 = 0.0f;
                }
            }

            core.GlobalSigmaN = sigmaS1 * corrFactor;
            core.PoissonA = 0.0f;
            core.GaussianB = core.GlobalSigmaN * core.GlobalSigmaN;
            Array.Fill(core.LocalSigmaN2, core.GaussianB);
        }

        private static void EstimatePoissonGaussianParams(float[] srcY, ImageAnalysisCore core)
        {
            int w = core.Width, h = core.Height;
            const int block = 16;
            if (w < block * 2 || h < block * 2) return;

            int maxBlocks = (w / block) * (h / block);
            var stats = new (float Mean, float Var)[maxBlocks];
            int count = 0;
            const double inv = 1.0 / (block * block);

            for (int by = 0; by + block <= h; by += block)
            {
                for (int bx = 0; bx + block <= w; bx += block)
                {
                    double sum = 0.0, sum2 = 0.0;
                    for (int y = by; y < by + block; y++)
                    {
                        int row = y * w;
                        for (int x = bx; x < bx + block; x++)
                        {
                            double v = srcY[row + x];
                            sum += v;
                            sum2 += v * v;
                        }
                    }
                    float m = (float)(sum * inv);
                    float vEst = (float)Math.Max(0.0, sum2 * inv - m * m);
                    if (m > 0.03f && m < 0.97f)
                    {
                        stats[count++] = (m, vEst);
                    }
                }
            }
            if (count < 12) return;

            Array.Sort(stats, 0, count, Comparer<(float Mean, float Var)>.Create((a, b) => a.Var.CompareTo(b.Var)));
            int keep = Math.Max(8, count * 30 / 100);

            float[] slopes = new float[keep * (keep - 1) / 2];
            int sCnt = 0;
            for (int i = 0; i < keep; i++)
            {
                for (int j = i + 1; j < keep; j++)
                {
                    float dm = stats[j].Mean - stats[i].Mean;
                    if (MathF.Abs(dm) > 0.05f)
                    {
                        slopes[sCnt++] = (stats[j].Var - stats[i].Var) / dm;
                    }
                }
            }
            if (sCnt == 0) return;

            float aEst = MathF.Max(0.0f, MedianSlice(slopes, sCnt));
            float[] intercepts = new float[keep];
            for (int i = 0; i < keep; i++)
            {
                intercepts[i] = stats[i].Var - aEst * stats[i].Mean;
            }
            float bEst = MathF.Max(1e-7f, MedianSlice(intercepts, keep));

            core.PoissonA = aEst;
            core.GaussianB = bEst;
            int n = w * h;
            for (int i = 0; i < n; i++)
            {
                core.LocalSigmaN2[i] = MathF.Max(1e-7f, aEst * core.LocalMean[i] + bEst);
            }
        }

        private void ComputeStructuralConfidence(float[] proxyY, ImageAnalysisCore core)
        {
            int w = core.Width, h = core.Height;
            Array.Clear(core.Tensor.GradX);
            Array.Clear(core.Tensor.GradY);
            Array.Clear(_ws.Jxx);
            Array.Clear(_ws.Jxy);
            Array.Clear(_ws.Jyy);

            for (int y = 1; y < h - 1; y++)
            {
                int ru = (y - 1) * w, rc = y * w, rd = (y + 1) * w;
                for (int x = 1; x < w - 1; x++)
                {
                    float gx = 0.125f * ((proxyY[ru + x + 1] + 2.0f * proxyY[rc + x + 1] + proxyY[rd + x + 1]) -
                                         (proxyY[ru + x - 1] + 2.0f * proxyY[rc + x - 1] + proxyY[rd + x - 1]));
                    float gy = 0.125f * ((proxyY[rd + x - 1] + 2.0f * proxyY[rd + x] + proxyY[rd + x + 1]) -
                                         (proxyY[ru + x - 1] + 2.0f * proxyY[ru + x] + proxyY[ru + x + 1]));
                    int i = rc + x;
                    core.Tensor.GradX[i] = gx;
                    core.Tensor.GradY[i] = gy;
                    _ws.Jxx[i] = gx * gx;
                    _ws.Jxy[i] = gx * gy;
                    _ws.Jyy[i] = gy * gy;
                }
            }

            BoxSum2D(_ws.Jxx, _ws.Scratch, _ws.SJxx, w, h, 2);
            BoxSum2D(_ws.Jxy, _ws.Scratch, _ws.SJxy, w, h, 2);
            BoxSum2D(_ws.Jyy, _ws.Scratch, _ws.SJyy, w, h, 2);

            const float inv25 = 1.0f / 25.0f;
            for (int y = 0; y < h; y++)
            {
                int yu = ClampI(y - 1, 0, h - 1) * w;
                int yd = ClampI(y + 1, 0, h - 1) * w;
                int off = y * w;
                for (int x = 0; x < w; x++)
                {
                    int i = off + x;
                    float jxx = _ws.SJxx[i] * inv25;
                    float jxy = _ws.SJxy[i] * inv25;
                    float jyy = _ws.SJyy[i] * inv25;

                    float trace = jxx + jyy;
                    float diff = jxx - jyy;
                    float disc = MathF.Sqrt(diff * diff + 4.0f * jxy * jxy);
                    float lam1 = 0.5f * (trace + disc);
                    float lam2 = MathF.Max(0.0f, 0.5f * (trace - disc));

                    float coherence = (lam1 + lam2 > Eps) ? ((lam1 - lam2) / (lam1 + lam2 + Eps)) : 0.0f;
                    float theta = 0.5f * MathF.Atan2(2.0f * jxy, diff);

                    core.Tensor.Coherence[i] = coherence;
                    core.Tensor.Orientation[i] = theta;
                    core.Tensor.TangentX[i] = -MathF.Sin(theta);
                    core.Tensor.TangentY[i] = MathF.Cos(theta);

                    float sigN2 = core.LocalSigmaN2[i];
                    float sigmaN = MathF.Sqrt(sigN2 + Eps);

                    float gx = core.Tensor.GradX[i], gy = core.Tensor.GradY[i];
                    float gmag = MathF.Sqrt(gx * gx + gy * gy);
                    float snrEdge = gmag / (2.5f * sigmaN + 1e-4f);
                    core.Confidence.Edge[i] = ClampF((snrEdge - 0.5f) * (0.4f + 0.6f * coherence), 0.0f, 1.0f);

                    int xl = ClampI(x - 1, 0, w - 1);
                    int xr = ClampI(x + 1, 0, w - 1);
                    float cVal = proxyY[i];
                    float dxx = proxyY[off + xl] + proxyY[off + xr] - 2.0f * cVal;
                    float dyy = proxyY[yu + x] + proxyY[yd + x] - 2.0f * cVal;
                    float ridgeResp = MathF.Max(MathF.Abs(dxx), MathF.Abs(dyy));
                    core.Confidence.Ridge[i] = ClampF((ridgeResp / (3.0f * sigmaN + 1e-4f) - 0.6f) * coherence, 0.0f, 1.0f);

                    float lv = core.LocalVar[i];
                    float varRatio = lv / (sigN2 + Eps);
                    core.Confidence.Texture[i] = ClampF((varRatio - 2.0f) * 0.25f * (1.0f - coherence), 0.0f, 1.0f);
                    core.Confidence.Noise[i] = ClampF(sigN2 / (lv + sigN2 + Eps) * 1.4f, 0.0f, 1.0f);
                }
            }
        }

        // ====================================================================
        // 6. Selective Adaptive Median & AVX2+FMA Directional Wiener
        // ====================================================================

        private static void DetectAndFilterImpulse(float[] src, float[] dst, ImageAnalysisCore core)
        {
            int w = core.Width, h = core.Height;
            Span<float> win3 = stackalloc float[9];
            Span<float> absDev3 = stackalloc float[9];
            Span<float> win5 = stackalloc float[25];

            for (int y = 0; y < h; y++)
            {
                int off = y * w;
                for (int x = 0; x < w; x++)
                {
                    int i = off + x;
                    float val = src[i];

                    int idx = 0;
                    for (int dy = -1; dy <= 1; dy++)
                    {
                        int row = ClampI(y + dy, 0, h - 1) * w;
                        for (int dx = -1; dx <= 1; dx++)
                        {
                            win3[idx++] = src[row + ClampI(x + dx, 0, w - 1)];
                        }
                    }
                    float med3 = Median9(win3);
                    for (int k = 0; k < 9; k++) absDev3[k] = MathF.Abs(win3[k] - med3);
                    float mad3 = Median9(absDev3);
                    float zM = MathF.Abs(val - med3) / (1.4826f * mad3 + 1e-4f);

                    float thresh = 3.5f * (1.0f + 1.5f * core.Confidence.Ridge[i]);
                    if (zM > thresh)
                    {
                        core.Confidence.ImpulseMask[i] = ClampF((zM - thresh) / 3.0f, 0.0f, 1.0f);
                        if (med3 <= 0.01f || med3 >= 0.99f)
                        {
                            int idx5 = 0;
                            for (int dy = -2; dy <= 2; dy++)
                            {
                                int row = ClampI(y + dy, 0, h - 1) * w;
                                for (int dx = -2; dx <= 2; dx++)
                                {
                                    win5[idx5++] = src[row + ClampI(x + dx, 0, w - 1)];
                                }
                            }
                            win5.Sort();
                            dst[i] = win5[12];
                        }
                        else
                        {
                            dst[i] = med3;
                        }
                    }
                    else
                    {
                        core.Confidence.ImpulseMask[i] = 0.0f;
                        dst[i] = val;
                    }
                }
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<float> FastExpNegAvx2(Vector256<float> x)
        {
            var minX = Vector256.Create(-87.0f);
            var log2e = Vector256.Create(1.4426950408889634f);
            var ln2 = Vector256.Create(0.6931471805599453f);
            var c1 = Vector256.Create(1.0f);
            var c2 = Vector256.Create(0.5f);
            var c3 = Vector256.Create(0.16666667f);
            var c4 = Vector256.Create(0.04166667f);

            x = Avx.Max(x, minX);
            var n = Avx.RoundToNearestInteger(Avx.Multiply(x, log2e));
            var r = Fma.MultiplyAddNegated(n, ln2, x);

            var p = Fma.MultiplyAdd(r, c4, c3);
            p = Fma.MultiplyAdd(r, p, c2);
            p = Fma.MultiplyAdd(r, p, c1);
            p = Fma.MultiplyAdd(r, p, c1);

            var ni = Avx.ConvertToVector256Int32(n);
            ni = Avx2.Add(ni, Vector256.Create(127));
            ni = Avx2.ShiftLeftLogical(ni, 23);
            return Avx.Multiply(ni.AsSingle(), p);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static float DirectionalWienerPixelScalar(float[] src, int w, int h, int x, int y,
                                                          float coh, float tx, float ty,
                                                          float sigN2Base, float strengthScale)
        {
            float sigPar = 1.6f * strengthScale;
            float sigPerp = MathF.Max(0.35f, 1.6f * (1.0f - 0.78f * coh) * strengthScale);
            float inv2Par2 = 0.5f / (sigPar * sigPar);
            float inv2Perp2 = 0.5f / (sigPerp * sigPerp);

            float wSum = 0.0f, meanAcc = 0.0f, sqAcc = 0.0f;
            for (int dy = -2; dy <= 2; dy++)
            {
                int row = ClampI(y + dy, 0, h - 1) * w;
                for (int dx = -2; dx <= 2; dx++)
                {
                    float uPar = dx * tx + dy * ty;
                    float uPerp = -dx * ty + dy * tx;
                    float wt = MathF.Exp(-(uPar * uPar * inv2Par2 + uPerp * uPerp * inv2Perp2));
                    float v = src[row + ClampI(x + dx, 0, w - 1)];
                    wSum += wt;
                    meanAcc += wt * v;
                    sqAcc += wt * v * v;
                }
            }

            float mu = meanAcc / (wSum + Eps);
            float localV = MathF.Max(0.0f, (sqAcc / (wSum + Eps)) - mu * mu);
            float sigN2 = sigN2Base * strengthScale;
            float gain = MathF.Max(localV - sigN2, 0.0f) / (localV + Eps);
            return mu + gain * (src[y * w + x] - mu);
        }

        private static unsafe void ApplyDirectionalWiener(float[] src, ImageAnalysisCore core,
                                                          float[] dst, float strengthScale)
        {
            int w = core.Width, h = core.Height;
            float[] cohP = core.Tensor.Coherence;
            float[] txP = core.Tensor.TangentX;
            float[] tyP = core.Tensor.TangentY;
            float[] sn2P = core.LocalSigmaN2;

            if (Avx2.IsSupported && Fma.IsSupported && w >= 12 && h >= 5)
            {
                float sigPar = 1.6f * strengthScale;
                var vInv2Par2 = Vector256.Create(0.5f / (sigPar * sigPar));
                var vScale = Vector256.Create(strengthScale);
                var v1p6Scale = Vector256.Create(1.6f * strengthScale);
                var v0p78 = Vector256.Create(0.78f);
                var vMinPerp = Vector256.Create(0.35f);
                var vHalf = Vector256.Create(0.5f);
                var vOne = Vector256.Create(1.0f);
                var vZero = Vector256<float>.Zero;
                var vEps = Vector256.Create(Eps);

                fixed (float* pSrc = src, pDst = dst, pCoh = cohP, pTx = txP, pTy = tyP, pSn2 = sn2P)
                {
                    for (int y = 0; y < h; y++)
                    {
                        int off = y * w;
                        if (y < 2 || y >= h - 2)
                        {
                            for (int x = 0; x < w; x++)
                            {
                                int i = off + x;
                                dst[i] = DirectionalWienerPixelScalar(src, w, h, x, y, cohP[i], txP[i], tyP[i], sn2P[i], strengthScale);
                            }
                            continue;
                        }

                        for (int x = 0; x < 2; x++)
                        {
                            int i = off + x;
                            dst[i] = DirectionalWienerPixelScalar(src, w, h, x, y, cohP[i], txP[i], tyP[i], sn2P[i], strengthScale);
                        }

                        int xVec = 2;
                        int xEnd = w - 2 - 7;
                        for (; xVec < xEnd; xVec += 8)
                        {
                            int idx = off + xVec;
                            var vTx = Avx.LoadVector256(pTx + idx);
                            var vTy = Avx.LoadVector256(pTy + idx);
                            var vCoh = Avx.LoadVector256(pCoh + idx);

                            var vSigPerp = Avx.Max(vMinPerp, Avx.Multiply(v1p6Scale, Fma.MultiplyAddNegated(v0p78, vCoh, vOne)));
                            var vInv2Perp2 = Avx.Divide(vHalf, Avx.Multiply(vSigPerp, vSigPerp));

                            var vWSum = vZero;
                            var vMAcc = vZero;
                            var vSqAcc = vZero;

                            for (int dy = -2; dy <= 2; dy++)
                            {
                                float* rowPtr = pSrc + (y + dy) * w + xVec;
                                var vDy = Vector256.Create((float)dy);
                                var vDyTy = Avx.Multiply(vDy, vTy);
                                var vDyTx = Avx.Multiply(vDy, vTx);

                                for (int dx = -2; dx <= 2; dx++)
                                {
                                    var vDx = Vector256.Create((float)dx);
                                    var uPar = Fma.MultiplyAdd(vDx, vTx, vDyTy);
                                    var uPerp = Fma.MultiplyAddNegated(vDx, vTy, vDyTx);

                                    var dist2 = Fma.MultiplyAdd(
                                        Avx.Multiply(uPar, uPar), vInv2Par2,
                                        Avx.Multiply(Avx.Multiply(uPerp, uPerp), vInv2Perp2));

                                    var wt = FastExpNegAvx2(Avx.Subtract(vZero, dist2));
                                    var v = Avx.LoadVector256(rowPtr + dx);

                                    vWSum = Avx.Add(vWSum, wt);
                                    vMAcc = Fma.MultiplyAdd(wt, v, vMAcc);
                                    vSqAcc = Fma.MultiplyAdd(wt, Avx.Multiply(v, v), vSqAcc);
                                }
                            }

                            var invW = Avx.Divide(vOne, Avx.Add(vWSum, vEps));
                            var mu = Avx.Multiply(vMAcc, invW);
                            var localV = Avx.Max(vZero, Fma.MultiplyAddNegated(mu, mu, Avx.Multiply(vSqAcc, invW)));

                            var sigN2 = Avx.Multiply(Avx.LoadVector256(pSn2 + idx), vScale);
                            var gain = Avx.Divide(Avx.Max(vZero, Avx.Subtract(localV, sigN2)), Avx.Add(localV, vEps));

                            var vSrc = Avx.LoadVector256(pSrc + idx);
                            var vOut = Fma.MultiplyAdd(gain, Avx.Subtract(vSrc, mu), mu);
                            Avx.Store(pDst + idx, vOut);
                        }

                        for (; xVec < w; xVec++)
                        {
                            int i = off + xVec;
                            dst[i] = DirectionalWienerPixelScalar(src, w, h, xVec, y, cohP[i], txP[i], tyP[i], sn2P[i], strengthScale);
                        }
                    }
                }
                return;
            }

            // Skaler yedek
            for (int y = 0; y < h; y++)
            {
                int off = y * w;
                for (int x = 0; x < w; x++)
                {
                    int i = off + x;
                    dst[i] = DirectionalWienerPixelScalar(src, w, h, x, y, cohP[i], txP[i], tyP[i], sn2P[i], strengthScale);
                }
            }
        }

        // ====================================================================
        // 7. Structure-Gated Fusion & O(1) Residual Rollback
        // ====================================================================

        private void ApplyStructureGatedFusion(float[] orig, float[] filtered, ImageAnalysisCore core,
                                               float[] lambdaMap, float[] denoisedOut, float strengthScale)
        {
            int n = orig.Length;
            float we = _config.Structure.WeightEdge;
            float wt = _config.Structure.WeightTexture;
            float wr = _config.Structure.WeightRidge;

            for (int i = 0; i < n; i++)
            {
                float p = ClampF(MathF.Max(we * core.Confidence.Edge[i],
                                 MathF.Max(wt * core.Confidence.Texture[i], wr * core.Confidence.Ridge[i])),
                                 0.0f, 1.0f);
                float lam = ClampF(core.Confidence.Noise[i] * (1.0f - p) * strengthScale, 0.0f, 1.0f);
                lambdaMap[i] = lam;
                denoisedOut[i] = orig[i] + lam * (filtered[i] - orig[i]);
            }
        }

        private float VerifyAndRollback(float[] orig, float[] denoised, ImageAnalysisCore core,
                                        float[] lambdaMap, float[] betaMap, float[] outFinal)
        {
            int w = core.Width, h = core.Height, n = w * h;
            RollbackConfig p = _config.Rollback;
            int nArea = (2 * p.WindowRadius + 1) * (2 * p.WindowRadius + 1);
            float invN = 1.0f / nArea;
            float invTg = 1.0f / MathF.Max(1e-4f, 1.0f - p.TauGrad);
            float invTa = 1.0f / MathF.Max(1e-4f, 1.0f - p.TauAuto);

            for (int i = 0; i < n; i++) _ws.RBuf[i] = orig[i] - denoised[i];
            BoxSum2D(_ws.RBuf, _ws.Scratch, _ws.SumR, w, h, p.WindowRadius);
            for (int i = 0; i < n; i++) _ws.RTilde[i] = _ws.RBuf[i] - _ws.SumR[i] * invN;

            Array.Clear(_ws.DotRD);
            Array.Clear(_ws.NrmR2);
            Array.Clear(_ws.NrmD2);
            for (int y = 1; y < h - 1; y++)
            {
                int ru = (y - 1) * w, rc = y * w, rd = (y + 1) * w;
                for (int x = 1; x < w - 1; x++)
                {
                    int idx = rc + x;
                    float gxR = _ws.RBuf[idx + 1] - _ws.RBuf[idx - 1];
                    float gyR = _ws.RBuf[rd + x] - _ws.RBuf[ru + x];
                    float gxD = denoised[idx + 1] - denoised[idx - 1];
                    float gyD = denoised[rd + x] - denoised[ru + x];

                    _ws.DotRD[idx] = gxR * gxD + gyR * gyD;
                    _ws.NrmR2[idx] = gxR * gxR + gyR * gyR;
                    _ws.NrmD2[idx] = gxD * gxD + gyD * gyD;
                }
            }
            BoxSum2D(_ws.DotRD, _ws.Scratch, _ws.SumDot, w, h, p.WindowRadius);
            BoxSum2D(_ws.NrmR2, _ws.Scratch, _ws.SumNR2, w, h, p.WindowRadius);
            BoxSum2D(_ws.NrmD2, _ws.Scratch, _ws.SumND2, w, h, p.WindowRadius);

            for (int i = 0; i < n; i++) _ws.R2[i] = _ws.RTilde[i] * _ws.RTilde[i];
            BoxSum2D(_ws.R2, _ws.Scratch, _ws.SumR2, w, h, p.WindowRadius);

            Array.Clear(_ws.MaxAbsCov);
            ReadOnlySpan<(int dx, int dy)> shifts = stackalloc (int, int)[] { (1, 0), (0, 1), (1, 1), (1, -1) };
            foreach (var (dx, dy) in shifts)
            {
                int yStart = Math.Max(0, -dy), yEnd = Math.Min(h - 1, h - 1 - dy);
                int xStart = Math.Max(0, -dx), xEnd = Math.Min(w - 1, w - 1 - dx);

                Array.Clear(_ws.ProdShift);
                for (int y = yStart; y <= yEnd; y++)
                {
                    int ra = y * w, rb = (y + dy) * w + dx;
                    for (int x = xStart; x <= xEnd; x++)
                    {
                        _ws.ProdShift[ra + x] = _ws.RTilde[ra + x] * _ws.RTilde[rb + x];
                    }
                }
                BoxSum2D(_ws.ProdShift, _ws.Scratch, _ws.SumCov, w, h, p.WindowRadius);
                for (int i = 0; i < n; i++)
                {
                    _ws.MaxAbsCov[i] = MathF.Max(_ws.MaxAbsCov[i], MathF.Abs(_ws.SumCov[i]));
                }
            }

            int rollbackPixels = 0;
            float rho0 = core.BaselineAutocorrRho0;
            bool fastP15 = MathF.Abs(p.SharpnessExpP - 1.5f) < 1e-3f;

            for (int i = 0; i < n; i++)
            {
                float sigN2 = core.LocalSigmaN2[i];
                float epsG = p.CGrad * nArea * sigN2 + Eps;
                float epsA = p.CAuto * nArea * sigN2 + Eps;

                float denomG = MathF.Sqrt((_ws.SumNR2[i] + epsG) * (_ws.SumND2[i] + epsG));
                float sGrad = MathF.Max(0.0f, _ws.SumDot[i]) / denomG;
                float sAutoAdj = MathF.Max(0.0f, (_ws.MaxAbsCov[i] / (_ws.SumR2[i] + epsA)) - rho0);

                float lG = ClampF((sGrad - p.TauGrad) * invTg, 0.0f, 1.0f);
                float lA = ClampF((sAutoAdj - p.TauAuto) * invTa, 0.0f, 1.0f);
                float l = MathF.Max(lG, lA);
                if (l > 0.0f) rollbackPixels++;

                float lPow = fastP15 ? (l * MathF.Sqrt(l)) : MathF.Pow(l, p.SharpnessExpP);
                float beta = p.MaxRollbackGamma * lPow * (1.0f - core.Confidence.ImpulseMask[i]);

                betaMap[i] = beta;
                lambdaMap[i] *= (1.0f - beta);
                outFinal[i] = ClampF(denoised[i] + beta * _ws.RBuf[i], 0.0f, 1.0f);
            }

            return (float)rollbackPixels / n;
        }

        // ====================================================================
        // 8. Optional Enhancements & O(1) Separable Box Sum
        // ====================================================================

        private void ApplyNoiseAwareClahe(float[] yPlane, ImageAnalysisCore core)
        {
            int w = core.Width, h = core.Height;
            int tileW = Math.Max(32, w / 8), tileH = Math.Max(32, h / 8);
            Span<float> hist = stackalloc float[256];
            Span<float> cdf = stackalloc float[256];

            for (int ty = 0; ty < h; ty += tileH)
            {
                int yEnd = Math.Min(h, ty + tileH);
                for (int tx = 0; tx < w; tx += tileW)
                {
                    int xEnd = Math.Min(w, tx + tileW);
                    hist.Clear();

                    float avgNoise = 0.0f;
                    int count = 0;
                    for (int y = ty; y < yEnd; y++)
                    {
                        int off = y * w;
                        for (int x = tx; x < xEnd; x++)
                        {
                            int b = ClampI((int)(yPlane[off + x] * 255.0f + 0.5f), 0, 255);
                            hist[b] += 1.0f;
                            avgNoise += core.Confidence.Noise[off + x];
                            count++;
                        }
                    }
                    if (count == 0) continue;
                    avgNoise /= count;

                    float cLimit = 1.0f + (_config.Enhancement.ClaheMaxClipLimit - 1.0f) /
                                   (1.0f + _config.Enhancement.ClaheNoiseSensitivityK * avgNoise);
                    float clipVal = cLimit * (count / 256.0f);

                    float excess = 0.0f;
                    for (int b = 0; b < 256; b++)
                    {
                        if (hist[b] > clipVal)
                        {
                            excess += hist[b] - clipVal;
                            hist[b] = clipVal;
                        }
                    }
                    float redist = excess / 256.0f;
                    float runSum = 0.0f;
                    for (int b = 0; b < 256; b++)
                    {
                        runSum += hist[b] + redist;
                        cdf[b] = runSum / count;
                    }

                    for (int y = ty; y < yEnd; y++)
                    {
                        int off = y * w;
                        for (int x = tx; x < xEnd; x++)
                        {
                            float v = yPlane[off + x];
                            if (v <= 0.01f || v >= 0.99f) continue;
                            int b = ClampI((int)(v * 255.0f + 0.5f), 0, 255);
                            yPlane[off + x] = ClampF(cdf[b], 0.0f, 1.0f);
                        }
                    }
                }
            }
        }

        private void ApplyAdaptiveSharpening(float[] yPlane, ImageAnalysisCore core)
        {
            int w = core.Width, h = core.Height, n = w * h;
            BoxSum2D(yPlane, _ws.Scratch, _ws.SumR, w, h, 1);
            Array.Copy(yPlane, _ws.DenoisedTmp, n);

            const float inv9 = 1.0f / 9.0f;
            float kMax = _config.Enhancement.SharpeningMaxGain;
            float we = _config.Structure.WeightEdge;
            float wt = _config.Structure.WeightTexture;
            float wr = _config.Structure.WeightRidge;

            for (int y = 0; y < h; y++)
            {
                int off = y * w;
                for (int x = 0; x < w; x++)
                {
                    int i = off + x;
                    float p = ClampF(MathF.Max(we * core.Confidence.Edge[i],
                                     MathF.Max(wt * core.Confidence.Texture[i], wr * core.Confidence.Ridge[i])),
                                     0.0f, 1.0f);
                    float kXy = kMax * p * (1.0f - core.Confidence.Noise[i]);
                    float sh = _ws.DenoisedTmp[i] + kXy * (_ws.DenoisedTmp[i] - _ws.SumR[i] * inv9);

                    if (_config.Enhancement.ClampLocalExtrema)
                    {
                        float lo = 1.0f, hi = 0.0f;
                        for (int dy = -1; dy <= 1; dy++)
                        {
                            int row = ClampI(y + dy, 0, h - 1) * w;
                            for (int dx = -1; dx <= 1; dx++)
                            {
                                float v = _ws.DenoisedTmp[row + ClampI(x + dx, 0, w - 1)];
                                if (v < lo) lo = v;
                                if (v > hi) hi = v;
                            }
                        }
                        sh = ClampF(sh, lo, hi);
                    }
                    yPlane[i] = ClampF(sh, 0.0f, 1.0f);
                }
            }
        }

        private void BoxSum2D(float[] src, float[] tmp, float[] dst, int w, int h, int radius)
        {
            for (int y = 0; y < h; y++)
            {
                int row = y * w;
                double acc = 0.0;
                for (int k = -radius; k <= radius; k++)
                {
                    acc += src[row + ClampI(k, 0, w - 1)];
                }
                tmp[row] = (float)acc;
                for (int x = 1; x < w; x++)
                {
                    int addIdx = Math.Min(x + radius, w - 1);
                    int subIdx = Math.Max(x - radius - 1, 0);
                    acc += src[row + addIdx] - src[row + subIdx];
                    tmp[row + x] = (float)acc;
                }
            }

            float[] accRow = _ws.AccRow;
            Array.Clear(accRow);
            for (int k = -radius; k <= radius; k++)
            {
                int inRow = ClampI(k, 0, h - 1) * w;
                for (int x = 0; x < w; x++) accRow[x] += tmp[inRow + x];
            }
            Array.Copy(accRow, 0, dst, 0, w);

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

        // ====================================================================
        // 9. Helper Methods
        // ====================================================================

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static float ClampF(float v, float lo, float hi) => (v < lo) ? lo : ((v > hi) ? hi : v);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static int ClampI(int v, int lo, int hi) => (v < lo) ? lo : ((v > hi) ? hi : v);

        private static float MedianSlice(float[] arr, int len)
        {
            if (len <= 0) return 0.0f;
            Array.Sort(arr, 0, len);
            return arr[len / 2];
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static float Median9(Span<float> a)
        {
            a.Sort();
            return a[4];
        }
    }
}