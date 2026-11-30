// SPDX-License-Identifier: Apache-2.0
using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text.Json;
using Aed;

internal static class Program
{
    private static void Check(bool ok, string message)
    {
        if (!ok) throw new InvalidOperationException(message);
    }

    private static void Validate(AdaptiveEdgeDetection engine, ReadOnlySpan<byte> packed, ReadOnlySpan<byte> expected, int w, int h)
    {
        ReadOnlySpan<byte> flat = engine.GetFlatEdgeMap();
        int rowBytes = (w + 7) / 8;
        Check(engine.Width == w && engine.Height == h && engine.PackedRowBytes == rowBytes, "incorrect dimensions");
        Check(flat.Length == checked(w * h) && packed.Length == checked(rowBytes * h), "incorrect output lengths");
        Check(flat.SequenceEqual(expected), "non-deterministic output or input adapter mismatch");
        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w; x++)
            {
                int v = flat[y*w+x];
                Check(v == 0 || v == 1, "not binary");
                Check(((packed[y*rowBytes + (x >> 3)] >> (7 - (x & 7))) & 1) == v, "packed / flat mismatch");
                if (v == 1)
                {
                    Check(float.IsFinite(engine.getSubPixelX(x,y)), "non-finite x");
                    Check(float.IsFinite(engine.getSubPixelY(x,y)), "non-finite y");
                }
            }
            if ((w & 7) != 0)
                Check((packed[y*rowBytes+rowBytes-1] & ((1 << (8-(w&7)))-1)) == 0, "nonzero row padding");
        }
    }

    private static int Main(string[] args)
    {
        try
        {
            if (args.Length != 7) throw new ArgumentException("Usage: Aed.Test width height input.rgb output.bin mode warmup runs");
            int w = int.Parse(args[0], CultureInfo.InvariantCulture), h = int.Parse(args[1], CultureInfo.InvariantCulture);
            int warmup = int.Parse(args[5], CultureInfo.InvariantCulture), runs = int.Parse(args[6], CultureInfo.InvariantCulture);
            Check(w > 0 && h > 0 && w <= 65535 && h <= 65535 && warmup >= 0 && runs >= 1, "invalid dimensions or iteration counts");
            string mode = args[4];
            Check(mode is "adaptive" or "global" or "adaptive_ridge" or "global_ridge", "invalid mode");
            byte[] rgb = File.ReadAllBytes(args[2]);
            int count = checked(w*h);
            Check(rgb.Length == checked(count*3), "incorrect RGB length");
            int[] pixels = new int[count];
            for (int i = 0; i < count; i++) pixels[i] = (rgb[3*i] << 16) | (rgb[3*i+1] << 8) | rgb[3*i+2];
            var engine = new AdaptiveEdgeDetection();
            engine.setSpatialAdaptation(!mode.StartsWith("global", StringComparison.Ordinal));
            engine.setRidgeDetection(mode.EndsWith("_ridge", StringComparison.Ordinal));
            engine.ApplyCanny(pixels, w, h);
            byte[] first = engine.GetFlatEdgeMap().ToArray();
            Validate(engine, engine.GetPackedEdgeMap(), first, w, h);
            // Additional adapter checks outside timing; test both tightly packed and padded RGB24.
            Validate(engine, engine.ApplyRgb24(rgb, w, h), first, w, h);
            int stride = checked(w*3+5);
            byte[] padded = new byte[checked(stride*h)];
            Array.Fill(padded, (byte)0xA5);
            for (int y = 0; y < h; y++) rgb.AsSpan(y*w*3,w*3).CopyTo(padded.AsSpan(y*stride,w*3));
            Validate(engine, engine.ApplyRgb24(padded,w,h,stride), first,w,h);
            for (int i = 0; i < warmup; i++) engine.ApplyCanny(pixels,w,h);
            double[] ms = new double[runs];
            for (int i = 0; i < runs; i++)
            {
                long start = Stopwatch.GetTimestamp();
                ReadOnlySpan<byte> packed = engine.ApplyCanny(pixels,w,h);
                long end = Stopwatch.GetTimestamp();
                ms[i] = (end-start)*1000.0/Stopwatch.Frequency;
                Validate(engine, packed, first, w, h);
            }
            File.WriteAllBytes(args[3], first);
            double[] sorted = (double[])ms.Clone(); Array.Sort(sorted);
            Console.WriteLine(JsonSerializer.Serialize(new {
                samples_ms = ms,
                median_ms = (sorted[(runs-1)/2] + sorted[runs/2])/2.0,
                min_ms = sorted[0], max_ms = sorted[runs-1],
                noise_std = engine.getLastNoiseStd(), effective_sigma = engine.getLastEffectiveSigma(),
                estimated_gradient_density = engine.getLastEdgeDensity(), effective_high_percentile = engine.getLastEffectiveHighPercentile()
            }));
            return 0;
        }
        catch (Exception ex) { Console.Error.WriteLine(ex); return 1; }
    }
}
