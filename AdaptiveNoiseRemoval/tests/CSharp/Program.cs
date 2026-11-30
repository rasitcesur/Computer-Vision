
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using Anr;

internal static class Program
{
    private sealed class ImageData
    {
        public int Width;
        public int Height;
        public int Channels;
        public byte[] Data = Array.Empty<byte>();
    }

    private static string ReadToken(Stream stream)
    {
        int c;
        do
        {
            c = stream.ReadByte();
            if (c == '#')
            {
                do { c = stream.ReadByte(); } while (c != -1 && c != '\n');
            }
        } while (c != -1 && char.IsWhiteSpace((char)c));

        var chars = new List<char>();
        while (c != -1 && !char.IsWhiteSpace((char)c))
        {
            chars.Add((char)c);
            c = stream.ReadByte();
        }
        return new string(chars.ToArray());
    }

    private static ImageData ReadPnm(string path)
    {
        using var stream = File.OpenRead(path);
        string magic = ReadToken(stream);
        int channels = magic == "P6" ? 3 : 1;
        int width = int.Parse(ReadToken(stream), CultureInfo.InvariantCulture);
        int height = int.Parse(ReadToken(stream), CultureInfo.InvariantCulture);
        int maxValue = int.Parse(ReadToken(stream), CultureInfo.InvariantCulture);
        if (maxValue != 255) throw new InvalidOperationException("Only 8-bit PPM/PGM is supported.");
        byte[] data = new byte[width * height * channels];
        stream.ReadExactly(data);
        return new ImageData { Width = width, Height = height, Channels = channels, Data = data };
    }

    private static void WritePnm(string path, PlanarImage img)
    {
        using var stream = File.Create(path);
        using var writer = new BinaryWriter(stream);
        int w = img.Width, h = img.Height, c = img.Channels;
        writer.Write(System.Text.Encoding.ASCII.GetBytes((c == 1 ? "P5\n" : "P6\n") + w + " " + h + "\n255\n"));
        byte[] raw = new byte[w * h * c];
        if (c == 1)
        {
            for (int i = 0; i < w * h; i++) raw[i] = (byte)Math.Clamp((int)MathF.Round(img.Planes[0][i] * 255f), 0, 255);
        }
        else
        {
            for (int i = 0; i < w * h; i++)
            {
                raw[3 * i] = (byte)Math.Clamp((int)MathF.Round(img.Planes[0][i] * 255f), 0, 255);
                raw[3 * i + 1] = (byte)Math.Clamp((int)MathF.Round(img.Planes[1][i] * 255f), 0, 255);
                raw[3 * i + 2] = (byte)Math.Clamp((int)MathF.Round(img.Planes[2][i] * 255f), 0, 255);
            }
        }
        writer.Write(raw);
    }

    private static void Main(string[] args)
    {
        if (args.Length < 3)
        {
            Console.Error.WriteLine("Usage: AnrCSharpRunner <input.pnm> <output.pnm> <metrics.json> [runs] [warmup]");
            Environment.Exit(2);
        }

        int runs = args.Length > 3 ? int.Parse(args[3], CultureInfo.InvariantCulture) : 5;
        int warmup = args.Length > 4 ? int.Parse(args[4], CultureInfo.InvariantCulture) : 1;
        var input = ReadPnm(args[0]);
        var engine = new AdaptiveNoiseRemoval();
        var times = new List<double>();
        AnrResult? last = null;
        for (int i = 0; i < warmup + runs; i++)
        {
            last = engine.Process(input.Data, input.Width, input.Height, input.Channels, input.Width * input.Channels);
            if (i >= warmup && last != null) times.Add(last.Diagnostics.ElapsedMs);
        }
        times.Sort();
        double median = times[times.Count / 2];
        WritePnm(args[1], last!.Denoised);
        string json = string.Format(CultureInfo.InvariantCulture,
            "{{\n  \"engine\": \"csharp\",\n  \"median_elapsed_ms\": {0:F6},\n  \"warmup\": {1},\n  \"runs\": {2},\n  \"diagnostics\": {{\n    \"estimated_global_sigma\": {3:F8},\n    \"poisson_a\": {4:F8},\n    \"gaussian_b\": {5:F8},\n    \"baseline_autocorr_rho0\": {6:F8},\n    \"impulse_pixel_ratio\": {7:F8},\n    \"rollback_pixel_ratio\": {8:F8},\n    \"iterations_executed\": {9},\n    \"elapsed_ms_last\": {10:F6}\n  }}\n}}\n",
            median, warmup, runs,
            last.Diagnostics.EstimatedGlobalSigma,
            last.Diagnostics.PoissonA,
            last.Diagnostics.GaussianB,
            last.Diagnostics.BaselineAutocorrRho0,
            last.Diagnostics.ImpulsePixelRatio,
            last.Diagnostics.RollbackPixelRatio,
            last.Diagnostics.IterationsExecuted,
            last.Diagnostics.ElapsedMs);
        File.WriteAllText(args[2], json);
    }
}
