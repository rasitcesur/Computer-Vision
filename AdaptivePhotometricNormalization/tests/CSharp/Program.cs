using System.Diagnostics;
using System.Globalization;
using Zermind.Apn;
CultureInfo.CurrentCulture=CultureInfo.InvariantCulture;
int w=int.Parse(args[2]), h=int.Parse(args[3]), c=int.Parse(args[4]), warm=int.Parse(args[5]), runs=int.Parse(args[6]);
byte[] input=File.ReadAllBytes(args[0]); if(input.Length!=w*h*c)throw new IOException("Invalid input length");
string output=args[1]; Directory.CreateDirectory(output);
var engine=new AdaptivePhotometricNormalization(); ApnResult r=null!;
using(var t=new StreamWriter(Path.Combine(output,"timings.txt"))){for(int i=-warm;i<runs;i++){r=null!;long a=Stopwatch.GetTimestamp();r=engine.NormalizeWithDiagnostics(input,w,h,c);long b=Stopwatch.GetTimestamp();if(i>=0)t.WriteLine((b-a)*1000.0/Stopwatch.Frequency);}}
void Bytes(string n, byte[] b)=>File.WriteAllBytes(Path.Combine(output,n+".bin"),b);
void Floats(string n,float[] values){using var f=new BinaryWriter(File.Create(Path.Combine(output,n+".bin")));foreach(float x in values)f.Write(x);}
Bytes("image",r.NormalizedImage); Floats("illumination_map",r.IlluminationMap);Floats("transmission_map",r.TransmissionMap);Floats("gain_map",r.GainMap);Floats("rollback_alpha_map",r.RollbackAlphaMap);Bytes("status_bitmask",r.StatusBitmask);Bytes("validity_class",r.ValidityClass);
using(var d=new StreamWriter(Path.Combine(output,"diagnostics.txt"))){d.WriteLine(r.EstimatedSigma);foreach(float x in r.EstimatedIlluminant)d.WriteLine(x);foreach(float x in r.EstimatedAirlight)d.WriteLine(x);d.WriteLine(r.AppliedPolarizerStrength);}
