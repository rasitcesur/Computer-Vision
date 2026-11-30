# 1.0.0 — C# integration update

- Added the validated independent C# implementation and C# 11 / .NET 7 build projects.
- Added C# runner, offline NuGet configuration and all-language orchestration support.
- Validated five languages and six configurations on Windows: 120/120 functional cases, exact Java/frozen binary parity, 12,000 measured calls.
- Replaced benchmark evidence with the latest same-host run; retained original run metadata.
- Preserved all existing Java, C++17, Python/Cython and Rust detector sources and frozen references.
- Public tests exclude the optional private photo by default.
- Retained Apache-2.0 and version 1.0.0 for repository compatibility.
