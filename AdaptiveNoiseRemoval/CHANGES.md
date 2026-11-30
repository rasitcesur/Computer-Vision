# v1.0.0 — public research release

- Standardize release metadata at 1.0.0 across the repository and build projects.
- Review source identifiers, comments, test scripts and documentation for English usage. Preserve conventional mathematical and programming abbreviations.
- Retain the validated algorithm sources byte-for-byte; no mathematical or API changes.
- Preserve original v0.1.0 test-session records and archive hashes as historical evidence.

## Included validation and packaging work

- Retain the existing five language implementations; no algorithm changes in this packaging update.
- Replace superseded evidence with the latest 116-case four-language run and 29-case native C++ run; all 145 outputs verified.
- Add combined quality, runtime and parity tables; preserve 2,900 individual C++ timing samples and per-session diagnostic data.
- Adopt the successfully tested native C++ runner, standalone benchmark script and hash-pinned Java reference manifest.
- Retain C# .NET 7/C# 11 compatibility and unsafe/duplicate compile item fixes.
- Preserve English source comments, Apache-2.0 software license and separate CC BY-SA 3.0 flower attribution.
- Remove workstation-specific user paths from public logs; preserve source archive hashes in the audit.
- Four slanted-edge noise cases still regress in PSNR; default-mode validation is not production qualification.
