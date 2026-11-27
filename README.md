# R267 SLDS Action-Certification Software and Results

This repository provides the R267 C/Python verifier source, the archived R267 experiment scripts, aggregate machine-readable results, and selected predecessor modules/configuration used in the manuscript.

## Contents and scope

- `Gemini_Revision_R267_ZeroDefect_and_Q1Pivot/Gemini_Results/c_src/`: C source for the R267 verifier and point-evaluation kernels.
- `.../src/`: Python API and joint-certification wrapper.
- `.../scripts/`: archived build and experiment scripts; see `RUN_STATUS.md` for their input requirements.
- `.../Batch_G1...` through `.../Batch_G5...`: archived result summaries and preregistration record.
- `DATA_SOURCES.md`: upstream dataset records, reuse terms and manuscript partitions.
- `R267_Code_and_Results_v1.0.0.zip`: checksummed source/results release archive.
- `BUILD_STATUS.md`: local build receipt and exact scope.

Download the fixed release archive: [R267_Code_and_Results_v1.0.0.zip](R267_Code_and_Results_v1.0.0.zip).

The original paper uses four public datasets. The Danish and UCI source files are mirrored in the companion data repository; Austria is available from Zenodo and NOAA ERSSTv5 from NOAA/NCEI. The original sources remain authoritative.

## Build the core native libraries

Requirements: a C compiler, GMP and MPFR development headers/libraries; FLINT/Arb is additionally required for the optional Arb comparison library. Run `./build_core.sh`. The script builds native libraries from the checked-in C sources; it does not rebuild historical baseline binaries or replay the full G1–G5 pipeline.

The build is provided as source instructions. The public release is not represented as a clean-room reproduction receipt. Several experiment runners refer to historical predecessor inputs and dataset files not bundled here. Their exact missing inputs and the scope of available artifacts are documented in `RUN_STATUS.md`.

## License

Original software source files are released under the MIT License. Third-party dataset files keep their upstream licenses; see `DATA_SOURCES.md`.
