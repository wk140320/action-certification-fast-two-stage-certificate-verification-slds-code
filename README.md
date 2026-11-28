# Action Certification and Fast Two-Stage Certificate Verification for Learned Switching Linear Dynamical Systems under Noise-Variance Scaling and Observation Shifts

## Software and experimental artifacts

This repository contains the C and Python implementation, archived experiment scripts and machine-readable result summaries associated with the paper.

- paper_implementation/artifacts/c_src/: native verifier kernels and point-evaluation code.
- paper_implementation/artifacts/src/: Python interfaces and joint-certification wrapper.
- paper_implementation/artifacts/scripts/: experiment runners and build scripts.
- paper_implementation/artifacts/Batch_G1... through .../Batch_G5...: archived result summaries and preregistration record.
- DATA_SOURCES.md: dataset records, reuse terms and manuscript partitions.
- Action_Certification_Fast_Two_Stage_Certificate_Verification_SLDS_Code_v1.0.0.zip: versioned source-and-results release archive.
- BUILD_STATUS.md and RUN_STATUS.md: build receipt and exact reproduction boundaries.

Download the fixed release archive: [Action_Certification_Fast_Two_Stage_Certificate_Verification_SLDS_Code_v1.0.0.zip](Action_Certification_Fast_Two_Stage_Certificate_Verification_SLDS_Code_v1.0.0.zip).

The paper uses four public datasets. Danish and UCI source files are mirrored in the companion [data repository](https://github.com/wk140320/action-certification-fast-two-stage-certificate-verification-slds-data); Austria is available from Zenodo and NOAA ERSSTv5 from NOAA/NCEI. The original sources remain authoritative.

## Build the native libraries

Requirements: a C compiler, GMP and MPFR development headers/libraries; FLINT/Arb is additionally required for the optional Arb comparison library. Run ./build_core.sh. The script builds native libraries from the checked-in C sources; it does not rebuild historical baseline binaries or replay every archived experiment.

The release provides source and build instructions. It is not presented as a clean-room reproduction receipt. Some experiment runners refer to predecessor inputs and dataset files that are not bundled here; their exact requirements are documented in RUN_STATUS.md.

## License

Original software source files are released under the MIT License. Third-party dataset files keep their upstream licenses; see DATA_SOURCES.md.
