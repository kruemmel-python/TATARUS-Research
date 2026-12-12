# Licence and Dependency Review

## Scope reviewed

This review covers the source material included in this scientific replication package: CMakeLists.txt, cmake, config, include, modules, src, tests, NERVUS.md, LICENSE, and NOTICE. It does not cover directories deliberately excluded from the package, including local AI runtimes, model files, generated build directories, application assets, and unrelated interactive demonstrations.

## Licence finding

The included LICENSE is the GNU General Public License, version 3. NOTICE identifies the work as TATARUS 4 - Synthetic Organism & Embodied Intelligence SDK, copyright 2026 Ralf Krümmel, and states that the product is licensed under GNU GPL version 3. The package preserves both files without modification. The corresponding SPDX identifier used by CITATION.cff and .zenodo.json is GPL-3.0-only.

The separate file LICENSE-STUDY-CC-BY-4.0 applies CC-BY-4.0 to the manuscript versions and original publication metadata only. It does not alter the GPL-3.0-only code licence.

## Build and runtime dependencies

The documented reproduction configuration requires CMake 3.22+, a C++20 compiler, and the platform threading facility requested by CMake. It disables optional Cortex, shared-library, and example targets. The CMake project may optionally find a Python interpreter for a separate test when shared-library targets are enabled; this optional path is not required by the packaged reproduction commands.

No package-manager manifest, vendored third-party source tree, FetchContent declaration, ExternalProject declaration, or source-level third-party licence/copyright marker was found in the included source scope during this review. This is a source-scope finding, not a claim about excluded material.

## Excluded material

The package intentionally excludes ai_runtime, prebuilt output, local model runtimes, caches, build directories, 3D assets, and interactive application directories. Their licences and redistribution terms are therefore not represented by this package and must not be implied by its GPL-3.0-only metadata.

## Remaining publication gate

This is a technical licence/dependency review, not legal advice. Before publication, the author should confirm provenance of every included source file, any later GitHub actions or release attachments, the chosen preprint/manuscript licence, and the accuracy of public metadata. No licence condition has been changed by this release candidate.
