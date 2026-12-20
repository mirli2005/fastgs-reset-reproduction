# Third-party code

The `fastgs/` directory contains the training, rendering, evaluation,
and CUDA sources from the team's local FastGS research snapshot. The
snapshot includes the team's restart experiments and does not correspond
to a single identified upstream commit. The repository version fixes
the source snapshot. Upstream FastGS is credited to Ren et al.

- [FastGS](https://github.com/fastgs/FastGS) MIT terms are in
  `fastgs/LICENSE`. The FastGS project also identifies 3DGS, Taming-3DGS,
  and Speedy-Splat as upstream dependencies with their own terms.
- The original [GraphDECO 3DGS](https://github.com/graphdeco-inria/gaussian-splatting)
  research license is in `fastgs/LICENSE_ORIGINAL.md` and
  `fastgs/LICENSE.md`. Keep the research license and source notices with
  any distribution of covered code. The bundled rasterizer and
  simple-knn have their own retained license files.
- [Fused SSIM](https://github.com/rahul-goel/fused-ssim) and
  [GLM](https://github.com/g-truc/glm) notices are included beside their
  respective sources.

Datasets and dependency weights are obtained separately under the
respective providers' terms.
