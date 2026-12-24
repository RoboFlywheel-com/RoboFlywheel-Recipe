# Third-party model terms

Recipe distributes its own integration code under Apache-2.0. The source
tree, wheel, and source distribution omit the external model implementations
and checkpoints listed below. Their licenses apply separately when you
obtain them. Hosted services also have their own terms.

The `dynhamer_hand_pose` adapter includes excerpts from
[HaMeR's `run.py`](https://github.com/ZhengdiYu/hamer/blob/2a5b8ee852d87fdb56d65df7fb0e473c0d4f7648/run.py).
At runtime, it matches these excerpts in a separately supplied script and
writes a local copy that uses SAM 3 for hand detection. The
[third-party notices](../recipe/THIRD_PARTY_NOTICES.txt) include the
copyright notice and MIT license for these excerpts.

For example, `track4world_trace` and the training backend load an external
Track4World checkout and locally provisioned weights. Recipe handles video
input, grid traces, and output storage. Both `hand_bbox` and
`dynhamer_hand_pose` can fetch the same SAM 3 checkpoint on demand when
online. A prepared cache or container image can therefore contain files
absent from the Recipe distribution.

Check the terms for the exact releases and checkpoints you use. The links
below point to upstream terms. This summary grants no additional rights.

## Restrictions by integration

| Recipe integration | External component | What to check before use |
| --- | --- | --- |
| `track4world_trace` and the Track4World training backend | [Track4World](https://github.com/TencentARC/Track4World/blob/master/LICENSE.txt) | The upstream license allows academic use only. It excludes commercial use and production deployments, including non-commercial production deployments. |
| Both Track4World paths | [Depth Anything 3 Nested Giant-Large 1.1](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE-1.1) | The DA3 checkpoint is licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Commercial use requires separate permission. Follow the attribution terms when sharing. Check the ConvNeXt checkpoint separately. |
| `dynhamer_hand_pose` and `mano_visualization` | Dyn-HaMR | The [license file](https://github.com/ZhengdiYu/Dyn-HaMR/blob/main/LICENSE) says MIT, while the [README](https://github.com/ZhengdiYu/Dyn-HaMR#license) limits code and models to non-commercial research. Obtain clarification from the rights holders before use outside that scope. Check the HaMeR and detector checkpoints separately. |
| `dynhamer_hand_pose` and `mano_visualization` | [MANO](https://mano.is.tue.mpg.de/license.html) | Obtain the model separately. The license requires prior written permission from Max-Planck to share the data or software with third parties. It also prohibits commercial use, including generating artifacts for commercial purposes. |
| `hand_bbox` and `dynhamer_hand_pose` | [SAM 3 checkpoint](https://huggingface.co/facebook/sam3) and [SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE) | Obtain access and follow Meta's terms. When sharing SAM materials or derivatives, provide the agreement and follow its distribution conditions. Acknowledge use in research publications. |
| `vipe_camera_pose` | [ViPE](https://github.com/nv-tlabs/vipe#license) | NVIDIA's own code is Apache-2.0. ViPE lists separate terms for incorporated code, including Unik3D under CC BY-NC-SA 4.0. Check the components and weights in your chosen release and pipeline before commercial use or redistribution. |
| `vipe_camera_pose` with the [ViPE 1.2.0 default pipeline](https://github.com/nv-tlabs/vipe/blob/v1.2.0/configs/pipeline/default.yaml) | [UniDepth](https://github.com/lpiccinelli-eth/UniDepth#license) | This pipeline selects `unidepth-l`. The UniDepth project declares CC BY-NC 4.0 for its software. Check the terms for the implementation and [checkpoint](https://huggingface.co/lpiccinelli/unidepth-v2-vitl14) used in your deployment. |

## Deployment and redistribution

- Keep model files outside the source tree. For Docker builds, leave
  `prewarm_models` disabled unless you intend to include prepared assets.
  Review any additional files supplied by extensions or custom build steps.
- Record the source revision, checkpoint identifier, applicable terms, and
  any separate permissions for each deployment. A local copy or a successful
  download provides no proof of permission for a particular use.
- Before publishing a cache, image, or training dataset, inspect its contents.
  Check redistribution rights for included code and weights and usage rights
  for generated artifacts separately. Include required notices and licenses.
- For hosted captioning, tagging, annotation, or embedding, check the provider's
  terms for uploading input data, retaining outputs, and using them for training.
